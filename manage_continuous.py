#!/usr/bin/env python3
"""
Management utility for continuous data collection system
Provides control over job queue, retries, and collection parameters
"""

import json
import uuid
from contextlib import ExitStack
import os
import sys
import subprocess
import time
import signal
import socket
from typing import Optional
import argparse
import fcntl
import re
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple

from hpc_metrics import append_event
from tools.attempt_history import attempt_key
from tools.route_difficulty import DifficultyModel


class ContinuousManager:
    def __init__(self, state_dir: str = None):
        if state_dir is None:
            project_root = os.environ.get('PROJECT_ROOT', os.getcwd())
            state_dir = os.environ.get('STATE_DIR') or os.path.join(project_root, 'collection_state')
        
        self.project_root = Path(os.environ.get('PROJECT_ROOT', os.getcwd()))
        self.state_dir = Path(state_dir)
        self.queue_file = self.state_dir / 'job_queue.json'
        self.gpu_status_file = self.state_dir / 'gpu_status.json'
        self.runtime_file = self.state_dir / 'runtime_estimates.json'
        self.completed_file = self.state_dir / 'completed_jobs.json'
        self.journal = self.state_dir / '.terminal-commit.json'
        self.lock_file = self.state_dir / '.scheduler.lock'

        self.node_name = os.environ.get('SLURMD_NODENAME') or os.uname().nodename
        # Prefer per-node GPU count; fall back to total or 8
        self.local_gpus = int(os.environ.get('LOCAL_GPUS')
                              or os.environ.get('GPUS_PER_NODE')
                              or os.environ.get('NUM_GPUS', 8))
        
        # Paths for discovering available routes and scenarios
        self.routes_dir = self.project_root / 'leaderboard/data/training_routes'
        self.scenarios_dir = self.project_root / 'leaderboard/data/scenarios'
        
        # Ensure state directory exists
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def _load_gpu_status(self) -> Dict[str, Any]:
        """Load gpu_status.json, supporting both legacy (flat) and v2 (namespaced) formats."""
        if self.gpu_status_file.exists():
            try:
                with open(self.gpu_status_file, 'r') as f:
                    return json.load(f)
            except json.JSONDecodeError:
                pass
        # Default to v2 namespaced schema
        return {"schema": 2, "nodes": {}}

    def _init_gpu_status_skeleton(self) -> Dict[str, Any]:
        """
        Return an EMPTY gpu status map.
        We purposely do NOT pre-populate the login node with fake GPUs.
        Real rows appear via healthbeats from workers.
        """
        return {"schema": 2, "nodes": {}}

    def _with_lock(self, func):
        """Execute function with file lock"""
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_file, 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                if self.journal.exists():
                    self._publish_terminal(json.loads(self.journal.read_text()))
                return func()
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
    
    def _commit_terminal(self, queue, changed, entries):
        """Persist intent before either view changes. Caller holds the scheduler lock."""
        gpu_state = self._load_gpu_status()
        for row in entries:
            if row.get("gpu") is None or not row.get("node"):
                continue
            node = gpu_state.setdefault("nodes", {}).setdefault(row["node"], {})
            totals = node.setdefault(str(row["gpu"]), {"jobs_completed": 0, "total_runtime": 0})
            totals["jobs_completed"] = int(totals.get("jobs_completed") or 0) + int(row["status"] == "completed")
            totals["total_runtime"] = int(totals.get("total_runtime") or 0) + max(0, row.get("duration") or 0)
        events = self.state_dir / "metrics" / "events.jsonl"
        intent = {'queue_rows': changed, 'attempts': entries, 'gpu_state': gpu_state,
                  'event_offset': events.stat().st_size if events.exists() else 0}
        _atomic_write_json(self.journal, intent)
        self._publish_terminal(intent, queue)

    def _publish_terminal(self, intent, queue=None):
        replay = queue is None
        if replay:
            queue = json.loads(self.queue_file.read_text())
            by_id = {row['id']: row for row in intent['queue_rows']}
            queue['jobs'] = [by_id.get(row['id'], row) for row in queue['jobs']]
        history = json.loads(self.completed_file.read_text()) if self.completed_file.exists() else {'jobs': []}
        known = {attempt_key(row) for row in history['jobs']}
        new_entries = [row for row in intent['attempts'] if attempt_key(row) not in known]
        history['jobs'].extend(new_entries)
        _atomic_write_json(self.completed_file, history)
        _atomic_write_json(self.queue_file, queue)
        _atomic_write_json(self.gpu_status_file, intent["gpu_state"])
        recorded = set()
        events = self.state_dir / "metrics" / "events.jsonl"
        if replay and events.exists():
            with events.open("rb") as src:
                src.seek(intent["event_offset"])
                for line in src:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get("event") == "end":
                        recorded.add(attempt_key(event))
        for row in intent["attempts"]:
            if attempt_key(row) not in recorded:
                self._job_event("end", row)
        self.journal.unlink()

    def _job_event(self, event, row):
        fields = ("id", "attempt_id", "attempts", "start_time", "allocation_id", "agent", "node", "gpu", "status", "exit_code")
        record = {key: row.get(key) for key in fields}
        record.update(event=event, ts=row.get("start_time" if event == "start" else "end_time") or row.get("reclaimed_at"))
        try:
            append_event(self.state_dir / "metrics" / "events.jsonl", record)
        except OSError as exc:
            print(f"Could not record {event} telemetry: {exc}", file=sys.stderr)

    def _attempt_lock(self, job_id):
        locks = self.state_dir / 'worker_locks'
        locks.mkdir(exist_ok=True)
        return (locks / ('%d.lock' % job_id)).open('a+')

    def _attempt_is_live(self, job):
        # Caller holds the scheduler lock, so a new owner cannot intervene.
        with self._attempt_lock(job['id']) as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def _discover_routes_and_scenarios(self, include_smoke: bool = False) -> Dict[str, List[str]]:
        """
        Discover available route files and their corresponding scenarios.
        Returns a mapping of town -> list of route files for that town.

        `*_smoke.xml` files (generated for `reset --smoke`) are excluded from
        normal discovery so they never pollute a full sweep; pass
        include_smoke=True to surface them.
        """
        town_routes = {}

        if not self.routes_dir.exists():
            print(f"Warning: Routes directory not found at {self.routes_dir}")
            return {}

        # Find all route XML files
        route_files = list(self.routes_dir.glob('*.xml'))

        for route_file in route_files:
            if route_file.name.endswith('_smoke.xml') and not include_smoke:
                continue
            # Extract town number from filename (e.g., routes_town01_short.xml -> 01)
            match = re.search(r'routes_town(\d+)_', route_file.name, flags=re.IGNORECASE)
            if match:
                town_num = match.group(1)
                
                # Check if corresponding scenario file exists
                scenario_file = self.scenarios_dir / f'town{town_num}_all_scenarios.json'
                if scenario_file.exists():
                    town_routes.setdefault(town_num, []).append(route_file.name)
                else:
                    print(f"Warning: No scenario file found for {route_file.name} "
                          f"(expected {scenario_file})")
        
        # Sort routes within each town
        for town in town_routes:
            town_routes[town].sort()
        
        return town_routes
    
    def _get_valid_combinations(self, agents_list: List[str] = None,
                               weather_list: List[int] = None,
                               routes_list: List[str] = None,
                               include_smoke: bool = False) -> List[Dict]:
        """
        Generate only valid combinations of agent/weather/route.
        Ensures routes are matched with their correct town scenarios.
        """
        # Discover available routes grouped by town
        town_routes = self._discover_routes_and_scenarios(include_smoke=include_smoke)
        
        if not town_routes:
            print("ERROR: No valid route/scenario combinations found!")
            print(f"  Checked routes dir: {self.routes_dir}")
            print(f"  Checked scenarios dir: {self.scenarios_dir}")
            return []
        
        # Default agents
        if agents_list is None:
            configs_dir = self.project_root / 'leaderboard/team_code/configs'
            agents_list = [f.stem for f in configs_dir.glob('*.yaml')] if configs_dir.exists() else []
            if not agents_list:
                print("Warning: No agent configs found, using default")
                agents_list = ['interfuser']
        
        # Default weather: 0-20 covers all CARLA presets including night conditions.
        # (0=ClearNoon … 13=SoftRainSunset; 14=ClearNight … 20=HardRainNight)
        if weather_list is None:
            weather_list = list(range(21))  # 0-20
        
        if not weather_list or any(w < 0 or w >= 21 for w in weather_list):
            raise ValueError("Weather indices must be in the range 0 through 20")

        # Filter routes if specific ones requested
        if routes_list is not None:
            filtered_town_routes = {}
            for town, routes in town_routes.items():
                filtered = [r for r in routes if r in routes_list]
                if filtered:
                    filtered_town_routes[town] = filtered
            town_routes = filtered_town_routes
        
        # Generate combinations
        combinations = []
        
        print(f"\nDiscovered routes by town:")
        for town, routes in sorted(town_routes.items()):
            print(f"  Town {town}: {len(routes)} routes")
            for route in routes:
                print(f"    - {route}")
        
        print(f"\nGenerating combinations:")
        print(f"  Agents: {agents_list}")
        print(f"  Weather conditions: {len(weather_list)} (indices: {min(weather_list)}-{max(weather_list)})")
        print(f"  Towns with routes: {sorted(town_routes.keys())}")
        
        for agent in agents_list:
            for weather_idx in weather_list:
                for town, routes in sorted(town_routes.items()):
                    for route in routes:
                        combinations.append({
                            'agent': agent,
                            'weather': weather_idx,
                            'route': route,
                            'town': town,
                            'status': 'pending',
                            'attempts': 0,
                        })
        
        print(f"\nTotal valid combinations: {len(combinations)}")
        return combinations

    def _ensure_smoke_routes(self, towns=('01', '03', '04', '05')) -> List[str]:
        """Generate minimal single-route files for a fast smoke test.

        For each town, extracts the FIRST <route> from routes_town{NN}_tiny.xml
        into routes_town{NN}_smoke.xml (idempotent). Returns the smoke filenames
        that were successfully created. One short route per town is enough to
        validate the pipeline end-to-end without running the hundreds of routes
        a full *_tiny.xml file contains.
        """
        import xml.etree.ElementTree as ET
        created = []
        for nn in towns:
            src = self.routes_dir / f'routes_town{nn}_tiny.xml'
            if not src.exists():
                print(f"[smoke] skip town{nn}: {src.name} not found")
                continue
            try:
                root = ET.parse(str(src)).getroot()
                first = root.find('route')
                if first is None:
                    print(f"[smoke] skip town{nn}: no <route> in {src.name}")
                    continue
                new_root = ET.Element(root.tag, root.attrib)
                new_root.append(first)
                out = self.routes_dir / f'routes_town{nn}_smoke.xml'
                ET.ElementTree(new_root).write(str(out), encoding='utf-8', xml_declaration=True)
                created.append(out.name)
            except Exception as e:
                print(f"[smoke] failed to build town{nn} smoke route: {e}")
        return created

    def _git_provenance(self):
        """Return (sha, dirty) for the project repo; ('unknown', None) on failure."""
        try:
            sha = subprocess.check_output(
                ['git', '-C', str(self.project_root), 'rev-parse', 'HEAD'],
                text=True, stderr=subprocess.DEVNULL).strip()
            dirty = bool(subprocess.check_output(
                ['git', '-C', str(self.project_root), 'status', '--porcelain'],
                text=True, stderr=subprocess.DEVNULL).strip())
            return sha, dirty
        except Exception:
            return 'unknown', None

    def _write_manifest(self, save_path, job, agent_cfg, routes_file,
                        scenarios_file, weather_idx, run_dir, seed, gpu=None):
        """Write a provenance manifest so any run is reproducible/citable.

        Records exactly what produced the run: agent + config (with content hash),
        route/scenario files, weather, seed, image, git SHA, host/gpu, time.
        """
        import hashlib
        cfg_sha = None
        try:
            with open(agent_cfg, 'rb') as f:
                cfg_sha = hashlib.sha256(f.read()).hexdigest()
        except Exception:
            pass
        sha, dirty = self._git_provenance()
        manifest = {
            'agent': job.get('agent'),
            'agent_config': str(agent_cfg),
            'agent_config_sha256': cfg_sha,
            'route_file': str(routes_file),
            'route_name': job.get('route'),
            'scenarios_file': str(scenarios_file),
            'town': job.get('town'),
            'weather_index': weather_idx,
            'weather_preset': os.environ.get('WEATHER_PRESET'),
            'seed': seed,
            'tm_seed': seed,
            'provider_seed': seed,
            'carla_sif': os.environ.get('CARLA_SIF'),
            'git_sha': sha,
            'git_dirty': dirty,
            'node': self.node_name,
            'gpu': gpu,
            'job_id': job.get('id'),
            'attempt': job.get('attempts'),
            'attempt_id': job.get('attempt_id'),
            'allocation_id': job.get('allocation_id'),
            'created_at': datetime.utcnow().isoformat() + 'Z',
            'checkpoint': os.path.join(run_dir, 'results.json'),
        }
        _atomic_write_json(Path(save_path) / 'manifest.json', manifest)

    def _derive_gpu_id(self, fallback_port: int) -> int:
        env_gpu = os.environ.get('GPU_ID')
        if env_gpu is not None and str(env_gpu).isdigit():
            return int(env_gpu)
        base = int(os.environ.get('BASE_RPC_PORT', '2000'))
        spacing = int(os.environ.get('PORT_SPACING', '100'))
        try:
            return max(0, (int(fallback_port) - base) // spacing)
        except Exception:
            return 0

    def _purge_sensor_stage(self, save_path: str) -> None:
        """Remove a finished job's node-local sensor staging dir (best-effort).

        Path layout mirrors leaderboard/team_code/sensor_stager.py
        (stage_root / _safe_name(save_path)).
        """
        try:
            try:
                from team_code.sensor_stager import discard_partial_stage
            except ModuleNotFoundError:  # host-side manager, outside the leaderboard package
                from leaderboard.team_code.sensor_stager import discard_partial_stage
            root = os.environ.get('HPC_CARLA_STAGE_ROOT') or '/dev/shm/hpc_carla_stage'
            name = str(save_path).strip('/').replace('/', '__').replace(' ', '_') or 'route'
            discard_partial_stage(os.path.join(root, name))
        except Exception:
            pass

    def _health_path(self, gpu_id: int) -> Path:
        return self.state_dir / 'health' / f"{self.node_name}_gpu{gpu_id}.json"

    def _write_health(self, gpu_id: int, status: str, message: str = "",
                      rpc_port: int = None, tm_port: int = None, current_job: int = None):
        p = self._health_path(gpu_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = _safe_read_json(p) if p.exists() else {}
        data.update({
            "node": self.node_name,
            "gpu_id": int(gpu_id),
            "status": status,
            "message": message,
            "rpc_port": rpc_port,
            "tm_port": tm_port,
            "current_job": current_job,
            "last_heartbeat": datetime.utcnow().isoformat() + 'Z'
        })
        _atomic_write_json(p, data)

    def _route_scores(self, route_names):
        model = DifficultyModel(self.routes_dir, self.scenarios_dir, strict=True)
        return {name: sum(model.route_terms(name)) for name in sorted(set(route_names))}

    def reset_queue(self, agents: List[str] = None, weather: List[int] = None,
                   routes: List[str] = None, smoke: bool = False, limit: int = None):
        """Reset the job queue with specified combinations.

        smoke=True builds a tiny validation queue: tiny routes only + weather 0
        (unless routes/weather are given explicitly), so the pipeline can be
        validated end-to-end in ~1h instead of the full multi-day sweep.
        limit=N caps the queue at N jobs, interleaved across agents so a small
        cap still exercises every agent.
        """
        agents_list, weather_list, routes_list = agents, weather, routes
        # Smoke preset: smallest representative slice that still touches
        # every agent. Only fills in defaults the caller didn't specify.
        # NB: *_tiny.xml files contain hundreds of short routes each, so we
        # generate single-route *_smoke.xml files instead of using them.
        if smoke:
            if routes_list is None:
                routes_list = self._ensure_smoke_routes()
                if not routes_list:
                    print("ERROR: could not generate any smoke routes")
                    return 0
                print(f"[smoke] using single-route files: {routes_list}")
            if weather_list is None:
                weather_list = [0]
                print("[smoke] using weather [0]")

        # Get valid combinations
        combinations = self._get_valid_combinations(agents_list, weather_list, routes_list,
                                                    include_smoke=smoke)
        if not combinations:
            print("ERROR: No valid combinations could be generated!")
            return 0

        route_scores = self._route_scores(j['route'] for j in combinations)

        def _reset(combinations):
            if self.queue_file.exists():
                with self.queue_file.open() as f:
                    existing = json.load(f)['jobs']
                if any(j.get('status') == 'running' and self._attempt_is_live(j) for j in existing):
                    raise RuntimeError("Cannot reset while workers own running jobs")
            # Cap total jobs, interleaving by agent so a small limit stays balanced.
            if limit and limit > 0 and len(combinations) > limit:
                from collections import defaultdict, deque
                by_agent = defaultdict(deque)
                for c in combinations:
                    by_agent[c['agent']].append(c)
                queues = list(by_agent.values())
                interleaved = []
                while queues and len(interleaved) < limit:
                    for q in [q for q in queues if q]:
                        interleaved.append(q.popleft())
                        if len(interleaved) >= limit:
                            break
                    queues = [q for q in queues if q]
                print(f"[limit] capping {len(combinations)} -> {len(interleaved)} jobs")
                combinations = interleaved
            
            # Generate jobs
            jobs = []
            for job_id, combo in enumerate(combinations):
                jobs.append({
                    'id': job_id,
                    'agent': combo['agent'],
                    'weather': combo['weather'],
                    'route': combo['route'],
                    'town': combo['town'],
                    'status': 'pending',
                    'attempts': 0,
                    'gpu': None,
                    'start_time': None,
                    'end_time': None,
                    'duration': None
                })
            
            _atomic_write_json(self.queue_file, {'jobs': jobs, 'total': len(jobs), 'completed': 0,
                                                 'route_difficulty': route_scores})
            
            # IMPORTANT: write an EMPTY gpu status skeleton (no fake login-node rows)
            _atomic_write_json(self.gpu_status_file, self._init_gpu_status_skeleton())
            
            # Reset completed jobs
            _atomic_write_json(self.completed_file, {'jobs': []})
            
            # Initial runtime estimates (heuristic by route length)
            runtime_estimates = {'default': 3600, 'combinations': {}}
            for job in jobs:
                key = f"{job['agent']}_{job['route']}"
                if key not in runtime_estimates['combinations']:
                    if 'short' in job['route']:
                        runtime_estimates['combinations'][key] = 1800
                    elif 'long' in job['route']:
                        runtime_estimates['combinations'][key] = 5400
                    else:
                        runtime_estimates['combinations'][key] = 3600
            _atomic_write_json(self.runtime_file, runtime_estimates)
            
            print(f"\nQueue reset with {len(jobs)} valid jobs")
            jobs_by_town = {}
            for job in jobs:
                jobs_by_town[job['town']] = jobs_by_town.get(job['town'], 0) + 1
            print("\nJobs per town:")
            for town in sorted(jobs_by_town.keys()):
                print(f"  Town {town}: {jobs_by_town[town]} jobs")
            return len(jobs)
        
        return self._with_lock(lambda: _reset(combinations))
    
    def reclaim_stale(self, stale_hours: float = 6.0):
        """Recover jobs stuck in 'running' state whose workers are no longer alive.

        A job is considered stale once it has been 'running' for longer than
        `stale_hours`. For each stale job:
          - If its results.json shows the leaderboard evaluated the whole route
            file, the evaluation finished but _finish() never recorded it: mark
            the job completed and add an entry to completed_jobs.json.
          - Otherwise reset it to pending so it is retried. (The retry starts the
            route file from its first route again and, being a later attempt,
            archives the previous output before starting a fresh job directory.)

        run_summary.json is deliberately not the completion signal: the agent
        writes it at the end of every route (and only when data collection is
        on), so it exists as soon as a single route has finished.
        """
        def _label_weather(idx):
            try: return f"weather_{int(idx)}"
            except: return f"weather_{idx}"

        def _label_map(tn):
            try: return f"map_{int(tn):02d}"
            except: return f"map_{tn or 'unknown'}"

        def _reclaim():
            with open(self.queue_file, 'r') as f:
                q = json.load(f)

            dataset_dir = os.environ.get('DATASET_DIR',
                str(self.project_root / 'dataset'))
            now = datetime.utcnow()
            terminal = []
            # A pre-journal worker may already have published its final queue row.
            history = json.loads(self.completed_file.read_text()) if self.completed_file.exists() else {"jobs": []}
            known = {attempt_key(r) for r in history["jobs"]}
            missing = [dict(r) for r in q["jobs"] if r.get("status") in ("completed", "failed")
                       and attempt_key(r) not in known]
            changed = []
            reclaimed_pending = 0

            for job in q['jobs']:
                if job.get('status') != 'running':
                    continue
                if self._attempt_is_live(job):
                    continue
                start = job.get('start_time')
                if start:
                    try:
                        elapsed = (now - datetime.fromisoformat(start.rstrip('Z'))).total_seconds() / 3600.0
                        if elapsed < stale_hours:
                            continue  # still young enough to be legitimately running
                    except Exception:
                        pass  # unparseable timestamp — treat as stale

                route_stem  = Path(job['route']).stem
                weather_lbl = _label_weather(job.get('weather', 0))
                map_lbl     = _label_map(job.get('town', ''))
                save_path   = os.path.join(dataset_dir, job['agent'], weather_lbl, map_lbl, route_stem)
                if job.get('repeat') is not None:  # same suffix run_next_job applies
                    save_path = '%s_rep%02d' % (save_path, int(job['repeat']))

                whole_file_done, cp = _attempt_checkpoint(save_path, job)
                changed.append(job)
                if whole_file_done:
                    # The evaluation finished — mark completed and archive it.
                    job['status']   = 'failed' if _policy_error(cp) else 'completed'
                    job['end_time'] = job.get('end_time') or now.isoformat() + 'Z'
                    try:
                        with open(Path(save_path) / 'run_summary.json') as sf:
                            job['global_steps'] = json.load(sf).get('global_steps')
                    except Exception:
                        pass
                    job.update(_checkpoint_scores(cp))
                    terminal.append(dict(job))
                else:
                    if job.get("attempt_id"):
                        # The worker's actual end time is unknowable after death.
                        terminal.append(dict(job, status="failed", end_time=None, duration=None,
                                             reclaimed_at=now.isoformat() + 'Z', **_checkpoint_scores(cp)))
                    job['status']   = 'pending'
                    job['end_time'] = None
                    reclaimed_pending += 1

            if missing:
                # Older writes can leave history behind the queue. The old GPU
                # total may already include the job, so do not increment it.
                history["jobs"].extend(missing)
                _atomic_write_json(self.completed_file, history)
            if terminal:
                self._commit_terminal(q, changed, terminal)
            elif reclaimed_pending:
                _atomic_write_json(self.queue_file, q)

            reclaimed_complete = sum(j["status"] == "completed" for j in terminal)
            print(f"Reclaimed {reclaimed_complete} completed + {reclaimed_pending} pending (was stale-running)")
            return reclaimed_complete, reclaimed_pending

        return self._with_lock(_reclaim)

    def retry_failed(self, max_attempts: int = 3):
        """Reset failed jobs for retry"""
        def _retry():
            with open(self.queue_file, 'r') as f:
                queue_data = json.load(f)
            retry_count = 0
            for job in queue_data['jobs']:
                if job['status'] == 'failed' and job['attempts'] < max_attempts:
                    job['status'] = 'pending'
                    retry_count += 1
            _atomic_write_json(self.queue_file, queue_data)
            print(f"Reset {retry_count} failed jobs for retry")
            return retry_count
        return self._with_lock(_retry)
    
    def add_jobs(self, agent: str, weather: List[int] = None, routes: List[str] = None):
        """Add new jobs to the queue"""
        combinations = self._get_valid_combinations([agent], weather, routes)
        if not combinations:
            return 0
        route_scores = self._route_scores(j['route'] for j in combinations)
        def _add(agent_name):
            with open(self.queue_file, 'r') as f:
                queue_data = json.load(f)
            max_id = max((j['id'] for j in queue_data['jobs']), default=-1)
            job_id = max_id + 1
            
            new_jobs = []
            for combo in combinations:
                new_jobs.append({
                    'id': job_id,
                    'agent': combo['agent'],
                    'weather': combo['weather'],
                    'route': combo['route'],
                    'town': combo['town'],
                    'status': 'pending',
                    'attempts': 0,
                    'gpu': None,
                    'start_time': None,
                    'end_time': None,
                    'duration': None
                })
                job_id += 1
            
            queue_data.setdefault('route_difficulty', {}).update(route_scores)
            queue_data['jobs'].extend(new_jobs)
            queue_data['total'] = len(queue_data['jobs'])
            _atomic_write_json(self.queue_file, queue_data)
            
            with open(self.runtime_file, 'r') as f:
                runtime_data = json.load(f)
            for job in new_jobs:
                key = f"{job['agent']}_{job['route']}"
                if key not in runtime_data['combinations']:
                    if 'short' in job['route']:
                        runtime_data['combinations'][key] = 1800
                    elif 'long' in job['route']:
                        runtime_data['combinations'][key] = 5400
                    else:
                        runtime_data['combinations'][key] = 3600
            _atomic_write_json(self.runtime_file, runtime_data)
            
            print(f"Added {len(new_jobs)} new valid jobs for agent '{agent_name}'")
            return len(new_jobs)
        return self._with_lock(lambda: _add(agent))
    
    def cancel_pending(self, agent: str = None):
        """Cancel pending jobs"""
        def _cancel(agent_name):
            with open(self.queue_file, 'r') as f:
                queue_data = json.load(f)
            cancel_count = 0
            for job in queue_data['jobs']:
                if job['status'] == 'pending' and (agent_name is None or job['agent'] == agent_name):
                    job['status'] = 'cancelled'
                    cancel_count += 1
            _atomic_write_json(self.queue_file, queue_data)
            if agent_name:
                print(f"Cancelled {cancel_count} pending jobs for agent '{agent_name}'")
            else:
                print(f"Cancelled all {cancel_count} pending jobs")
            return cancel_count
        return self._with_lock(lambda: _cancel(agent))
    
    def _scan_health(self) -> list:
        """Return list of live healthbeats found under state_dir/health."""
        health_dir = self.state_dir / 'health'
        entries = []
        if health_dir.exists():
            for p in sorted(health_dir.glob('*.json')):
                try:
                    with open(p) as f:
                        d = json.load(f)
                    entries.append(d)
                except Exception:
                    pass
        return entries

    def get_status(self):
        """Get current collection status"""
        try:
            with open(self.queue_file, 'r') as f:
                queue_data = json.load(f)
            # Try to load gpu_status (may be empty by design)
            if self.gpu_status_file.exists():
                with open(self.gpu_status_file, 'r') as f:
                    gpu_status = json.load(f)
            else:
                gpu_status = {"schema": 2, "nodes": {}}
            with open(self.runtime_file, 'r') as f:
                runtime_data = json.load(f)
            
            # Derive ALL counts from job statuses. The stored 'completed'/'total'
            # fields are written once at reset and never updated, so trusting them
            # makes status/summary always report "completed: 0".
            jobs = queue_data.get('jobs', [])
            def _n(*statuses):
                return sum(1 for j in jobs if j.get('status') in statuses)

            # gpus_active from the queue's running set (distinct node/gpu): workers
            # write 'busy' heartbeats once at job start and never refresh them, so
            # counting busy beats over-counts (stale beats from old/other runs,
            # e.g. months-old files, linger). The queue running set is the truth.
            running_jobs = [j for j in jobs if j.get('status') in ('assigned', 'running')]
            active_gpus = {(j.get('node'), j.get('gpu')) for j in running_jobs}

            # gpus_idle: only FRESH idle beats (idle workers re-write their beat
            # ~every 15s, so a live idle GPU is <~20s old; stale idle beats from
            # dead/old allocations are minutes-to-months old and must be dropped).
            # Also exclude any GPU already counted active, and dedup by node/gpu —
            # so active + idle can't exceed the live GPU count.
            fresh_sec = float(os.environ.get('HEARTBEAT_FRESH_SEC', '120'))
            def _beat_age(b):
                ts = b.get('last_heartbeat') or b.get('timestamp')
                if not ts:
                    return float('inf')
                try:  # beats are naive-UTC isoformat + 'Z'
                    s = str(ts).replace('Z', '').replace('+00:00', '')
                    return (datetime.utcnow() - datetime.fromisoformat(s)).total_seconds()
                except Exception:
                    return float('inf')
            idle_gpus = set()
            for b in self._scan_health():
                if (b.get('status') or '').lower() != 'idle':
                    continue
                if _beat_age(b) > fresh_sec:
                    continue
                key = (b.get('node'), b.get('gpu_id'))
                if key not in active_gpus:
                    idle_gpus.add(key)

            status = {
                'total': len(jobs),
                'completed': _n('completed'),
                'pending': _n('pending'),
                'running': len(running_jobs),
                'failed': _n('failed'),
                'cancelled': _n('cancelled'),
                'gpus_active': len(active_gpus),
                'gpus_idle': len(idle_gpus)
            }
            return status
        except FileNotFoundError:
            return None
    
    def export_results(self, output_file: str = 'collection_results.json'):
        """Export completed job results"""
        try:
            completed_data = self._with_lock(lambda: json.loads(self.completed_file.read_text()))
            latest = {row['id']: row for row in completed_data['jobs']}
            completed = [row for row in latest.values() if row.get('status') == 'completed']
            results = {
                'summary': {
                    'total_completed': len(completed),
                    'export_time': datetime.utcnow().isoformat() + 'Z'
                },
                'jobs': completed_data['jobs'],
                'statistics': {}
            }
            
            if completed_data['jobs']:
                durations = [j['duration'] for j in completed_data['jobs'] if j.get('duration')]
                if durations:
                    results['statistics'] = {
                        'total_runtime': sum(durations),
                        'average_duration': sum(durations) / len(durations),
                        'min_duration': min(durations),
                        'max_duration': max(durations)
                    }
                
                by_agent = {}
                for job in completed_data['jobs']:
                    agent = job['agent']
                    # 'duration' is None for entries recovered by `reclaim`.
                    by_agent.setdefault(agent, []).append(job.get('duration') or 0)
                
                results['by_agent'] = {
                    agent: {
                        'count': len(times),
                        'total_time': sum(times),
                        'avg_time': sum(times) / len(times) if times else 0
                    }
                    for agent, times in by_agent.items()
                }
                
                by_town = {}
                for job in completed_data['jobs']:
                    town = job.get('town', 'unknown')
                    by_town.setdefault(town, {'completed': 0, 'total_time': 0})
                    by_town[town]['total_time'] += job.get('duration') or 0
                
                for job in completed:
                    by_town[job.get('town', 'unknown')]['completed'] += 1
                results['by_town'] = by_town
            
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            
            print(f"Exported results to {output_file}")
            return output_file
        
        except FileNotFoundError:
            print("No completed jobs found")
            return None
    
    def prune_redundant(self, dry_run: bool = False) -> int:
        """Retain all conditions until an axis-specific pruning rule is validated."""
        print("Scalar difficulty orders dispatch only. All pending conditions are retained.")
        return 0

    def optimize_runtime_estimates(self):
        """Optimize runtime estimates based on completed jobs"""
        def _optimize():
            with open(self.completed_file, 'r') as f:
                completed_data = json.load(f)
            with open(self.runtime_file, 'r') as f:
                runtime_data = json.load(f)
            
            if not completed_data['jobs']:
                print("No completed jobs to analyze")
                return 0
            
            combinations = {}
            for job in completed_data['jobs']:
                if job.get('status') == 'completed' and job.get('duration'):
                    key = f"{job['agent']}_{job['route']}"
                    combinations.setdefault(key, []).append(job['duration'])
            
            updates = 0
            for key, durations in combinations.items():
                if len(durations) >= 2:
                    durations.sort()
                    median = durations[len(durations)//2]
                    old_estimate = runtime_data['combinations'].get(key, runtime_data['default'])
                    new_estimate = 0.7 * median + 0.3 * old_estimate
                    runtime_data['combinations'][key] = new_estimate
                    updates += 1
                    print(f"Updated {key}: {old_estimate:.0f}s -> {new_estimate:.0f}s")
            
            _atomic_write_json(self.runtime_file, runtime_data)
            print(f"Optimized {updates} runtime estimates")
            return updates
        return self._with_lock(_optimize)
    
    def show_runtime_analysis(self):
        """Show detailed runtime analysis"""
        try:
            with open(self.completed_file, 'r') as f:
                completed_data = json.load(f)
            with open(self.runtime_file, 'r') as f:
                runtime_data = json.load(f)
            with open(self.queue_file, 'r') as f:
                queue_data = json.load(f)
            
            if not completed_data['jobs']:
                print("No completed jobs to analyze")
                return
            
            print("\nRUNTIME ANALYSIS")
            print("="*60)
            
            failed_jobs = [j for j in queue_data['jobs'] if j['status'] == 'failed']
            if failed_jobs:
                print("\nFAILURE ANALYSIS:")
                print(f"Total failed jobs: {len(failed_jobs)}")
                failures_by_town = {}
                for job in failed_jobs:
                    failures_by_town.setdefault(job.get('town', 'unknown'), []).append(job)
                print("\nFailures by town:")
                for town, jobs in sorted(failures_by_town.items()):
                    print(f"  Town {town}: {len(jobs)} failures")
                    failed_routes = set(j['route'] for j in jobs)
                    for route in sorted(failed_routes):
                        count = sum(1 for j in jobs if j['route'] == route)
                        print(f"    - {route}: {count} failures")
            
            by_agent = {}
            for job in completed_data['jobs']:
                if job.get('status') == 'completed' and job.get('duration'):
                    a = job['agent']
                    by_agent.setdefault(a, {'durations': [], 'routes': {}})
                    by_agent[a]['durations'].append(job['duration'])
                    r = job['route']
                    by_agent[a]['routes'].setdefault(r, []).append(job['duration'])
            
            for agent, data in sorted(by_agent.items()):
                durations = data['durations']
                avg_time = sum(durations) / len(durations)
                min_time = min(durations); max_time = max(durations)
                print(f"\n{agent}:")
                print(f"  Jobs completed: {len(durations)}")
                print(f"  Average time: {str(timedelta(seconds=int(avg_time)))}")
                print(f"  Min/Max: {str(timedelta(seconds=int(min_time)))} - {str(timedelta(seconds=int(max_time)))}")
                print("  By route:")
                for route, route_times in sorted(data['routes'].items()):
                    route_avg = sum(route_times) / len(route_times)
                    estimate_key = f"{agent}_{route}"
                    estimate = runtime_data['combinations'].get(estimate_key, runtime_data['default'])
                    accuracy = (1 - abs(route_avg - estimate) / max(route_avg, 1e-6)) * 100
                    print(f"    {route[:30]:30} Avg: {route_avg:6.0f}s Est: {estimate:6.0f}s ({accuracy:.0f}% accurate)")
            print("="*60)
        except FileNotFoundError:
            print("State files not found")
    
    def check_setup(self):
        """Check if the environment is properly set up"""
        print("\nCHECKING SETUP")
        print("="*60)
        if self.routes_dir.exists():
            route_files = list(self.routes_dir.glob('*.xml'))
            print(f"✓ Routes directory exists: {self.routes_dir}")
            print(f"  Found {len(route_files)} route files")
        else:
            print(f"✗ Routes directory not found: {self.routes_dir}")
        
        if self.scenarios_dir.exists():
            scenario_files = list(self.scenarios_dir.glob('*.json'))
            print(f"✓ Scenarios directory exists: {self.scenarios_dir}")
            print(f"  Found {len(scenario_files)} scenario files")
        else:
            print(f"✗ Scenarios directory not found: {self.scenarios_dir}")
        
        town_routes = self._discover_routes_and_scenarios()
        if town_routes:
            print(f"\n✓ Found {sum(len(r) for r in town_routes.values())} valid route/scenario combinations")
            for town, routes in sorted(town_routes.items()):
                print(f"  Town {town}: {len(routes)} routes")
        else:
            print("\n✗ No valid route/scenario combinations found!")
        
        configs_dir = self.project_root / 'leaderboard/team_code/configs'
        if configs_dir.exists():
            agent_configs = list(configs_dir.glob('*.yaml'))
            print(f"\n✓ Agent configs directory exists: {configs_dir}")
            print(f"  Found {len(agent_configs)} agent configurations:")
            for config in agent_configs:
                print(f"    - {config.stem}")
        else:
            print(f"\n✗ Agent configs directory not found: {configs_dir}")
        print("="*60)

    def run_next_job(self, host: str = "127.0.0.1", port: int = 2000, tm_port: int = 5000, extra_args: list = None) -> int:
        """
        Pop the next pending job from the queue and execute it via the CARLA leaderboard evaluator.
        Returns process return code (0 on success), or 2 if no pending jobs.
        """
        with ExitStack() as leases:
            return self._run_with_lease(leases, host, port, tm_port)

    def _run_with_lease(self, leases, host, port, tm_port):

        _runtime_estimates = []   # loaded once; see _estimate_sec

        def _estimate_sec(job):
            # prefer longest first (your heuristic), but also prefer fewer attempts
            # This is evaluated inside the sort key, i.e. once per pending job while
            # the scheduler lock is held, so read the estimates file only once.
            if not _runtime_estimates:
                try:
                    with open(self.runtime_file, 'r') as f:
                        _runtime_estimates.append(json.load(f))
                except Exception:
                    _runtime_estimates.append({"default": 3600, "combinations": {}})
            rt = _runtime_estimates[0]
            key = f"{job['agent']}_{job['route']}"
            est = rt.get("combinations", {}).get(key, rt.get("default", 3600))
            return int(est)

        def _illum_bin(job):
            # Illumination bin of a job's weather preset (see tools/weather_axes.py):
            #   idx 0-13 alternate Noon (even) / Sunset (odd); 14-20 are Night (sun -90).
            w = int(job.get('weather', 0))
            return 'night' if w >= 14 else ('sunset' if w % 2 else 'noon')

        # Legacy queues acquire their cache on first use. Parse outside the
        # scheduler lock and merge only route names still present on reservation.
        recovered_scores = {}

        def _reserve_next():
            with open(self.queue_file, 'r') as f:
                q = json.load(f)

            # Balance retries and illumination coverage, then drain each tied
            # condition across agents before moving to the next condition.
            def output_key(j):
                return (j['agent'], str(j.get('weather', 0)), str(j.get('town', '')).lstrip('0'),
                        Path(j['route']).stem, j.get('repeat'))

            occupied = {output_key(j) for j in q['jobs'] if j.get('status') == 'running'}
            pending = [j for j in q['jobs'] if j.get('status') == 'pending' and output_key(j) not in occupied]
            if not pending:
                return None

            # ── Illumination-stratified coverage ─────────────────────────────
            # Hardest-first alone marches down the _WEATHER_DIFF ranking and never
            # reaches the bright presets, so the completed sample collapses onto
            # night+rain (weathers 14-20): illumination ends up unsampled and its
            # per-model sensitivity is unidentifiable (tools/sensitivity_matrix.py).
            # Guarantee COVERAGE_QUOTA finished jobs per (agent, illumination-bin)
            # BEFORE reverting to pure hardest-first. COVERAGE_QUOTA=0 disables it
            # (the key below then collapses to the original hardest-first sort).
            try:
                _quota = int(os.environ.get('COVERAGE_QUOTA', '3'))
            except ValueError:
                _quota = 3
            _cov = {}
            if _quota > 0:
                for j in q['jobs']:
                    if j.get('status') in ('completed', 'running'):
                        k = (j.get('agent', ''), _illum_bin(j))
                        _cov[k] = _cov.get(k, 0) + 1

            route_scores = q.setdefault('route_difficulty', {})
            missing = {j['route'] for j in pending} - route_scores.keys()
            if missing - recovered_scores.keys():
                return missing
            route_scores.update((name, recovered_scores[name]) for name in missing)

            def _sort_key(j):
                c = _cov.get((j.get('agent', ''), _illum_bin(j)), 0)
                under = _quota > 0 and c < _quota
                return (
                    j.get('attempts', 0),      # fewest attempts first (fair retries)
                    0 if under else 1,         # coverage-deficit bins first (until quota)
                    c if under else 0,         # within coverage: least-covered bin first
                    -(route_scores[j['route']] + DifficultyModel.weather_difficulty(j['weather'])),       # hardest first (primary once quotas met)
                    j['route'], j['weather'],  # finish a condition before another tied condition
                    j.get('agent', ''),        # interleave agents within a tier
                    -_estimate_sec(j),         # longest first (tiebreak)
                )

            job = min(pending, key=_sort_key)
            lease = leases.enter_context(self._attempt_lock(job['id']))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            job['previous_attempt_id'] = job.get('attempt_id')
            job['attempt_id'] = uuid.uuid4().hex
            job['allocation_id'] = os.environ.get('SLURM_JOB_ID')
            seed = job.get('seed')
            job['effective_seed'] = int(os.environ.get('RUN_SEED', '2000') if seed is None else seed)
            for key in ('end_time', 'duration', 'score_route', 'score_composed', 'score_n_routes', 'route_statuses', 'exit_code'):
                job.pop(key, None)
            job['status'] = 'running'
            job['attempts'] = int(job.get('attempts', 0)) + 1

            # stamp node+gpu so the monitor can correlate
            job['node'] = self.node_name
            # ensure gpu id exists even if GPU_ID wasn't exported
            job['gpu'] = self._derive_gpu_id(port)

            job['start_time'] = datetime.utcnow().isoformat() + 'Z'
            _atomic_write_json(self.queue_file, q)
            self._job_event("start", job)
            return job, lease

        reservation = self._with_lock(_reserve_next)
        while isinstance(reservation, set):
            recovered_scores.update(self._route_scores(reservation))
            reservation = self._with_lock(_reserve_next)
        if not reservation:
            print("No pending job is available on this worker.")
            return 2

        job, lease = reservation

        def owns_attempt(record):
            return (record['id'] == job['id'] and record.get('status') == 'running'
                    and record.get('attempt_id') == job['attempt_id'])

        # Resolve paths
        agent_name = job['agent']
        route_name = job['route']
        town = job.get('town', 'unknown')
        weather_idx = job.get('weather', 0)

        agent_cfg = self.project_root / 'leaderboard' / 'team_code' / 'configs' / f'{agent_name}.yaml'
        agent_code = self.project_root / 'leaderboard' / 'team_code' / 'consolidated_agent.py'
        routes_file = self.routes_dir / route_name

        m = re.search(r'(?:town)?(\d+)', str(town)) or re.search(r'routes_town(\d+)_', route_name, flags=re.IGNORECASE)
        town_num = m.group(1) if m else None
        if town_num:
            scenarios_file = self.scenarios_dir / f'town{town_num}_all_scenarios.json'
        else:
            candidates = sorted(self.scenarios_dir.glob('town*_all_scenarios.json'))
            scenarios_file = candidates[0] if candidates else None

        missing = []
        if not agent_cfg.exists(): missing.append(str(agent_cfg))
        if not agent_code.exists(): missing.append(str(agent_code))
        if not routes_file.exists(): missing.append(str(routes_file))
        if not (scenarios_file and scenarios_file.exists()): missing.append(str(scenarios_file) if scenarios_file else "scenarios_file")

        if missing:
            print("FATAL: Cannot run job due to missing files:")
            for mpath in missing:
                print(" -", mpath)
            def _fail():
                with open(self.queue_file, 'r') as f:
                    q = json.load(f)
                for j in q['jobs']:
                    if owns_attempt(j):
                        j['status'] = 'failed'
                        j['end_time'] = datetime.utcnow().isoformat() + 'Z'
                        j['duration'] = 0
                        j['exit_code'] = 1
                        self._commit_terminal(q, [j], [j])
                        break
                lease.close()
            self._with_lock(_fail)
            return 1

        # Build command (env overrides supported)
        eval_cmd_template = os.environ.get('EVAL_CMD_TEMPLATE', '').strip()
        host = str(host); port = str(port); tm_port = str(tm_port)
        env = os.environ.copy()

        # Core job context always available here:
        route_stem = Path(routes_file).stem  # e.g., "routes_town04_tiny"

        # Fill base env first
        env.update({
            'AGENT_CFG':       str(agent_cfg),
            'ROUTES_FILE':     str(routes_file),
            'SCENARIOS_FILE':  str(scenarios_file),
            'WEATHER_INDEX':   str(weather_idx),
            'CARLA_HOST':      host,
            'CARLA_PORT':      port,
            'TM_PORT':         tm_port,

            'AGENT_NAME':      str(agent_name),
            'ROUTE_NAME':      str(route_stem),
            'TOWN_NUM':        str(town_num) if town_num is not None else '',
            'DATASET_DIR':     env.get('DATASET_DIR', str(self.project_root / 'dataset')),
        })

        # Derive normalized labels exactly like consolidated_agent
        def _label_weather(wi):
            try:  return f"weather_{int(wi)}"
            except: return f"weather_{str(wi)}"

        def _label_map(tn):
            try:
                return f"map_{int(tn):02d}"
            except:
                return f"map_{tn or 'unknown'}"

        weather_label = _label_weather(env['WEATHER_INDEX'])
        map_label     = _label_map(env.get('TOWN_NUM', ''))

        # Construct the per-job SAVE_PATH and CHECKPOINT_ENDPOINT (where LB writes results.json)
        save_path = os.path.join(env['DATASET_DIR'], env['AGENT_NAME'], weather_label, map_label, env['ROUTE_NAME'])
        # P2 repeat-variance: keep each repeat's results.json distinct so different
        # seeds of the same (agent,route,weather) triple don't overwrite one another.
        # Normal jobs carry no 'repeat' -> path unchanged.
        if job.get('repeat') is not None:
            save_path = '%s_rep%02d' % (save_path, int(job['repeat']))
        env.update({
            'SAVE_PATH':            save_path,
            'CHECKPOINT_ENDPOINT':  os.path.join(save_path, 'results.json'),
        })

        # --- Reproducibility: fixed, recorded seeds ---
        # A single RUN_SEED determines both the scenario-spawn RNG
        # (CarlaDataProvider) and the traffic-manager device seed, so every agent
        # faces identical scenarios (fair comparison) and any run is reproducible.
        seed = job['effective_seed']

        if 'WEATHER_PRESET' in os.environ and os.environ['WEATHER_PRESET'].strip():
            env['WEATHER_PRESET'] = os.environ['WEATHER_PRESET'].strip()

        # --- Pin the agent's PyTorch to a specific GPU ---
        # Without this, CUDA_VISIBLE_DEVICES was never set for the agent, so the
        # model's hardcoded device="cuda" resolved to cuda:0 (physical GPU 0) in
        # every worker — all 8 workers' inference dogpiled GPU 0 while the CARLA
        # servers were correctly spread across GPUs. Co-locate each agent on its
        # own CARLA server's GPU. AGENT_GPU_OFFSET (default 0 = co-locate) shifts
        # the agent onto a neighbour GPU for split experiments; with all GPUs
        # visible inside the container, CUDA_VISIBLE_DEVICES selects the physical
        # one as torch cuda:0.
        carla_gpu = job.get('gpu')
        if carla_gpu is None:
            carla_gpu = self._derive_gpu_id(port)
        try:
            local_gpus = max(1, int(self.local_gpus))
            pin = os.environ.get('AGENT_GPU_PIN')
            if pin is not None and pin.strip() != '':
                # Benchmark/override: force ALL agents onto one fixed GPU.
                # AGENT_GPU_PIN=0 reproduces the pre-fix dogpile (every worker's
                # inference on GPU 0) for A/B comparison against co-location.
                agent_gpu = int(pin) % local_gpus
            else:
                offset = int(os.environ.get('AGENT_GPU_OFFSET', '0'))
                agent_gpu = (int(carla_gpu) + offset) % local_gpus
        except Exception:
            agent_gpu = int(carla_gpu)
        env['CUDA_VISIBLE_DEVICES'] = str(agent_gpu)

        # Hard forward into container env
        def _mirror(keys):
            for k in keys:
                if k in env and env[k] is not None:
                    env['SINGULARITYENV_' + k] = str(env[k])
                    env['APPTAINERENV_' + k]   = str(env[k])

        _mirror([
            'AGENT_CFG','ROUTES_FILE','SCENARIOS_FILE',
            'AGENT_NAME','ROUTE_NAME','TOWN_NUM','DATASET_DIR',
            'WEATHER_INDEX','WEATHER_PRESET',
            'CARLA_HOST','CARLA_PORT','TM_PORT',
            'SAVE_PATH','CHECKPOINT_ENDPOINT',
            'CUDA_VISIBLE_DEVICES'
        ])


        # Proceed to build the command as before (EVAL_CMD_TEMPLATE or fallback)
        if eval_cmd_template:
            fmt = eval_cmd_template.format(
                AGENT_CFG=str(agent_cfg),
                AGENT_CODE=str(agent_code),
                ROUTES_FILE=str(routes_file),
                SCENARIOS_FILE=str(scenarios_file),
                CHECKPOINT=os.path.join(save_path, 'results.json'),
                HOST=host, PORT=port, TM_PORT=tm_port, WEATHER=weather_idx,
                TM_SEED=seed, PROVIDER_SEED=seed
            )
            cmd = ['bash','-lc', fmt]
        else:
            sif = os.environ.get('CARLA_SIF', 'carla_official.sif')
            cmd = [
                'singularity','exec','--nv', sif, 'python3','-m','leaderboard.leaderboard_evaluator',
                '--routes', str(routes_file),
                '--scenarios', str(scenarios_file),
                '--agent', str(agent_code),
                '--agent-config', str(agent_cfg),
                '--checkpoint', os.path.join(save_path, 'results.json'),
                '--trafficManagerSeed', str(seed), '--carlaProviderSeed', str(seed),
                '--host', host, '--port', port, '--trafficManagerPort', tm_port
            ]


        # Emit a per-job header ("[GPU g] Starting Job #N") into the worker log;
        # `continuous_cli.py logs --job N --gpu G` greps for it.
        print("=" * 42)
        print(f"[GPU {job.get('gpu', '?')}] Starting Job #{job['id']}")
        print(f"Agent: {agent_name}")
        print(f"Route: {route_name}")
        print(f"Weather: {weather_idx}")
        print("=" * 42)
        print(f"[RUN] Job {job['id']} agent={agent_name} route={route_name} weather={weather_idx}")
        gpu_id_for_display = job['gpu'] if job.get('gpu') is not None else self._derive_gpu_id(port)
        self._write_health(
            gpu_id=gpu_id_for_display,
            status="busy",
            message=f"running job {job['id']} {agent_name}/{route_stem} w{weather_idx}",
            rpc_port=int(port),
            tm_port=int(tm_port),
            current_job=job['id']
        )

        # --- Fast-fail if the CARLA server on this port isn't reachable ---
        # On a degraded node the evaluator otherwise blocks the full client
        # timeout (~600s) at get_trafficmanager() before dying. A sub-second
        # socket probe turns that 10-minute waste into an instant skip. The job
        # is returned to 'pending' (attempt refunded) so it retries once a
        # healthy server is back; a short backoff avoids busy-spin on a dead node.
        def _port_open(h, p, t=1.0):
            try:
                with socket.create_connection((h, int(p)), timeout=t):
                    return True
            except Exception:
                return False

        if not _port_open(host, port):
            print(f"[run] CARLA RPC {host}:{port} unreachable; skipping job {job['id']} (server down)")
            def _requeue():
                with open(self.queue_file, 'r') as f:
                    q = json.load(f)
                for j in q['jobs']:
                    if owns_attempt(j):
                        self._job_event("end", dict(j, status="requeued", exit_code=3,
                                                    end_time=datetime.utcnow().isoformat() + "Z"))
                        j['status'] = 'pending'
                        j['attempts'] = max(0, int(j.get('attempts', 1)) - 1)
                        j['start_time'] = None
                        break
                _atomic_write_json(self.queue_file, q)
                lease.close()
            self._with_lock(_requeue)
            # Request a server restart: the persistent CARLA servers segfault over
            # time (cluster render/glibc instability) and nothing else brings them
            # back, so a crashed server stays dead for the rest of the run and its
            # GPU spins here forever. Drop a restart flag the worker picks up on its
            # next loop (it re-ensures CARLA), so dead servers self-heal instead of
            # permanently idling the GPU.
            try:
                restart_dir = self.state_dir / 'restart'
                restart_dir.mkdir(parents=True, exist_ok=True)
                (restart_dir / f"{self.node_name}_gpu{gpu_id_for_display}.restart").write_text(
                    datetime.utcnow().isoformat() + 'Z')
            except Exception:
                pass
            self._write_health(gpu_id=gpu_id_for_display, status="idle",
                               message=f"server down on port {port}; job {job['id']} requeued (restart requested)",
                               rpc_port=int(port), tm_port=int(tm_port), current_job=None)
            time.sleep(float(os.environ.get('DEAD_SERVER_BACKOFF_SEC', '20')))
            return 3

        # Prepare the output dir only now that the server answered: a job skipped
        # above must not have its previous attempt's results wiped for nothing.
        #
        # --- Launch with a hard wall-clock cap ---
        # The leaderboard's route timeout is measured in *game* time; on a node
        # where the sim runs ~8-12x slower than real-time (observed median ratio
        # ~0.12) a single route can burn many real hours, and a 20-route file
        # (e.g. routes_town04_long) can run for days. JOB_TIMEOUT_SEC bounds the
        # real wall-clock per job regardless of game-time progress.
        job_timeout = int(os.environ.get('JOB_TIMEOUT_SEC', '3600'))
        start_ts = time.time()
        rc = None
        proc = None
        try:
            # A directory is owned by exactly one attempt. Preserve previous data
            # outside the active dataset glob, including pre-upgrade directories.
            if Path(save_path).exists():
                relative = Path(save_path).relative_to(env['DATASET_DIR'])
                archived = Path(env['DATASET_DIR']) / '.previous_attempts' / job['attempt_id'] / relative
                archived.parent.mkdir(parents=True, exist_ok=True)
                os.rename(save_path, archived)
                print(f"[run] preserved previous output at {archived}")

            # The leaderboard opens --checkpoint for writing at the very start of
            # run() (clear_record), BEFORE the agent creates its save dir, so the
            # parent must exist now or the evaluator dies with FileNotFoundError.
            os.makedirs(save_path, exist_ok=True)

            # Provenance manifest next to results.json: exactly what produced this run.
            self._write_manifest(save_path, job, agent_cfg, routes_file, scenarios_file,
                                 weather_idx, save_path, seed, gpu=job.get('gpu'))

            # start_new_session => own process group, so we can kill the whole
            # singularity->python subtree on timeout (the persistent CARLA
            # server runs in a separate group and is left untouched).
            # Keep a child-side lease holder even when the container runtime
            # closes inherited descriptors and the parent worker is interrupted.
            supervisor = ['bash', '-c', '"$@"; exit $?', 'evaluate'] + cmd
            proc = subprocess.Popen(supervisor, env=env, start_new_session=True, pass_fds=(lease.fileno(),))
            try:
                rc = proc.wait(timeout=job_timeout)
            except subprocess.TimeoutExpired:
                print(f"[run] job {job['id']} exceeded JOB_TIMEOUT_SEC={job_timeout}s; terminating")
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    pass
                try:
                    rc = proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        pass
                    try:
                        rc = proc.wait(timeout=30)
                    except Exception:
                        rc = 124
                rc = 124  # preserve timeout across termination and signal handling
        except OSError as exc:
            print(f"[run] evaluation setup failed: {exc}", file=sys.stderr)
            rc = 1
        except KeyboardInterrupt:
            if proc is not None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            rc = 130
        end_ts = time.time()

        # An evaluator that was killed (timeout, watchdog, crash) never reaches
        # the agent's destroy(), so its last partial sensor shard is left in the
        # node-local staging dir. That dir defaults to /dev/shm -- RAM -- and is
        # otherwise only cleared if this same job reruns on this node.
        self._purge_sensor_stage(save_path)

        complete, checkpoint = _attempt_checkpoint(save_path, job)
        if rc == 0 and _policy_error(checkpoint):
            rc = 1
        if rc == 0 and not complete:
            print("[run] evaluator exited successfully with an incomplete checkpoint", file=sys.stderr)
            rc = 1

        def _finish():
            duration = int(end_ts - start_ts)
            with open(self.queue_file, 'r') as f:
                q = json.load(f)
            for j in q['jobs']:
                if owns_attempt(j):
                    j['status'] = 'completed' if rc == 0 else 'failed'
                    j['end_time'] = datetime.utcnow().isoformat() + 'Z'
                    j['duration'] = duration
                    break
            else:
                return
            j['exit_code'] = rc
            entry = dict(j)

            entry.update(_checkpoint_scores(checkpoint))
            j.update(entry)
            if rc == 124 and j['attempts'] < int(os.environ.get('JOB_MAX_ATTEMPTS', '3')):
                j['status'] = 'pending'
            self._commit_terminal(q, [j], [entry])

            gpu_id_for_display = job.get('gpu')
            if gpu_id_for_display is None:
                gpu_id_for_display = self._derive_gpu_id(port)

            self._write_health(
                gpu_id=gpu_id_for_display,
                status="idle",
                message=f"last job {job['id']} rc={rc} dur={duration}s",
                rpc_port=int(port),
                tm_port=int(tm_port),
                current_job=None
            )
            lease.close()

        self._with_lock(_finish)
        return rc

def _checkpoint_scores(checkpoint):
    records = [r for r in (checkpoint.get("records") or []) if isinstance(r, dict)]
    if not records:
        return {}
    summary = {"score_n_routes": len(records), "route_statuses": [r.get("status", "") for r in records]}
    for field in ("score_composed", "score_route"):
        values = [(r.get("scores") or {}).get(field) for r in records if isinstance(r.get("scores"), dict)]
        values = [v for v in values if isinstance(v, (int, float))]
        summary[field] = round(sum(values) / len(values), 4) if values else None
    return summary


def _policy_error(checkpoint):
    return any(r.get('status') in ("Failed - Agent crashed", "Failed - Agent couldn't be set up",
                                    "Failed - Agent's sensors were invalid")
               for r in (checkpoint.get("records") or []) if isinstance(r, dict))


def _attempt_checkpoint(save_path, job):
    """Return completion and available route records belonging to this attempt."""
    directory = Path(save_path)
    manifest = _safe_read_json(directory / 'manifest.json')
    if not isinstance(manifest, dict) or manifest.get('attempt_id') != job.get('attempt_id'):
        return False, {}
    data = _safe_read_json(directory / 'results.json')
    checkpoint = data.get('_checkpoint') if isinstance(data, dict) else None
    if not isinstance(checkpoint, dict):
        return False, {}
    progress = checkpoint.get('progress')
    records = checkpoint.get('records')
    complete = (data.get('entry_status') in ('Finished', 'Finished with agent errors')
                and isinstance(progress, list) and len(progress) == 2
                and all(type(n) is int for n in progress) and progress[1] > 0
                and isinstance(records, list) and progress[0] == progress[1] == len(records)
                and all(isinstance(r, dict) and type(r.get('index')) is int and r['index'] == i
                        for i, r in enumerate(records)))
    return complete, checkpoint


def _safe_read_json(path: Path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}

def _atomic_write_json(path, obj) -> None:
    """Write shared state via a temp file + rename.

    The queue/health files are read without the scheduler lock (monitor,
    watchdog, coordinator supervisor), and a worker can be killed mid-write
    when the allocation ends. Writing in place would expose a truncated file
    to those readers and could leave the queue itself corrupt; a rename swaps
    the complete file in atomically.
    """
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)

def main():
    parser = argparse.ArgumentParser(description='Manage continuous data collection')
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    subparsers.add_parser('check', help='Check setup and available combinations')
    subparsers.add_parser('status', help='Show current status')

    run_parser = subparsers.add_parser('run', help='Run the next pending job (one evaluation)')
    run_parser.add_argument('--host', default=os.environ.get('CARLA_HOST', '127.0.0.1'))
    run_parser.add_argument('--port', type=int, default=int(os.environ.get('CARLA_PORT', '2000')))
    run_parser.add_argument('--trafficManagerPort', type=int, default=int(os.environ.get('TM_PORT', os.environ.get('TRAFFIC_MANAGER_PORT', '5000'))))
    run_parser.add_argument('extra', nargs=argparse.REMAINDER, help='Additional args passed to evaluator')

    reset_parser = subparsers.add_parser('reset', help='Reset job queue')
    reset_parser.add_argument('--agents', nargs='+', help='Agents to include')
    reset_parser.add_argument('--weather', nargs='+', type=int, help='Weather indices')
    reset_parser.add_argument('--routes', nargs='+', help='Route files')
    reset_parser.add_argument('--smoke', action='store_true',
                              help='Tiny validation queue (tiny routes + weather 0) for ~1h end-to-end checks')
    reset_parser.add_argument('--limit', type=int, default=None,
                              help='Cap total jobs, interleaved across agents')
    
    retry_parser = subparsers.add_parser('retry', help='Retry failed jobs')
    retry_parser.add_argument('--max-attempts', type=int, default=3, help='Maximum attempts')
    
    add_parser = subparsers.add_parser('add', help='Add new jobs')
    add_parser.add_argument('agent', help='Agent name')
    add_parser.add_argument('--weather', nargs='+', type=int, help='Weather indices')
    add_parser.add_argument('--routes', nargs='+', help='Route files')
    
    cancel_parser = subparsers.add_parser('cancel', help='Cancel pending jobs')
    cancel_parser.add_argument('--agent', help='Cancel only for specific agent')
    
    export_parser = subparsers.add_parser('export', help='Export results')
    export_parser.add_argument('--output', default='collection_results.json', 
                              help='Output file')
    
    subparsers.add_parser('optimize', help='Optimize runtime estimates')
    subparsers.add_parser('analyze', help='Show runtime analysis')

    prune_parser = subparsers.add_parser('prune', help='Report pruning policy (retain all conditions)')
    prune_parser.add_argument('--dry-run', action='store_true', help='Report without modifying the queue')

    reclaim_parser = subparsers.add_parser('reclaim', help='Recover jobs stuck in running state after worker crash')
    reclaim_parser.add_argument('--stale-hours', type=float, default=6.0,
                                help='Hours in the running state before a job is considered stale (default: 6)')
    
    default_state_dir = os.path.join(
        os.environ.get('PROJECT_ROOT', os.getcwd()),
        'collection_state'
    )
    parser.add_argument('--state-dir', default=default_state_dir,
                       help='Path to state directory')
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    manager = ContinuousManager(args.state_dir)
    
    if args.command == 'check':
        manager.check_setup()
    elif args.command == 'status':
        status = manager.get_status()
        if status:
            print("\nCOLLECTION STATUS")
            print("="*40)
            for key, value in status.items():
                print(f"{key:15}: {value}")
            print("="*40)
        else:
            print("No active collection found")
    elif args.command == 'reset':
        count = manager.reset_queue(args.agents, args.weather, args.routes,
                            smoke=getattr(args, 'smoke', False),
                            limit=getattr(args, 'limit', None))
        sys.exit(0 if count else 1)
    elif args.command == 'retry':
        manager.retry_failed(args.max_attempts)
    elif args.command == 'add':
        manager.add_jobs(args.agent, args.weather, args.routes)
    elif args.command == 'cancel':
        manager.cancel_pending(args.agent)
    elif args.command == 'export':
        sys.exit(0 if manager.export_results(args.output) else 1)
    elif args.command == 'optimize':
        manager.optimize_runtime_estimates()
    elif args.command == 'analyze':
        manager.show_runtime_analysis()
    elif args.command == 'prune':
        manager.prune_redundant(dry_run=getattr(args, 'dry_run', False))
    elif args.command == 'reclaim':
        manager.reclaim_stale(stale_hours=args.stale_hours)
    elif args.command == 'run':
        extra = args.extra if hasattr(args, 'extra') else []
        if extra and extra[0] == '--':  # argparse quirk when using REMAINDER
            extra = extra[1:]
        rc = manager.run_next_job(host=args.host, port=args.port,
                                tm_port=args.trafficManagerPort, extra_args=extra)
        sys.exit(rc)

if __name__ == '__main__':
    main()