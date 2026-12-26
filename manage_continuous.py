#!/usr/bin/env python3
"""
Management utility for continuous data collection system
Provides control over job queue, retries, and collection parameters
"""

import difflib
import json
import uuid
from contextlib import ExitStack
import os
import sys
import subprocess
import time
import signal
from typing import Optional
import argparse
import errno
import fcntl
import re
import shlex
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any

from hpc_metrics import (CAMPAIGN_ENV, append_event, evaluations_on_port, evaluators_of, find_gpucomp, is_port_open,
                         kill_evaluators, running_evaluators, setting as _setting, utc_now, visible_gpu_device)
from tools.attempt_history import attempt_key
from tools.route_difficulty import DifficultyModel
try:
    from leaderboard.utils.log_stream import LogStream
except ModuleNotFoundError:             # run from the project root, not inside the leaderboard's path
    from leaderboard.leaderboard.utils.log_stream import LogStream


class SchedulerLockError(RuntimeError):
    """The scheduler lock was found held by two processes at once."""


class DamagedRecord(RuntimeError, ValueError):
    """The queue, the history or the record of a commit that was cut off cannot be read.
    The message names the file and says what can be done."""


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
        # Who holds the scheduler lock right now, and the record written when
        # two holders are seen at once (see _with_lock).
        self.lock_owner_file = self.state_dir / '.scheduler.owner'
        self.lock_violation_file = self.state_dir / 'lock_violation.json'

        self.node_name = os.environ.get('SLURMD_NODENAME') or os.uname().nodename
        # Prefer per-node GPU count; fall back to total or 8
        self.local_gpus = (_setting('LOCAL_GPUS', 0) or _setting('GPUS_PER_NODE', 0)
                           or _setting('NUM_GPUS', 8))
        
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

    def _read_queue(self, retries: int = 5, delay: float = 0.5) -> Dict[str, Any]:
        """Load the queue for the run path, tolerating a short-lived bad read.

        Writers replace the file atomically under the scheduler lock, so a
        reader that holds the lock should never see a partial file. On a shared
        filesystem a stale or incomplete view is still possible for a moment;
        re-reading costs nothing, whereas acting on it would crash the worker's
        run (or worse, publish a queue rebuilt from a truncated job list).
        """
        error = None
        for attempt in range(max(1, retries)):
            if attempt:
                time.sleep(delay)
            try:
                with open(self.queue_file, 'r') as f:
                    queue = json.load(f)
            except FileNotFoundError:
                raise
            except (OSError, ValueError) as exc:
                error = exc
                continue
            if isinstance(queue, dict) and isinstance(queue.get('jobs'), list):
                return queue
            error = ValueError("no job list")
        raise DamagedRecord(f"{self.queue_file} is unreadable after {retries} reads: {error}") from error

    def _read_history(self) -> Dict[str, Any]:
        """The record of all attempts. FileNotFoundError if there is none yet."""
        problem = "no job list"
        try:
            history = json.loads(self.completed_file.read_text())
            if isinstance(history, dict) and isinstance(history.get('jobs'), list):
                return history
        except ValueError as exc:
            problem = exc
        raise DamagedRecord(f"{self.completed_file} is damaged: {problem}. Repair it, or start a new queue "
                            f"with `reset`, which keeps the old files.")

    def _read_estimates(self) -> Dict[str, Any]:
        """How long the jobs are expected to take. This only orders them, and `optimize` works
        it out anew, so a file that is missing or damaged counts as one without entries."""
        try:
            estimates = json.loads(self.runtime_file.read_text())
            if isinstance(estimates['combinations'], dict) and estimates['default'] > 0:
                return estimates
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return {'default': 3600, 'combinations': {}}

    def _with_lock(self, func, finish_commit=True):
        """Execute function with file lock.

        Every node of a run takes this lock on the shared state directory, so
        the whole design rests on the filesystem making `flock` exclusive
        ACROSS nodes. Some mounts only enforce it within one node (or not at
        all), and then two workers update the queue at once without any error.
        To notice that, the holder writes its identity next to the lock and
        checks it again before releasing: finding another identity there means
        a second process was inside the lock at the same time. That is recorded
        in lock_violation.json and raised; the coordinators stop on the record.
        Only a real overlap can trip this (each identity is fsynced before its
        holder goes on), but an overlap whose traces this node cannot see is
        missed: tools/fs_lock_selftest.py is the check to run before a campaign.

        A commit that was cut off is carried out first (`finish_commit`).
        """
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        intruder = None
        with open(self.lock_file, 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _settle_after_lock(self.state_dir)
            token = self._sign_lock()
            try:
                if finish_commit and self.journal.exists():
                    self._finish_commit()
                result = func()
            finally:
                intruder = self._lock_intruder(token)
                fcntl.flock(lock, fcntl.LOCK_UN)
                if intruder:
                    self._record_lock_violation(token, intruder)
        if intruder:
            raise SchedulerLockError(
                f"the scheduler lock in {self.state_dir} was held by two processes at once "
                f"(this one: {token}; the other: {intruder})")
        return result

    def _sign_lock(self):
        """Write this holder's identity; None when it could not be written."""
        token = f"{self.node_name}:{os.getpid()}:{uuid.uuid4().hex}"
        try:
            with open(self.lock_owner_file, 'w') as f:
                f.write(token)
                _flush_to_storage(f)
            return token
        except OSError:
            return None

    def _lock_intruder(self, token):
        """Identity of another holder seen during this hold, else None."""
        if token is None:
            return None
        try:
            current = self.lock_owner_file.read_text().strip()
        except (OSError, ValueError):
            return None
        return current if current and current != token else None

    def _record_lock_violation(self, token, intruder) -> None:
        message = (f"[lock] FATAL: the scheduler lock was held by two processes at once "
                   f"(this one: {token}; the other: {intruder}). File locks on {self.state_dir} "
                   f"are not exclusive between the processes that share it, so queue updates can "
                   f"be lost and jobs can run twice. The run is being stopped. Check the "
                   f"filesystem with tools/fs_lock_selftest.py before starting again.")
        print(message, file=sys.stderr, flush=True)
        try:
            if not self.lock_violation_file.exists():   # keep the first record
                _atomic_write_json(self.lock_violation_file, {
                    'detected_at': utc_now().isoformat() + 'Z',
                    'detected_by': token,
                    'other_holder': intruder,
                    'state_dir': str(self.state_dir),
                })
        except OSError:
            pass
    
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

    def _read_commit(self):
        """What a process had begun to commit when it was killed. FileNotFoundError if there is nothing."""
        try:
            intent = json.loads(self.journal.read_text())
            wanted = {'queue_rows', 'attempts', 'gpu_state', 'event_offset'}
            problem = None if isinstance(intent, dict) and wanted <= set(intent) else "it is not complete"
        except ValueError as exc:
            problem = exc
        if problem is not None:
            raise DamagedRecord(f"{self.journal} is damaged: {problem}. It holds the end of an attempt that was being "
                                f"recorded. Move it away, and the attempt is repeated if the queue does not have its "
                                f"end yet, or start a new queue with `reset`, which keeps the old files.")
        return intent

    def _finish_commit(self):
        self._publish_terminal(self._read_commit())

    def _publish_terminal(self, intent, queue=None):
        replay = queue is None
        if replay:
            queue = self._read_queue()
            by_id = {row['id']: row for row in intent['queue_rows']}
            queue['jobs'] = [by_id.get(row['id'], row) for row in queue['jobs']]
        history = self._read_history() if self.completed_file.exists() else {'jobs': []}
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
        
        configs_dir = self.project_root / 'leaderboard/team_code/configs'
        if agents_list is None:
            agents_list = [f.stem for f in configs_dir.glob('*.yaml')] if configs_dir.exists() else []
            if not agents_list:
                print("Warning: No agent configs found, using default")
                agents_list = ['interfuser']
        else:
            agents_list = _known(agents_list, sorted(f.stem for f in configs_dir.glob('*.yaml')), 'agent')
        
        # Default weather: 0-20 covers all CARLA presets including night conditions.
        # (0=ClearNoon … 13=SoftRainSunset; 14=ClearNight … 20=HardRainNight)
        if weather_list is None:
            weather_list = list(range(21))  # 0-20
        
        if not weather_list or any(w < 0 or w >= 21 for w in weather_list):
            raise ValueError("Weather indices must be in the range 0 through 20")
        weather_list = list(dict.fromkeys(weather_list))

        # Filter routes if specific ones requested
        if routes_list is not None:
            routes_list = _known(routes_list, sorted(r for routes in town_routes.values() for r in routes),
                                 'route file')
            filtered_town_routes = {}
            for town, routes in town_routes.items():
                filtered = [r for r in routes if r in routes_list]
                if filtered:
                    filtered_town_routes[town] = filtered
            town_routes = filtered_town_routes
        
        # Generate combinations
        combinations = []
        
        print("\nDiscovered routes by town:")
        for town, routes in sorted(town_routes.items()):
            print(f"  Town {town}: {len(routes)} routes")
            for route in routes:
                print(f"    - {route}")
        
        print("\nGenerating combinations:")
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
            # Job ids restart at 0 on every reset; the campaign id is what tells
            # this run apart from an earlier campaign's job with the same id.
            'campaign_id': job.get('campaign_id'),
            'attempt': job.get('attempts'),
            'attempt_id': job.get('attempt_id'),
            'allocation_id': job.get('allocation_id'),
            'created_at': utc_now().isoformat() + 'Z',
            'checkpoint': os.path.join(run_dir, 'results.json'),
        }
        _atomic_write_json(Path(save_path) / 'manifest.json', manifest)

    def _derive_gpu_id(self, fallback_port: int) -> int:
        env_gpu = os.environ.get('GPU_ID')
        if env_gpu is not None and str(env_gpu).isdigit():
            return int(env_gpu)
        base = _setting('BASE_RPC_PORT', 2000)
        spacing = _setting('PORT_SPACING', 100)
        try:
            return max(0, (int(fallback_port) - base) // spacing)
        except Exception:
            return 0

    def _purge_sensor_stage(self, save_path: str) -> str:
        """Remove a finished job's node-local sensor staging dir (best-effort).

        Returns the I/O error that kept its last frames from being written to the
        dataset, "" if there was none. The frames are then kept on the node.
        """
        try:
            stager = _sensor_stager()
            kept, error = stager.discard_partial_stage(stager.stage_of(str(save_path)))
            if kept:
                print(f"[run] the last sensor frames of {save_path} were not written to the dataset "
                      f"({error or 'the evaluator was ended first'}); they are kept on {self.node_name} "
                      f"in {kept}", file=sys.stderr)
            return error
        except Exception:
            return ''

    def _request_server_restart(self, gpu_id: int, reason: str) -> None:
        """Ask this GPU's worker to replace its CARLA server before the next job.

        The worker reads the flag at the top of its loop and runs
        `carla_server_manager.py ensure --force`, which replaces the server even
        when its RPC port still accepts connections.
        """
        try:
            restart_dir = self.state_dir / 'restart'
            restart_dir.mkdir(parents=True, exist_ok=True)
            (restart_dir / f"{self.node_name}_gpu{gpu_id}.restart").write_text(
                utc_now().isoformat() + 'Z ' + reason + '\n')
        except Exception as exc:
            print(f"[run] could not request a server restart for gpu {gpu_id}: {exc}", file=sys.stderr)

    def _health_path(self, gpu_id: int) -> Path:
        return self.state_dir / 'health' / f"{self.node_name}_gpu{gpu_id}.json"

    def _write_health(self, gpu_id: int, status: str, message: str = "",
                      rpc_port: int = None, tm_port: int = None, current_job: int = None):
        p = self._health_path(gpu_id)
        data = _safe_read_json(p)
        data = data if isinstance(data, dict) else {}
        data.update({
            "node": self.node_name,
            "gpu_id": int(gpu_id),
            "status": status,
            "message": message,
            "rpc_port": rpc_port,
            "tm_port": tm_port,
            "current_job": current_job,
            "last_heartbeat": utc_now().isoformat() + 'Z'
        })
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(p, data)
        except OSError as exc:        # only the monitor reads it; the job goes on
            print(f"[run] could not write the heartbeat of gpu {gpu_id}: {exc}", file=sys.stderr)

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
            if self.journal.exists():
                try:
                    self._finish_commit()
                except Exception as exc:        # whatever is wrong with it: it is kept beside the queue
                    print(f"The end of an attempt could not be recorded: {exc}")
            if self.queue_file.exists():
                try:
                    started = [j['id'] for j in self._read_queue()['jobs'] if j.get('status') == 'running']
                except (RuntimeError, KeyError, TypeError, AttributeError) as exc:
                    # A damaged queue can be replaced as well. Whoever works on a job holds its lock.
                    print(f"The queue is damaged: {exc}")
                    started = [int(lock.stem) for lock in (self.state_dir / 'worker_locks').glob('*.lock')]
                if any(self._attempt_is_live({'id': job_id}) for job_id in started):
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
            
            # Generate jobs. Ids restart at 0 here while DATASET_DIR keeps the
            # previous campaign's output, so every job (and, through the
            # manifest, every run directory) carries the id of the campaign that
            # created it. The result tools use it to leave older output out.
            campaign_id = uuid.uuid4().hex
            jobs = []
            for job_id, combo in enumerate(combinations):
                jobs.append({
                    'id': job_id,
                    'campaign_id': campaign_id,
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
            
            # The queue and the history are the only record of when each attempt
            # of the campaign that ends here ran. Keep them: nothing else tells
            # that campaign's output from older output in the same dataset tree.
            kept = self._keep_previous_queue()
            if self.journal.exists():
                self.journal.unlink()       # first: it would be carried out on the new queue

            _atomic_write_json(self.queue_file, {'jobs': jobs, 'total': len(jobs), 'completed': 0,
                                                 'campaign_id': campaign_id,
                                                 'created_at': utc_now().isoformat() + 'Z',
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
            if kept is not None:
                kept = Path(os.path.abspath(str(kept)))
                print(f"\nThe queue that this reset replaced and its attempt records are kept in {kept}")
                for line in _queue_notes(kept / 'job_queue.json', self.project_root, replaced=True):
                    print(line)
            return len(jobs)
        
        return self._with_lock(lambda: _reset(combinations), finish_commit=False)

    def _keep_previous_queue(self):
        """Copy the queue and its attempt history aside before `reset` replaces them.

        Returns the directory (<state>/previous_queues/<UTC time>), or None when
        no job of the queue was ever started: then there is no record to lose.
        A file that cannot be read is kept as it is rather than judged. Called
        with the scheduler lock held. If the copy fails, so does the reset, and
        nothing has been replaced.
        """
        started = False
        present = []
        for path in (self.queue_file, self.completed_file, self.journal):
            try:
                text = path.read_text()
            except FileNotFoundError:
                continue
            except OSError:
                present.append(path)
                started = True
                continue
            present.append(path)
            try:
                jobs = json.loads(text)['jobs']
                if path == self.completed_file:
                    started = started or bool(jobs)
                else:
                    started = started or any(int(job.get('attempts') or 0) > 0
                                             or job.get('status') not in (None, 'pending', 'cancelled')
                                             for job in jobs)
            except (ValueError, KeyError, TypeError, AttributeError):
                started = True
        if not started:
            return None
        base = self.state_dir / 'previous_queues' / utc_now().strftime('%Y%m%dT%H%M%SZ')
        target, number, made = base, 1, False
        try:
            while True:
                try:
                    target.mkdir(parents=True)
                    made = True
                    break
                except FileExistsError:      # a second reset within the same second
                    number += 1
                    target = base.with_name(f"{base.name}-{number}")
            for path in present:
                _copy_to_storage(path, target / path.name)
        except OSError as exc:
            if made:                         # leave no half-written copy that reads as a kept queue
                for path in present:
                    try:
                        (target / path.name).unlink()
                    except OSError:
                        pass
                try:
                    target.rmdir()
                except OSError:
                    pass
            raise RuntimeError(f"Cannot keep the records of the queue that this reset would replace "
                               f"({exc}). Nothing was changed.")
        return target
    
    def _output_dir(self, job) -> str:
        """The dataset directory that a queue row's attempts write to."""
        def _label(prefix, value, fmt="%d"):
            try: return prefix + fmt % int(value)
            except (TypeError, ValueError): return prefix + str(value or 'unknown')

        path = os.path.join(os.environ.get('DATASET_DIR', str(self.project_root / 'dataset')), job['agent'],
                            _label('weather_', job.get('weather', 0)), _label('map_', job.get('town', ''), "%02d"),
                            Path(job['route']).stem)
        if job.get('repeat') is not None:  # same suffix run_next_job applies
            path = '%s_rep%02d' % (path, int(job['repeat']))
        return path

    def _end_late_evaluations(self) -> None:
        """End the evaluations on this node that have run beyond their time limit.

        The worker that started an evaluation does so. But an evaluation can outlive
        its worker (a plain `stop` lets the running ones finish, and a worker can die
        on its own), and one that hangs would then keep its job, and its GPU, for ever.
        """
        def _late():
            return {(j['id'], j.get('attempt_id')): j for j in self._read_queue()['jobs']
                    if j.get('status') == 'running' and j.get('node') == self.node_name and _is_late(j)}

        late = _late()
        if not late:
            return
        evaluators = {attempt: sorted(evaluators_of(self._output_dir(j))) for attempt, j in late.items()}
        still_late = _late()       # if so, none of the evaluators belongs to a newer attempt
        ended = []
        for attempt, j in late.items():
            pids = evaluators[attempt]
            if pids and attempt in still_late:
                print(f"Job {j['id']} has run beyond its time limit (since {j.get('start_time')}) and its worker "
                      f"is gone; ending evaluator pid(s) {pids}", file=sys.stderr)
                kill_evaluators(pids)
                ended += pids
        patience = time.monotonic() + 5
        while time.monotonic() < patience and running_evaluators().keys() & set(ended):
            time.sleep(0.05)

    def reclaim_stale(self, stale_hours: float = 6.0, gpu: Optional[int] = None, quiet: bool = False):
        """Recover jobs stuck in 'running' state whose workers are no longer alive.

        A job is considered stale once it has been 'running' for longer than
        `stale_hours`. For each stale job:
          - If its results.json shows the leaderboard evaluated the whole route
            file, the evaluation finished but _finish() never recorded it: settle
            the job as _finish() would have (completed, or failed if the agent
            failed or sensor data was lost) and add an entry to completed_jobs.json.
          - Otherwise reset it to pending so it is retried. (The retry starts the
            route file from its first route again and, being a later attempt,
            archives the previous output before starting a fresh job directory.)

        run_summary.json is deliberately not the completion signal: the agent
        writes it at the end of every route (and only when data collection is
        on), so it exists as soon as a single route has finished.

        With `gpu`, only jobs of that GPU on this node are considered. With `quiet`,
        nothing is said when there was nothing to recover.

        An evaluation on this node that has outlived its worker and its time limit is
        ended first.
        """
        self._end_late_evaluations()

        def _reclaim():
            q = self._read_queue()

            now = utc_now()
            terminal = []
            # A pre-journal worker may already have published its final queue row.
            history = self._read_history() if self.completed_file.exists() else {"jobs": []}
            known = {attempt_key(r) for r in history["jobs"]}
            missing = [dict(r) for r in q["jobs"] if r.get("status") in ("completed", "failed")
                       and attempt_key(r) not in known]
            changed = []
            reclaimed_pending = 0

            for job in q['jobs']:
                if job.get('status') != 'running':
                    continue
                if gpu is not None and (job.get('node'), job.get('gpu')) != (self.node_name, gpu):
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

                save_path = self._output_dir(job)
                whole_file_done, cp = _attempt_checkpoint(save_path, job)
                # Frames and notes that the agent left on a node can only be read
                # there. This node may hold some of an earlier attempt.
                here = job.get('node') == self.node_name
                unpublished = self._purge_sensor_stage(save_path) if here else ''
                storage_errors = _collect_storage_errors(save_path, unpublished, on_node=here)
                changed.append(job)
                if whole_file_done:
                    # The evaluation finished — settle and archive it.
                    kind = 'storage' if storage_errors else 'agent' if _policy_error(cp) else None
                    job['status']   = 'failed' if kind else 'completed'
                    if kind:
                        job['failure_kind'] = kind
                    if storage_errors:
                        job['storage_errors'] = storage_errors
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
                        attempt = dict(job, status="failed", end_time=None, duration=None,
                                       reclaimed_at=now.isoformat() + 'Z', **_checkpoint_scores(cp))
                        if storage_errors:
                            attempt.update(failure_kind='storage', storage_errors=storage_errors)
                        terminal.append(attempt)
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
            reclaimed_failed = sum(j["status"] == "failed" for j in changed)
            if changed or not quiet:
                print(f"Reclaimed {reclaimed_complete} completed + {reclaimed_pending} pending"
                      + (f" + {reclaimed_failed} failed" if reclaimed_failed else "") + " (was stale-running)")
            return reclaimed_complete, reclaimed_pending

        return self._with_lock(_reclaim)

    def retry_failed(self, max_attempts: Optional[int] = None):
        """Reset failed jobs for retry: all of them, or those below `max_attempts`.

        There is no limit by default. Failures of the infrastructure are repeated
        automatically until JOB_MAX_ATTEMPTS is used up, so the jobs an outage hit
        are the ones with many attempts.
        """
        def _retry():
            queue_data = self._read_queue()
            retry_count = skipped = 0
            for job in queue_data['jobs']:
                if job['status'] != 'failed':
                    continue
                if max_attempts is not None and job['attempts'] >= max_attempts:
                    skipped += 1
                    continue
                job['status'] = 'pending'
                for key in ('launch_failures', 'launch_failed_on'):    # an operator retry starts a fresh launch budget
                    job.pop(key, None)
                retry_count += 1
            _atomic_write_json(self.queue_file, queue_data)
            print(f"Reset {retry_count} failed jobs for retry")
            if skipped:
                print(f"Left {skipped} failed jobs as they are: they have had {max_attempts} or more "
                      f"attempts (--max-attempts)")
            return retry_count
        return self._with_lock(_retry)
    
    def add_jobs(self, agent: str, weather: List[int] = None, routes: List[str] = None):
        """Add new jobs to the queue"""
        combinations = self._get_valid_combinations([agent], weather, routes)
        if not combinations:
            return 0
        route_scores = self._route_scores(j['route'] for j in combinations)
        def _add(agent_name):
            queue_data = self._read_queue()
            max_id = max((j['id'] for j in queue_data['jobs']), default=-1)
            job_id = max_id + 1
            campaign_id = queue_data.get('campaign_id')   # None for a pre-campaign-id queue
            
            new_jobs = []
            for combo in combinations:
                new_jobs.append({
                    'id': job_id,
                    **({'campaign_id': campaign_id} if campaign_id else {}),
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
            
            runtime_data = self._read_estimates()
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
            queue_data = self._read_queue()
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
            queue_data = self._read_queue()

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
            fresh_sec = _setting('HEARTBEAT_FRESH_SEC', 120.0)
            def _beat_age(b):
                ts = b.get('last_heartbeat') or b.get('timestamp')
                if not ts:
                    return float('inf')
                try:  # beats are naive-UTC isoformat + 'Z'
                    s = str(ts).replace('Z', '').replace('+00:00', '')
                    return (utc_now() - datetime.fromisoformat(s)).total_seconds()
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
            completed_data = self._with_lock(self._read_history)
            latest = {row['id']: row for row in completed_data['jobs']}
            completed = [row for row in latest.values() if row.get('status') == 'completed']
            results = {
                'summary': {
                    'total_completed': len(completed),
                    'export_time': utc_now().isoformat() + 'Z'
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
                    by_agent.setdefault(job['agent'], []).append(job.get('duration') or 0)
                
                # Entries that `reclaim` recovered have no duration: they count as
                # attempts, but say nothing about how long one takes.
                results['by_agent'] = {
                    agent: {
                        'count': len(times),
                        'total_time': sum(times),
                        'avg_time': sum(times) / max(1, sum(1 for t in times if t))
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
            completed_data = self._read_history()
            runtime_data = self._read_estimates()
            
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
        completed_data = self._read_history()
        runtime_data = self._read_estimates()
        queue_data = self._read_queue()
        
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
        Returns 0 when the job was completed, 2 if no job can be taken, 3 if the
        CARLA server is to be replaced or is still used by an earlier evaluation,
        4 if the scheduler is halted, 5 if the job could not be started (no route
        was driven), 6 if the CARLA server is unreachable, 69 if it died during the
        evaluation, 78 if it lacks the map or the map's roads, 124 if the job hit
        the time limit, 130 if this process was interrupted, and otherwise the
        evaluator's exit status.
        """
        # A lock acquisition found two holders at once (see _with_lock): the
        # queue cannot be trusted to have a single writer. Take no job.
        if self.lock_violation_file.exists():
            print(f"[run] not taking a job: {self.lock_violation_file} records that file locks in "
                  f"{self.state_dir} were not exclusive. Check the filesystem with "
                  f"tools/fs_lock_selftest.py, then remove that file to run again.",
                  file=sys.stderr)
            return 4
        with ExitStack() as leases:
            return self._run_with_lease(leases, host, port, tm_port)

    def _server_in_use(self, host, port, tm_port) -> bool:
        """Whether an evaluation started earlier still drives on this GPU's CARLA server.

        An evaluation outlives its worker: a plain `stop` lets the running ones
        finish, and a worker can die on its own. The server then answers like an
        idle one, but a second evaluator would load its own map into the running
        simulation and tick it too, which spoils both drives.

        Once it has ended its job is settled.
        """
        gpu = self._derive_gpu_id(port)

        def _rows():
            return [j for j in self._read_queue()['jobs'] if j.get('status') == 'running'
                    and (j.get('node'), j.get('gpu')) == (self.node_name, gpu)]

        local = str(host) in ('127.0.0.1', 'localhost', '::1')
        evaluators = evaluations_on_port(port) if local else {}
        rows = _rows()
        if rows and not evaluators:
            self.reclaim_stale(0, gpu=gpu)
            # What is left holds its job's lock. That is reason enough to wait, but
            # not for ever: a lock can outlive its evaluation (a failed node).
            rows = [j for j in _rows() if not _is_late(j)]
        if not rows and not evaluators:
            return False

        jobs = ', '.join(f"job {j['id']}" for j in rows) or 'none of this queue\'s jobs'
        print(f"[run] an earlier evaluation still drives on the CARLA server at port {port} ({jobs}, "
              f"evaluator pid(s) {sorted(evaluators) or 'not visible'}); no job is started on it until it ends")
        self._end_late_evaluations()
        self._write_health(gpu_id=gpu, status="busy",
                           message=f"waiting for an earlier evaluation on port {port} to end ({jobs})",
                           rpc_port=int(port), tm_port=int(tm_port),
                           current_job=rows[0]['id'] if rows else None)
        return True

    def _run_with_lease(self, leases, host, port, tm_port):

        if self._server_in_use(host, port, tm_port):
            # Not a dead server: no restart is requested, and no job is taken.
            time.sleep(_dead_server_backoff())
            return 3

        # The worker leaves a restart request in place while an earlier evaluation
        # drives on the server. If that has ended since the worker looked, the
        # request comes first: a job started now would drive on the server that
        # is to be replaced.
        restart_flag = os.environ.get('RESTART_FLAG')
        if restart_flag and os.path.exists(restart_flag):
            print("[run] a restart of this CARLA server has been requested; no job is started before it")
            time.sleep(_dead_server_backoff())
            return 3

        _runtime_estimates = []   # loaded once; see _estimate_sec

        def _estimate_sec(job):
            # prefer longest first (your heuristic), but also prefer fewer attempts
            # This is evaluated inside the sort key, i.e. once per pending job while
            # the scheduler lock is held, so read the estimates file only once.
            if not _runtime_estimates:
                _runtime_estimates.append(self._read_estimates())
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
        held = []       # pending jobs that an evaluator of an earlier attempt still holds

        def _reserve_next():
            held.clear()
            q = self._read_queue()

            # Balance retries and illumination coverage, then drain each tied
            # condition across agents before moving to the next condition.
            def output_key(j):
                return (j['agent'], str(j.get('weather', 0)), str(j.get('town', '')).lstrip('0'),
                        Path(j['route']).stem, j.get('repeat'))

            running = [j for j in q['jobs'] if j.get('status') == 'running']
            occupied = {output_key(j) for j in running}

            # A job that did not start here may start elsewhere. It is left to the others while
            # any of them is at work, so that one broken node does not use up all its starts.
            here = (self.node_name, self._derive_gpu_id(port))
            at_work = {(j.get('node'), j.get('gpu')) for j in running if not _is_late(j)}
            if here in at_work:
                return ()                          # another worker of this GPU was quicker

            def left_to_others(j):
                tried = {tuple(place) for place in j.get('launch_failed_on') or ()}
                tried_nodes = {node for node, _ in tried}
                return (here[0] in tried_nodes and any(node not in tried_nodes for node, _ in at_work)
                        or here in tried and bool(at_work - tried))

            waiting = [j for j in q['jobs'] if j.get('status') == 'pending']
            pending = [j for j in waiting if output_key(j) not in occupied and not left_to_others(j)]
            if not pending:
                return () if waiting else None      # (): all of them have to wait for others

            # ── Illumination-stratified coverage ─────────────────────────────
            # Hardest-first alone marches down the _WEATHER_DIFF ranking and never
            # reaches the bright presets, so the completed sample collapses onto
            # night+rain (weathers 14-20): illumination ends up unsampled and its
            # per-model sensitivity is unidentifiable (tools/sensitivity_matrix.py).
            # Guarantee COVERAGE_QUOTA finished jobs per (agent, illumination-bin)
            # BEFORE reverting to pure hardest-first. COVERAGE_QUOTA=0 disables it
            # (the key below then collapses to the original hardest-first sort).
            _quota = _setting('COVERAGE_QUOTA', 3)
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

            resting = _resting_agents(q['jobs'])

            def _sort_key(j):
                c = _cov.get((j.get('agent', ''), _illum_bin(j)), 0)
                under = _quota > 0 and c < _quota
                return (
                    # an agent that could not drive its last job waits while the
                    # others have work, whatever its own jobs' priority
                    j.get('agent') in resting,
                    # fewest attempts first (fair retries). A launch that never
                    # started does not spend an attempt, but it does send the job
                    # to the back so the same worker is not handed it straight away.
                    j.get('attempts', 0) + int(j.get('launch_failures') or 0),
                    0 if under else 1,         # coverage-deficit bins first (until quota)
                    c if under else 0,         # within coverage: least-covered bin first
                    -(route_scores[j['route']] + DifficultyModel.weather_difficulty(j['weather'])),       # hardest first (primary once quotas met)
                    j['route'], j['weather'],  # finish a condition before another tied condition
                    j.get('agent', ''),        # interleave agents within a tier
                    -_estimate_sec(j),         # longest first (tiebreak)
                )

            # An evaluator can outlive its attempt (stuck in I/O, or on a node that
            # was cut off) and still holds that job's lock. The job has to wait for
            # it; the others do not.
            for job in sorted(pending, key=_sort_key):
                lease = self._attempt_lock(job['id'])
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    held.append(job['id'])
                    continue
                leases.enter_context(lease)
                break
            else:
                return ()
            job['previous_attempt_id'] = job.get('attempt_id')
            job['attempt_id'] = uuid.uuid4().hex
            job['allocation_id'] = os.environ.get('SLURM_JOB_ID')
            seed = job.get('seed')
            job['effective_seed'] = _setting('RUN_SEED', 2000) if seed is None else int(seed)
            for key in ('end_time', 'duration', 'score_route', 'score_composed', 'score_n_routes', 'route_statuses',
                        'exit_code', 'failure_kind', 'storage_errors'):
                job.pop(key, None)
            job['status'] = 'running'
            job['attempts'] = int(job.get('attempts', 0)) + 1

            # stamp node+gpu so the monitor can correlate
            job['node'] = self.node_name
            # ensure gpu id exists even if GPU_ID wasn't exported
            job['gpu'] = self._derive_gpu_id(port)

            job['start_time'] = utc_now().isoformat() + 'Z'
            job['timeout_sec'] = _job_timeout()
            _atomic_write_json(self.queue_file, q)
            self._job_event("start", job)
            return job, lease

        def _reserve():
            reservation = self._with_lock(_reserve_next)
            while isinstance(reservation, set):
                for name in reservation:
                    try:
                        recovered_scores.update(self._route_scores([name]))
                    except Exception as exc:
                        # It only orders the jobs. One without a route file fails by itself when its
                        # turn comes, and must not keep the others from starting.
                        print(f"[run] no difficulty score for {name}, taken as 0: {exc!r}", file=sys.stderr)
                        recovered_scores[name] = 0.0
                reservation = self._with_lock(_reserve_next)
            return reservation

        reservation = _reserve()
        if reservation == ():
            # A row that is marked running can have lost its process. While jobs are
            # pending, nobody else looks for that, and its job, or all, would wait for it.
            try:
                self.reclaim_stale(0, quiet=True)
            except (OSError, ValueError) as exc:
                print(f"[run] could not take back the jobs of workers that are gone: {exc}", file=sys.stderr)
            reservation = _reserve()
        if held:
            print(f"[run] passing over job(s) {', '.join(map(str, held))}: the evaluator of an earlier "
                  f"attempt still holds them")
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
                        j['end_time'] = utc_now().isoformat() + 'Z'
                        j['duration'] = 0
                        j['exit_code'] = 1
                        j['failure_kind'] = 'launch' if agent_cfg.exists() and agent_code.exists() else 'agent'
                        self._commit_terminal(q, [j], [j])
                        break
                lease.close()
            self._with_lock(_fail)
            return 5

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
            # Under these names the agent notes them beside its data; the original
            # agent classes do not even start without ROUTES.
            'ROUTES':               str(routes_file),
            'HPC_CARLA_AGENT_NAME': str(agent_name),
            'HPC_CARLA_JOB_ID':     str(job['id']),
            CAMPAIGN_ENV:           str(self.state_dir.resolve()),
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
        # agent_gpu is this node's ordinal (0..N-1). It is the device index only
        # when the allocation's devices are numbered from zero; otherwise select
        # the matching entry of the inherited device list (see visible_gpu_device).
        env['CUDA_VISIBLE_DEVICES'] = visible_gpu_device(agent_gpu)

        # Driver-library bind for the evaluator container, resolved on THIS node:
        # the launcher runs on the login node and cannot see the compute nodes'
        # driver version or library directory.
        gpucomp = _evaluator_gpucomp()
        # The agent writes to these under their own names, and the container shows them
        # only if they lie in the project tree or are bound.
        outside = _dirs_outside(self.project_root, env['DATASET_DIR'], env.get('HPC_CARLA_STAGE_ROOT'))
        # By name also if it is the default: the user can have another id in the container.
        env['HPC_CARLA_STAGE_ROOT'] = _sensor_stager().node_stage_root()
        for var in ('SINGULARITY_BINDPATH', 'APPTAINER_BINDPATH'):
            binds = [b for b in env.get(var, '').split(',') if b]
            binds += [f"{p}:{p}" for p in ([gpucomp] if gpucomp else []) + outside if f"{p}:{p}" not in binds]
            if binds:
                env[var] = ','.join(binds)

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
            'ROUTES','HPC_CARLA_AGENT_NAME','HPC_CARLA_JOB_ID',CAMPAIGN_ENV,
            'HPC_CARLA_STAGE_ROOT','CUDA_VISIBLE_DEVICES'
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
                TM_SEED=seed, PROVIDER_SEED=seed,
                GPUCOMP_BIND=(f"-B {shlex.quote(gpucomp + ':' + gpucomp)}" if gpucomp else ''),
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
        # `continuous_cli.py logs --job N` looks for it.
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
        # timeout (~600s) at get_trafficmanager() before dying. A look at the
        # port turns that 10-minute waste into an instant skip. The job
        # is returned to 'pending' (attempt refunded) so it retries once a
        # healthy server is back; a short backoff avoids busy-spin on a dead node.
        if not is_port_open(host, port):
            print(f"[run] CARLA RPC {host}:{port} unreachable; skipping job {job['id']} (server down)")
            def _requeue():
                q = self._read_queue()
                for j in q['jobs']:
                    if owns_attempt(j):
                        self._job_event("end", dict(j, status="requeued", exit_code=6,
                                                    end_time=utc_now().isoformat() + "Z"))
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
            self._request_server_restart(gpu_id_for_display, f"rpc port {port} unreachable")
            self._write_health(gpu_id=gpu_id_for_display, status="idle",
                               message=f"server down on port {port}; job {job['id']} requeued (restart requested)",
                               rpc_port=int(port), tm_port=int(tm_port), current_job=None)
            time.sleep(_dead_server_backoff())
            return 6

        # Prepare the output dir only now that the server answered: a job skipped
        # above must not have its previous attempt's results wiped for nothing.
        #
        # --- Launch with a hard wall-clock cap ---
        # The leaderboard's route timeout is measured in *game* time; on a node
        # where the sim runs ~8-12x slower than real-time (observed median ratio
        # ~0.12) a single route can burn many real hours, and a 20-route file
        # (e.g. routes_town04_long) can run for days. JOB_TIMEOUT_SEC bounds the
        # real wall-clock per job regardless of game-time progress.
        start_ts = time.time()
        rc = None
        proc = None
        interrupted = False
        archived, created = None, False
        try:
            # A directory is owned by exactly one attempt. Preserve previous data
            # outside the active dataset glob, including pre-upgrade directories.
            if Path(save_path).exists():
                relative = Path(save_path).relative_to(env['DATASET_DIR'])
                aside = Path(env['DATASET_DIR']) / '.previous_attempts' / job['attempt_id'] / relative
                aside.parent.mkdir(parents=True, exist_ok=True)
                os.rename(save_path, aside)
                archived = aside
                print(f"[run] preserved previous output at {archived}")

            # The leaderboard opens --checkpoint for writing at the very start of
            # run() (clear_record), BEFORE the agent creates its save dir, so the
            # parent must exist now or the evaluator dies with FileNotFoundError.
            os.makedirs(save_path, exist_ok=True)
            created = True
            # Left on this node by an attempt that died unrecorded: not this one's.
            _discard_storage_note(save_path)
            self._purge_sensor_stage(save_path)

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
            rc = _wait_for_evaluator(proc, job, host, port)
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
            interrupted = True
        # None: the evaluator was never launched, however long the filesystem took
        # to refuse.
        run_sec = time.time() - start_ts if proc is not None else None

        # An evaluator that was killed (timeout, watchdog, crash) never reaches
        # the agent's destroy(), so its last partial sensor shard is left in the
        # node-local staging dir. That dir defaults to /dev/shm -- RAM -- and is
        # otherwise only cleared if this same job reruns on this node.
        unpublished = self._purge_sensor_stage(save_path)

        # Sensor writes that failed with an I/O error. The agent keeps driving
        # through them (they are not the agent's failure), so the route records
        # stay truthful; the job itself is incomplete as a dataset.
        storage_errors = _collect_storage_errors(save_path, unpublished)

        complete, checkpoint = _attempt_checkpoint(save_path, job)
        evaluator_rc = rc
        if complete and rc != 0 and not _policy_error(checkpoint):
            # Every route is on record. The evaluator writes the last of them before
            # it lets go of the simulator and of the GPU, and it can die or hang in
            # doing so. That spoils no result, and `reclaim` counts them as well.
            print(f"[run] job {job['id']}: the evaluator ended with exit status {rc} after it had "
                  f"recorded every route; its results count", file=sys.stderr)
        if complete:
            rc = 1 if _policy_error(checkpoint) else 0
        elif rc == 0:
            print("[run] evaluator exited successfully with an incomplete checkpoint", file=sys.stderr)
            rc = 1
        if rc == 0 and storage_errors:
            print(f"[run] job {job['id']}: {storage_errors} sensor write(s) failed with an I/O error; "
                  f"the saved sensor data is incomplete, recording the job as failed (storage)",
                  file=sys.stderr)
            rc = 1

        if proc is None:
            _restore_previous_output(save_path, archived, created)

        kind = _failure_kind(rc if complete else evaluator_rc, rc, checkpoint, run_sec, storage_errors,
                             interrupted=interrupted and not complete)
        if evaluator_rc == _SERVER_GONE and not checkpoint.get('records'):
            # A town of which the simulator has only some of the files can crash it while it loads.
            print(f"[run] job {job['id']}: the simulator ended during the first route. If every job in this "
                  f"town ends like that, the simulator probably lacks some of the town's files: see "
                  f"'Additional towns' in README.md")
        max_attempts = _setting('JOB_MAX_ATTEMPTS', 3)
        max_launch = _setting('JOB_MAX_LAUNCH_FAILURES', 3)
        # An attempt that ended without driving a single route says more about
        # where it ran than about the job: the container, the checkout, the GPU
        # (a CUDA failure shows up as "Agent couldn't be set up", or as "Agent
        # crashed" at the first tick, on every route) or the node. It is handed
        # back unspent, a bounded number of times, so another worker can run it.
        never_started = kind == 'launch' or (kind == 'agent' and _never_drove(checkpoint))
        gpu_id_for_display = job.get('gpu')
        if gpu_id_for_display is None:
            gpu_id_for_display = self._derive_gpu_id(port)

        # A simulator that failed a job is not trusted for the next one. A hung
        # server keeps accepting TCP connections, so the reachability check at
        # the top of every job passes and each job in turn waits out the client
        # timeout; only a restart clears it. RESTART_SERVER_ON_SIM_FAILURE=0
        # turns this off. Failed sensor writes do not explain a dead server, so
        # what else went wrong is asked here. Neither do complete results clear
        # one that the evaluator then could not let go of. A server without the map is
        # sound, although the route is on record as a simulator crash.
        cause = _failure_kind(evaluator_rc, evaluator_rc or rc, checkpoint, run_sec, interrupted=interrupted)
        suspect_server = (cause in _RESTART_KINDS or (complete and evaluator_rc == _TIME_LIMIT)
                          or (rc != 0 and cause != 'map' and _simulator_crashed(checkpoint)))
        if suspect_server and os.environ.get('RESTART_SERVER_ON_SIM_FAILURE', '1').strip() != '0':
            why = f"exit status {evaluator_rc} after the last route" if complete else f"{cause} failure"
            print(f"[run] job {job['id']} ended with {why}; requesting a CARLA restart on "
                  f"gpu {gpu_id_for_display}")
            self._request_server_restart(gpu_id_for_display, f"job {job['id']}: {why}")

        def _finish():
            duration = int(run_sec or 0)
            q = self._read_queue()
            for j in q['jobs']:
                if owns_attempt(j):
                    break
            else:
                return
            now = utc_now().isoformat() + 'Z'

            def _release(message):
                self._write_health(
                    gpu_id=gpu_id_for_display,
                    status="idle",
                    message=message,
                    rpc_port=int(port),
                    tm_port=int(tm_port),
                    current_job=None
                )
                lease.close()

            if never_started:
                # Hand it back without spending an attempt (as the dead-server
                # skip does), but only a bounded number of times: a job that can
                # never start anywhere must still end, with its own failure kind.
                failures = int(j.get('launch_failures') or 0) + 1
                j['launch_failures'] = failures
                j['launch_failed_on'] = (j.get('launch_failed_on') or []) + [[j.get('node'), j.get('gpu')]]
                if failures < max_launch:
                    print(f"[run] job {job['id']}: evaluator exited rc={rc} after {duration}s without "
                          f"driving a route (launch failure {failures}/{max_launch}); requeued",
                          file=sys.stderr)
                    self._job_event("end", dict(j, status="requeued", exit_code=rc, end_time=now))
                    j['status'] = 'pending'
                    j['attempts'] = max(0, int(j.get('attempts', 1)) - 1)
                    j['start_time'] = None
                    j['end_time'] = now
                    j['failure_kind'] = kind
                    _atomic_write_json(self.queue_file, q)
                    _release(f"job {job['id']} failed to launch (rc={rc}); requeued")
                    return
                print(f"[run] job {job['id']}: launch failure {failures}/{max_launch}; giving up on it",
                      file=sys.stderr)
            else:
                for key in ('launch_failures', 'launch_failed_on'):    # it did start: a later failure to do so counts anew
                    j.pop(key, None)

            j['status'] = 'completed' if rc == 0 else 'failed'
            j['end_time'] = now
            j['duration'] = duration
            j['exit_code'] = rc
            if kind:
                j['failure_kind'] = kind
            if storage_errors:
                j['storage_errors'] = storage_errors
            entry = dict(j)

            entry.update(_checkpoint_scores(checkpoint))
            j.update(entry)
            # Failures of the infrastructure are retried on a fresh attempt
            # (previous output archived, route file restarted) while the job has
            # attempts left; what the agent itself did wrong stays terminal.
            if kind in _RETRY_KINDS and j['attempts'] < max_attempts:
                j['status'] = 'pending'
                print(f"[run] job {job['id']}: {kind} failure on attempt {j['attempts']}/{max_attempts}; "
                      f"requeued", file=sys.stderr)
            self._commit_terminal(q, [j], [entry])
            _release(f"last job {job['id']} rc={rc} dur={duration}s" + (f" ({kind})" if kind else ""))

        self._with_lock(_finish)
        # The worker loop acts on 2, 3, 4, 5 and 130 (see run_next_job). An evaluator
        # that happens to exit with one of them is an ordinary failure.
        if interrupted:
            return 130
        if never_started:
            return 5
        return 1 if rc in (2, 3, 4, 5, 6, 130) else rc


# Failure kinds (job field `failure_kind`), from the evaluator's exit and the
# attempt's own route records:
#   launch       exited within LAUNCH_FAIL_SEC without recording a route, or could
#                not be launched at all. Handed back unspent (as is an 'agent'
#                failure in which no route was driven) up to JOB_MAX_LAUNCH_FAILURES
#                times. A missing route or scenario file is final at once
#   no_result    ran longer, still no route record (e.g. the client timed out on
#                a hung server, or the evaluator was killed before the first route)
#   simulator    a route is recorded as 'Simulation crashed', the evaluator took
#                its own crash exit, or the CARLA server died under it
#   map          the simulator does not have the route's map, or has it without its
#                roads (terminal: no other GPU or attempt has them either)
#   killed       the evaluator died from a signal with routes recorded
#   timeout      JOB_TIMEOUT_SEC expired
#   agent        the agent's code or configuration failed (terminal)
#   storage      sensor writes failed with I/O errors, whatever else happened, or the
#                results could not be written: what was saved is incomplete (terminal;
#                fix the storage, then `retry`)
#   incomplete / evaluator / interrupted   anything else (terminal)
_SIM_CRASH = "Failed - Simulation crashed"
_RETRY_KINDS = ('timeout', 'simulator', 'no_result', 'killed')
_RESTART_KINDS = ('simulator', 'no_result')

# Exit statuses with a meaning of their own. The first two stand for an evaluator that was
# ended here, the others are those that leaderboard_evaluator.py gives.
_TIME_LIMIT, _SERVER_GONE, _MAP_MISSING, _WRITE_FAILED = 124, 69, 78, 74
_SERVER_CHECK_SEC = 10.0


def _wait_for_evaluator(proc, job, host, port) -> int:
    """Wait for the end of an evaluation, or end it: at its time limit, or when its CARLA server is gone.

    A server that crashes closes its port at once. The evaluator does not notice: it waits for an
    answer until its client timeout (600 s) is over, and the GPU idles as long. An evaluator that is
    about to end by itself gets the time for it.
    """
    end, missing = time.monotonic() + job['timeout_sec'], 0
    while True:
        left = end - time.monotonic()
        try:
            return proc.wait(timeout=max(0.0, min(left, _SERVER_CHECK_SEC)))
        except subprocess.TimeoutExpired:
            missing = 0 if is_port_open(host, port) else missing + 1
        if left <= _SERVER_CHECK_SEC:
            print(f"[run] job {job['id']} exceeded JOB_TIMEOUT_SEC={job['timeout_sec']}s; terminating")
            status = _TIME_LIMIT
            break
        if missing == 3:
            print(f"[run] job {job['id']}: no CARLA server on {host}:{port} any more; ending the evaluation")
            status = _SERVER_GONE
            break
    # `proc` is the shell around the evaluator. It ends with the first signal, the
    # evaluator perhaps not: its group is always killed too.
    for sig, patience in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(proc.pid, sig)
        except Exception:
            pass
        try:
            proc.wait(timeout=patience)
        except Exception:
            pass
    return status


_SETUP_FAILURES = ("Failed - Agent couldn't be set up", "Failed - Agent's sensors were invalid")


def _known(names, existing, what) -> list:
    """The names, each once. One that does not exist is an error: the queue would lack it without a word."""
    unknown = [name for name in dict.fromkeys(names) if name not in existing]
    if unknown:
        similar = [n for name in unknown for n in difflib.get_close_matches(name, existing)]
        raise ValueError(f"no such {what}: {', '.join(unknown)}. There are: {', '.join(similar or existing)}")
    return list(dict.fromkeys(names))


def _launch_fail_sec() -> float:
    return _setting('LAUNCH_FAIL_SEC', 120.0)


def _agent_rest_sec() -> float:
    return _setting('AGENT_REST_SEC', 600.0)


def _dead_server_backoff() -> float:
    return _setting('DEAD_SERVER_BACKOFF_SEC', 20.0, least=0.0)


def _seconds_since(stamp) -> Optional[float]:
    """Seconds since a UTC time stamp of the queue; None when it cannot be read."""
    try:
        return (utc_now() - datetime.fromisoformat(stamp.rstrip('Z'))).total_seconds()
    except (AttributeError, TypeError, ValueError):
        return None


def _is_late(job) -> bool:
    """Whether the worker of a running job would have ended it by now.

    It does so within 90 s of the time limit, which the run that started the job may
    have set in another way than this one.
    """
    age = _seconds_since(job.get('start_time'))
    return age is None or age > job.get('timeout_sec', _job_timeout()) + 120


def _could_not_drive(job) -> bool:
    """The job's last attempt failed at launch or in the agent, and drove no route."""
    not_driven = _SETUP_FAILURES + ("Failed - Agent crashed",)
    return (job.get('failure_kind') in ('launch', 'agent')
            and all(status in not_driven for status in job.get('route_statuses') or ()))


def _resting_agents(jobs) -> set:
    """Agents that could not drive the job they ended last, less than AGENT_REST_SEC ago.

    Their next job waits while other agents have any. An agent that cannot be set
    up fails within seconds, and a worker stops after several such failures in a
    row (see the back-off in persistent_carla_worker.sh). Given its jobs one after
    the other, every worker would stop and leave the other agents' jobs pending.
    After the rest the agent is tried again, so a repaired one comes back by itself.
    """
    last = {}
    for job in jobs:
        ended = job.get('end_time')
        if ended and ended > (last.get(job.get('agent')) or {}).get('end_time', ''):
            last[job.get('agent')] = job
    resting = set()
    for agent, job in last.items():
        age = _seconds_since(job['end_time'])
        if age is not None and abs(age) < _agent_rest_sec() and _could_not_drive(job):
            resting.add(agent)
    return resting


def _job_timeout() -> int:
    """Wall-clock seconds that this run allows a job."""
    return _setting('JOB_TIMEOUT_SEC', 3600)


def _never_drove(checkpoint) -> bool:
    """Every recorded route failed before the agent could drive it.

    Some agents load their network at the first tick, so a GPU that cannot be used
    shows up as a crash there. A second of game time is 20 ticks.
    """
    def _not_driven(record):
        if record.get('status') == "Failed - Agent crashed":
            driven = (record.get('meta') or {}).get('duration_game')
            return isinstance(driven, (int, float)) and driven < 1.0
        return record.get('status') in _SETUP_FAILURES

    records = [r for r in (checkpoint.get('records') or []) if isinstance(r, dict)]
    return bool(records) and all(map(_not_driven, records))


def _simulator_crashed(checkpoint) -> bool:
    """A route of this attempt is recorded as a simulator crash."""
    return any(isinstance(r, dict) and r.get('status') == _SIM_CRASH
               for r in (checkpoint.get('records') or []))


def _restore_previous_output(save_path, archived, created) -> None:
    """Undo the preparations of an attempt whose evaluator was never launched.

    Its directory (`created`) holds nothing, perhaps not even the manifest that
    leads the harvest to the attempts before it. The output that was moved aside
    for it (`archived`, if there was any) goes back to where it was.
    """
    try:
        if created:
            try:
                os.unlink(os.path.join(save_path, 'manifest.json'))
            except FileNotFoundError:
                pass
            os.rmdir(save_path)
        if archived is not None:
            os.rename(archived, save_path)
            for parent in archived.parents:         # the empty directories made for it
                if parent.name == '.previous_attempts':
                    break
                parent.rmdir()
    except OSError as exc:
        print(f"[run] could not restore the previous output of {save_path}: {exc}", file=sys.stderr)


def _discard_storage_note(save_path) -> None:
    """Drop a node-local storage-error note before a new attempt starts."""
    _durable, local = _storage_note_paths(save_path)
    if local is not None:
        try:
            local.unlink()
        except OSError:
            pass


def _failure_kind(evaluator_rc, rc, checkpoint, duration, storage_errors=0, interrupted=False):
    """Why an attempt did not complete, or None when it did.

    `duration`: seconds the evaluator ran, None if it was never launched.
    `interrupted`: `run` itself was (Ctrl-C). An evaluator that exits with 130 was
    ended by a signal, like any other.
    """
    if rc == 0:
        return None
    if interrupted:
        return 'interrupted'
    if storage_errors or evaluator_rc == _WRITE_FAILED:
        # Whatever else happened, what this attempt saved is incomplete and
        # a retry would write to the same storage; leave it to the operator.
        return 'storage'
    if evaluator_rc == _TIME_LIMIT and not _never_drove(checkpoint):
        return 'timeout'             # a file of hundreds of routes takes that long to fail on each
    if evaluator_rc == _MAP_MISSING:
        return 'map'
    records = [r for r in (checkpoint.get('records') or []) if isinstance(r, dict)]
    if evaluator_rc == _SERVER_GONE or _simulator_crashed(checkpoint):
        return 'simulator'
    if _policy_error(checkpoint):
        return 'agent'
    if evaluator_rc == 0:
        return 'incomplete'
    if not records:
        return 'launch' if duration is None or duration < _launch_fail_sec() else 'no_result'
    if evaluator_rc == 255:      # the evaluator's own exit(-1), taken on its "Crashed" paths
        return 'simulator'
    if evaluator_rc < 0 or evaluator_rc > 128:
        return 'killed'
    return 'evaluator'


def _dirs_outside(project_root, *paths):
    """Those of the directories that are not in the project tree. Created if they are
    missing: a container does not start when the source of a bind does not exist."""
    found = []
    for path in filter(None, paths):
        path = os.path.abspath(path)
        if os.path.commonpath([path, os.path.abspath(project_root)]) != os.path.abspath(project_root):
            try:
                os.makedirs(path, exist_ok=True)
                found.append(path)
            except OSError as exc:
                print(f"[run] {path} cannot be created on this node: {exc}", file=sys.stderr)
    return found


def _evaluator_gpucomp():
    """libnvidia-gpucomp to bind into the evaluator container on this node, or None.

    HPC_CARLA_GPUCOMP_LIB names the file explicitly ("" disables the bind). A
    configured path that this node does not have is not bound: the bind source
    has to exist for the container to start, so the node's own copy is looked
    up instead.
    """
    override = os.environ.get('HPC_CARLA_GPUCOMP_LIB')
    if override is not None:
        override = override.strip()
        if not override:
            return None
        if os.path.exists(override):
            return override
        print(f"[run] HPC_CARLA_GPUCOMP_LIB={override} does not exist on this node; "
              f"looking the library up instead", file=sys.stderr)
    return find_gpucomp()


def _sensor_stager():
    """The module that knows where the evaluator on this node keeps its frames and notes."""
    try:
        from team_code import sensor_stager
    except ImportError:          # host-side manager, outside the leaderboard package
        from leaderboard.team_code import sensor_stager
    return sensor_stager


def _storage_note_paths(save_path):
    """(durable, node-local) locations of the agent's storage-error note."""
    try:
        stager = _sensor_stager()
        return Path(save_path) / stager.STORAGE_ERRORS_FILE, Path(stager.storage_error_note(str(save_path)))
    except Exception:
        return None, None


def _collect_storage_errors(save_path, unpublished='', on_node=True) -> int:
    """Number of sensor writes that failed for this job directory.

    The agent writes the note next to the data and, because the dataset
    filesystem is the one that is failing, also on node-local storage. The
    node-local copy is consumed here; the copy beside the data is kept as the
    record (and created from the node-local one when it could not be written).
    If the job ran on another node (`on_node` false), only the latter counts.

    A failed shard is not noted by the agent, because the next one can still
    save its frames. `unpublished` is the error of one for which that did not
    happen: the evaluator was killed before (see _purge_sensor_stage).
    """
    durable, local = _storage_note_paths(save_path)
    if durable is None:
        return int(bool(unpublished))
    count = 0
    notes = {}
    for path in (durable, local) if on_node else (durable,):
        if os.path.exists(path):
            data = _safe_read_json(path)      # {} when the full disk took no more than an empty note
            notes[path] = data if isinstance(data, dict) else {}
            count = max(count, 1)
            try:
                count = max(count, int(notes[path].get('errors')))
            except (TypeError, ValueError):
                pass
    if unpublished and not any(notes.values()):
        count = max(count, 1)
        error = {'message': f'writing a sensor shard: {unpublished}'}
        notes[local] = {'errors': count, 'first_error': error, 'last_error': error['message']}
    if local in notes:
        if not notes.get(durable) and durable.parent.is_dir():
            try:
                _atomic_write_json(durable, notes[local] or {'errors': count})
            except OSError:
                pass
        try:
            local.unlink()
        except OSError:
            pass
    return count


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

    The bytes are flushed to stable storage before the rename: on a cached or
    networked mount the new name must never point at data that is still only
    in a write cache (an empty or partial queue after a node failure).
    """
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, 'w') as f:
            json.dump(obj, f, indent=2)
            _flush_to_storage(f)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

def _settle_setting(state_dir=None):
    """(seconds, where from) of the pause after taking the scheduler lock; (0.0, None) = no pause.

    STATE_FS_SETTLE_SEC decides when it holds a number: 0 or less turns the
    pause off, also one that is stored. Otherwise the value that
    tools/fs_preflight.py stored in <state>/fs_settle.json applies, after it
    measured stale reads between the nodes of a job. The file is read every
    time, so a pause stored while a job is running is in force for that job's
    next update of the queue.
    """
    setting = (os.environ.get('STATE_FS_SETTLE_SEC') or '').strip()
    if setting:
        try:
            seconds = float(setting)
            return (seconds, 'STATE_FS_SETTLE_SEC') if seconds > 0 else (0.0, None)
        except ValueError:
            pass                      # not a number: as if it were not set
    if state_dir is None:
        return 0.0, None
    stored = Path(state_dir) / 'fs_settle.json'
    try:
        seconds = float(json.loads(stored.read_text())['settle_sec'])
    except (OSError, ValueError, TypeError, KeyError):
        return 0.0, None
    return (seconds, str(stored)) if seconds > 0 else (0.0, None)


def _settle_after_lock(state_dir=None) -> None:
    """Optional pause between taking the scheduler lock and reading the state files.

    The queue is replaced by rename and read by name. A shared filesystem whose
    clients cache name lookups for a while (WekaFS documents its dentry cache
    as not strongly consistent between clients, refreshed after
    dentry_max_age_positive, 1000 ms by default) can let a node that takes the
    lock right after another node's update still open the file as it was
    before it, and write a queue built from that. The pause makes every lock
    holder wait before it reads anything, so that whatever this node cached
    before the lock was taken is past its refresh time. It is off unless
    stale reads were measured (see _settle_setting), by the check that
    multi-node jobs run at their start or by hand with
    tools/fs_lock_selftest.py, which takes FS_SELFTEST_SETTLE_SEC to try the
    same pause.
    """
    pause = _settle_setting(state_dir)[0]
    if pause > 0:
        time.sleep(min(pause, 30.0))   # seconds; the cap catches a value meant as milliseconds


def _queue_notes(queue_file, project_root, replaced=False):
    """What `status` and `reset` say about a queue from before queues had a campaign id.

    Only times tell such a queue's results from output that an earlier queue
    left at the same paths of the dataset directory, and the files that carry
    those times are gone once that directory is cleared. Nothing to say about a
    queue with an id, or one of which no job was ever started.
    """
    try:
        queue = json.loads(Path(queue_file).read_text())
        jobs = queue['jobs']
        if queue.get('campaign_id') or not any(
                int(job.get('attempts') or 0) > 0 or job.get('status') not in (None, 'pending', 'cancelled')
                for job in jobs):
            return []
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []
    dataset_dir = os.path.abspath(os.environ.get('DATASET_DIR', str(Path(project_root) / 'dataset')))
    which = "that queue" if replaced else "this queue"
    lines = ["" if not replaced else None,
             f"NOTE: {which} has no campaign id (it was built before queues had one), so only times",
             "tell its results from output that an earlier queue left in the dataset directory.",
             "This shows whether its results include such output, and changes nothing:",
             f"  python3 {Path(project_root) / 'tools' / 'harvest_results.py'} --queue {os.path.abspath(str(queue_file))}"
             f" --dataset-dir {dataset_dir} --out-dir harvest_check",
             "It needs the dataset directory as it is: run it before that directory is cleared."]
    if replaced:
        lines.append("(Output that jobs of the new queue move aside is still found.)")
    return [line for line in lines if line is not None]


def _filesystem_notes(state_dir):
    """What `status` says about the shared filesystem: what the check at the
    start of the last multi-node job found (tools/fs_preflight.py) and the
    pause in force after taking the scheduler lock."""
    notes = []
    record = Path(state_dir) / 'fs_check.json'
    try:
        check = json.loads(record.read_text())
    except (OSError, ValueError):
        check = None
    if isinstance(check, dict) and check.get('verdict') in ('clean', 'inconclusive', 'broken', 'stale'):
        origin = (f"The shared-filesystem check of {check.get('checked_at', 'an earlier job')} "
                  f"(SLURM job {check.get('slurm_job', '?')}, {check.get('nodes', '?')} nodes)")
        reasons = "; ".join(str(reason) for reason in check.get('reasons') or [])
        if check['verdict'] == 'clean':
            notes.append(f"\n{origin} found the lock exclusive and no stale read.")
        elif check['verdict'] == 'inconclusive':
            notes.append(f"\n{origin} was inconclusive ({reasons or 'no reason on record'}): whether the "
                         f"filesystem keeps the nodes apart is not known.")
        elif check['verdict'] == 'broken':
            notes.append(f"\nWARNING: {origin} found that the filesystem under {state_dir} does not keep "
                         f"the nodes apart: {reasons}. Queue updates can be lost. See {record}.")
        else:
            with_pause = check.get('run_with_pause')
            if check.get('pause_in_force_sec') is not None:
                risk = " That job did not wait as long as was found necessary, so queue updates can be lost."
            elif _settle_setting(state_dir)[0] <= 0:
                risk = " No pause is in force after taking the scheduler lock, so queue updates can be lost."
            elif not (isinstance(with_pause, dict) and with_pause.get('verdict') == 'clean'):
                risk = f" The pause was not shown to be enough, so queue updates can be lost. See {record}."
            else:
                risk = ""
            notes.append(("\nWARNING: " if risk else "\n") + f"{origin} found that a node can read the "
                         f"queue as it was before another node's update: {reasons}.{risk}")
    pause, origin = _settle_setting(state_dir)
    if pause > 0:
        notes.append(f"Pause after taking the scheduler lock: {min(pause, 30.0):g} s ({origin}).")
    return notes


def _copy_to_storage(source, target) -> None:
    """Copy a state file, flush the copy to stable storage and give it the source's times."""
    with open(source, 'rb') as src, open(target, 'wb') as dst:
        for block in iter(lambda: src.read(1 << 20), b''):
            dst.write(block)
        _flush_to_storage(dst)
    info = os.stat(source)
    os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))


def _flush_to_storage(f) -> None:
    """Flush an open file to stable storage.

    A filesystem that has no fsync for regular files (EINVAL / ENOSYS /
    ENOTSUP) is not a reason to fail the write: the file is then as durable as
    it was before this flush existed. Real write errors (EIO, ENOSPC, EDQUOT)
    propagate, so an incomplete file is never renamed into place.
    """
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP):
            raise


def main():
    parser = argparse.ArgumentParser(description='Manage continuous data collection')
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    subparsers.add_parser('check', help='Check setup and available combinations')
    subparsers.add_parser('status', help='Show current status')

    run_parser = subparsers.add_parser('run', help='Run the next pending job (one evaluation)')
    run_parser.add_argument('--host', default=os.environ.get('CARLA_HOST', '127.0.0.1'))
    run_parser.add_argument('--port', type=int, default=_setting('CARLA_PORT', 2000))
    run_parser.add_argument('--trafficManagerPort', type=int,
                            default=_setting('TM_PORT', _setting('TRAFFIC_MANAGER_PORT', 5000)))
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
    retry_parser.add_argument('--max-attempts', type=int, default=None,
                              help='Only jobs with fewer attempts than this (default: every failed job)')
    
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
    reclaim_parser.add_argument('--quiet', action='store_true', help='Say nothing if there was nothing to recover')
    
    # No default here: ContinuousManager resolves $STATE_DIR, then
    # $PROJECT_ROOT/collection_state, which is what the worker, watchdog and
    # coordinator scripts use. A computed default would pin this tool to the
    # project directory while they follow STATE_DIR.
    parser.add_argument('--state-dir', default=None,
                       help='Path to state directory (default: $STATE_DIR, else $PROJECT_ROOT/collection_state)')
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    if args.command in ('run', 'reclaim'):
        sys.stdout.reconfigure(line_buffering=True)     # in the log at once, and before what the evaluator says
        sys.stdout, sys.stderr = LogStream(sys.stdout), LogStream(sys.stderr)

    manager = ContinuousManager(args.state_dir)
    try:
        _carry_out(args, manager)
    except FileNotFoundError as exc:
        if not manager.queue_file.exists():
            sys.exit(f"There is no queue in {manager.state_dir}. `continuous_cli.py reset` builds one; STATE_DIR "
                     f"or --state-dir names another directory.")
        if str(exc.filename) != str(manager.completed_file):
            raise
        sys.exit(f"{args.command}: {exc.filename} does not exist: no attempt has ended yet")
    except (DamagedRecord, SchedulerLockError) as exc:
        sys.exit(f"{args.command}: {exc}")


def _carry_out(args, manager):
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
        for line in _filesystem_notes(manager.state_dir):
            print(line)
        for line in _queue_notes(manager.queue_file, manager.project_root):
            print(line)
        if manager.lock_violation_file.exists():
            print(f"\nWARNING: the scheduler is halted. {manager.lock_violation_file} records that "
                  f"file locks in {manager.state_dir} were not exclusive between the processes "
                  f"sharing it. Check the filesystem with tools/fs_lock_selftest.py, then remove "
                  f"that file to run again.")
    elif args.command == 'reset':
        try:
            count = manager.reset_queue(args.agents, args.weather, args.routes,
                                smoke=getattr(args, 'smoke', False),
                                limit=getattr(args, 'limit', None))
        except (RuntimeError, ValueError) as exc:
            sys.exit(f"Not reset: {exc}")
        sys.exit(0 if count else 1)
    elif args.command == 'retry':
        manager.retry_failed(args.max_attempts)
    elif args.command == 'add':
        try:
            added = manager.add_jobs(args.agent, args.weather, args.routes)
        except ValueError as exc:               # an agent, a weather or a route file that there is not
            sys.exit(f"Nothing added: {exc}")
        sys.exit(0 if added else 1)
    elif args.command == 'cancel':
        manager.cancel_pending(args.agent)
    elif args.command == 'optimize':
        manager.optimize_runtime_estimates()
    elif args.command == 'export':
        sys.exit(0 if manager.export_results(args.output) else 1)
    elif args.command == 'analyze':
        manager.show_runtime_analysis()
    elif args.command == 'prune':
        manager.prune_redundant(dry_run=getattr(args, 'dry_run', False))
    elif args.command == 'reclaim':
        manager.reclaim_stale(stale_hours=args.stale_hours, quiet=args.quiet)
    elif args.command == 'run':
        extra = args.extra if hasattr(args, 'extra') else []
        if extra and extra[0] == '--':  # argparse quirk when using REMAINDER
            extra = extra[1:]
        rc = manager.run_next_job(host=args.host, port=args.port,
                                tm_port=args.trafficManagerPort, extra_args=extra)
        sys.exit(rc)

if __name__ == '__main__':
    main()
