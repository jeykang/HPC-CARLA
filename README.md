# HPC-CARLA Persistent

Distributed verification of autonomous-driving agents on a **SLURM + Singularity** cluster. A
persistent CARLA server per GPU continuously drains a queue of **agent × route × weather** jobs,
collecting per-route CARLA-Leaderboard driving scores (and, optionally, raw sensor data) across a
roster of driving agents.

**Paper:** *HPC-CARLA: Closed-Loop Evaluation of Autonomous Driving Agents as a Resilient,
Schedulable HPC Workload* — accepted at WORKS 2026 (SC26 Workshops). J. Kang, S. Jung, K. Kim,
C. Gardner, J.-S. Yeom, T.-H. Ahn, J.-W. Kim.

The current focus is a **cross-hardware comparison (A100 ↔ L40S).** The A100 is a compute GPU with
a weak real-time rasteriser, so CARLA renders slowly and segfaults intermittently at GL-context
creation; the pipeline is hardened to *recover* from that rather than crash. A portable launcher
under [`examples/`](examples/) lets a contributor reproduce the same run on RTX-class hardware to
quantify the difference.

> **Deep reference:** [`PAPER_REFERENCE.md`](PAPER_REFERENCE.md) is the living technical reference —
> architecture, every agent, the difficulty model, and cluster reliability. **This README is the
> entry point; that file is the detail.**

---

## Agent roster

Every agent is a CARLA-Leaderboard method re-implemented as a **modular inference pipeline** — a
YAML list of composable [`pipeline_modules.py`](leaderboard/team_code/pipeline_modules.py) stages
driven by [`consolidated_agent.py`](leaderboard/team_code/consolidated_agent.py), not a monolithic
class. Sensors, model, and control are independently configurable without touching agent code, and a
generic `TorchModelRunner` loads any checkpointed model from `{module, class_name, args}`.

| Agent | Method | Sensors | Status |
|-------|--------|---------|--------|
| **TCP** | Trajectory-guided Control Prediction (NeurIPS'22) | 1 camera | productive |
| **InterFuser** | Interpretable multi-sensor fusion transformer (CoRL'22) | 3 cameras + LiDAR | productive |
| **CILRS** | Conditional Imitation Learning + ResNet (ICCV'19) | 1 camera | productive ([integration audit, §5.4](PAPER_REFERENCE.md)) |
| **NEAT** | Neural Attention Fields (ICCV'21) | 3 cameras | productive |
| **Roach** | RL-Coached imitation (ICCV'21) | 1 camera | productive |
| **LAV** | Learning from All Vehicles (CVPR'22) | 4 cameras + LiDAR | **server-blocked on A100** — crashes CARLA at `load_world`; runs on L40S ([L40S run](#l40s-cross-hardware-run)) |

Four of the five productive agents are camera-only; **only InterFuser (and LAV) use LiDAR.** That
modality split drives the difficulty analysis below. Agent weights are gitignored and fetched on
demand by each agent's `fetch_weights.sh`.

---

## Repository layout

```
.
├── continuous_cli.py                 # single entry point: reset / start / monitor / summary / export
├── manage_continuous.py              # job queue + scheduler (difficulty + illumination coverage)
├── carla_server_manager.py           # per-GPU persistent CARLA server + segfault resilience
├── carla_health_manager.py           # out-of-band server health monitoring
├── continuous_collection_persistent.sh   # SLURM coordinator (one per allocation)
├── persistent_carla_worker.sh        # per-GPU worker (server + agent)
├── leaderboard/team_code/
│   ├── consolidated_agent.py         # universal agent: runs a YAML pipeline each tick
│   ├── pipeline_modules.py           # reusable pipeline stage classes (~2500 lines)
│   ├── configs/{tcp,interfuser,cilrs,neat,roach,lav}.yaml
│   └── {tcp,interfuser,cilrs,neat,roach,lav}/   # per-agent model code + fetch_weights.sh
├── tools/                            # analysis (see below): harvest_results, difficulty_validation,
│                                     #   sensitivity_matrix, weather_axes, verification_report, ...
├── examples/                         # portable cross-cluster launcher + CLUSTER_SETUP.md
├── collection_state/                 # live job queue, completed_jobs.json, metrics
├── dataset/                          # per-route results.json (+ optional per-frame sensor data)
├── PAPER_REFERENCE.md                # the deep technical reference
└── genfig.py                         # figure generation
```

---

## How it works

### Persistent servers + segfault resilience
Each GPU runs one long-lived CARLA server that workers connect to, eliminating the ~60 s per-job
startup. On the A100, GL-context creation segfaults intermittently (a host driver/rasteriser issue,
not a code bug); `carla_server_manager.py` makes this **recoverable**: it kills the stale server,
health-checks the reboot (port open *and* process still alive), retries, and **parks** a GPU that
cannot boot (so it stops burning the queue) while periodically re-attempting. A restart request
(`restart-gpu`, the stall watchdog, or a job that ended with a simulator failure) replaces the
server even when its port still answers, because a server can hang while its port still accepts
connections.
Each server is meant to have its own `HOME` (UE4 config, shader cache, lock files); whether it
does depends on the container runtime, see [Changes since the paper](#changes-since-the-paper).
See [`PAPER_REFERENCE.md` §9](PAPER_REFERENCE.md).

### How route evaluations are saved
A job runs one agent through one route file in one weather preset. The routes run in sequence.
For example, the eight `_tiny` files contain 117–442 routes each. The evaluator checkpoints each
route's outcome and scores in `results.json`. If the job stops partway through the file, whether
because of a time limit or an error, the records already written can still be harvested.

[`tools/harvest_results.py`](tools/harvest_results.py) collects these records in
`per_route_results.csv`, one row per saved route evaluation. A row can describe a completed drive,
a driving failure, or a simulator crash. The queue records the outcome of the enclosing job
separately; for a job that ran more than once, its rows carry the status of the latest attempt.
Such a job still has one row per route: of the attempts that drove the route, the one that got
through the most routes is used, and a setup error or simulator crash only where no attempt drove it.

If an allocation ends while jobs are running, the next `start` puts those jobs back in the queue.
The exception is a job whose `results.json` shows that its whole route file had already been
evaluated: it is recorded as completed, or as failed if its agent failed or sensor data was lost.
A requeued job starts its route file from the first route again. Each attempt writes a fresh job
directory. When the worker finds previous output, it moves the directory intact under
`DATASET_DIR/.previous_attempts/` before starting the evaluator.
A worker holds an exclusive file lock through evaluation, so another allocation can reclaim only
abandoned attempts. Finish any allocation running the older worker before upgrading a shared queue.

A failed attempt records why it failed in the job's `failure_kind`:

| `failure_kind` | Meaning | What happens next |
|---|---|---|
| `timeout` | `JOB_TIMEOUT_SEC` expired | requeued while the job has attempts left (`JOB_MAX_ATTEMPTS`, default 3) |
| `simulator` | a route is recorded as `Simulation crashed`, or the evaluator took its crash exit | requeued as above; the GPU's CARLA server is replaced first |
| `no_result` | the evaluator ran but recorded no route (for example a client timeout on a hung server) | requeued as above; the server is replaced first |
| `killed` | the evaluator died from a signal after recording routes | requeued as above |
| `launch` | the evaluator exited within `LAUNCH_FAIL_SEC` (default 120 s) without recording a route | handed back without using an attempt, up to `JOB_MAX_LAUNCH_FAILURES` (default 3) times |
| `agent` | the agent's code or configuration failed | final. If it failed within `LAUNCH_FAIL_SEC` and no route was driven, it is handed back like `launch` |
| `storage` | sensor writes failed with an I/O error; the route records are intact, the saved sensor data is not. Frames that could not be written to a full dataset disk are kept on the node, and the worker log names the directory | final; fix the storage, then `retry` |
| `incomplete`, `evaluator`, `interrupted` | anything else | final |

A requeued job starts its route file from the first route. Set `RESTART_SERVER_ON_SIM_FAILURE=0`
to keep the server after a `simulator` or `no_result` failure.

A worker whose jobs keep failing within seconds (a broken container, checkout or GPU) pauses
instead of taking the next job: after `FAST_FAIL_LIMIT` (3) failures in a row that each ended
within `FAST_FAIL_SEC` (120 s) it waits `FAST_FAIL_BACKOFF_SEC` (60 s, doubling up to
`FAST_FAIL_BACKOFF_MAX_SEC`, 900 s) and then tries one job. After `FAST_FAIL_MAX_BACKOFFS` (6)
pauses in a row it stops, about 45 minutes with the defaults. When every node of an allocation
has no worker left and jobs are still pending, the coordinator ends the run with the queue
intact. The health table shows such a worker as `degraded` while it pauses and `failed` once it
has stopped.

An agent that cannot drive (its weights are missing, or it crashes in its first tick) fails as
quickly, on every worker. After such a job the agent's next one waits `AGENT_REST_SEC` (600 s)
while other agents have jobs, so that one broken agent does not stop the workers for the rest.
It is tried again after each rest and at the end of the queue. `AGENT_REST_SEC=0` turns this off.

The harvester reads each attempt's seed from its manifest or queue entry. Older results without a
recorded seed have a blank CSV field. The CSV also includes `route_geometry_id`, a hash of the town
and ordered XYZ waypoints. The difficulty model comparison holds a geometry in one fold across
route IDs, agents, weather conditions, and repeats.

### Scheduling — job-first, hardest-first, coverage-aware
`manage_continuous.py` sorts pending jobs by
`(agent_resting, attempts, coverage_deficit, coverage_count, −difficulty, agent, −est)`:

- **Broken agents last.** `agent_resting` is 1 for an agent that could not drive its last job, for
  `AGENT_REST_SEC` after it ended (see above).
- **Job-first / agent-interleaved.** Difficulty is *agent-independent* (`route + scenario +
  weather`), so all agents' jobs for a `(route, weather)` tie and the `agent` field interleaves them
  — the queue drains as `[all agents × condition 1], [all agents × condition 2], …`, so an early
  cutoff leaves **every agent with balanced coverage on the same conditions**. (This replaced an old
  hard-coded agent priority that drained one agent first and starved the others.)
- **Hardest-first.** Within a tier the hardest `(route+scenario+weather)` runs first. Scalar difficulty does not justify dropping a condition.
- **Illumination-stratified coverage.** Pure hardest-first collapses the completed sample onto the
  darkest+rainiest presets (night). `COVERAGE_QUOTA` (env, default 3) prioritizes bins with fewer than that many running or completed
  jobs per `(agent, illumination-bin ∈ {noon, sunset, night})` before reverting to hardest-first;
  `COVERAGE_QUOTA=0` restores the original sort exactly.

### Difficulty and per-model sensitivity
For episode-level model fits, place the output of `tools/route_map_density.py` beside the
harvest as `route_map_density.csv` or pass `--route-features PATH` to either analysis tool.
The vector model uses distinct junctions and matched scenario-trigger sites on each route.
Reports identify legacy waypoint-based exposure estimates and weather-only samples.

Queue creation and additions precompute the route and scenario terms once per distinct route file.
Each job gets a scalar difficulty (route geometry + scenario density + weather) used for scheduling. But a *single scalar* washes out against performance because different architectures
fail on different axes. So difficulty is also analysed as a **vector**:

- [`tools/weather_axes.py`](tools/weather_axes.py) decomposes the 0–20 weather ordinal into physical
  axes (`illum_dark / precip / road_water / cloud / fog`).
- [`tools/sensitivity_matrix.py`](tools/sensitivity_matrix.py) fits a **per-agent noisy-OR** failure
  model `P(fail)=1−exp(−λ₀ − Σ λⱼ·xⱼ)`, reporting each axis's hazard weight per agent with CIs — and
  flagging axes the current sample can't identify. λ₀ holds the failures that no axis explains.
  Validated on synthetic agents ([`tools/noisy_or_sanity.py`](tools/noisy_or_sanity.py)): the fit
  tells those made sensitive to illumination from those that were not, and does not blame failures
  that have nothing to do with the axes on illumination.
- [`tools/difficulty_validation.py`](tools/difficulty_validation.py) correlates difficulty against
  per-route driving score.

---

## Usage

From the **login node** — the CLI generates and submits the SLURM job (do not `sbatch` by hand):

```bash
# 1. Build the queue (agent × route × weather). --smoke = tiny ~1h validation queue.
python3 continuous_cli.py reset            # or: reset --smoke

# 2. Launch persistent workers on SLURM (one CARLA server + one agent per GPU).
python3 continuous_cli.py start --slurm \
    --slurm-nodes 1 --slurm-gpus 8 --slurm-time 48:00:00 \
    --slurm-nodelist hpc-pr-a-pod17

# 3. Watch it (the run keeps going if you stop watching).
python3 continuous_cli.py monitor
```

The run is **resumable** (rerun `start` to reuse completed work) and self-balances across agents.
Persistent servers are the only mode. The `--persistent` flag that earlier versions required is
still accepted and has no effect.

- **Which campaign.** `continuous_cli.py` and `manage_continuous.py` use `STATE_DIR`, `LOG_DIR` and
  `DATASET_DIR` when they are set, as the workers do. Without them they use `collection_state/`,
  `logs/` and `dataset/` under the project root. `--project-root` and `--state-dir` name a
  location explicitly.
- **Filters.** `--agents`, `--weather` and `--routes` choose jobs when the queue is built
  (`reset`, or `start --reset`). `start` with filters that do not describe the existing queue
  stops with a message instead of running the queue as it is.
- **Stopping.** `continuous_cli.py stop` cancels every SLURM job recorded for the campaign, not only
  the latest, and exits non-zero if one could not be cancelled. For a run started without SLURM it
  signals the coordinator only if the recorded PID still is that process on this host. A local
  run stops its idle CARLA servers and its metrics daemon when it ends; a server whose evaluation
  is still running is left up, and `stop --force` ends those too. `KEEP_CARLA_SERVERS=1` keeps
  the servers for the next local run. If a new run starts while such an evaluation is still going
  on, that GPU takes no job and its server is not restarted until it has ended; the
  `JOB_TIMEOUT_SEC` it was started with still applies. `start` waits up to a minute for an earlier
  coordinator that is shutting down, and `stop` also ends a `start` that is still waiting.
- **Retrying.** `continuous_cli.py retry` puts every failed job back in the queue, for example after
  an outage that used up the automatic attempts. `--max-attempts N` leaves out jobs that have had N
  or more. A job beyond `JOB_MAX_ATTEMPTS` runs once per `retry`.

**After / during a run — read the results:**
```bash
python3 tools/harvest_results.py        # per-route scores (the real metric) + illumination coverage
python3 tools/verification_report.py    # per-agent pass-rate / score, by town/weather
python3 tools/classify_outcomes.py      # agent-result vs infra-failure taxonomy
python3 tools/sensitivity_matrix.py     # per-axis × per-agent difficulty sensitivity
```

The outcome and failure-model tools treat a simulator crash as an infrastructure failure, not as
the agent failing to drive (see [Changes since the paper](#changes-since-the-paper)).

The dataset directory outlives a queue `reset`. `harvest_results.py`, `classify_outcomes.py`,
`verification_report.py` and `paper_artifacts.py` report the current campaign, the one
`job_queue.json` describes, and say how much they left out. `--all-campaigns` makes each of them
include everything. A queue from before `reset` wrote campaign ids is scoped by time instead:
see [Results after a queue reset](#changes-since-the-paper).

**Running on a different cluster (L40S)?** See [`examples/CLUSTER_SETUP.md`](examples/CLUSTER_SETUP.md)
and the one-file launcher [`examples/run_cluster.sh`](examples/run_cluster.sh) — edit one config
block, then `setup → smoke → run → export`.

---

## Final campaign (paper numbers)

The numbers in this section and the next were produced before the tooling changes listed under
[Changes since the paper](#changes-since-the-paper).

The GIST campaign ran on two nodes with eight A100 GPUs each. All 2,835 evaluation jobs
(5 agents × 27 route files × 21 weather presets) reached a terminal state in 108.6 hours.
The queue marked 511 jobs `completed` and 2,324 `failed`. **Of the 13,059 saved route evaluations,
12,316 (94%) came from jobs marked `failed`.** Each job can contribute several records, including records of unsuccessful drives.

Each agent had a saved record in all 168 town × weather combinations and a non-crash record in
126. In the 42 combinations from Town06 and Town10, all 525 records were simulator crashes.

| Agent | route-evals | mean driving score | mean route completion |
|-------|------------:|-------------------:|----------------------:|
| TCP | 2,515 | 66.8 | 80.8 |
| Roach | 3,304 | 61.8 | 87.5 |
| InterFuser | 1,238 | 56.6 | 71.8 |
| NEAT | 1,860 | 55.1 | 79.4 |
| CILRS | 4,142 | 24.6 | 54.1 |

Both means include the 105 Town06 and Town10 crash records per agent. Each of those records
contributes zero to both columns. Every agent was assigned the same 567 jobs, but the jobs
produced different sets of episode records, so the means cover different episodes.

CILRS had the lowest mean driving score. We checked channel order, normalization, command mapping,
brake gating, and checkpoint loading and found no integration error that explained its low score.
See the [CILRS audit in §5.4](PAPER_REFERENCE.md) for the implementation checks.

**TCP and CILRS did not drive exactly like the original agents in this campaign.** TCP never
recognised a turn, steered with too high a gain and lost its throttle at the slightest braking. CILRS
lost its throttle whenever its brake was at least as large, which the audit had missed. All of this is
corrected now (see *Changes to how the agents drive* under
[Changes since the paper](#changes-since-the-paper)); how much it changed the scores has not been
measured.

Full figures and tables: [`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md).

## L40S cross-hardware run

TCP, NEAT, and LAV also ran on SLU's Libra cluster. For TCP and NEAT, the two sites used the same
container, policy configuration, route files, weather presets, and random seed (`RUN_SEED=2000`).
Both the GPU and the driver differed between GIST and SLU, so their individual effects cannot be
separated. The SLU launch scripts set a one-hour limit per job for TCP and NEAT. On GIST, 359 A100
jobs recorded evaluator durations longer than 61 minutes.

| Agent | route-evals (L40S) |
|-------|-------------------:|
| TCP | 5,930 |
| NEAT | 3,027 |
| LAV | 1,255 |

The table compares driving scores for episodes matched on agent, route file, route ID, weather,
and seed. Both full matched sets include Town01–Town07 and Town10.

| Population | episodes | mean change (L40S − A100) | identical scores |
|------------|---------:|--------------------------:|-----------------:|
| TCP, all matched | 2,505 | +15.9 | 59% |
| TCP, Towns 01–05 † | 2,014 | −0.05 | 73% |
| NEAT, all matched | 1,516 | −0.7 | 70% |

† The TCP comparison restricted to Towns 01–05 was added after the camera-ready. TCP's overall
score shift was concentrated in Town07 (a suspected scoring anomaly) and Town06/Town10, where
all A100 records were simulator crashes.

None of TCP's 104 matched A100 simulator crashes recurred on L40S. For NEAT, all 105 recurred.
Those 105 pairs scored zero on both stacks and count toward NEAT's 70% score agreement.

In the four-route illumination comparison, NEAT's mean L40S driving scores at noon, sunset,
and night were 75.9, 69.2, and 71.7, respectively. Its noon-to-night change was −4.2 points on
L40S and −27.0 on A100. LAV's L40S means were 32.3, 33.7, and 29.5 (−2.8 points); **they were very
probably driven with faulty route inputs** and say little about LAV (see *LAV's route inputs* under
[Changes since the paper](#changes-since-the-paper)). At night the headlights were off, on both
systems (see *Headlights* there).

A separate model of episode failure fitted to the full campaigns gave NEAT a darkness weight of 0.58
on A100 and 0.50 on L40S. That model had no constant term, and **its darkness weights do not show an
effect of darkness** (see *Darkness weights* under
[Changes since the paper](#changes-since-the-paper)).

Watchdog stall restarts on L40S: LAV 388, TCP 1, NEAT 0.

---

## Changes since the paper

Fixes made on 2026-11-22 that matter when re-running the analysis or reusing collected data:

- **Failure-model fits.** [`tools/sensitivity_matrix.py`](tools/sensitivity_matrix.py),
  [`tools/difficulty_model_comparison.py`](tools/difficulty_model_comparison.py), and
  `tools/difficulty_validation.py --per-route` now use driving outcomes only. A record with status
  `Failed - Simulation crashed`, or an agent setup error, is left out instead of being counted as
  a failure. The darkness weights quoted above predate this change. Pass
  `--count-crashes-as-failures` to any of the three tools to get the earlier labelling.
- **Outcome reports.** `tools/classify_outcomes.py` and `tools/verification_report.py` count a
  simulator crash as an infrastructure failure. They used to count it as a driving failure.
- **Job status of harvested rows.** `tools/harvest_results.py` labels a job by its latest attempt.
  The set of route evaluations and the per-agent means are unchanged. The split between
  `completed` and `failed` jobs changes only for jobs that ran more than once.
- **Sensor shards.** Each route of a job used to restart shard numbering at `shard_00000.tar`, so
  the routes of a multi-route job overwrote one another's sensor frames. This affects sensor data
  written with sharding enabled, which has been the default since 2026-07-15. The scores recorded
  in `results.json` are not altered by it, but it kept many routes of the final campaign from
  being driven (next item).
- **Jobs ended by the stall watchdog.** The watchdog kills the evaluator when a job's directory has
  gained no new file for 15 minutes. With the numbering above, a route no longer than an earlier
  one of its job replaced files instead of adding any, so a job that finished one route after
  another looked stalled. Numbering has continued from route to route since 2026-11-22, which ends
  this. According to the exported job times of the final campaign, 1,635 of the 1,799 jobs that
  failed outside Town06 and Town10 ended on the watchdog's polling clock, and 5 of the 1,785 jobs
  on route files with more than two routes completed. The recorded scores are the evaluator's own.
  What is missing are the later routes of each file and whatever was being driven at the kill, so
  routes that take long are under-represented. See *Stall watchdog* in
  [`PAPER_REFERENCE.md`](PAPER_REFERENCE.md) (§9).
- **Interrupted jobs.** With data collection on, `reclaim` used to record an interrupted job as
  completed once one of its routes had finished. It now requeues the job unless the whole route
  file was evaluated.
- **Town07 and Town10HD.** The previous files contained Town02 triggers. The replacements combine
  the seven town-specific scenario definitions from TransFuser at revision
  `21bdb7eaf3aa9fa95219329883d520b3d48e4892`. Historical runs on these maps used the old files.
  [Source annotations](https://github.com/autonomousvision/transfuser/tree/21bdb7eaf3aa9fa95219329883d520b3d48e4892/leaderboard/data/training/scenarios)
  · [License](leaderboard/data/scenarios/TransFuser-LICENSE)
- **Headlights.** The evaluator switches them on when the sun is below the horizon. Until
  2026-11-30 it looked for the sun in the route file. None of the route files names a weather, so it
  always assumed day. **All night runs of the campaigns above (weathers 14 to 20) were therefore
  driven with the headlights off**, and what they say about darkness holds for driving without
  lights. The queued weather decides now.
- **Weather and statistics.** The evaluator now uses the queued preset when setting up the route.
  Agent tick errors produce a route record. Global infraction rates divide
  total events by total driven kilometres. Archived scores retain the calculation used at collection.
- **Sensor recovery.** If the final shard write fails, the evaluator exits with an error and logs
  the node-local staging path containing the frames. Recover those frames while that node and
  staging volume are available.
- **Launcher.** The non-persistent ("original") mode and its two scripts were removed.

Fixes made on 2026-12-22, after a code review. They are covered by the tests in `tests/` and
by local reproductions. **None of them has run on a cluster yet**; what that leaves open is
listed in [`tests/README.md`](tests/README.md#what-the-tests-cannot-show).

- **Results after a queue reset.** Job ids restart at 0 with every `reset` and the dataset
  directory is kept. The first attempt of a new campaign archives whatever its job directory
  already holds, and the harvest follows archived attempts by job id. Where the previous campaign
  had given the same id to the same condition, the harvest read that campaign's routes as
  earlier attempts of the new job, and kept them wherever they had got further than the new
  attempt. The outcome and report tools scanned the whole dataset directory in any case.
  `reset` now gives the queue a campaign id, which is also written to each job and each run
  manifest. The harvest follows archived attempts only within the campaign, and the outcome and
  report tools count only the campaign's run directories (`--all-campaigns` for everything).

  A queue built before this change has no id, so its output is told from older output by time.
  What was written before the queue's first attempt on record (the earliest `start_time` in
  `job_queue.json` and `completed_jobs.json`) is left out, with five minutes allowed for clocks
  that disagree. For runs made since attempts have ids (2026-11-30) the time is the manifest's
  `created_at`, and an attempt the queue has on record is never left out. For earlier runs it is
  the modification time of `results.json`: that code reused an existing job directory on a first
  attempt and rewrote `manifest.json` at once, but `results.json` only when the evaluator had
  connected to CARLA and started its route list. A job that died before that kept the file it
  found, and the harvest read it as the job's result. The final campaign above ran on that code,
  and its dataset directory had not been cleared: the output of the illumination test
  (`routes_town02_illum.xml` and `routes_town05_illum.xml` in weathers 0, 1 and 14) was still there.
  **Its exported job times and route results show no result that came from such a file**
  (*Output from before the queue* in [`PAPER_REFERENCE.md`](PAPER_REFERENCE.md)). That evidence is
  indirect. With that campaign's `collection_state` and dataset directories still in place, this
  checks the files themselves without changing either (`--out-dir` keeps the earlier CSV from
  being overwritten):

  ```bash
  python3 tools/harvest_results.py --queue collection_state/job_queue.json --dataset-dir dataset --out-dir harvest_check
  ```

  The summary gives the first attempt on record and the number of result files and route records
  written before it; `harvest_check/result_files_in_doubt.csv` lists them. File times do not
  survive a copy that resets them, so the summary also counts result files that are newer than
  the attempt on record for them, and result files whose routes add up to more driving time than
  that attempt lasted. The last count does not depend on file times, and by itself leaves nothing
  out: a later attempt that left no record produces it as well. A job of that campaign that has
  since been run again is compared with its last attempt of that time, not with the new one, and
  is in neither count where that attempt left no record (it was still running when its
  allocation ended).

  **The check needs that campaign's files in the dataset directory: run it before the directory
  is cleared.** A `reset` does not end the possibility. It used to overwrite `job_queue.json` and
  `completed_jobs.json`, the only record of when each attempt ran; it now keeps both in
  `collection_state/previous_queues/<UTC time>/` when a job of the queue was ever started, and
  says where. Jobs of the next queue move aside what they find at their paths (to
  `dataset/.previous_attempts/`); the harvest of a kept queue follows those moves, and its summary
  counts the paths concerned and how many of the queue's own directories it found. For a queue
  without a campaign id, `status` and `reset` print the command with the paths filled in:

  ```bash
  python3 tools/harvest_results.py --queue collection_state/previous_queues/<UTC time>/job_queue.json --dataset-dir dataset --out-dir harvest_check
  ```

  The kept directories are small and nothing reads them by itself; delete them when they are no
  longer wanted. In a queue of that campaign that is continued instead of replaced, a job that
  was taken again but could not start (its CARLA server was down) used to lose its earlier
  routes from the harvest until its next attempt started; they are now read where they are.
- **Failed attempts.** Timeouts used to be the only failures that were retried. Simulator crashes,
  runs without a result and killed evaluators are now retried as well, an attempt that never
  started driving is handed back unspent, and a simulator failure replaces the CARLA server. See
  the `failure_kind` table above. One consequence: a job that can never start is tried up to three
  times before it fails.
- **A worker that cannot run jobs.** One worker with a broken container or GPU used to take a job
  every few seconds and mark the whole queue failed. It now pauses and then stops (see above).
- **Restart requests.** A restart request from `restart-gpu` or the watchdog used to be dropped
  when the server's port still answered, which is the case of a server that hangs without
  exiting. The worker now replaces the server (`carla_server_manager.py ensure --force`), and a
  job that ends with a simulator failure makes the same request.
- **Stall watchdog.** The watchdog tracked progress per job directory. A retry reuses the
  directory and starts it empty, so when the same GPU ran the job again its file count stayed
  below the previous attempt's and the healthy retry could be killed as stalled. The watchdog now
  follows the attempt.
- **Per-GPU `HOME`.** The per-GPU directory was bound into the container, but `HOME` was requested
  through `SINGULARITYENV_HOME`, which the runtime refuses: the server logs carry `WARNING:
  Overriding HOME environment variable with SINGULARITYENV_HOME is not permitted`. The servers
  therefore shared the host home. Before it launches a server, the launcher now starts a
  throwaway container with `--home <dir>:/carla_home` and uses `--home` if `HOME` reads
  `/carla_home` there and a file written to it appears in the per-GPU directory. Otherwise it
  keeps the previous launch and says so in the log. That check shows what the runtime does, not
  that CARLA boots with `--home`, so a boot that fails with it is repeated with the previous
  launch, which keeps all of its `CARLA_BOOT_ATTEMPTS`; the boot telemetry
  (`metrics/servers/<node>/carla_pool.jsonl`) records which of the two each launch used
  (`home_mode`). `CARLA_HOME_MODE=flag` or `=bind` skips the check and forces one or the other.
- **GPU selection and driver library.** A worker's GPU ordinal is now mapped through the
  `CUDA_VISIBLE_DEVICES` the scheduler handed the job, instead of being used as the device index.
  A list that names fewer devices than the node runs workers on is ignored, with a message in the
  log, and the ordinals are used as before.
  The evaluator's `libnvidia-gpucomp` bind is looked up on the compute node that runs it, not
  written into the job script on the login node with one driver version. `HPC_CARLA_GPUCOMP_LIB`
  still overrides it.
- **Agent memory.** The evaluator builds a new agent, with its own copy of the model, for every
  route of a route file, and each finished route's agent stayed referenced until the job ended.
  A GPU memory trace of a 14-route CILRS job on an A100 showed the evaluator growing by about
  50 MiB per route. The agent now drops its model when the route ends and the evaluator drops the
  agent.
- **Pipeline arguments.** A step's YAML `args` must match its constructor. A misspelled name used
  to build the step with its defaults without any message; it is now an error at agent start-up,
  and `tools/validate_config.py` reports it before a job is submitted.
- **Failed sensor writes.** An I/O error while saving sensor data (quota, a full filesystem) used
  to be recorded as `Agent crashed` for the route. The agent now keeps driving and leaves a note,
  and the scheduler records the job as failed with `failure_kind` `storage`.
- **Command line.** See [Usage](#usage) for the directories the tools address, `start` with
  filters, and what `stop` signals and cancels.
- **Scheduler lock.** Every node of a run updates the queue under one `flock` in the state
  directory, which is only safe if the filesystem makes that lock exclusive between nodes.
  [`tools/fs_lock_selftest.py`](tools/fs_lock_selftest.py) checks this from several nodes
  without a GPU (see [`examples/CLUSTER_SETUP.md`](examples/CLUSTER_SETUP.md)). During a run, a
  lock holder that finds another holder's identity on the lock writes
  `collection_state/lock_violation.json`; workers then take no more jobs and the coordinators
  stop. `start` refuses while that file exists. The self-test also reports whether a node can
  still read the queue as it was before another node replaced it (`stale_reads`). For a
  filesystem where it can, `STATE_FS_SETTLE_SEC=<seconds>` makes every lock holder wait that
  long before it reads the queue (off by default). A multi-node job runs the same measurement
  on its own nodes before it starts any worker
  ([`tools/fs_preflight.py`](tools/fs_preflight.py), `[fs-check]` lines in the job output): if
  it finds stale reads it stores a pause in `collection_state/fs_settle.json`, which every
  scheduler process then takes; if it finds the lock failing it warns and goes on, or stops the
  job with `FS_PREFLIGHT=strict`; `FS_PREFLIGHT=off` skips it. This check has only run against a
  stand-in for `srun`.

Fixes made on 2026-12-23, after another code review. Again they are covered by tests and local
reproductions only; **none of them has run on a cluster yet**.

- **One broken agent ended the run.** The jobs of an agent that cannot be set up fail within
  seconds and do not count towards its illumination quota, so its next job always came first. Every
  worker then met its limit for quick failures and stopped, with the other agents' jobs still
  pending. Such an agent now waits `AGENT_REST_SEC` while other agents have jobs (see above).
- **Full dataset disk.** Sensor frames wait on the node until a shard is written. When the disk was
  full, no new file appeared in the dataset, the watchdog ended the drive as stalled, and the job was
  driven three times and recorded as `killed` or `no_result`. The watchdog now also counts the frames
  waiting on the node, so the drive goes on, and the job is recorded as `storage` after one attempt.
  If the disk has room again before the route ends, the waiting frames are written and nothing is
  lost. A job that was cut off together with its worker still runs again; its entry in
  `completed_jobs.json` names `storage`.
- **Evaluations left running by `stop`.** The next run started its jobs on the same CARLA servers at
  once, so that two evaluators changed one simulation. A GPU now waits for such an evaluation. Its
  job was also recorded as completed when sensor writes had failed; it is now `failed` with
  `failure_kind` `storage`.
- **`start --local` said "Started" when nothing ran.** The coordinator ends at once while another
  one owns the machine, for example in `stop && start --local`, where the earlier one was still
  shutting its CARLA servers down. `start` now waits for that, reports a coordinator that did not come
  up or could not read the queue, and no longer overwrites the record that `stop` needs to find the
  run that goes on.
- **Example job script.** `examples/example_slurm_job.sh` looked for the queue in
  `collection_state/` even with `STATE_DIR` set. Finding none, it built a smoke queue over the one in
  `$STATE_DIR`.
- **`retry`.** It skipped jobs with three or more attempts, which is what a job has used up when an
  outage fails it. It now takes every failed job unless `--max-attempts` is given.
- **Results of jobs that ran more than once.** `classify_outcomes.py`, `verification_report.py` and
  `paper_artifacts.py` read only the latest attempt, so routes that an earlier attempt had finished
  counted as infrastructure failures. `harvest_results.py` did read all attempts, but an attempt in
  which the agent could not be set up replaced the routes that others had driven. All four now count
  each route once and by the same rule (see
  [How route evaluations are saved](#how-route-evaluations-are-saved)). This matters most since
  2026-12-22, when crashed and killed jobs began to be repeated automatically. The final campaign's
  harvest is not affected: it holds no setup errors, and each job had one directory.
- **Darkness weights.** The failure model had no constant term, so it had to explain an agent's
  general failure rate by the weather and the route. `tools/sensitivity_matrix.py` therefore called
  darkness significant for every agent, even in simulated campaigns in which weather had no effect
  (200 of 200 fits; 0 of 1,000 with a constant). **The claim that darkness raises the failures of
  all five agents, and the order of the agents by it, do not hold.** Refitted with a constant, the
  final campaign shows no significant darkness weight for any agent. In the plain failure shares,
  only Roach clearly fails more at night (30% against 15% at noon); driving scores do fall at night
  on the same routes, by 8 points for Roach, 5 for CILRS and 3 for TCP. The headlights were off in
  all of these nights (see *Headlights* above). Numbers and limits:
  [`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md), B2 and B3.
  `tools/difficulty_model_comparison.py` had the same fault, and its AUC now ranks only routes of
  the same held-out fold against each other.

Changes to how the agents drive. They bring the pipeline closer to the original agents' code and were
checked against that code with the same inputs, but not in a simulator. **TCP, CILRS, LAV and, since
2026-12-24, InterFuser no longer drive as they did for the scores above, so new scores of theirs cannot
be compared with those.** NEAT and Roach still do. For them, too, new scores are not comparable at night
(weathers 14 to 20) and in Town07 and Town10HD: since 2026-11-30 the headlights are on at night, and
these two towns have their own scenarios (see *Headlights* and *Town07 and Town10HD* above).

- **LAV's route inputs (2026-12-23).** The network was told on every tick that the next route point
  lay behind the car: the pipeline turned the signs of a target that was already in LAV's frame. The
  command of a turn also ended about 4 m before the turn began, so that LAV was told to follow the
  lane through every turn. Both now agree with the original agent on every tick of a synthetic drive
  with turns, a junction and lane changes. Every earlier version of `lav.yaml` in this repository had
  both faults, so the L40S scores of LAV above very probably come from them. The run folder of the
  illumination routes fits: on Town05 route 0 the car drives straight on where the route turns left,
  in both weathers on record. Those runs would have to be repeated.
- **LAV's LiDAR points, position filter and first tick (2026-12-24).** A tick holds half a turn of the
  LiDAR, so LAV adds the points of the tick before and labels both halves with the current camera
  images. The pipeline labelled each half with the images of its own tick, so half of the points got
  their labels from images one tick old. The position filter, which lines up older points, got the
  steering one tick late. The networks were asked on the first tick and the car set off, where the
  original only reads its sensors. On synthetic drives, LAV now gets the original agent's network inputs
  and gives its controls on every tick. The new step `LidarWithPreviousTick` replaces the argument
  `concat_with_prev` of `TemporalLidarAccumulator`. A copy of `lav.yaml` that still names the argument
  stops at the start with a message that says so; take over the new steps then, because without them LAV
  gets only half of its points. LAV's LiDAR network should also run faster: PyTorch 1.10.1, which the
  containers use, lacks an operation, and its replacement looped over thousands of cells per frame. The
  new one gave the same result in 0.31 s instead of 5.5 s on a CPU; on a GPU it has not been timed.
- **TCP's steering gain (2026-12-23).** The controller that follows TCP's planned path had
  InterFuser's gain (`turn_KP` 1.25) instead of TCP's own (0.75), which steers a third harder in a
  steady curve. The TCP scores above were driven with it.
- **Throttle while braking, TCP and CILRS (2026-12-23).** The agent wrapper dropped the throttle at
  any brake above 0. TCP itself does so only above 0.5 and often brakes a little: with synthetic
  network output its throttle was cut on a third of the ticks. CILRS lost its throttle when it was not
  larger than the brake. The other agents never return both.
- **TCP's start and small brakes (2026-12-24).** Four smaller differences are gone, too. The averages of
  the controller that follows the planned path started empty instead of with zeros, which changed the
  steering by up to 0.29 in the first two seconds of a synthetic drive that begins in a turn. The
  network's throttle was limited to 0.75 before the two controllers were blended instead of after. A
  brake below 0.05 from the network was dropped. The pipeline drove from the first tick, the original
  agent from the second. On synthetic drives, TCP now gets the original agent's network inputs and
  gives its controls on every tick. `TCPBetaControl` lost four arguments with this; a copy of
  `tcp.yaml` that still names them stops at the start with a message that says so.
- **CILRS's first tick (2026-12-24).** The route planner now also runs on the first tick, on which CILRS
  gives a zero control, as in the original agent. This was checked by reading only, since this repository
  does not contain that agent. It can matter only where two route points lie within 4 m of the start.
- **InterFuser's held controls and pictures (2026-12-24).** The original decides on every tick, but from
  the sixth tick on it passes on only every second control and repeats it on the tick after. The pipeline
  gave the car a new one on each tick. The original also shrinks its pictures with a bicubic filter, where
  the pipeline used a bilinear one, and the pipeline cut out the two side views one pixel too far to the
  left. On synthetic drives, InterFuser now gets the original agent's network inputs and gives its
  controls on every tick. How much this changes its scores is not known.
- **LiDAR of InterFuser and LAV (2026-12-23).** Neither YAML says what LiDAR the agent needs. Since
  2026-12-01 the Leaderboard lets an agent choose, and the pipeline then filled the gaps with a weaker
  one: 32 channels, 50 m and 100,000 points per second. The agents now get the Leaderboard's own again
  (64 channels, 85 m, 600,000 points per second), which every run before 2026-12-01 had, so the scores
  above are not affected. InterFuser and LAV runs made with the code in between are; `git_sha` in a
  run's `manifest.json` tells which code it used.
- **Turns of TCP, commands and position of LAV (2026-12-01).** These changes were not listed here at
  the time. TCP blends its two controllers differently in turns, but looked for its last steering in
  the wrong place and so never recognised a turn; the scores above were driven that way. LAV's
  position filter missed the steering for the same reason. LAV also read each command as the next one
  in its list: left as right, right as straight, lane-follow as a lane change to the left. The L40S
  runs of LAV are older than this change too.

---

## Documentation map

- [`PAPER_REFERENCE.md`](PAPER_REFERENCE.md) — full architecture, per-agent detail, difficulty model, reliability.
- [`examples/CLUSTER_SETUP.md`](examples/CLUSTER_SETUP.md) — reproduce on your cluster (A100 ↔ L40S).
- [`leaderboard/team_code/PIPELINE_MODULES.md`](leaderboard/team_code/PIPELINE_MODULES.md) — pipeline stage catalogue + context-key contract (to add/modify an agent).
