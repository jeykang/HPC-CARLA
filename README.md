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
│   ├── pipeline_modules.py           # reusable pipeline stage classes (~2600 lines)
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
Such a job still has one row per route: the first attempt that drove the route counts. A setup error
or simulator crash is used only where no attempt drove it, and then the latest.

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
| `simulator` | a route is recorded as `Simulation crashed`, the evaluator took its crash exit, or the CARLA server ended during the drive | requeued as above; the GPU's CARLA server is replaced first. If every job in one town ends like that at its first route, the simulator probably lacks some of the town's files (see [Additional towns](#additional-towns)) |
| `map` | the simulator does not have the map of the route file, or has it without its roads. The official image has only Town01 to Town05 | final; the worker log says what is missing. Install the town (see [Additional towns](#additional-towns)), then `retry` |
| `no_result` | the evaluator ran but recorded no route (for example a client timeout on a hung server) | requeued as above; the server is replaced first |
| `killed` | the evaluator died from a signal after recording routes | requeued as above |
| `launch` | the evaluator could not be started, or exited within `LAUNCH_FAIL_SEC` (default 120 s) without recording a route | handed back without using an attempt, up to `JOB_MAX_LAUNCH_FAILURES` (default 3) times, and left to other GPUs and nodes while any of them is at work. A missing route or scenario file is final at once |
| `agent` | the agent's code or configuration failed, wrong sensor settings included | final. If no route was driven, it is handed back like `launch`, however long the attempt took |
| `storage` | sensor writes failed with an I/O error; the route records are intact, the saved sensor data is not. Or the results themselves could not be written. Frames that could not be written to a full dataset disk are kept on the node until later jobs need the space there, and the worker log names the directory | final; fix the storage, then `retry` |
| `incomplete`, `evaluator`, `interrupted` | anything else | final |

A requeued job starts its route file from the first route. Set `RESTART_SERVER_ON_SIM_FAILURE=0`
to keep the server after a `simulator` or `no_result` failure.

A worker whose jobs keep failing within seconds (a broken container, checkout or GPU) pauses
instead of taking the next job: after `FAST_FAIL_LIMIT` (3) failures in a row that each ended
within `FAST_FAIL_SEC` (120 s), drove no route, or found the CARLA server gone again before the
evaluation began, it waits `FAST_FAIL_BACKOFF_SEC` (60 s,
doubling up to `FAST_FAIL_BACKOFF_MAX_SEC`, 900 s) and then tries one job. After
`FAST_FAIL_MAX_BACKOFFS` (6) pauses in a row, about 45 minutes with the defaults, it stops for the
rest of the run. If the server was gone at its last try as well, it stays and tries a job every
`PARK_RETRY_SEC` (300 s) instead. The health table shows such a worker as `degraded` while it pauses,
and then as `failed` or, if it goes on trying, `parked`.

A GPU whose CARLA server does not start is `parked`, and its worker tries again every
`PARK_RETRY_SEC`. If it is still without a server at a try `PARK_GIVE_UP_SEC` (2,700 s) later, it
counts as a GPU without a worker until a server does start. A GPU whose server dies before every job
counts as one, too, once its worker has reached the limit above, until a job has driven on it.

When no GPU of an allocation has a worker left and jobs are still pending, the coordinators end the
run with the queue intact. They also end it when nothing has moved for `PARK_GIVE_UP_SEC`: no job has
started or ended, and none within its time limit is running. That happens when an evaluator hangs in
the kernel, where nothing can end it, and keeps its job. A standstill of the whole node, for example
while its file system does not answer, counts for a quarter of that time at most. Set it higher than
`FAST_FAIL_BACKOFF_MAX_SEC`, or to 0 to wait for ever.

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
  tells those made sensitive to illumination from those that were not, and it does not count other
  failures as an effect of illumination.
- [`tools/difficulty_validation.py`](tools/difficulty_validation.py) correlates difficulty against
  per-route driving score. Its p-values come from shuffling the difficulties among route files and
  weathers, because all routes of a file share one value (see *P-values of the difficulty score*
  under [Changes since the paper](#changes-since-the-paper)).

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

- **Without a job of its own.** `start --local` runs the campaign on the machine, or inside the SLURM job,
  in which it is typed. `--slurm-gpus N` or `GPUS_PER_NODE` says how many GPUs it uses. Without them it
  takes those in `CUDA_VISIBLE_DEVICES`, else as many as the SLURM job has, else all that `nvidia-smi`
  lists.
- **Which campaign.** `continuous_cli.py` and `manage_continuous.py` use `STATE_DIR`, `LOG_DIR` and
  `DATASET_DIR` when they are set, as the workers do. Without them they use `collection_state/`,
  `logs/` and `dataset/` under the project root. `--project-root` and `--state-dir` name a
  location explicitly.
- **Filters.** `--agents`, `--weather` and `--routes` choose jobs when the queue is built
  (`reset`, or `start --reset`). Routes are given by their full file name, such as
  `routes_town01_tiny.xml`. If one of the names does not exist, nothing is built, and the message
  names similar ones. `start` with filters that do not describe the existing queue
  stops with a message instead of running the queue as it is. It also stops if the queue or the
  history of the campaign is damaged; `reset` begins with a new queue and keeps the old files in
  `collection_state/previous_queues/`.
- **Stopping.** `continuous_cli.py stop` cancels every SLURM job recorded for the campaign, not only
  the latest, and exits non-zero if one could not be cancelled. For a run started without SLURM it
  signals the coordinator only if the recorded PID still is that process on this host. The run then
  takes no more jobs and ends its metrics daemon and its idle CARLA servers. Evaluations that are
  driving finish and are recorded; their servers stay up until another `stop` ends them.
  `stop --force` ends every evaluation and every server of the campaign on this machine at once, also
  those of an earlier run with other ports. Workers whose coordinator was killed are ended by `stop`,
  with or without `--force`, and by the next `start`.
  - An interactive job in which `start --local` was typed goes on after a `stop`. It is cancelled if
    `stop` is called on another machine, if more nodes of that job work on the campaign, or if SLURM
    has put a job script that calls `start --local` back in its queue and is about to run it again.
  - `KEEP_CARLA_SERVERS=1` keeps the servers for the next local run with the same state directory. A
    server belongs to the campaign that started it, and no other campaign uses or ends it.
  - If a new run starts while an evaluation of the last one is still going on, that GPU takes no job
    and its server is not restarted until it has ended; the `JOB_TIMEOUT_SEC` it was started with
    still applies. `start` waits up to a minute for an earlier coordinator that is shutting down, and
    `stop` also ends a `start` that is still waiting.
- **Retrying.** `continuous_cli.py retry` puts every failed job back in the queue, for example after
  an outage that used up the automatic attempts. `--max-attempts N` leaves out jobs that have had N
  or more. A job beyond `JOB_MAX_ATTEMPTS` runs once per `retry`.
- **Logs of a job.** `continuous_cli.py logs --job 17` shows every attempt of job 17, on whichever
  GPUs and nodes it ran. `--gpu` limits this to the workers of one GPU number.

**After / during a run — read the results:**
```bash
python3 tools/harvest_results.py        # per-route scores (the real metric) + illumination coverage
python3 tools/verification_report.py    # per-agent pass-rate / score, by town/weather
python3 tools/classify_outcomes.py      # agent-result vs infra-failure taxonomy
python3 tools/sensitivity_matrix.py     # per-axis × per-agent difficulty sensitivity
```

The outcome and failure-model tools treat a simulator crash as an infrastructure failure, not as
the agent failing to drive (see [Changes since the paper](#changes-since-the-paper)). During a run
they leave out the routes that running and pending jobs have yet to drive, and say how many.

The dataset directory outlives a queue `reset`. `harvest_results.py`, `classify_outcomes.py`,
`verification_report.py` and `paper_artifacts.py` report the current campaign, the one
`job_queue.json` describes, and say how much they left out. `--all-campaigns` makes each of them
include everything. For another campaign, for example one that `reset` has put into
`collection_state/previous_queues/`, name its directory with `--state-root` (with
`harvest_results.py`: its queue file with `--queue`). A queue from before `reset` wrote campaign ids
is scoped by time instead: see [Results after a queue reset](#changes-since-the-paper).

### Additional towns

CARLA's official image has Town01 to Town05. Town06, Town07 and Town10HD come in a package of their own,
`AdditionalMaps_0.9.10.1.tar.gz`, **and all of it has to be in the simulator, not only its `Maps` folder.** A
town's file in `Maps` just names the meshes of its roads and of everything else in it, which lie in
`Content/Carla/Static`. Two things can happen without them:

- CARLA loads the town and says nothing. The car then falls or drives on whatever lies below, and the route
  scores 0, because it counts as driven outside the lanes.
- The simulator crashes while it loads the town. In a test with Town03, one missing mesh was enough, that of a
  traffic light.

These commands add the package to a copy of the image, as CARLA's own `ImportAssets.sh` does:

```bash
singularity build --sandbox carla_all_towns carla_official.sif
```

```bash
tar --keep-newer-files -xzf AdditionalMaps_0.9.10.1.tar.gz -C carla_all_towns/home/carla
```

```bash
singularity build carla_all_towns.sif carla_all_towns/
```

Then set `CARLA_SIF` to the full path of `carla_all_towns.sif`, and move a `carla_maps/` folder out of the
project: it is laid over the image's `Maps` folder. (`CARLA_SIF` may also name the unpacked
`carla_all_towns/`.) To see whether an image has the roads of Town07, count their files. This needs no GPU:

```bash
singularity exec "$CARLA_SIF" ls /home/carla/CarlaUE4/Content/Carla/Static/Road/RoadsTown07 | wc -l
```

The official image has 11, none of them a road. A town that is complete has hundreds (Town03 to Town05:
496, 679 and 494). A job whose car is not at the height of the road network one second after its start fails
as `map`, and one whose simulator crashed as `simulator`. All of this was tried with Town03, taken out of the
image and put back from a package made for the test; the real package could not be downloaded there.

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

**The results in Town06, Town07 and Town10 say nothing about the agents.** The simulator did not have all files
of these towns:

- **Town07 had no roads.** Its 2,865 evaluations, 22% of all, have a driving score of 0.1 on average, although
  1,115 of them are marked `Completed`. The cars fell below the road network, which counts as driving outside
  the lanes. The positions in a saved result file prove it.
- **Town06 and Town10 very probably crashed the simulator while it loaded them.** Each of the 525 records is the
  first route of its file, and none has any driving in it.

[`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md) gives the evidence, and
[Additional towns](#additional-towns) the remedy. The right half of the table leaves the three towns out:

| Agent | route-evals | mean driving score | mean route completion | route-evals, Towns 01–05 | driving score | route completion |
|-------|------------:|-------------------:|----------------------:|------------:|-------------------:|----------------------:|
| TCP | 2,515 | 66.8 | 80.8 | 2,021 | **83.2** | 86.9 |
| Roach | 3,304 | 61.8 | 87.5 | 2,600 | **78.6** | 93.7 |
| InterFuser | 1,238 | 56.6 | 71.8 | 954 | **73.4** | 78.7 |
| NEAT | 1,860 | 55.1 | 79.4 | 1,402 | **73.2** | 82.9 |
| CILRS | 4,142 | 24.6 | 54.1 | 2,692 | **37.8** | 49.2 |

The means on the left are the published ones. They also include the 105 Town06 and Town10 crash records per
agent, each of which contributes zero to both columns. Every agent was assigned the same 567 jobs, but the jobs
produced different sets of episode records, so the means cover different episodes.

**The route files repeat routes.** Counted within each file, their 2,352 routes are 690 different ones, and a
job drives the repeats too. The 9,669 evaluations of Towns 01–05 cover 6,247 combinations of agent, route file,
weather, and route. In 66 to 85% of the repeated combinations, depending on the agent, every repeat has the same
score. If each combination counts once, the mean driving scores are TCP 81.4, InterFuser 74.4, Roach 73.8,
NEAT 67.0, and CILRS 33.7.

**The order of these means is not a ranking of the agents**, since each agent drove other conditions. On the
routes and weathers of Towns 01–05 that two agents both drove, TCP scores 8.8 points [2.8, 14.7] above Roach and
11.7 [4.5, 19.5] above NEAT, and all four others score 29 to 44 points above CILRS. InterFuser is 3.6 points
[−2.9, 10.5] below TCP and 5.4 [−5.2, 15.5] above Roach, so its place is open. Roach completes the most routes
(80% of the shared ones, TCP 58%). Details: section C of
[`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md).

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
and seed. The rows "all matched" include Town01–Town07 and Town10.

| Population | episodes | mean change (L40S − A100) | identical scores |
|------------|---------:|--------------------------:|-----------------:|
| TCP, all matched | 2,505 | +15.9 | 59% |
| TCP, Towns 01–05 † | 2,014 | −0.05 | 73% |
| NEAT, all matched | 1,516 | −0.7 | 70% |
| NEAT, Towns 01–05 † | 1,369 | −0.8 | 67% |

† Added after the camera-ready, NEAT's on 2026-12-24.

**TCP's shift does not come from the hardware.** It lies in the other 491 episodes, in Town06, Town07 and Town10,
where TCP scored about 81 points more on the L40S system. The A100 system did not have these towns complete:
all its records of Town06 and Town10 are simulator crashes, and in Town07 every agent scores about 0
(see [Final campaign](#final-campaign-paper-numbers)).

None of TCP's 104 matched A100 simulator crashes recurred on L40S. For NEAT, all 105 recurred, and its 42 matched
episodes of Town07 are simulator crashes on L40S as well. These 147 pairs scored zero on both systems and count
toward NEAT's 70% score agreement.

In the four-route illumination comparison, NEAT's mean L40S driving scores at noon, sunset,
and night were 75.9, 69.2, and 71.7, respectively. Its noon-to-night change was −4.2 points on
L40S and −27.0 on A100. LAV's L40S means were 32.3, 33.7, and 29.5 (−2.8 points); **they were very
probably driven with faulty route inputs** and say little about LAV (see *LAV's route inputs* under
[Changes since the paper](#changes-since-the-paper)). At night the headlights were off, on both
systems (see *Headlights* there).

Those are four routes. Over its whole L40S campaign NEAT did as well at night as at noon: on the same
145 routes, its driving score was 0.6 points higher at night (95% interval −2.6 to +4.0) and its share of
failures 0.1 points lower (−3.6 to +3.6).

A separate model of episode failure fitted to the full campaigns gave NEAT a darkness weight of 0.58
on A100 and 0.50 on L40S. That model had no constant term. With one, the weights are 0.04 [−0.18, 0.27]
on A100 (Towns 01–05) and 0.00 [−0.15, 0.15] on L40S: **neither campaign shows an effect of darkness on NEAT's failures** (see
*Darkness weights* under [Changes since the paper](#changes-since-the-paper)).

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

Fixes made on 2026-12-22, after a code review. They are covered by the tests in `tests/`. On 2026-12-24
they also ran with the real CARLA, SLURM and Apptainer, but on one computer and without a GPU.
**None of them has run on a GPU cluster yet**; what that leaves open is listed in
[`tests/README.md`](tests/README.md#what-the-tests-cannot-show).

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
  job with `FS_PREFLIGHT=strict`; `FS_PREFLIGHT=off` skips it. This check has run with the real
  `srun`, but not yet on the shared filesystem of a cluster.

Fixes made on 2026-12-23, after another code review. They were tested in the same way.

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
  final campaign shows no significant darkness weight for any agent, nor does NEAT's L40S campaign
  (0.00 [−0.15, 0.15], where the old fit gave 0.50). In the plain failure shares (Towns 01–05),
  only Roach clearly fails more at night (22% against 10% at noon); driving scores do fall at night
  on the same routes, by 10 points for Roach, 7 for CILRS and 4 for TCP. (With each repeated route
  counted once these are 11, 7 and 3, and TCP's could be chance.) The headlights were off in
  all of these nights (see *Headlights* above). Numbers and limits:
  [`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md), B2 and B3.
  `tools/difficulty_model_comparison.py` had the same fault, and its AUC now ranks only routes of
  the same held-out fold against each other.

Fixes made on 2026-12-24: the smaller faults that the same review had found, and those that came up when the
pipeline then ran with the real CARLA 0.9.10.1, SLURM 23.11.4 and Apptainer 1.6.1. That was on one computer
without a GPU: CARLA ran without graphics for the scheduler's part, and with pictures drawn by the processor
for the six agents. **None of the fixes has run on a GPU cluster yet.** What was tried is listed in
[`tests/README.md`](tests/README.md#tried-with-the-real-programs).

*Results and analysis*

- **P-values of the difficulty score.** `tools/difficulty_validation.py` counted every route as
  independent. All routes of a file share one difficulty value, though, and files also differ in how well
  they go for other reasons. In simulated campaigns in which difficulty had no effect, 40 to 80% of the
  correlations came out significant at the 5% level. The p-values now come from shuffling the
  difficulties among route files and weathers, which brings that to between 0 and 10%. The weather part is
  compared within each agent and route, because a campaign does not drive the same routes in every weather.
  **The p-values published for the final campaign (below 10⁻⁴) do not hold, and neither does the positive
  sign of its correlation of difficulty with driving score (+0.44).** The sign came from Town07 (see
  [Final campaign](#final-campaign-paper-numbers)). On Towns 01–05 the correlation is −0.13 (p = 0.29); of the
  single agents' only TCP's is significant (−0.23, p = 0.04). Of the three parts only the weather is (−0.12,
  p = 0.002), and only for CILRS (−0.26) and Roach (−0.16). That the score does not justify dropping conditions
  still holds. Numbers:
  [`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md), B1.
- **Intervals of the failure model.** `tools/sensitivity_matrix.py` took every drive for independent, although
  an agent mostly has the same result on a route in all weathers. With junction and scenario counts drawn at
  random, 20 to 45% of their weights came out as significant in simulated campaigns (2.5% is the aim); now it
  is 0 to 6%. The one weight of the final campaign that was still significant, Roach's for fog, no longer is.
- **Cloudiness of three weathers.** For WetCloudySunset, HardRainSunset and SoftRainSunset (9, 11 and 13)
  `tools/weather_axes.py` had a cloudiness of 80, 90 and 70. In CARLA 0.9.10.1 it is 90, 80 and 90. The
  runs themselves had the right weathers, because the evaluator uses the simulator's own presets; only the
  failure model was given the wrong numbers. A harvest holds what the table said when it was made, so
  `tools/sensitivity_matrix.py` now looks up the axes itself. Little changes: no weight of the final campaign
  moves by more than 0.05, and still none is significant.
- **Which attempt counts.** Where several attempts had driven a route, the result tools took the one that
  had got through the most routes. Under a time limit that is the attempt that lost the least time, so
  its routes timed out less often: 25 to 27% in a simulation, against 36 to 37% over all attempts. The
  first attempt that drove a route counts now. The campaigns of July and August 2026 are not affected,
  because each of their jobs has one directory.
- **Reports on one campaign, also during a run.** Routes that a job had yet to drive counted as
  infrastructure failures. `paper_artifacts.py` took GPU load and simulation speed from every campaign
  on the disk, and `--state-root` did not choose the campaign. Both are corrected. The simulation speed now
  comes from the route records, so the option `--logs` is gone.
- **Wrong paths and tools without data.** With a mistyped path, several tools replaced the files of an
  earlier run by empty ones and reported success, `harvest_results.py` among them. A path that is named on
  the command line now has to exist; otherwise the tool ends with an error and leaves these files as they
  were. `figure_data_export.py --out paper_artifacts` emptied the harvest that it copies.
  `run_cluster.sh export` no longer mixes the files of two campaigns in one bundle.
- **Statistics from another directory.** `difficulty_validation.py`, `difficulty_model_comparison.py` and
  `sensitivity_matrix.py` looked for the route files in the directory in which they were started. Elsewhere
  they took every route for one without junctions and scenarios, and said nothing. For the final campaign
  without its simulator crashes, the first of them then gave a correlation of −0.08 (p = 0.002) instead of
  +0.23 (p = 0.50). They now use the files of the checkout that they belong to, and end with an error if a
  route is missing.
- **GPU hours.** `gpu_hours_audit.py` cuts each attempt at the time limit on its record, not at that of the
  shell in which the tool runs. Without `--completed` it added the attempts of the campaign of July 2026 to
  those of any queue; now it reads the `completed_jobs.json` beside the queue.
- **Figures.** `genfig.py` looked for durations, images and scores under names that nothing writes. Its
  throughput figure showed one job of an hour for any number of GPUs, and the sensor mosaic and the
  topology map were empty. These three images are removed from `paper_figures/`. A figure without data is
  not drawn any more. The topology maps, also that of `topo_map.py`, leave out simulator crashes, which were
  drawn as driving with score 0. See *Figure generation* in [`PAPER_REFERENCE.md`](PAPER_REFERENCE.md) (§10).

*Running jobs*

- **Jobs that do not start.** An attempt in which the agent failed before it drove any route is handed back
  however long it took. A crash in the first second counts as well, because TCP, NEAT and LAV load their
  network in the first tick; on a broken GPU their jobs used to fail for good. A job that did not start on one
  GPU is left to the others while any of them is at work: near the end of a queue, a broken node could use up
  all three starts of a job. An allocation in which no GPU gets a CARLA server ends after `PARK_GIVE_UP_SEC`
  instead of idling until its time limit, and so does one in which nothing moves any more. A worker whose
  server dies each time before the evaluation begins took the same job again and again; it now pauses like one
  whose jobs fail at once, and in the end tries a job every five minutes. In a queue made before difficulty
  scores were stored with the jobs, one route file that was gone kept every job from starting; now only its
  own jobs fail.
- **Finished results stay finished.** An evaluator that died or hung after its last route, while it let go
  of the simulator, turned a complete job into a failed one. And while the evaluator of an earlier attempt
  still held the lock of its job, no worker was given any job; that job is now passed over, and the jobs of
  workers that have died are taken back also while all others are held in this way. An evaluation that
  outlived its worker is ended at its time limit also if the next run has no worker on its GPU, or if it
  hangs in the start of its container.
- **Servers after a killed evaluation.** The time limit ends an evaluation in the middle of a drive, and
  its server is kept for the next job. The world was still waiting for a tick then. When the next
  evaluation started its traffic manager and loaded a world in that state, CARLA took up about half a
  gigabyte more every second. In a test with the real CARLA 0.9.10.1, the server was killed for lack of
  memory, and so the job after the slow one lost its attempt as well. The evaluator now lets the world
  that it finds run freely first. A drive after a killed one was then the same as on a fresh server. How
  often this has happened in earlier campaigns is not known.
- **A look that could end a server.** Before every job, and at every check of a server, the pipeline opened
  a connection to CARLA and closed it at once. In a test with the real CARLA 0.9.10.1, 4 of 3,229 such
  connections made the server crash (`Exception thrown: close: Bad file descriptor`, signal 11). It now asks
  the kernel whether the port is open. How many crashes of earlier campaigns had this cause is not known;
  that line in `logs/carla_*.log` would show them.
- **A server that dies during a drive.** The evaluator waited 10 minutes for an answer, and the GPU with it.
  The scheduler now sees that the port is closed, ends the evaluation after 20 to 30 seconds, and has the
  server replaced. If that happens during the first route of a file, the worker log adds that some of the
  town's files may be missing in the simulator.
- **Missing maps.** A route in a town that the simulator does not have was taken for a simulator crash: the
  job was tried three times, each time after a new start of the server. It now fails once, as `map`.
- **A town without its roads.** CARLA loads a town whose road meshes are missing without a message. The car
  falls below the road network, every route scores 0, and the job looks like any other. That happened to the
  whole of Town07 in the final campaign (see [Final campaign](#final-campaign-paper-numbers)).
  The evaluator now compares the car's height with that of the nearest lane one second after the start of a
  route, and such a job fails once, as `map`. A `carla_maps/` folder in the project is not enough for a
  complete town: see [Additional towns](#additional-towns).
- **A full dataset disk at the end of a route.** When the last sensor data did not fit, the job was recorded
  as `storage`, but the log spoke of a simulator failure, and a sound server was replaced. When the results
  themselves did not fit, the route was driven up to three times for the same full disk. Both now end the job
  as `storage` at once, and the server stays.
- **Several campaigns on one computer.** Two campaigns with the same ports used and ended each other's
  CARLA servers, and the stall watchdog ended every evaluation and every server on its port. Servers and
  evaluations now carry the state directory of their campaign, and the watchdog ends only the evaluation
  that it watches. If a port belongs to another program, the GPU is parked and the message says to set
  `BASE_RPC_PORT`, which generated SLURM jobs now follow. That holds as well for a campaign that had a
  server of its own on this port before. `CARLA_ADOPT_SERVERS=1` allows a server that was started by hand;
  `stop` leaves it up.
- **Stop.** A stop request during the start-up could get lost. `stop` cancelled the `salloc` session in which
  `start --local` had been typed, and did not find a job that SLURM had put back in its queue. `stop --force`
  left an evaluation alone whose container was still starting, or a server that an earlier run with other
  ports had started. After a `stop`, the job that a local run was still driving never got its result on record
  before the next start, and its server stayed up for good; *Stopping* in [Usage](#usage) says what happens
  now. Workers whose coordinator had been killed went on without anybody noticing; `stop` and the next start
  now end them. `stop` said that it had cancelled jobs that were already over, because the `scancel` of SLURM
  23.11 reports no error for them.
- **Start.** `start` now refuses settings that are not numbers, and hands on those that used to stay on the
  login node, such as `COVERAGE_QUOTA` and `HPC_CARLA_COLLECT_DATA`. `--slurm-extra` takes options that begin
  with a dash (`--slurm-extra=--constraint=v100`). A request for GPUs given that way, such as
  `--slurm-extra=--gres=gpu:8` or `--slurm-extra=--gpus-per-node=a100:4`, replaces the launcher's own.
  `start --local` began with eight workers unless it was told how many GPUs there are. In an interactive job
  with fewer, it would also have put servers on the GPUs of other jobs, unless the cluster hides them. In a
  session of several nodes it never gave up, because it waited for the other nodes, which have no coordinator
  then. Typed inside an interactive job, `start --slurm` took that job's numbers of GPUs and tasks for the new
  one, which then used a single GPU of eight, or one node of several. Of that job's settings, the new one is
  now given only those that say how to reach SLURM. A job on a damaged queue ended as soon as it had its nodes;
  `start` now refuses to submit it. `reset` replaces a damaged queue or history, also when the end of an
  attempt was cut off while it was being recorded, and keeps the old files.
- **Mistyped names.** `reset`, `add` and `start` left out a route file that does not exist without a word,
  and took an agent without a configuration file, whose jobs then all failed. They now build nothing and name
  what there is. `CARLA_SIF` may name an unpacked image (a directory).
- **Missing and damaged records.** The commands that need a queue ended with a traceback if there was none, or if
  a file of the campaign was damaged, and most of them with status 0 all the same. They now name the file in one
  line and end with status 1. So do `status`, `summary` and `logs` when there is nothing to show.
- **Logs.** What the scheduler and the evaluator had printed reached the log of the worker in blocks of
  several thousand characters, or at their end. The heading of a job came after its messages, so that
  `logs --job` showed the job after it, and a crash or the time limit took the last block with it. Each line
  is now written at once. `logs --job` needed the number of the GPU; now it finds every attempt of the job in the
  logs of all workers. On Python 3.12 and later the log no longer fills with warnings about `utcnow()`.
- **Directories outside the project.** `DATASET_DIR` and `HPC_CARLA_STAGE_ROOT` are bound into the
  evaluator's container. Before, they were missing there unless the site binds them for every container.
- **Metrics.** The GPU and system files are continued in a new file at `METRICS_ROTATE_MB` (100), and the old
  one is compressed. On shared nodes the samples named the device where jobs name the worker, so the two did
  not match. `tools/plot_gpu_util.py` drew any number in a sample as the load of GPU 0.

*Sensor data and full disks*

- **Full disks.** A frame that a full disk cut short was taken for complete. Once the node's stage
  (`/dev/shm`) had run full, no job on that node wrote another shard. With a full log disk, every route was
  recorded as `Agent crashed`, and workers and coordinator ended. All of this is corrected, and what cannot
  be saved is recorded as `storage`.
- **Stages of several users.** Frames wait in `HPC_CARLA_STAGE_ROOT`, by default now
  `/dev/shm/hpc_carla_stage_<user id>`. Before, the default was the same directory for everybody. It belonged
  to the first user who drove on the node, and the others had each frame written to the shared filesystem as
  a file of its own. What earlier versions left on a node in `/dev/shm/hpc_carla_stage` has to be copied or
  deleted by hand.
- **Frames kept on a node.** Frames whose shard could not be written, or was being written when the
  evaluator was killed, stay on the node as `*.recovery-*` under `HPC_CARLA_STAGE_ROOT`, and the worker log
  names the directory. **Copy them soon:** when together they leave less room free than they take up, a
  later job deletes the oldest. A stage without new frames for a day is cleared as well. Nothing else in that
  directory is touched.
- **`tools/unpack_shards.py`** unpacks nothing when two frames of a job have the same name. One used to
  replace the other, and `--purge` then deleted the only copy. There is one such file for nearly every route
  collected so far, a speed that was read before the route's first tick (see *Speeds one tick late* below). It
  used to replace the last speed of the route before; now it is left out.

*Agents and tools*

- **Agent configuration.** A misspelled sensor setting was ignored. A missing one ended as a simulator crash:
  the server was replaced and the job driven again. Both now stop the agent with a message that names the
  sensor and the setting, and the job fails as `agent`. So do a sensor slower than the simulation
  (`sensor_tick` above 0.05 s), which can never work, a camera of an impossible size, a pipeline without
  sensors, and `"false"` in quotes, which counted as true. A checkpoint that fits the network only in part
  is reported, and one of which nothing fits is refused. A radar can be used.
  `continuous_cli.py validate-config` finds the faults of a configuration before a job is submitted.
- **Weights from the internet.** TCP and InterFuser asked for the ImageNet weights of their picture encoder
  at every start, although the agent's own checkpoint then replaces them all. Without internet access, and
  without a copy from an earlier download, the agent could not be set up. These weights are no longer needed.
- **Records of a run.** `metadata.json` and `run_summary.json` name the agent, the route and the job, which
  the scheduler did not hand on before. The summary counts all routes of the job, not only the last one.
  An error while an agent is taken down no longer costs the result of the route.
- **Launcher and scripts.** `examples/run_cluster.sh` can be called from inside an interactive job and passes
  on further `sbatch` options (`SLURM_EXTRA`). A download of model weights that was cut short is noticed
  and does not stay in place, and other users of a shared checkout can read the weights. `ref.sh`, which starts
  over, deletes `logs/` and `dataset/` only after every evaluation has ended; it could delete them under a running
  one. If the shell still named another campaign (`STATE_DIR`), it ended that one and deleted the results of its
  own checkout; now it always works on its own. `make_timelapses.sh`, `list_limited.sh`,
  `tools/generate_scenarios.py` and the stand-ins in `slurm-shim/` did not do what they describe.
- **Tools for making routes.** `generate_intersection_routes.py`, `interpolate_route.py` and
  `sample_junctions.py` loaded their maps into the CARLA server on port 2100. By default that is the server of a
  campaign's second GPU, so the evaluation there would have found itself in another town. They now ask for the
  port of a server (`--port`). The first one wrote every route twice, and it and the last one needed `lxml`,
  which the image's recipe does not name.
- **`tools/lav_probe.py`** reported that LAV's models load without having loaded them. It does load them now.

Changes to how the agents drive. They bring the pipeline closer to the original agents' code and were
checked against that code with the same inputs. Each agent then drove a little in the real simulator, but
TCP, InterFuser, LAV and Roach without (all of) their released weights, so how well these drive now is still
open. **TCP, CILRS, LAV and, since 2026-12-24, InterFuser no longer drive as they did for the scores above, so
new scores of theirs cannot be compared with those.** NEAT and Roach still do, but for the first item. For
them, too, new scores are not comparable at night (weathers 14 to 20) and in Town07 and Town10HD: since
2026-11-30 the headlights are on at night, and these two towns have their own scenarios (see *Headlights* and
*Town07 and Town10HD* above).

- **Speeds one tick late, all agents (2026-12-24).** The evaluator reads the speed in a thread of its own.
  From the second route of a file on, this thread sent one value too many before the first tick, and the agent
  was given each speed one tick (0.05 s) late until the thread happened to miss a tick. In eight jobs on the
  real simulator that took between 10 and 3,108 ticks, once the whole route. Every tick now has its own speed,
  as on the first route of a file. What the delay did to the scores has not been measured.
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
  original only reads its sensors. On a tick without a compass (the simulator gives NaN now and then) the
  pipeline aimed at the route as if the compass read 0, where the original lets the car roll. On synthetic
  drives, LAV now gets the original agent's network inputs and gives its controls on every tick. The new
  step `LidarWithPreviousTick` replaces the argument `concat_with_prev` of `TemporalLidarAccumulator`. A
  copy of `lav.yaml` that still names the argument stops at the start with a message that says so; take
  over the new steps then, because without them LAV gets only half of its points. LAV's LiDAR network
  should also run faster: PyTorch 1.10.1, which the containers use, lacks an operation, and its
  replacement looped over thousands of cells per frame. The new one gave the same result in 0.31 s instead
  of 5.5 s on a CPU; on a GPU it has not been timed.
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
- **InterFuser's checkpoint (2026-12-24).** It is loaded strictly, as the original agent does. The pipeline
  accepted any file, and what was missing in it kept random weights. A complete checkpoint drives as before.
- **Controls that are not numbers (2026-12-24).** A NaN from a network passed the clipping and went to the
  simulator. The car now brakes fully until the agent gives numbers again, and the log says so. This holds
  for every agent and changes nothing where all controls are numbers.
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
