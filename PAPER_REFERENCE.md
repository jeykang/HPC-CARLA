# Technical Reference — HPC-CARLA Persistent Data Collection System

*Comprehensive reference for paper writing. Contains exact parameter values,
architecture specifications, implementation details, and engineering decisions.*

*Last updated: **2026-07-21**. State of the project: five productive agents
(TCP, InterFuser, CILRS, NEAT, Roach; **LAV** server-limited) evaluated as modular
pipelines. The full stratified sweep **completed** on the rebooted pod09/pod17:
**13,059 per-route evaluations** harvested, **94% recovered from crashed / "failed"
jobs**, with **balanced illumination coverage** (noon/sunset/night ≈ equal) — the
recovery-and-accounting thesis at full scale (§6, §8). On this balanced 13k set the
per-agent means dropped ~30 pts and **re-ranked** (TCP top, InterFuser mid) versus the
earlier coverage-collapsed 1,648-eval slice (§8; in December 2026 it turned out that Town07, 22%
of the set, had no roads in the simulator: without it, Town06 and Town10HD the
means are 13 to 18 points higher). The difficulty model was reworked and
**re-validated at n=1648** (analyses §7 pre-date the full sweep): the single scalar
**washes out**, its geometry/scenario terms are **degenerate** (2-waypoint endpoints),
and the recoverable signal is **illumination + map urban-density** (the part about
illumination was withdrawn on 2026-12-23, §7), with per-route `n_distinct_junctions` a
real axis and the ~0.65 AUC ceiling shown partly **irreducible closed-loop noise** (§7,
§11). Cluster reliability: WekaFS storage fencing was the
whole-node-crash root cause; an admin reboot + **sensor-sharding** cleared it, validated
by the 4.5-day sweep completing with **no fencing** (§9). Sections **4–5** (agent
internals), **10**, and the **appendices** are stable reference; **§1–3, 6–9, 11** carry
the current-state narrative. NB: §7 correlations still cite the n=1648 harvest; those of the
13k balanced set are in `METRICS_REFRESH_RESULTS_2026-07-21.md` (§B, with corrections). The
p-values of the difficulty score were withdrawn on 2026-12-24 (§7).*

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Hardware and HPC Infrastructure](#2-hardware-and-hpc-infrastructure)
3. [CARLA Simulation Environment](#3-carla-simulation-environment)
4. [Modular Agent Architecture](#4-modular-agent-architecture)
5. [Agent Implementations](#5-agent-implementations)
   - 5.1 [TCP](#51-tcp--trajectory-guided-control-prediction)
   - 5.2 [LAV](#52-lav--learning-from-all-vehicles)
   - 5.3 [InterFuser](#53-interfuser--interpretable-multi-sensor-fusion-transformer)
   - 5.4 [CILRS](#54-cilrs--conditional-imitation-learning)
   - 5.5 [NEAT](#55-neat--neural-attention-fields)
   - 5.6 [Roach](#56-roach--rl-coached-imitation-learning)
6. [Data Collection Pipeline](#6-data-collection-pipeline)
7. [Job Scheduling and Difficulty Estimation](#7-job-scheduling-and-difficulty-estimation)
8. [Dataset Structure and Statistics](#8-dataset-structure-and-statistics)
9. [Implementation Challenges and Solutions](#9-implementation-challenges-and-solutions)
10. [Metrics and Evaluation](#10-metrics-and-evaluation)
11. [Key Findings](#11-key-findings)
12. [Appendix A — Weather Presets](#appendix-a--weather-presets)
13. [Appendix B — Scenario Type Difficulty Weights](#appendix-b--scenario-type-difficulty-weights)
14. [Appendix C — Pipeline Module Reference](#appendix-c--pipeline-module-reference)

---

## 1. System Overview

The system evaluates published imitation-learning driving agents at scale by running them across
the combinatorial space of CARLA towns, routes, and weather on an HPC A100 cluster. Every agent is
re-implemented as a declarative YAML pipeline of composable stages (§4), so sensor wiring, model
parameters, and control logic are reconfigured independently of agent code — a single
`ConsolidatedAgent` wrapper *is* every agent, distinguished only by its config.

Three findings shape everything downstream and recur through this document:

1. **The reportable unit is the per-route evaluation, not the completed job.** CARLA's leaderboard
   checkpoints `results.json` *per route within a route-file suite*, so a server that crashes
   mid-suite still leaves every route it finished on disk — even though SLURM/queue accounting
   marks the whole job `failed`. A harvester (§6, §9) recovers these. Of the **1,648 route-evals**
   collected to date, **≈86% were recovered from "failed" jobs** that file-level accounting
   discards entirely.
2. **Difficulty is agent-relative and the single scalar difficulty score does not predict
   performance.** Re-validated honestly at n=1648 it *washes out* (pooled Spearman ≈ 0); the
   earlier encouraging per-agent correlations (n≈204) were small-sample artifacts that reverse or
   vanish at scale. The recoverable signal is **illumination ("dark = hard") + map urban-density**,
   near a **~0.65 AUC ceiling** independently corroborated by a sister AV-scene-scoring project
   (§7, §11). *Corrected on 2026-12-23: the fitted illumination weights came from a model without a
   constant term. In the full sweep only Roach clearly fails more often in the dark (§7).*
3. **Reliability is a host-infrastructure story, not an agent-code story.** The A100 GL stack
   segfaults intermittently and, under sustained multi-day load, escalates to whole-node crashes.
   The pipeline was hardened to *recover* rather than *collapse* (segfault restart → park-on-
   unkillable), which is what makes the 86% recovery possible; the node-crash mode is beyond any
   user-side fix and currently gates the run (§9).

**Agent roster (six agents, five productive):**
- **TCP** (§5.1) — trajectory + control imitation learning
- **InterFuser** (§5.3) — camera+LiDAR sensor-fusion transformer IL
- **CILRS** (§5.4) — conditional imitation learning (weak baseline; audited, with one open question, §5.4)
- **NEAT** (§5.5) — neural attention fields
- **Roach** (§5.6) — RL-coached imitation learning
- **LAV** (§5.2) — camera+LiDAR IL from all vehicles — **server-limited** on A100 (crashes during
  `load_world`, yields ≈0 metrics); code/config retained, excluded from throughput runs (§9)

All five productive agents are camera-centric except InterFuser (camera+LiDAR fusion); LAV is the
only LiDAR-primary agent, which is precisely the one A100 cannot serve — so the collected data
cannot yet contrast camera-only vs LiDAR illumination sensitivity from the LAV side (§7, §11).

**Scope of a full collection cycle:**
- 5 productive agents × 22 route files × 21 weather presets ≈ 2,300 jobs (LAV would add a 6th)
- 8 CARLA towns (Town01–Town07, Town10HD)
- Route types: **long** (11–75 real waypoints, 0.5–2.8 km) vs **short**/**tiny** (stored as **2
  waypoints — endpoints only**; the driven path is interpolated at runtime — see §3, §7)
- 21 CARLA weather presets, ClearNoon (0) → HardRainNight (20)

**Core design decisions:**
- **Persistent CARLA servers** (one per GPU) amortise the ~120 s boot across many jobs — **~83% of
  per-job boots eliminated as measured** over the 135 executed jobs (up to 98.6% projected over a
  full sweep; §10).
- **One wrapper, many agents:** agent identity is a YAML config over a shared runner (§4).
- **Job-first scheduling:** each agent advances through the queue in lockstep, so metrics
  accumulate *interleaved across agents* — if the run is cut short, no agent is left un-sampled
  (§7).
- **Server + GPU resilience:** a crashed CARLA is killed, health-checked, relaunched; a GPU whose
  process survives SIGKILL (uninterruptible D-state) is *parked* so it neither burns the queue nor
  drains the node (§9).
- **Illumination-stratified coverage:** the scheduler guarantees noon/sunset/night samples per
  agent before reverting to hardest-first, so the identifiable difficulty axis is actually
  sampled (§7).
- Leaderboard scores are parsed from `results.json` per route and unioned across the queue by the
  harvester (§6).

---

## 2. Hardware and HPC Infrastructure

### Cluster configuration

| Parameter | Value |
|-----------|-------|
| Scheduler | SLURM |
| Nodes assigned to this project | `hpc-pr-a-pod09`, `hpc-pr-a-pod17` (8 A100 each) |
| GPUs per node | 8 × NVIDIA A100 (driver 575.57.08) |
| Max parallelism | 16 concurrent CARLA evaluations (1 per GPU) when both nodes are up |
| Job time limit | 336 h (14 days) |
| Evaluator wall-clock (`JOB_TIMEOUT_SEC`) | 3600 s per route-file attempt. Expiry kills the evaluator and requeues its job up to `JOB_MAX_ATTEMPTS` (default 3). Since 2026-12-22 simulator crashes, runs without a result and killed evaluators are requeued the same way (§9, "Failure handling"). |
| Node allocation | Exclusive |

**Effective capacity is well below 16 GPUs.** Under sustained multi-day load these A100 nodes crashed
(§9): over the recent runs **pod09 went fully "Not responding"** and **pod17 repeatedly drained**
("Kill task failed"), traced to WekaFS storage fencing (§9). After an admin reboot (2026-07-15) that
cleared the fence and re-attached the WekaFS clients, both nodes were re-validated end-to-end (a
persistent-mode smoke completed cleanly with no drain/fence/park recurrence) and returned to service.
Even so, the run has historically spent significant time on a **single node or paused entirely**
rather than the nominal 16-way. Throughput figures in this document are single-node-realistic, not
16-GPU-ideal. The simulation itself runs **~8–12× slower than real time** with no per-*sweep*
wall-clock cap, so a full sweep does not drain quickly — the run is treated as a continuous harvest,
not a fixed batch (§7, §8).

### Container runtime

Agents run inside a Singularity/Apptainer container (`carla_official.sif`) that bundles the
CARLA Python API, PyTorch, and all agent dependencies. The project root
(`/scratch/autodr_test/HPC-CARLA-persistent`) is bind-mounted into the container as
`/workspace`. Environment variables are forwarded via `SINGULARITYENV_*` / `APPTAINERENV_*`.

The container does **not** include `torch_scatter`; the LAV `PointPillarNet` scatter operations
were replaced with pure-PyTorch equivalents (see §9).

### Port allocation

Each GPU slot uses three ports:

| Purpose | Node 0 base | Node 1 base | Per-GPU offset |
|---------|------------|------------|----------------|
| CARLA RPC | 2000 | 3000 | +100 per GPU |
| Traffic Manager | 7000 | 8000 | +100 per GPU |

Example: node 0, GPU 4 → RPC 2400, TM 7400.

### Multi-node coordination

A master node (NODE_ID=0) initialises the queue and shared state; secondary nodes wait 10 s
then begin consuming jobs. Each node runs a separate coordinator process that claims GPU slots
and dispatches `singularity exec` subprocesses. A file-level lock (`.scheduler.lock`) serialises
queue writes across nodes.

That lock is a `flock`, and the design depends on the filesystem making it exclusive **between
nodes**, and on a queue file replaced on one node being what the next lock holder on another node
reads. Neither has been measured on this cluster's `/scratch` (WekaFS). The second is the one
WEKA's documentation gives a reason to doubt: it describes the client's dentry cache as not
strongly consistent across clients, with a cached entry refreshed after
`dentry_max_age_positive` milliseconds
([mount modes](https://docs.weka.io/weka-system-overview/weka-client-and-mount-modes),
[mount options](https://docs.weka.io/weka-filesystems-and-object-stores/mounting-filesystems)),
and the login node mounts `/scratch` with `dentry_max_age_positive=1000`. Whether a rename made
on another client can stay hidden for that long has not been established here.
`tools/fs_lock_selftest.py` measures both from several nodes without a GPU
(`examples/CLUSTER_SETUP.md` §3); if it reports stale reads, `STATE_FS_SETTLE_SEC` makes every
lock holder wait before it reads the queue. A multi-node job now makes that measurement on its
own nodes before it starts any worker (`tools/fs_preflight.py`) and stores such a pause itself
when it finds stale reads; this has not yet run on the cluster, so the question above is open
until the first multi-node job reports. As a check during a run, each lock holder writes its
identity to `.scheduler.owner` and reads it back before releasing; a different identity there
means two processes were inside the lock at once. The holder then writes `lock_violation.json`,
after which workers take no more jobs, the coordinators stop and `start` refuses until the file
is removed.
The check cannot see an overlap whose traces do not reach this node, so it does not replace the
self-test.

### State files

| File | Purpose |
|------|---------|
| `collection_state/job_queue.json` | Live queue: every job with its current status |
| `collection_state/completed_jobs.json` | Archive with scores: one entry per finished attempt (a retried job appears more than once) |
| `collection_state/runtime_estimates.json` | Empirical runtime estimates per (agent, route) |
| `collection_state/gpu_status.json` | Per-GPU health snapshots |
| `collection_state/health/<gpu>.json` | Per-GPU live status |
| `collection_state/metrics/` | Node-level GPU/system utilisation time-series |
| `collection_state/restart/<node>_gpu<N>.restart` | Request to replace that GPU's CARLA server; the text is the reason (operator, watchdog, or the job that failed) |
| `collection_state/slurm_jobs/<jobid>.<node>` | One marker per node of every allocation serving the campaign, removed when the node's coordinator exits, except after a SIGTERM, which SLURM also sends to a job that it will start again; `stop` cancels each job listed, but not the session in which `start --local` was typed (README, "Stopping") |
| `collection_state/gave_up/<allocation>.<node>` | No worker of the node can take a job although jobs are pending: all have stopped, or their GPUs have had no CARLA server for `PARK_GIVE_UP_SEC`. Or nothing in the campaign has moved for that long. Also written when the node's coordinator ends with an error (§9, "Failure handling") |
| `collection_state/parked/<node>_gpu<N>.parked` | That GPU has no usable CARLA server: why, since when, and when the last try was |
| `collection_state/parked/<node>_gpu<N>.dying` | The servers of that GPU start, but have died before each of the last jobs could begin (§9, "Failure handling"). Removed by a job that drives |
| `collection_state/coordinator.pid`, `coordinator.meta.json` | Local (non-SLURM) coordinator: its PID, host and start time, which `stop` checks before signalling, and the node and SLURM job in which it was started, if any, with the number of times that SLURM had restarted that job |
| `collection_state/coordinator_<node>.ending` | That node's coordinator is shutting down (its PID); `start --local` waits for it instead of refusing. The next coordinator removes it |
| `collection_state/lock_violation.json` | Written when the scheduler lock was found held twice; halts the run until removed |
| `collection_state/previous_queues/<UTC time>/` | `job_queue.json` and `completed_jobs.json` of a queue that `reset` replaced, kept when one of its jobs was ever started, and `.terminal-commit.json` if it held the end of an attempt that could not be recorded any more. Nothing reads them by itself; `tools/harvest_results.py --queue` takes them |

The queue, archive, runtime, GPU-status and health files are replaced atomically (temp file +
rename). The monitor, watchdog and coordinator read them without taking the scheduler lock, so an
in-place write could hand them a truncated file.

---

## 3. CARLA Simulation Environment

**CARLA version:** 0.9.10 (leaderboard evaluator 1.0)

**Python version inside container:** 3.7

### Towns

| Town | Description | Scenario types available |
|------|-------------|--------------------------|
| Town01 | Grid-layout urban, 4-way intersections | Scenario1,3,4,7,8,9,10 |
| Town02 | Residential, smaller scale | Scenario1,3,4,7,8,9,10 |
| Town03 | Complex multi-lane, roundabout | Scenario1,3,4,7,8,9,10 |
| Town04 | Highway + ramps, complex interchanges | Scenario1,3,4,7,8,9,10 |
| Town05 | Multi-lane city + large roundabout | Scenario1,3,4,7,8,9,10 |
| Town06 | European-style, tram tracks | Scenario1,3,4,7,8,9,10 |
| Town07 | Rural roads, narrow lanes | Scenario1,3,4,7,8,9,10 |
| Town10HD | High-detail urban (HD version) | Scenario1,3,4,7,8,9,10 |

### Routes

22 XML route files in `leaderboard/data/training_routes/`. Each file contains multiple
`<route>` elements with `<waypoint>` nodes (x, y, z, yaw attributes, CARLA world coordinates).

| Type | Towns covered | Stored waypoints/route | Driven path |
|------|--------------|------------------------|-------------|
| Long | Town01–06 | **11–75** (real geometry) | 0.5–2.8 km |
| Short | Town01–07, Town10 | **2 (endpoints only)** | interpolated at runtime |
| Tiny | Town01–07, Town10 | **2 (endpoints only)** | interpolated at runtime |

> **Important correction (2-waypoint degeneracy).** The `_short` and `_tiny` route files — which
> constitute the *entire current sweep* — store each route as just its **start and end waypoint**.
> The actual driven path is reconstructed at runtime by CARLA's `GlobalRoutePlanner` (A\* over the
> map topology). Any offline metric that parses these XMLs (route length, sharp-turn count, heading
> change, along-path scenario density) therefore measures only **endpoint displacement**, not the
> real route — it is near-noise. This single fact explains why two of the three inputs to the
> scalar difficulty score (§7) are uninformative for the routes actually being collected, and why
> the earlier route-geometry correlations did not survive at scale. Only the `_long` files carry
> real, parseable geometry.

**Files repeat routes.** The 27 route files of the July sweep hold 2,352 routes, but only 690 different
ones, counted within each file (same town, same waypoints): `routes_town01_tiny.xml`, for example, has 46
different routes among its 292. A job drives the repeats too. The 13,059 evaluations of the sweep cover
8,195 different combinations of agent, file, weather and route, so they hold less independent evidence than
their number suggests. `tools/route_geometry.py` gives each route the id by which repeats can be found
(`route_geometry_id` in the harvest).

**Difficulty score range** (see §7): `_long` files score high (`routes_town04_long` = 73.26);
`_short`/`_tiny` files collapse to a narrow, mostly weather-driven band because their geometry and
scenario terms are degenerate per the note above.

### Scenarios

Scenario triggers are defined in `leaderboard/data/scenarios/town*_all_scenarios.json`. All
scenario types share **identical spawn locations** within a town — confirmed by comparing position
sets across all 7 types: zero differing positions (486 unique positions in Town01, 119 unique
20 m-grid cells). *(Not for Town07 and Town10HD since 2026-11-30: their files held triggers of Town02
until then, and now hold their own, with other positions for each type.)*

| Scenario ID | Description | Difficulty weight |
|-------------|-------------|-------------------|
| Scenario1 | Slow leading vehicle | 1.0 |
| Scenario3 | Cut-in vehicle | 3.0 |
| Scenario4 | Stationary obstacle in lane | 2.0 |
| Scenario7 | Pedestrian at marked crossing | 2.5 |
| Scenario8 | Jaywalking pedestrian | 3.5 |
| Scenario9 | Sudden appearance from occlusion | 4.5 |
| Scenario10 | Slow vehicle + secondary hazard | 2.0 |

Mean type weight across all 7 types: **2.64**.

### Weather presets

See Appendix A for the full 21-preset table with difficulty scores.

---

## 4. Modular Agent Architecture

### ConsolidatedAgent

`leaderboard/team_code/consolidated_agent.py` — a universal `AutonomousAgent` subclass that
operates in two modes:

**Legacy mode:** delegates `run_step()` to an original agent class (e.g., `InterfuserAgent`).

**Pipeline mode:** reads a `pipeline:` block from the agent YAML and executes it each tick via
`PipelineEngine`.

Each tick follows four stages:
1. `_ensure_pipeline_or_inner_loaded()` — lazy-initialises the pipeline on first call
2. `_save_sensor_data(input_data, timestamp)` — writes per-frame sensor data when
   `COLLECT_DATA=1`
3. Pipeline execution: `pipeline.run(ctx)` → `ctx['control']`
4. `_postprocess_control(control)` — coerces output to `carla.VehicleControl` and clamps it.
   Until 2026-12-23 it also dropped the throttle whenever the brake was above 0. Since 2026-12-24 a
   control of which a part is not a number becomes a full stop

Context dict keys injected before pipeline execution:

| Key | Type | Description |
|-----|------|-------------|
| `input_data` | dict | Leaderboard sensor dict `{sensor_id: (frame, raw)}` |
| `timestamp` | float | Simulation timestamp |
| `global_step` | int | 0-based frame counter |
| `last_control` | carla.VehicleControl | Previous tick's output, before extensions and clamping (`None` on the first tick) |
| `config` | dict | Parsed YAML config |
| `agent` | ConsolidatedAgent | Agent instance (carries `_global_plan`) |

### PipelineEngine

`leaderboard/team_code/pipeline_engine.py` — iterates the module list, calling `module.run(ctx)`
on each. Stops early if `ctx['__pipeline_stop__'] = True` (used by `WarmupAndFrameSkip`).
If a module has a `setup(agent, config)` method it is called once on first tick.

### pipeline_modules.py

Single file (~2,600 lines) with the 47 pipeline stage classes of TCP, InterFuser, LAV and CILRS:
- Sensor extraction (5 classes)
- Routing/planning (2 classes)
- Image processing (3 classes)
- LiDAR processing — InterFuser-style (1 class)
- EKF localisation + LAV LiDAR pipeline (5 classes)
- BEV detection (1 class)
- Control modules (5 classes)
- TCP-specific (6 classes)
- LAV-specific (7 classes)
- InterFuser-specific (3 classes)
- Torch utilities (2 classes)
- Scheduling (2 classes)
- Glue / state (5 classes)

Appendix C lists them. The steps that only NEAT, Roach or CILRS use are in the `modules.py` of each.

---

## 5. Agent Implementations

**The GPS has no noise, for any agent.** `agent_wrapper.py` contains the lines that would give latitude,
longitude and altitude a standard deviation of 5×10⁻⁶ (in latitude about 0.6 m), but they have been
commented out since the file's first version in this repository (2026-06-04). What remains is CARLA's
default, for which its [sensor reference](https://carla.readthedocs.io/ref_sensors/) gives 0. All
campaigns therefore ran with exact positions. The IMU has its noise. The lines are left as they are,
because new runs could not be compared with the campaigns otherwise.

### 5.1 TCP — Trajectory-guided Control Prediction

**Reference:** [Wu et al., 2022, "Trajectory-guided Control Prediction for End-to-end Autonomous Driving:
A Simple yet Strong Baseline"](https://arxiv.org/abs/2206.08129)

**Original codebase:** `leaderboard/team_code/tcp/`

**Checkpoint:** `tcp_model.ckpt` (PyTorch Lightning checkpoint)

#### Sensors

| Sensor | Position (x,y,z) | Resolution | FOV | Notes |
|--------|-----------------|------------|-----|-------|
| `sensor.camera.rgb` (rgb) | (−1.5, 0, 2.0) | 900×256 | 100° | Looks ahead, from behind the car's centre |
| `sensor.other.imu` (imu) | (0, 0, 0) | — | — | |
| `sensor.other.gnss` (gps) | (0, 0, 0) | — | — | |
| `sensor.speedometer` (speed) | — | — | — | |

Every sensor of every agent measures once per simulation step, 20 times a second. The Leaderboard does not
use the `sensor_tick` in the YAML files.

#### Model architecture

**Backbone:** ResNet34 (ImageNet pretrained)
- Input: 900×256 RGB (no resize/crop — full resolution fed directly)
- Output: 1000-dim embedding (`feature_emb`) + spatial features `cnn_feature` (8×29×512)

**State head:** Linear(9→128) → ReLU → Linear(128→128) → ReLU
- State vector: `[speed/12, target_x, target_y, cmd_one_hot(6)]`, shape (1, 9)

**Trajectory path (waypoint prediction):**
- `join_traj`: Linear(1128→512) → ReLU → Linear(512→512) → ReLU → Linear(512→256) → ReLU
- `GRUCell(4, 256)` — autoregressive over `pred_len` steps, initial hidden = join_traj output; its input is
  the last waypoint and the target point
- Output: `pred_wp` — waypoint positions (the network adds up its steps), shape (`pred_len`=4, 2), metres

**Control path (Beta-distribution):**
- `join_ctrl`: Linear(640→512) → ReLU → Linear(512→512) → ReLU → Linear(512→256) → ReLU
- `policy_head`: Linear(256→256) → ReLU → Linear(256→256) → Dropout → ReLU
- `GRUCell(260, 256)` — autoregressive, for the actions of the next `pred_len` steps, which the agent does
  not use for driving
- `dist_mu`: Linear(256→2) → **Softplus** → `mu_branches` (α parameters, range (0,∞))
- `dist_sigma`: Linear(256→2) → **Softplus** → `sigma_branches` (β parameters, range (0,∞))

**Auxiliary heads:**
- `pred_speed`: Linear(1000→256) → ReLU → Linear(256→256) → Dropout → ReLU → Linear(256→1)
- Attention-weighted sum over `cnn_feature` spatial positions (8×29 → 1)

#### Dual-path control

The pipeline implements two control paths blended by turning status:

**Beta-distribution path (`TCPBetaControl`):**

The model's `mu_branches` and `sigma_branches` are Softplus outputs — they are the α and β
parameters of a Beta distribution directly, not mean and sigma. Action is computed as the
distribution **mode** using the `_get_action_beta` formula from the original codebase:

```
x = 0.5 (default)
if α > 1 and β > 1:  x = (α − 1) / (α + β − 2)    # mode
if α ≤ 1 and β > 1:  x = 0.0                          # minimum
if α > 1 and β ≤ 1:  x = 1.0                          # maximum
if α ≤ 1 and β ≤ 1:  x = α / (α + β)                 # mean (bimodal case)
action = x * 2 − 1  ∈ [−1, 1]
```

Outputs: `steer = clip(action[1], −1, 1)`, and `acc = action[0]` as throttle (`max(acc, 0)`) and brake
(`max(−acc, 0)`), unlimited: only the blend is.

**PID path (`TCPPIDControl`):**

Reimplementation of `TCP.control_pid()` including the three-angle outlier-rejection:

```
dir(p)       = degrees(π/2 − arctan2(p[1], p[0])) / 90       # 0 ahead, 1 = 90° to the right
aim          = wps[i], for the i whose midpoint (wps[i] + wps[i+1]) / 2 lies nearest to aim_dist (4 m)
angle        = dir(aim)
angle_last   = dir(wps[−1] − wps[−2])             # direction of the last piece of the path
angle_target = dir(target)                        # GPS-derived direction

use_target = (|angle_target| < |angle|) OR
             (|angle_target − angle_last| > angle_thresh AND target[1] < dist_thresh)
final_angle = angle_target if use_target else angle
```

Before that, `wps[:,1]` and `target[1]` change their sign, because forward is negative in TCP's frame. So
`target[1]` is how far ahead the target lies, not its distance. The desired speed is twice the mean distance
between waypoints. The car brakes when it is below `brake_speed` (0.4 m/s) or when the car is faster than
`brake_ratio` (1.1) times it. Speed delta: `clip(desired_speed − speed, 0, clip_delta)`.

PID parameters: `turn_KP=0.75, turn_KI=0.75, turn_KD=0.3, turn_n=40`,
`speed_KP=5.0, speed_KI=0.5, speed_KD=1.0, speed_n=40`.

**Blending (`TCPBlendControl`):**

Turning status is detected using a 20-frame rolling window of `|steer|`:
- Turning if more than 10 of the last 20 frames have `|steer| > 0.1`

```
straight: control = 0.3 × Beta + 0.7 × PID
turning:  control = 0.7 × Beta + 0.3 × PID
```

Output is clamped: `steer ∈ [−1, 1]`, `throttle ∈ [0, 0.75]`, `brake ∈ [0, 1]`. The throttle is
dropped when the blended brake exceeds 0.5.

The first tick of a route only advances the route planner and gives a zero control.

> **The published TCP scores were not driven this way.** In that code `turn_KP` was 1.25
> (InterFuser's value), the throttle was dropped at any brake above 0, and turns were never detected,
> so the blend for straight roads applied throughout. The Beta path was limited before the blend
> (throttle 0.75, no brake below 0.05), the controllers averaged over the ticks so far instead of 40,
> and the first tick already drove. See *Changes to how the agents drive* in
> [`README.md`](README.md#changes-since-the-paper).

---

### 5.2 LAV — Learning from All Vehicles

**Reference:** [Chen et al., 2022, "Learning from All Vehicles"](https://arxiv.org/abs/2203.11934)

**Original codebase:** `leaderboard/team_code/lav/`

**Checkpoints (all in `/workspace/leaderboard/team_code/lav/weights/`):**

| File | Component | Version |
|------|-----------|---------|
| `seg_1.th` | ERFNet segmentation | v1 |
| `lidar_v2_7.th` | PointPillarNet detection | v2 iter 7 |
| `bra_v2_9.th` | Brake predictor | v2 iter 9 |
| `uniplanner_v2_7.th` | UniPlanner trajectory | v2 iter 7 |
| `bev_v2_64.th` | BEV expert planner | v2, 64 features |

#### Sensors

| Sensor | id | Position (x,y,z) | Resolution | FOV | Yaw |
|--------|-----|-----------------|------------|-----|-----|
| `sensor.speedometer` | EGO | — | — | — | — |
| `sensor.other.gnss` | GPS | (0, 0, 2.4) | — | — | — |
| `sensor.other.imu` | IMU | (0, 0, 2.4) | — | — | — |
| `sensor.lidar.ray_cast` | LIDAR | (0, 0, 2.4) | — | — | 0° |
| `sensor.camera.rgb` | RGB_0 | (1.5, 0, 2.4) | 256×288 | 64° | −60° |
| `sensor.camera.rgb` | RGB_1 | (1.5, 0, 2.4) | 256×288 | 64° | 0° |
| `sensor.camera.rgb` | RGB_2 | (1.5, 0, 2.4) | 256×288 | 64° | +60° |
| `sensor.camera.rgb` | TEL_RGB | (1.5, 0, 2.4) | 480×288 | 40° | 0° |

The YAML gives no LiDAR settings, so the Leaderboard's own apply (`agent_wrapper.py`): 64 channels,
85 m, 600,000 points per second, 10 Hz, +10° to −30°. The same holds for InterFuser (§5.3).

#### Pipeline (execution order)

**Localisation:**
1. `EKFEgoLocalizer` — kinematic bicycle model EKF fusing GPS + IMU + speed. Parameters:
   `lf=1.477531 m`, `lr=1.3936 m` (front/rear axle to CoG),
   `gnss_noise=5×10⁻⁶`, `compass_noise=1×10⁻⁷`, `max_steer=70°`, `freq=20 Hz`.

The first tick of a route ends here with a zero control, after `LidarWithPreviousTick` has kept its
points. Route planners, networks and controllers start on the second tick.

**Perception — RGB:**
2. `MultiCameraToTorchBatch` — stacks RGB_0, RGB_1, RGB_2 → (3, 3, 288, 256) float tensor batch
3. `LAVRGBSegmentationRunner` — ERFNet, outputs seg maps for channels [4, 6, 7, 10]

**Perception — LiDAR:**
4. `LidarWithPreviousTick` — adds the previous tick's points: a tick holds half a turn of the LiDAR.
   `LidarVehicleBodyFilter` — removes points in ego footprint:
   x ∈ (−2.4, 0), y ∈ (−0.8, 0.8), z ∈ (−1.5, −1.0)
5. `PointPaintingModule` — projects LiDAR into each segmentation map, appends 4 semantic
   channels. Camera geometry: `cam_yaws=(−60°, 0°, +60°)`, `lidar_xyz=(0,0,2.4)`,
   `cam_xyz=(1.5,0,2.4)`, `rgb_h=288`, `rgb_w=256`, `fov=64°`
6. `TemporalLidarAccumulator` — ego-motion-compensated 3-frame stacking:
   `num_frame_stack=2`, `gap=5` (every 5th frame).
   Appends one-hot time encoding of length `num_frame_stack+1=3`.

   > The published LAV scores were driven with the previous tick's points painted from that tick's
   > images instead of the current ones, with a filter that never got any steering, and with networks and
   > controllers already running on the first tick. See *Changes to how the agents drive* in
   > [`README.md`](README.md#changes-since-the-paper).

**Feature pipeline:**

*Input to LiDAR model:* 11 features per point (xyz + intensity + 4 painted + 3 time one-hot).
After `PointPillarNet.decorate()` adds 5 features (3 cluster-offset + xp + yp): **16 total**.

7. `LAVLiDARModelRunner` — `PointPillarNet` + `ConvBackbone` + 4 heads.
   BEV: min_x=−10, max_x=70, min_y=−40, max_y=40 (@ 4 ppm → **320×320 canvas**).
   `num_features=[64, 64]`.

8. `BEVHeatmapNMS` — maxpool NMS (kernel=7) on center heatmap. Min score=0.1, max_det=15.
   Class 0 is pedestrians, class 1 vehicles; only the vehicles go on to the planner.
   Ego filter: radius 2 px around pixel (160, 280).
   Size filter: `(i==1 and w < 0.4) or h < 0.8`, in pixels: 0.1 m and 0.2 m at 4 px per metre. `w` and `h`
   are half the sides of the box on the ground.
   Output: `[(x, y, w, h, cos, sin), ...]` per class in BEV pixel coordinates.

**Brake prediction:**
9. `HorizontalCameraConcat` — concatenates RGB_0,RGB_1,RGB_2 horizontally
10. `LAVBrakePredictionRunner` — one ResNet-18 for the wide and the telephoto picture; for each of them an
    attention layer with a learned query (8 heads) makes 512 values, and a linear layer turns both into the
    probability to brake. TEL_RGB bottom-cropped by 96 px.

**Planning:**
11. `LAVUniPlannerRunner` — GRU-based multi-command trajectory planner.
    - Crop size: 96 px, feature_x_jitter=1.5, feature_angle_jitter=20°
    - `num_plan=20` waypoints, `num_plan_iter=5` refinement iterations, `num_cmds=6`
    - Command from `LAVRoutePlanner` (LAV's own `Waypointer` and `RoutePlanner`): a turn's command
      lasts from 4.5 m before the turn to its end; a lane-change command takes effect at once and
      becomes lane-follow after **300 consecutive frames**
    - Target from `TargetPointFromNextWaypoint`, in LAV's frame (x to the right, y backwards). On a tick
      without a compass (NaN) it is NaN, and so is the plan: LAV then sends no steering, throttle or brake
    - Outputs: ego plan (20×2), cast trajectories for other agents, command probabilities

    > Before 2026-12-23 the target reached the network with both signs turned, behind the car
    > instead of ahead of it, and the command of a turn ended about 4 m before the turn began. See
    > *Changes to how the agents drive* in [`README.md`](README.md#changes-since-the-paper).

12. `LAVCollisionCheck` — checks if predicted other-vehicle trajectories intersect ego plan:
    `dist_threshold_static=1.0 m`, `dist_threshold_moving=2.5 m`, `cmd_thresh=0.2`

**Control:**
13. `WaypointTrackingPID` — command-conditioned PID.
    Aim points by command: `[4, 4, 4, 3, 6, 6]` (waypoint index into 20-step plan).
    Speed ratios: `[0.8, 0.8, 0.8, 0.6, 0.8, 0.8]`.
    `turn_KP=0.8, turn_KI=0.5, turn_KD=0.2`. `speed_KP=5.0, speed_KI=0.5, speed_KD=1.0`.
    Brakes when the waypoints are less than 0.2 m apart on average (`brake_speed`); `max_throttle=0.8`.

14. `EmergencyBrakeOverride` — applies: brake if collision flag or brake_pred > 0.1, no throttle above
    35 km/h, and throttle 0.4 for 20 ticks after `stop_limit=600` ticks of standing (the first tick included).

#### PointPillarNet architecture detail

```
DynamicPointNet:
  net: Linear(16, 64) → BN → ReLU → Linear(64, 64) → BN → ReLU
  scatter_max: max-pool features over pillar (pure PyTorch, replaces torch_scatter)

PointPillarNet:
  decorate(): appends (cluster_xyz, xp, yp) → 11+5=16 features
  grid_locations(): filters to BEV bounds, computes pixel coords
  pillar_generation(): unique pillar coords + inverse indices
  scatter_points(): scatter features to 320×320 canvas

ConvBackbone (ReLU → BN after every convolution):
  conv1: Conv2d(64,64,3,stride=2) + 3× Conv2d(64,64,3,stride=1)
  conv2: Conv2d(64,128,3,stride=2) + 5× Conv2d(128,128,3,stride=1)
  conv3: Conv2d(128,128,3,stride=2) + 5× Conv2d(128,128,3,stride=1)
  upconv1: ConvTranspose2d(64,128,1,stride=1)
  upconv2: ConvTranspose2d(128,128,4,stride=2,padding=1)
  upconv3: ConvTranspose2d(128,128,4,stride=4,padding=1,out_padding=2)
  output: cat[u1, u2, u3] → 384 channels
```

Detection heads (applied to 384-channel BEV feature map):
```
Head(384 → channels): Conv2d(384,64,3) → ReLU → BN → ConvTranspose2d(64,channels,3,stride=2)
center_head: 2-channel heatmap (pedestrian, vehicle)
box_head:    2-channel size map (half the sides of the box on the ground, in pixels)
ori_head:    2-channel orientation (cos, sin)
seg_head:    3-channel segmentation + sigmoid
```

---

### 5.3 InterFuser — Interpretable Multi-sensor Fusion Transformer

**Reference:** [Shao et al., 2023, "Safety-Enhanced Autonomous Driving Using Interpretable Sensor Fusion Transformer"](https://arxiv.org/abs/2207.14024)

**Original codebase:** `leaderboard/team_code/interfuser/`

**Checkpoint:** `interfuser.pth.tar` (key: `state_dict`, loaded with `strict=True` as in the original
agent; until 2026-12-24 with `strict=False`, which would have accepted a file that does not fit)

#### Sensors

| Sensor | id | Position (x,y,z) | Resolution | FOV | Yaw |
|--------|-----|-----------------|------------|-----|-----|
| `sensor.camera.rgb` | rgb | (1.3, 0, 2.3) | 800×600 | 100° | 0° |
| `sensor.camera.rgb` | rgb_left | (1.3, 0, 2.3) | 400×300 | 100° | −60° |
| `sensor.camera.rgb` | rgb_right | (1.3, 0, 2.3) | 400×300 | 100° | +60° |
| `sensor.lidar.ray_cast` | lidar | (1.3, 0, 2.5) | — | — | −90° |
| `sensor.other.imu` | imu | (0, 0, 0) | — | — | 0° |
| `sensor.other.gnss` | gps | (0, 0, 0) | — | — | 0° |
| `sensor.speedometer` | speed | — | 20 Hz | — | — |

#### Image preprocessing

As `create_carla_rgb_transform()` of the original agent: resized with PIL's default filter, which is
bicubic (`resample: bicubic`), and cropped with torchvision's rounding:

| Stream | Input resolution | Resize (W×H) | Crop | Output |
|--------|-----------------|--------------|------|--------|
| rgb (front) | 800×600 | 341×256 | 224×224 | (1,3,224,224) |
| rgb_left | 400×300 | 195×146 | 128×128 | (1,3,128,128) |
| rgb_right | 400×300 | 195×146 | 128×128 | (1,3,128,128) |
| rgb_center | 800×600 | none | 128×128 | (1,3,128,128) |

All images normalised: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.

> The published InterFuser scores were driven with bilinear resizing and with the two side views cut out
> one pixel further left, although this section already called the preprocessing identical.

#### LiDAR preprocessing

```
lidar_xyz = input[:, :3]      # xyz only (flip_y=True → y *= −1)
transform_2d_points(xyz, π/2 − compass, −pos[0], −pos[1], ...)
lidar_hist = lidar_to_histogram_features(transformed_xyz, crop=224)
```

LiDAR histogram cached every 2 frames (`reuse_every_n=2`, warmup: always update for first 4).

#### Held controls

Network, tracker and controller run on every tick, but from the sixth tick on the car gets only the
control of every second one, repeated on the tick after (`HoldControl`, as in the original's `run_step`).

> The published InterFuser scores were driven with a new control on every tick.

#### Input tensor assembly

```
measurements = [cmd_one_hot(6), speed]  → float32 (1, 7)
target_point  = [x, y]                  → float32 (1, 2)
lidar_hist    = histogram               → float32 (1, 3, 224, 224): points up to −2 m, points above, both
```

`measurements` construction: `cmd_one_hot[command − 1] = 1` (1-based command → 0-based index),
then `append(speed_m_s)`.

#### Model architecture summary

**InterFuser (transformer-based multi-modal fusion):**

Backbone encoders, as `interfuser_baseline` sets them up (`HybridEmbed`: ResNet, then a 1×1 convolution to
`embed_dim`=256; one token per position plus their mean as a global token):
- All four pictures: the same ResNet-50d, 7×7 tokens for the front view and 4×4 for the others
- LiDAR histogram: a ResNet-18d of its own, 7×7 tokens

Position encodings: sinusoidal, plus a learned embedding for each of the five views.

Transformer encoder: 6 layers of self-attention over the tokens of all views together. Decoder: 6 layers, with
cross-attention from the queries to these tokens.

Decoder query embeddings (`query_embed`): `(num_queries, B, embed_dim)`, 411 queries.
Outputs `hs` of shape `(B, 411, embed_dim)`:
- `hs[:, :400]` → `traffic_feature` (20×20 BEV agent grid)
- `hs[:, 400]` → shared feature for junction/traffic_light/stop_sign heads
- `hs[:, 401:411]` → waypoint prediction features (10 tokens)

Output heads:
- `traffic_pred_head`: a 20×20 grid of 1 m cells (400 × 7), from 2 m behind the car to 18 m ahead, each cell
  with `[probability, x offset, y offset, heading, half length, half width, speed]`, scaled to 0–1
  (`reweight_array` in `render.py` undoes that)
- `waypoints_generator`: GRU that starts from the target point → 10 future waypoints × 2
- `junction_pred_head`: Linear(embed_dim, 2) — class 0=not-junction, class 1=junction
- `traffic_light_pred_head`: Linear(embed_dim, 2) — class 0=red/yellow, class 1=green
- `stop_sign_head`: Linear(embed_dim, 2) — class 0=no-sign, class 1=stop-sign

**Softmax extraction (critical for correct interpretation):**

```python
is_junction     = softmax(logits, dim=1)[0, 0]  # p(not at junction)
traffic_light   = softmax(logits, dim=1)[0, 0]  # p(red or yellow light)
stop_sign       = softmax(logits, dim=1)[0, 0]  # p(no stop sign)
```

Training label conventions (from `carla_dataset.py`):
- `is_junction`: 1 if at junction (class 1 = junction, class 0 = not junction)
- `traffic_light`: 0 if red light present, 1 if absent — **note: class 0 = red/yellow**
- `stop_sign`: `int(affordances['stop_sign'])` — 1 if stop sign, so class 0 = no stop sign

#### Traffic-meta tracking

`TrafficMetaTracker` wraps the original `Tracker` class:
- Updates on even global steps and first 4 steps (`update_every_n=2`)
- `momentum=0.0` — no EMA smoothing (each update fully replaces previous)
- GPS coordinate system: planner-calibrated (same as route planner's `pos` output)
- Timestamp: `global_step // 2` (tracks at half the control frequency)

#### InterfuserController

Direct import of the reference `InterfuserController` class (unchanged). Key logic:

| Condition | Action | Anti-deadlock |
|-----------|--------|---------------|
| `d_0 < max(3, speed)` | `brake=True, desired_speed=0` | `stop_steps > 1200` → 12 forced frames |
| `junction > 0 and traffic_light > 0.3` | `brake=True` | `red_light_steps > 1000` → 80 unblocked frames |
| `stop_sign < 0.6` | Full brake until the car stands, then up to 3 more stops, 2 m apart | Not needed: a stop ends at `speed < 0.06` |

`d_0` is the free distance ahead less 2 m. `red_light_steps` counts ticks in a row with `traffic_light > 0.7`.
Collision detection threshold: `detect_threshold=0.04`, `collision_buffer=[2.5, 1.2] m`.
Max speed: `5.0 m/s`. `stop_limit=1200 frames`.

**Known behaviour:** The car stands for a long time, moves briefly and stands again. After more than 1,200 ticks
(60 s) of standing, the controller drives for 12 ticks whatever is ahead. Two things can hold the car that
long: a free path that is too short (an object on it now or expected within 2 s, or a plan of less than 5 m),
or a red light, which is ignored for 80 ticks after 1,000. These are rules of the original's controller, which
the pipeline runs unchanged.

> Until 2026-12-24 this section blamed the stop signs. With a stop sign reported on every tick, the controller
> alone, driving a simple car model, stops every 2 m but never for more than a few ticks.

---

### 5.4 CILRS — Conditional Imitation Learning

**Paradigm:** conditional imitation learning (the classic CARLA baseline).
**Source:** `autonomousvision/transfuser` @ `cvpr2021` branch.
**Vendored:** `leaderboard/team_code/cilrs/` — `model.py` (`ImageCNN`/`Controller`/`CILRS` verbatim
+ a `CILRSInterface` dict-in/dict-out adapter), `modules.py` (`CILRSControl`), `config.py`.
**Checkpoint:** `best_model.pth` (48 MB, ResNet-18 encoder; bare `OrderedDict`, `strict=True`);
`fetch_weights.sh` pulls it from the transfuser model-zoo S3 bundle.
**Config:** `configs/cilrs.yaml` (8 steps). The first tick only advances the route planner and gives a zero
control.

**Sensors:** front RGB 400×300 fov100 at (x=1.3, z=2.3). *(The reference's 3 side/rear cameras are
dropped — the model consumes only the front camera, so they add render/crash exposure for nothing.)*

**Pipeline:** `ExtractCameraRGB → ExtractSpeed → ExtractGNSS → RoutePlannerNextCommand →
ImageHWCToTorchCHW → TorchModelRunner(CILRSInterface) → CILRSControl`.

**Load-bearing detail:** the image is fed as float32 in **[0,255] with NO `/255`** — ImageNet
normalization happens *inside* the encoder (`ImageCNN(normalize=True)`). `command` is the raw
1-based RoadOption value; the `Controller` selects branch `command−1`. Control:
`steer = 2σ−1`, `throttle = σ·0.75`, `brake = σ`, then reference brake gating
(`brake<0.05→0`; `throttle>brake→brake=0`).

**Performance note (verified 2026-07-07):** CILRS's mean `score_composed` (≈39) is the roster
floor — well below the others — but this is *genuine model weakness, not an integration artifact*.
Audited end-to-end after the low score: channel order (`bgr_to_rgb`, the same helper the working
agents use), the [0,255]/ImageNet-norm path (train-eval consistent), brake/throttle gating (verbatim
`cilrs_agent.py:209-210`), and the `next_command` source (1-based RoadOption — the *same*
`RoutePlannerNextCommand` output the known-good TCP consumes) all check out; the checkpoint loads
`strict=True` with no missing/unexpected keys. The dominant failure is **timeout (59%)** — slow,
conservative driving — not the collisions/route-deviations a perception bug produces, and CILRS
still scores 100 on 15 routes (perception demonstrably works). ≈39 DS is in-line-to-above published
CILRS baselines (~7–30). This is the *opposite* signature to the historical InterFuser color bug
(which caused a **uniform** collapse); CILRS's bimodal functional-but-weak profile is what a real
weak baseline looks like, and it usefully anchors the low end of the agent comparison.

> **Correction (2026-12-23).** The audit covered the pipeline's steps but not the agent wrapper around
> them. The wrapper dropped CILRS's throttle whenever its brake was at least as large; the reference
> passes both on. How much that cost has not been measured. The kind of failure is no argument either:
> the 59% above come from an earlier harvest, and in the full sweep CILRS left the route in 44% of its
> 3,167 driving failures, timed out in 39% and got blocked in 17%. So "not an integration artifact" is
> not settled. The wrapper's rule is gone; the published CILRS scores were driven with it.

### 5.5 NEAT — Neural Attention Fields

**Paradigm:** implicit BEV attention fields → waypoints (camera-only).
**Source:** `autonomousvision/neat` (`MultiTaskAgent`).
**Vendored:** `leaderboard/team_code/neat/` — `architectures/` (`AttentionField`, `encoder.py`,
`decoder.py`, `controller.py`), `modules.py` (`NEATImagePreprocess`, `NEATModelRunner`,
`NEATControlPID`), `config.py`.
**Checkpoints:** `best_encoder.pth` (113 MB) + `best_decoder.pth` (13 MB); fetched from the AVG S3
bundle.
**Config:** `configs/neat.yaml` (13 steps).

**Sensors:** 3 RGB cameras (yaw 0/−60/+60), 400×300 fov100 at (x=1.3, z=2.3) — **all
model-consumed** (this is the heaviest of the new agents' sensor rigs). *(The save-only `rgb_front`
800×600 and `bev` cameras are omitted.)*

**Architecture:** encoder = ResNet-34 + AdaptiveAvgPool(8,8) + velocity embed + learnable pos-emb
+ 2-layer transformer (n_embd=512, n_head=4). Decoder = iterative attention field
(`attention_iters=2`, `onet_blocks=5`, `num_class=5`). `plan()` samples a plan grid and iteratively
re-weights attention, accumulating waypoint offsets **in place across ticks** (deliberate — mirrors
the released agent). Waypoints → `control_pid` (aim_dist=4, turn/speed PID). Uses
`resnet34(pretrained=False)` (weights come from the checkpoint; avoids a fragile runtime torch-hub
download).

### 5.6 Roach — RL-Coached Imitation Learning

**Paradigm:** camera IL policy distilled from a privileged RL coach — the **sensorimotor** agent,
**not** the BEV coach (which needs rendered birdview input we don't provide).
**Source:** `zhejz/carla-roach` (`agents/cilrs`, `CoILICRA`).
**Vendored:** `leaderboard/team_code/roach/` — `cilrs_model.py` (`CoILICRA` verbatim + a
`RoachILPolicy` adapter), `networks/` (`resnet`/`fc`/`join`/`branching`), `modules.py`
(`RoachRouteTarget`, `CilrsStateVector`, `CilrsActionFromBranches`).
**Checkpoint:** `cilrs_ckpt_lk_12uzu2lu.pth` (287 MB, L_K LeaderBoard run;
`{policy_init_kwargs, policy_state_dict}` format); fetched from Weights & Biases (public API).
**Config:** `configs/roach.yaml` (11 steps).

**Sensors:** front RGB 900×256 fov100 at (x=−1.5, z=2.0) + imu/gnss/speedometer.

**Measurements:** state = `[forward_speed/12, loc_in_ev.x, loc_in_ev.y]` (S=3), where `loc_in_ev`
is the ego-frame vector to the next route GPS target (Mercator `gps_to_location` +
`vec_global_to_ref`, yaw=`compass−90°`). *Verified 0.0 m error against Roach's own carla transform;
deliberately does **not** reuse `RoutePlannerNextCommand`, whose planar frame differs.*

**Architecture:** ResNet-34 perception + measurement MLP → join → 6 command branches,
`action_distribution=beta_shared`. Command clamps + selects a branch; Beta **mode** → action via
`_get_action_beta` (`[-1,1]`); `process_act` maps `acc≥0→throttle`, `acc<0→brake`. Control via
`ControlFromAccSteer` + `ClampControl`.

---

## 6. Data Collection Pipeline

### Per-frame sensor saving

When `COLLECT_DATA=1`, `ConsolidatedAgent._save_sensor_data()` runs **before** pipeline
inference each tick. This guarantees data is saved even if inference crashes.

Data is saved to:
```
$DATASET_DIR/{agent}/{weather_N}/map_{NN}/{route_stem}/
  {folder}/
    {frame_number}.{ext}
  metadata.json
  run_summary.json       (written at destroy())
```

Every sensor in the agent's `sensors()` list is saved:

| Folder | Files | Content of a frame |
|--------|-------|--------------------|
| `rgb_{sensor_id}` | `.png` | camera picture without its alpha channel |
| `lidar_{sensor_id}` | `.npy` | (N, 4) float32: x, y, z, intensity |
| `gps` | `.npy` | (3,): latitude, longitude, altitude |
| `imu` | `.npy` | (7,): acceleration, angular velocity, compass |
| `measurements` | `.json` | `speed` in m/s; `_timestamp`, seconds since the route began |

The frame number is the simulator's, and all files of a tick have the same. *(Until 2026-12-24 the speed was
an exception from the second route of a job on: the first file of such a route has the number of the last
frame of the route before and holds a speed from before the first tick, and one frame of the route has no
speed. `tools/unpack_shards.py` leaves these first files out. The agent also got each speed a tick late, see
"Speeds one tick late" in [`README.md`](README.md#changes-since-the-paper).)*

### WekaFS-friendly sharded writes (default since 2026-07-15)

The naïve layout above writes ~7 tiny files per tick (one per sensor) — tens of thousands of
small files per route. On the cluster's **WekaFS** `/scratch` each create is a metadata op + file
lease; that small-file storm is a direct contributor to the Weka `HangingIos`/node-fencing that
crashed the nodes (§9). To avoid it, `ConsolidatedAgent` now writes sensor frames to a **node-local
staging dir** (`/dev/shm`, never Weka) and rolls them into a few large **tar shards** on `/scratch`
(`leaderboard/team_code/sensor_stager.py`):
```
$DATASET_DIR/{agent}/{weather_N}/map_{NN}/{route_stem}/
  shards/shard_00000.tar        # each holds {folder}/{frame}.{ext}
  shards/shard_00001.tar        # rolled every HPC_CARLA_SHARD_SIZE ticks (default 64)
  shard_manifest.json
  metadata.json / run_summary.json / results.json   ← still direct small writes to /scratch
```
This turns ~77k small-file/lease ops per route into a few dozen large sequential writes (the access
pattern Weka handles well). Knobs: `HPC_CARLA_SHARD_SENSORS=0` disables it (legacy direct writes),
`HPC_CARLA_SHARD_SIZE`, `HPC_CARLA_STAGE_ROOT` (default `/dev/shm/hpc_carla_stage_<user id>`; until 2026-12-24
one directory for all users, writable only for the first). It **fails safe** — if node-local staging isn't
writable it reverts to direct `/scratch` writes. Bounded loss on a mid-route crash = only the
current partial shard (< shard_size ticks). Crucially, **`results.json` stays a live file on
`/scratch`** so the per-route harvester (§9) is unaffected. Reconstruct the classic per-frame layout
with `tools/unpack_shards.py`.

A job directory is shared by every route of the job's route file, and the leaderboard builds a new
agent, and so a new stager, for each route. Shard numbering and `shard_manifest.json` continue
from what is already in the directory. *(Until 2026-11-22 each route restarted at
`shard_00000.tar`, so the routes of a multi-route job overwrote one another's shards. Sensor data
sharded before that date is affected. The recorded scores are not, but the stall watchdog ended many
jobs early because of it, see §9.)* When a job's evaluator exits, the worker
removes any staging directory it left behind in `/dev/shm`. Frames whose shard could not be written, or
was being written when the evaluator was killed, are kept there under another name (§9, *Storage
failures*). Except for the speeds named above, `tools/unpack_shards.py` unpacks nothing and exits with 1 when
two frames of a job have the same name, also with `--purge`, because one would replace the other.

### run_summary.json

Written on `destroy()`, which the leaderboard calls at the end of **each route**. The file is
rewritten after every route and describes all routes the job has finished so far; its existence does
not mean the job's route file is finished. Contains:

```json
{
  "run_id": "SLURM_JOB_ID",
  "job_id": "the queue's job id",
  "run_tag": "route_stem",
  "node": "hostname",
  "gpu_id": "GPU_ID",
  "routes": N,
  "global_steps": N,
  "frames_saved_by_sensor": {"GPS": N, "LIDAR": N, ...},
  "storage_errors": N,
  "data_collection_started_at": "ISO8601",
  "data_collection_ended_at": "ISO8601"
}
```

`routes` is the number of routes behind the counts. `global_steps` adds up the index of each route's
last tick, so a route of 400 ticks adds 399. With one route, `global_steps=0` and 1 frame per sensor
indicate a crash on the first inference step.

*(Until 2026-12-24 there was no `routes`, and all counts were those of the last route only. The files of
the campaigns before that date have `job_id` and `run_tag` empty, and their `metadata.json` names neither
the agent nor the route: the scheduler did not hand these to the evaluator. The directory's path and
`manifest.json` do.)*

### Leaderboard results.json

The CARLA evaluator writes `results.json` to `$CHECKPOINT_ENDPOINT` = `$SAVE_PATH/results.json`.
After each job, `_finish()` parses this and records into `completed_jobs.json`:

```json
{
  "score_composed": float,    // mean composite driving score (0–100)
  "score_route": float,       // mean route completion (0–100)
  "score_n_routes": int,      // number of route evaluations
  "route_statuses": [str]     // "Completed" / "Failed" per route
}
```

Leaderboard composite score formula (CARLA 1.0):
```
score_composed = score_route × score_penalty
```
where `score_penalty` is a product of infraction multipliers (collision with vehicle,
collision with layout, red light violation, stop sign violation, off-road).

---

## 7. Job Scheduling and Difficulty Estimation

### Queue structure

Each job entry in `job_queue.json`:

```json
{
  "id": int,
  "agent": "tcp" | "lav" | "interfuser",
  "weather": int (0–20),
  "route": "routes_town04_long.xml",
  "town": "04",
  "status": "pending" | "running" | "completed" | "failed" | "skipped",
  "attempts": int,
  "gpu": int,
  "node": str,
  "start_time": "ISO8601Z",
  "end_time": "ISO8601Z",
  "duration": int (seconds)
}
```

**Interrupted jobs.** A job still marked `running` when a new allocation starts has lost its
worker. `manage_continuous.py reclaim` (run by the coordinator at start-up) records it as
`completed` if its `results.json` shows the whole route file was evaluated (`entry_status`
`Finished…` and `_checkpoint.progress = [N, N]`), and otherwise returns it to `pending`. A requeued
job is a later attempt: it starts the route file from the first route and replaces the job
directory. `tools/harvest_results.py` labels each job with the status of its latest attempt.

**Several attempts, one result per route (2026-12-23).** The harvest and the outcome tables
(`classify_outcomes.py`, `verification_report.py`, `paper_artifacts.py`) read the job directory and
the attempts archived under `.previous_attempts/`, and keep one record per route
(`classify_outcomes.record_rank`): the one of the first attempt that drove the route (completed, or failed
by driving). If every attempt ended there with a setup error, an agent crash or a simulator crash, the last
one counts. Neither choice looks at the score. *(Until 2026-12-24 the attempt that got through the most
routes counted. Under a time limit that is the one that lost the least time: in a simulation with 36 to 37%
timed-out routes over all attempts, the chosen ones had 25 to 27%; with the first attempt they have 34 to
36%. Jobs of the July and August 2026 campaigns have one directory each, so their numbers do not change.)*

**Output from before the queue.** `reset` restarts job ids at 0 and keeps the dataset tree, so
a job's path can hold what an earlier queue wrote. A queue now carries a campaign id that every
manifest repeats, and the result tools match on it. A queue from before that is scoped by time
(README, *Changes since the paper*): output written before its first attempt on record is left
out and counted. The §8 harvest of 2026-07-21 was made by a harvester that read whatever
`results.json` was at a finished job's path, on scheduler code that left an existing
`results.json` in place when a first attempt died before the evaluator started its route list.
Its exported job intervals and per-route results (checked 2026-12-23) show no result that came from
an older file. Of the 2,833 jobs with results, 511 exited normally. 525 hold the crash record that
the evaluator writes itself, after it has opened its results file. 1,753 failed after more than
1,160 s, longer than the stall watchdog leaves an attempt without a new file, so their evaluators had
written some, which they do only after emptying `results.json`. The other 44 ended earlier: 26 had
finished routes at about the pace of longer jobs of the same agent on the same file, and 18 hold one
route where an older file would have held two. The one attempt that evidently died while connecting to
the simulator (job 1131, after 605 s) has no result. The dataset tree had not been cleared, though. On
the route files of the illumination triads (§7), 19 of 30 jobs in weathers 0/1/14 failed after one
route while all 180 in other weathers completed: the triads' own shards were still there, so the
watchdog saw no new file.

All of this is indirect evidence. The harvest's check compares file times. It reads that campaign's
files in the dataset tree, so it has to be made before the tree is cleared. A `reset` keeps the queue
and the archive it replaces, and the harvest follows directories that a later queue's jobs moved
aside.

### Scheduling priority

`_reserve_next` sorts pending jobs by this key (ascending) and the worker takes the first:

```
(agent_resting, attempts, coverage_deficit, coverage_count, −difficulty_score, route, weather, agent, −estimated_runtime_s)
```

0. **Broken agents last** (added 2026-12-23; not in the final campaign) — `1` for `AGENT_REST_SEC`
   (default 600) after a job that the agent could not drive: it was handed back, or the agent failed
   without finishing a route. See *Failure handling* in §9.
1. **Fewest attempts first** — retries deprioritised relative to fresh jobs.
2. **Illumination coverage first** — `0` while the job's `(agent, illumination-bin)` is below
   `COVERAGE_QUOTA` running or completed jobs, else `1` (see *Illumination-stratified coverage* below).
3. **Least-covered bin first** (coverage phase only) — interleaves noon/sunset/night.
4. **Highest difficulty first** — hardest `(route+scenario+weather)` early.
5. **Condition, then agent** (tiebreak) — interleaves agents on each tied condition so none monopolises the
   fleet (replaced the old hard-coded `{interfuser:0,…}` priority that starved the newer agents).
6. **Longest estimated runtime** (tiebreak) — fills GPU time efficiently.

**Illumination-stratified coverage.** Pure hardest-first marches down the `_WEATHER_DIFF`
ranking; on the tiny/short suites (small route+scenario difficulty) it effectively sorts by
weather alone, so the completed sample collapses onto the darkest+rainiest presets. On the A100
run **100% of the first completions were night** (weathers 17–20), leaving illumination
unsampled and its per-model sensitivity unidentifiable (see *Multi-axis difficulty*).
`COVERAGE_QUOTA` (env, default 3) prioritizes bins with fewer than that many running or completed jobs per `(agent,
illumination-bin ∈ {noon, sunset, night})` before reverting to pure hardest-first;
`COVERAGE_QUOTA=0` restores the original sort exactly. Bright bins are front-loaded and are the
faster / less-crash-prone jobs, so they yield data sooner.

### Difficulty scoring

**Route geometric difficulty** (memoised per XML file):

```
geo_score(route) = mean over routes in file of:
    sharp_turns × 2.0 + path_length_m / 500 + total_heading_change_deg / 180
```

where:
- `sharp_turns` = count of consecutive-waypoint heading jumps > 45°
- `path_length_m` = Euclidean sum of inter-waypoint distances
- `total_heading_change_deg` = sum of absolute heading deltas (wrapped to [0, 180])

**Scenario density** (memoised per town):

```
scen_score(route) = mean over routes of:
    unique_hit_cells × mean_type_weight × 0.25
```

where:
- `unique_hit_cells` = unique 20 m-grid cells containing at least one scenario trigger
  within 25 m of any route waypoint
- `mean_type_weight` = 2.64 (mean of all 7 type weights)
- `SCALE = 0.25` (calibrated so scenario contribution is comparable to geometry score)

**Weather difficulty:**

Lookup in `_WEATHER_DIFF[0..20]` — see Appendix A.

**Total job difficulty:**

```
difficulty = geo_score + scen_score + weather_diff
```

**Observed score ranges** (from offline computation on all route files):
- Highest: `routes_town04_long.xml` = 73.26 (geo=29.69, scen=43.57)
- Lowest: `routes_town10_short.xml` = 1.97 (geo=0.20, scen=1.76). *(In the July sweep, whose files for
  Town07 and Town10HD held triggers of Town02: `routes_town07_short.xml` = 0.14, scen=0.00.)*

### Redundant pruning

The dispatcher retains every pending condition. The compatibility command
`python3 manage_continuous.py prune` reports this policy and returns zero.

### Difficulty validation — and why the scalar score does not survive

The scalar difficulty score is only useful if it predicts agent performance: a harder-scored route
should yield a *lower* driving score. `tools/difficulty_validation.py` tests this by correlating
per-job difficulty against `score_composed`, with `tools/harvest_results.py` supplying the
fine-grained per-route sample (§6/§9).

**At small n it looked validated; at scale it does not.** An early per-route check (n ≈ 204) gave
the right sign and apparent significance — InterFuser Spearman ρ = −0.642, TCP ρ = −0.311. Those
did **not** survive the larger harvest. At **n = 1,648** the pooled correlation is ≈ 0 (the score
*washes out*), and the per-agent picture is inconsistent rather than merely weaker:

| Agent | ρ at n≈204 | ρ at n=1648 | Verdict |
|-------|-----------|-------------|---------|
| InterFuser | −0.642 (sig) | ≈ −0.15 (n.s.) | collapsed to noise |
| TCP | −0.311 (sig) | ≈ +0.14 (**sign flipped**, sig) | *anti*-correlated |

The TCP sign flip is not a rounding effect — it is real and diagnostic: TCP's cautious control
**times out in dense grid towns (Town02)**, which the geometry proxy rates *easy*, so higher
"difficulty" as scored actually tracks *higher* TCP success. **This is a paper reframe, not a
number swap:** the honest conclusion is that a single route+scenario+weather scalar is the wrong
model, for two independently diagnosed reasons (next subsection). It is reported this way
deliberately — the old n≈204 figures should not be cited.

> **Correction (2026-12-24): no sign of these correlations is established, TCP's included.** The "sig"
> marks above rest on p-values that count every route as independent. All routes of a file share one
> difficulty value, though, and files also differ in how well they go for other reasons, such as the town.
> In simulated campaigns in which difficulty had no effect, 40 to 80% of such p-values were below 0.05, and
> a correlation as large as TCP's at n=269 came up in 20 to 31% of them. The p-values of
> `tools/difficulty_validation.py` now come from shuffling the difficulties among route files and weathers.
> In simulations without an effect 0 to 10% of them are below 0.05, and strong effects are still found. The
> weather part compares only the results of one agent on one route with each other. On the full sweep, on Towns
> 01 to 05 with their 20 route files:
>
> | | n | Spearman ρ | p |
> |---|---:|---:|---:|
> | all agents | 9,669 | −0.13 | 0.29 |
> | CILRS / NEAT / Roach / InterFuser / TCP | | −0.21 / −0.06 / −0.12 / −0.14 / −0.23 | 0.21 / 0.76 / 0.36 / 0.55 / **0.04** |
> | route part / scenario part | 9,669 | −0.04 / −0.14 | 0.79 / 0.26 |
> | weather part | 9,669 | −0.12 | **0.002** |
> | weather part: CILRS / Roach / TCP / NEAT / InterFuser | | −0.26 / −0.16 / −0.04 / −0.04 / −0.03 | **0.001** / **0.001** / 0.23 / 0.40 / 0.51 |
>
> So TCP is not shown to be *anti*-correlated, here or under *Per-agent nuance* below. The strong positive
> correlation of July (+0.44 for all agents) came from Town07: the score rates its files as easy, and they
> all score 0, because the simulator had that town without its roads (§8). Harder weather goes
> with lower scores, which is shown for CILRS and Roach. The practical conclusion stands: the score does not
> predict performance well enough to leave out conditions by it. More in B1 of
> [`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md).

Note the methodological point that still holds: **per-route granularity is what makes any
validation possible at all** — per-*file* aggregation (n = 13) is far too coarse. The harvester's
per-route recovery is the enabling instrument; the negative result is a property of the *scalar
model*, not of the measurement.

### Multi-axis difficulty and per-model sensitivity

> **Outcome definition (changed 2026-11-22).** `tools/sensitivity_matrix.py`,
> `tools/difficulty_model_comparison.py` and `tools/difficulty_validation.py --per-route` now use
> driving outcomes only: a completed route is a success and a driving failure (timed out, blocked,
> deviated) is a failure. Simulator-crash records and agent setup errors are left out. The numbers
> in this section were computed before that change, when every non-`Completed` record counted as a
> failure; `--count-crashes-as-failures` restores that labelling.

> **Constant term (added 2026-12-23).** The noisy-OR fits quoted in this section had no constant
> term: they could explain a failure only by one of the axes, and spread each agent's general failure
> rate over them. In simulated campaigns without any influence of the weather, such a fit called
> `illum_dark` significant every time. **The fitted evidence for "dark = hard", here and in F4 and F6
> (§11), is withdrawn.** Refitted with a constant on the full sweep of 2026-07-21 (Towns 01 to 05),
> `illum_dark` is significant for no agent, and in the plain failure shares only Roach clearly fails more
> often at night (21.7% against 10.2% at noon). Driving scores do fall at night on the same routes, by 10
> points for Roach, 7 for CILRS and 4 for TCP. NEAT's L40S campaign shows no effect of darkness either.
> The statements about the other weather axes do not hold for the same reason: the text below calls them
> noise, B2 called `road_water` and `cloud` significant, and with a constant the sample shows nothing for
> them. The AUC values quoted below come from fits of the same kind. On the full sweep, the weather alone
> predicts the failures on routes held out no better than the plain mean failure rate; with the junctions and
> scenario sites of each route the prediction is better for CILRS, Roach and NEAT, but only moderately so.
> Numbers and limits: B2 and B3 in
> [`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md). The illumination
> triads below are a separate experiment and stand as reported; the full sweep does not repeat their
> order of the agents (there Roach, not NEAT, is affected most). **In both, all nights were driven with
> the headlights off** (*Headlights* in [`README.md`](README.md#changes-since-the-paper)).

A single scalar difficulty **washes out** against performance (pooled Spearman **+0.036**), a
lesson echoing a sister project (illumination-difficulty for AV scene scoring). Two independent
causes, both since diagnosed.

**1 — Illumination dominates, against a low ceiling.** Decomposing the 0–20 weather ordinal into
physical axes (`tools/weather_axes.py`: `illum_dark / precip / road_water / cloud / fog`; Night
params from the evaluator's `route_parser.py`, the others from CARLA) and fitting a per-agent noisy-OR
`P(fail)=1−exp(−Σ λ_j x_j)` (`tools/sensitivity_matrix.py`, Newton MLE + Hessian CIs; validated on
synthetic ground truth in `tools/noisy_or_sanity.py`) shows the recoverable signal is
**illumination** — "dark = hard." A cross-validated head-to-head
(`tools/difficulty_model_comparison.py`) puts the old scalar at AUC ≈ **0.53** and a parsimonious
`illumination + geometry` model at ≈ **0.62**, near the **~0.65 ceiling** the sister project found
robust even to reasoning foundation models; the extra weather axes are noise. An independent
second-domain replication.

*Controlled confirmation (illumination triads).* Beyond the conditioned fit, a controlled experiment
(`routes_town0{2,5}_illum.xml`; fixed agent+route, vary **only** illumination on matched clear
presets ClearNoon/ClearSunset/ClearNight — weather 0/1/14, no precip confound; n=4 routes/cell) shows
the effect is **real but agent-specific**, not universal: mean `score_composed` noon→night falls
**−27.0 for NEAT** (camera-only) and **−6.4 for InterFuser** (camera+**LiDAR** fusion — less
affected, consistent with the sister project's "LiDAR is not illumination-biased"), while **Roach is
flat (−0.5)** and **TCP slightly inverts (+2.1)**. So "dark = hard" is a strong effect for
camera-only imitation but attenuates with LiDAR and does not generalise across all agents —
reinforcing that difficulty is agent-relative. (Small per-cell n; suggestive, not a significance
claim.)

*Why the ceiling is a ceiling — irreducible closed-loop variance (repeat-eval study).* The
0–20 weather ordinal and all scene features are fixed per condition, so if repeating an identical
`(agent, route, weather)` triple under **different traffic-manager / scenario seeds** yields
different outcomes, that variance is unpredictable *by construction* and bounds any classifier. We
tested this directly (`manage_continuous.py` per-job `seed`+`repeat`; 2 agents × 3 routes ×
MidRainyNoon × **12 seeds**). Result: variance is concentrated **at the competence boundary**. For
NEAT on a mid-difficulty Town05 route the 12 seeds gave a **bimodal** `score_composed`
`[9.5, 11.8, 100×10]` (**std 33**) — 10 clean successes and 2 catastrophic seed-triggered failures
under *identical* conditions; away from the boundary the outcome is deterministic (easy Town03: 100
every seed, std 0; hard dense Town02: 22/24 genuine "agent deviated" failures every seed). No
condition feature can predict which seed collides, because the collision is set by closed-loop RNG
(NPC spawn/behaviour). So a real fraction of outcomes are seed coin-flips: **the ~0.65 AUC ceiling
is partly irreducible closed-loop stochasticity, not merely missing features** — a mechanism for the
sister project's "robust even to reasoning world models" ceiling. (Run was infra-clean: 0 parked
GPUs, no drain/fence.)

**2 — The geometry & scenario terms are degenerate.** The `_tiny`/`_short` route files (the entire
current sweep) store each route as **2 waypoints — endpoints only**; the driven path is
interpolated at runtime by `GlobalRoutePlanner`. So `route_difficulty`/`scenario_difficulty`, which
parse those XMLs, measure only endpoint displacement — near-noise. Two of the scalar's three inputs
are thus uninformative for the routes being collected. (Only `_long` routes carry real geometry,
11–75 waypoints.)

**Map is a dominant, missed factor.** Fail rates split hard by town — Town02 (dense grid) 72–100%
vs Town05 (open) 10–19% — yet the model scores all towns ~identically. The fix is a map-intrinsic
**urban-density axis** (`tools/map_density.py`): junctions per km of road / per km², mean segment
length, curvature — read from **OpenDRIVE**, offline from a `.xodr` or in-sim via
`carla.Map.to_opendrive()`, so **custom user maps score by the same logic with no hardcoding**.
Validated on the collected towns: `junctions_per_road_km` ranks Town02 (4.00) > Town01 (2.85) >
Town05 (2.27), matching observed difficulty.

**Per-route map density is now computed (not blocked).** `tools/route_map_density.py` reproduces the
leaderboard's runtime interpolation (`GlobalRoutePlanner` over the map topology) **offline** — it
builds `carla.Map(name, xodr)` from the town `.xodr` with **no server and no GL** (so it sidesteps
the segfault entirely) — and measures, along the true driven path of all 2,345 routes: interpolated
length, junction waypoints, distinct junctions traversed, and curvature. Joined to the 1,648
route-evals (100% match), the useful feature is the **count of distinct intersections driven
through**, `n_distinct_junctions` (pooled Spearman **−0.295** vs `score_composed`) — a real per-route
difficulty axis and stronger than the old scalar (~0). Note the *rate* form washes out
(`junctions_per_km` +0.022); it is the absolute intersection **count** that predicts, with curvature
`heading_deg_per_km` a weaker second (−0.186). This supersedes the earlier "needs the sim / endpoint
approximation too coarse" limitation and gives the noisy-OR model a geometry input that survives at
n=1648.

> **Confirmed on the full sweep (2026-12-24).** Among the routes of the same town (Towns 01 to 05), more
> junctions on the route go with a lower score for every agent: ρ = −0.47 for all together (p = 0.001),
> −0.75 for CILRS, −0.61 for Roach, −0.41 for InterFuser, −0.34 for NEAT and −0.33 for TCP. This is not
> only the length of the route, which adds nothing once the junctions are known. The number of scenario sites
> does as well as the junctions, and the two go together too closely to be told apart. `junctions_per_km` has
> the opposite sign, and curvature shows no effect. Tables: B3 and B4 of
> [`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md).

**Per-agent nuance.** Difficulty predicts failure for the condition-dependent agents (InterFuser /
NEAT / Roach, near the ceiling) but **not** CILRS (fails near-uniformly) or TCP (failures run
*opposite* to route geometry — its cautious control times out in dense Town02, which the geometry
proxy rates easy). Net: the real difficulty signal is **illumination + map urban-density**, not the
geometry/scenario terms the model was built around.

### Runtime estimation

`collection_state/runtime_estimates.json` stores empirical runtimes:
- Long routes: 5400 s
- Short routes: 1800 s
- Tiny routes: 3600 s (default)
- Updated by `optimize_runtime_estimates()` after ≥2 completed runs per combination

---

## 8. Dataset Structure and Statistics

### Directory layout

```
dataset/
  {agent}/
    weather_{N}/
      map_{NN}/
        {route_stem}/
          shards/             ← sensor frames, 64 ticks to a file (§6)
          shard_manifest.json
          manifest.json       ← the attempt and its settings
          metadata.json
          run_summary.json
          results.json
```

### Current collection status (as of 2026-07-21 — full sweep complete)

**Headline: 13,059 per-route evaluations across the 5 productive agents, 94.3% recovered from
"failed" jobs** by `tools/harvest_results.py` (which unions `job_queue.json` with
`completed_jobs.json` and reads every expected `results.json`, §6/§9). File-level completion
accounting would report only the ~6% from cleanly-finished jobs; the per-route harvest is what turns
crash-truncated suites into usable data. **The route-eval is the reportable unit**, not the completed
job. The full 2,835-job stratified sweep ran to a clean SLURM `COMPLETED` over 4.5 days on
pod09/pod17 with **no WekaFS fencing** — validating the reboot + sensor-sharding fix at full scale
(§9).

**Illumination coverage is now balanced** — noon 4,130 / sunset 4,483 / night 4,446 (on Towns 01 to 05,
3,155 / 3,432 / 3,082) — a direct result
of the `COVERAGE_QUOTA` stratified scheduler (§7). This is the key qualitative change from the earlier
1,648-eval harvest, whose coverage had collapsed onto the darkest/rainiest presets.

Per-agent mean `score_composed` from the canonical harvest (n = 13,059):

| Agent | n (route-evals) | Mean score_composed | Mean route completion | Character |
|-------|----------------:|--------------------:|----------------------:|-----------|
| TCP | 2,515 | **66.8** | 80.8 | most robust across the full condition space |
| Roach | 3,304 | 61.8 | 87.5 | strong; RL-coached |
| InterFuser | 1,238 | 56.6 | 71.8 | camera+LiDAR fusion (fewest evals — slow, times out more) |
| NEAT | 1,860 | 55.1 | 79.4 | neural attention fields |
| CILRS | 4,142 | 24.6 | 54.1 | weak baseline (audited, with one open question, §5.4) |

> **Town07 says nothing about the agents (2026-12-24, proven on 2026-12-26).** Its 2,865 evaluations, 22% of the
> sweep, score 0.1 on average, for every agent, although 1,115 of them are marked `Completed`. The simulator had
> this town without the meshes of its roads, so that the cars fell below the road network, which counts as driving
> outside the lanes. Town06 and Town10HD have nothing but simulator crashes, very probably because their files were
> incomplete too (evidence: top of
> [`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md)). On Towns 01 to 05 the table
> reads:
>
> | Agent | n | Mean score_composed | Mean route completion |
> |---|---:|---:|---:|
> | TCP | 2,021 | **83.2** | 86.9 |
> | Roach | 2,600 | 78.6 | 93.7 |
> | InterFuser | 954 | 73.4 | 78.7 |
> | NEAT | 1,402 | 73.2 | 82.9 |
> | CILRS | 2,692 | 37.8 | 49.2 |

> **Note (2026-12-23).** The TCP and CILRS rows are scores of this pipeline's versions of the two
> agents, whose control differed from the originals (§5.1, §5.4). The effect on the scores has not been
> measured. TCP's throttle was cut whenever it braked at all, so part of the "cautious control" that
> the text below credits to TCP may be the pipeline's.

*(2026-12-24, for the next paragraph: the earlier harvest had only Towns 01 to 05. There, the means fell by 3
points for TCP, 4 for CILRS, 8 for Roach, 13 for NEAT and 15 for InterFuser, not by 30.)*

**The numbers dropped ~30 points and re-ranked versus the 1,648-eval harvest** (which had InterFuser
top at 88.7, all four non-CILRS clustered 86–89). This is not a regression — it is the balanced,
full-coverage dataset: the earlier means were measured on a coverage-collapsed slice dominated by
easier conditions, so adding the full night/rain/long-route space lowers every mean and spreads them
out. **TCP rises to the top and InterFuser falls to mid** — TCP's cautious control pays off across the
harder conditions, exactly the robustness §7 attributes to it, while InterFuser's earlier lead was an
easy-condition artifact. This is the third and largest confirmation of the standing caution that the
intra-agent ranking is not robust to sample/coverage (cf. the n≈204→1648 reshuffle) — **now settled
on 13k balanced evals.**

**One comparability caveat for Table 2:** per-agent `n` differs 3× (CILRS 4,142 vs InterFuser 1,238)
because faster agents complete more routes per timeout-capped job, so the *conditions actually scored*
are not identically distributed across agents. The means are informative and the CILRS-vs-rest gap is
unambiguous, but a fully rigorous cross-agent comparison should be condition-matched (per weather×town
cell) — worth a paragraph if the ranking is load-bearing in the paper.

> **Condition-matched comparison and repeated routes (2026-12-24).** On the routes and weathers of Towns 01 to
> 05 that both agents of a pair drove, TCP scores above Roach (+8.8 points [+2.8, +14.7]) and NEAT (+11.7
> [+4.5, +19.5]), and all four score 29 to 44 points above CILRS. **InterFuser's fall below Roach is not
> confirmed**: there it is 5.4 points above Roach [−5.2, +15.5] and 3.6 below TCP [−2.9, +10.5]. The ranking is
> thus not "settled" as the text above says. The evaluations also contain repeats of the same route in the same
> job; with each counted once (6,247 on these towns), the means are TCP 81.4, InterFuser 74.4, Roach 73.8, NEAT
> 67.0 and CILRS 33.7. Tables: §C of [`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md).

**Validation smokes (post-resilience):** interfuser 8/8 and tcp 8/8 routes; CILRS/NEAT/Roach 4/4
each — zero agent-code errors, zero GPUs parked. LAV 0/4 (server crash at `load_world`). These
confirm the five productive agents are integration-clean; residual failures are host/server, not
agent code.

**Historical (earliest partial single-agent run, retained for frame-count reference):** InterFuser
only — 16 routes × 12 weather over Town03/Town04, ~179,520 frames, **3,413,973** `.npy` files on
disk.

### Run history and current disposition

The active sweep is **~2,300 jobs** (5 agents × 22 route files × 21 weather; LAV excluded, §9),
scheduled **job-first** so metrics accumulate interleaved across agents — if the run is cut short,
every agent has coverage. Because the sim runs 8–12× slower than real time (§2), a full cycle does
not drain; it is a continuous harvest.

Recent runs did not proceed uninterrupted. Under sustained load the assigned A100 nodes degraded
(§9): pod17 repeatedly **drained** ("Kill task failed" on an unkillable CARLA), and pod09 went
fully **"Not responding."** The `park-on-unkillable` mitigation (§9, commit 5037b4b) contains the
*drain* mode by isolating a wedged GPU instead of letting it take the node down, but it cannot
prevent a full kernel-level node crash. After repeated pod crashes the run was **paused pending
admin stabilization** (node reboot + a SLURM `UnkillableStepProgram`) — its current state. The
1,648 route-evals above are what the resilience + harvest machinery preserved *through* those
outages, which is itself the reliability evidence (§9).

### InterFuser detailed frame statistics

Observed frames per run (`global_steps`): 11,150–11,342 (mean ~11,220).
Each run covers all routes in the route XML file (routes_town04_long has 20).

### Sensors saved per InterFuser run

| Sensor key | Content | Shape per frame |
|------------|---------|-----------------|
| `gps` | GNSS latitude, longitude, altitude | (3,) |
| `lidar` | 3D point cloud | (N, 4) |
| `imu` | acceleration, angular velocity, compass | (7,) |
| `speed` | Vehicle speed | scalar |
| `rgb` | Front camera (800×600) | (600, 800, 3) |
| `rgb_left` | Left camera (400×300) | (300, 400, 3) |
| `rgb_right` | Right camera (400×300) | (300, 400, 3) |

### Sensors saved per LAV run (when available)

| Sensor key | Content |
|------------|---------|
| GPS | GNSS (3,) |
| LIDAR | 3D point cloud (N, 4) |
| IMU | IMU data (7,) |
| EGO | Speed scalar |
| RGB_0, RGB_1, RGB_2 | Three cameras (256×288×3) |
| TEL_RGB | Telephoto camera (480×288×3) |

### Sensors saved per TCP run (when available)

| Sensor key | Content |
|------------|---------|
| `rgb` | Front camera (900×256×3) |
| `gps` | GNSS (3,) |
| `imu` | IMU data (7,) |
| `speed` | Speed scalar |

---

## 9. Implementation Challenges and Solutions

This section documents the non-trivial engineering problems encountered when re-implementing each
agent as a modular pipeline. These may be relevant as related-work discussion or as evidence of
the complexity of faithful agent reimplementation.

### TCP

#### Bug 1: Beta-distribution parameter misinterpretation

**Symptom:** Car steered with near-zero steer regardless of model predictions.

**Root cause:** `mu_branches` and `sigma_branches` from the model are produced by `nn.Softplus`
and are therefore the α and β parameters of the Beta distribution with range (0, ∞). The
initial pipeline implementation clamped them to [0, 1] and applied method-of-moments conversion
(treating them as mean/sigma), producing `dist.mean ≈ 0.5` → steer ≈ 0 always.

**Fix:** Replace with `_get_action_beta` mode formula (see §5.1).

#### Bug 2: PID missing angle_target outlier rejection

**Symptom:** Hard turn on straight road — car pulled immediately into barriers.

**Root cause:** The three-angle outlier rejection in `TCP.control_pid()` was missing. Without it,
noisy waypoint angles on straight roads produce large steer commands. The GPS-derived angle
(`angle_target`) must override the waypoint angle when waypoints are noisier than the route.

**Fix:** Implement full three-angle logic with `use_target` condition (see §5.1).

#### Bug 3: PID steer clipping bound

**Symptom:** Steer magnitude capped at 0.25 instead of 1.0.

**Root cause:** `clip_delta` (throttle clipping, 0.25) was mistakenly applied to steer.

**Fix:** Separate steer clip to `[−1, 1]`.

### LAV

#### Bug 1: Missing `torch_scatter` dependency

**Symptom:** `ModuleNotFoundError: No module named 'torch_scatter'` at first inference step.

**Root cause:** `PointPillarNet` used `scatter_mean` and `scatter_max` from `torch_scatter`,
which is not bundled in the CARLA container.

**Fix:** Pure-PyTorch replacements:
- `_scatter_mean`: `scatter_add_` + count normalisation (O(1) per call, any PyTorch version)
- `_scatter_max`: `scatter_reduce_` with `reduce='amax'` (PyTorch ≥1.12). The containers pin 1.10.1,
  where the rows are sorted by pillar and merged in pairs, about a dozen tensor operations per frame.
  Until 2026-12-24 that case was a loop over the pillars, thousands per frame

#### Bug 2: Wrong `num_input` for PointPillarNet

**Symptom:** `RuntimeError: size mismatch for point_pillar_net.point_net.net.0.weight:
copying a param with shape torch.Size([64, 16]) from checkpoint, the shape in current model
is torch.Size([64, 11]).`

**Root cause:** `num_input=11` was set as the raw feature count, but `DynamicPointNet`'s
`nn.Linear(num_input, 64)` receives the **post-`decorate()`** feature count (raw + 5).
Raw=11, decorate adds 5, so `num_input` must be 16.

**Fix:** `num_input: 16` in `lav.yaml` and as the class default.

#### Bug 3: `ExtractLidarXYZ` dropping intensity

**Symptom:** `RuntimeError: mat1 and mat2 shapes cannot be multiplied (9103×15 and 16×64)`.

**Root cause:** `ExtractLidarXYZ` sliced `arr[:, :3]` (xyz only), discarding intensity. With
only 3 raw features: 3 + 4 painted + 3 time = 10 raw → decorate → 15. Checkpoint expects 16.

**Fix:** Added `num_cols` parameter; `lav.yaml` uses `num_cols: 4` to retain XYZΙ.

#### Bug 4: `PointPillarNet.nx`/`ny` stored as float

**Symptom:** `TypeError: zeros(): argument 'size' must be tuple of ints, but found element
of type float at pos 3`.

**Root cause:** `self.nx = (max_x − min_x) × pixels_per_meter` produces a Python float.

**Fix:** `int((max_x − min_x) × pixels_per_meter)`.

#### Bug 5: BEVHeatmapNMS height filter operator precedence

**Symptom:** Detections of pedestrians that the reference drops. They did not change the driving: only class 1,
the vehicles, goes to UniPlanner, and for that class both filters are the same.

**Root cause:** Reference filter is `if i==1 and w < 0.1*ppm or h < 0.2*ppm:` which Python
parses as `(i==1 and w<0.1*ppm) or (h<0.2*ppm)` — filtering ANY class with h < 0.8 pixels (0.2 m).
The pipeline wrapped the `or` inside the `i==1` condition, restricting the filter to vehicles.
*(This entry took class 1 for the pedestrians until 2026-12-24. In LAV's data, class 0 is.)*

**Fix:** `(i == 1 and w < 0.1 × ppm) or h < 0.2 × ppm`.

#### Bug 6: `LAVCollisionCheck` trajectory shape

**Symptom:** `ValueError: The truth value of an array with more than one element is ambiguous`
whenever another vehicle was present (long masked by the server crashes; surfaced once the
resilience work let LAV reach the collision check).

**Root cause:** `LAVCollisionCheck` assumed `trajs` was `(T, 2)` and did
`init_x, init_y = trajs[0,0], trajs[0,1]`; the real shape is `(num_cmds, T, 2)`, so `init_y` became
a `(2,)` array and `if init_y > threshold` raised.

**Fix:** `init_x, init_y = trajs[0, 0]` (unpack the `(x,y)` of cmd-0/step-0), matching
`lav_agent.plan_collide`. *(This fix was itself initially masked by stale container bytecode — see
"Cluster reliability" below — so it only took effect after `PYTHONDONTWRITEBYTECODE` was enabled.)*

### InterFuser

#### No code bugs found

The observed "stuck for thousands of frames then moves briefly" behaviour comes from the rules of the
original's controller, which the pipeline runs unchanged. See *Known behaviour* in §5.3.

*(This section called the reimplementation faithful to the reference. A comparison on synthetic drives found
three differences, corrected on 2026-12-24: a new control on every tick instead of every second one, bilinear
instead of bicubic resizing, and the side views cut out one pixel further left. See §5.3.)*

### Cluster reliability — intermittent CARLA GL segfault (host issue) + resilience

**Symptom:** Persistent CARLA servers segfault (`Signal 11`) intermittently at **GL/EGL context
creation**, uniformly across all GPUs (each server crashes 4–17× per multi-hour run). Before
mitigation this collapsed full runs (e.g. 2 completed of 45).

**Root cause (host, not project code):** a UE4-4.24 / NVIDIA-driver-575 GL-init instability on
these A100 nodes. Ruled out with direct probes (`tools/gl_probe.sh`, `tools/gl_version_probe.sh`):
the NVIDIA GL/EGL stack **is** present and version-consistent (575) inside the container — it is
*not* a missing-lib / Mesa-software-fallback / driver-version-mismatch / render-on-GPU-0 problem.
Per-process `nvidia-smi` confirms each server renders `C+G` on its **own** GPU (so
`CUDA_VISIBLE_DEVICES` + the C+G coupling already pins EGL here — no `-graphicsadapter` needed). The
crash precedes UE4's own logging, so `-stdout` capture shows only the crash handler.

**Mitigation — makes it recoverable, not fatal** (`carla_server_manager.py`,
`persistent_carla_worker.sh`):
- **Clean restart:** before relaunch, kill any lingering/segfaulted server bound to the GPU's RPC
  port (its own process group), and wait for the port/process to free.
- **Boot health-check:** a server counts as up only if the port opens **and** the process is still
  alive a few seconds later (catches segfault-right-after-bind).
- **Retry + park:** retry `CARLA_BOOT_ATTEMPTS` (default 3); if every boot segfaults, **park** the
  GPU — the worker stops pulling jobs (which would fail at once, for want of a server) and
  periodically re-attempts recovery.
- **Per-GPU HOME isolation** (`/carla_home`): each server gets its own directory for `TMPDIR` and
  `XDG_CACHE_HOME`; first-render is staggered by GPU index. *Correction (2026-12-22):* `HOME`
  itself was requested through `SINGULARITYENV_HOME`, which the runtime refuses (every server log
  has `WARNING: Overriding HOME environment variable with SINGULARITYENV_HOME is not permitted`),
  so whatever the engine and the driver write under `$HOME` directly was still shared between the
  servers of a node. The launcher now uses `--home <dir>:/carla_home` after checking with a
  throwaway container that the runtime honours it, and otherwise keeps the previous launch
  (`CARLA_HOME_MODE=flag|bind` forces either). A boot that fails with `--home` is repeated with
  the previous launch, and each boot event in `carla_pool.jsonl` records which one it used
  (`home_mode`). Apptainer 1.6.1 honours `--home`, and CARLA starts with it (tried without a GPU on
  2026-12-24). Not yet run on the cluster, so the results below were all obtained with the
  shared `HOME`. To measure whether a private `HOME` changes the boot crash rate, force
  `CARLA_HOME_MODE=flag` for one run and `=bind` for another: in the default mode a crashed
  `--home` boot switches that server to the shared `HOME`, which mixes the two.

**Result:** servers still crash but recover — 2-GPU smokes: interfuser 8/8, tcp 8/8, and the three
new (camera-lighter) agents 4/4 each, with 0 GPUs parked and no queue-burn. **LAV** is the
exception: it triggers a server crash during `load_world` ("failed to connect to newly created
map") that recovery cannot pre-empt, so LAV stays server-limited.

**Confirmed not node-specific (2026-07-16 probe).** A dedicated LAV-only run on the freshly-rebooted
pod09 reproduced the failure identically — a crash-retry loop of **Signal 11 + "failed to connect to
newly created map"** at `load_world`; the restart-hardening does eventually force a boot through, but
throughput is ≈0 and the few routes that ran failed ("agent deviated" / "timed out"). So LAV's
server-limitation is an intrinsic LAV↔A100/host-GL interaction, **not** a property of the crashed
nodes — a clean node/reboot does not fix it. LAV therefore remains excluded pending an L40S (or a
CARLA build that survives its `load_world`); the camera-vs-LiDAR illumination contrast (§7, P1b) is
carried by InterFuser's LiDAR fusion, not LAV.

**Per-route data recovery.** Because `results.json` is checkpointed *per route* within a
route-file *suite* (§6), a server that segfaults mid-suite still leaves every route it
finished on disk — even though the job is marked `failed`. `tools/harvest_results.py` unions
`job_queue.json` with `completed_jobs.json` and reads each expected `results.json`, recovering
those per-route evals. Across the run this recovered **≈86% of the 1,648 route-evals from jobs the
queue calls "failed"** — data the file-level completion count discards entirely. The reportable
unit is therefore the **route-eval**, not the completed job/file.

### Escalation: from recoverable segfault to unrecoverable node crash + park-on-unkillable

Under sustained multi-day load the failure mode escalated past what the segfault-restart logic
above can handle.

**Failure chain.** When a route exceeds `JOB_TIMEOUT` (3600 s, §2), `manage_continuous.py` kills the
eval's process group (`SIGTERM` → 60 s → `SIGKILL`) while deliberately leaving the *persistent*
CARLA server alive for the next job. But if that CARLA is mid-render on the wedged GL driver, the
kill leaves it in **uninterruptible D-state** — SIGKILL cannot reap it. SLURM then reports
**"Kill task failed"** and **drains the node**; a run of these escalated on pod09 to a full
**"Not responding"** kernel hang. Three distinct severities result:

| Severity | Trigger | Recoverable? |
|----------|---------|--------------|
| GL segfault at context creation | UE4-4.24 / driver-575 instability | **Yes** — restart-hardening (above) |
| GPU wedged in D-state after timeout-kill | CARLA killed mid-GL-render | **Partly** — park-on-unkillable (below) |
| Whole-node "Not responding" | kernel hang under sustained load | **No** — admin reboot required |

**Mitigation — park-on-unkillable** (`carla_server_manager.py`, commit 5037b4b). The manager now
reads `/proc/<pid>/stat` process state and treats a process that survives SIGKILL as a wedge, not a
transient:
- `_proc_state(pid)` — reads the state char (`D` = uninterruptible, `Z` = zombie).
- `_wedged_pid_on_port(rpc)` — flags a process bound to a GPU's RPC port only if it stays `D`/`Z`
  across a ~1.5 s confirmation window (fast-path; `R`/`S` are never flagged — unit-tested).
- After the kill loop in `_kill_gpu_server`, any surviving PID on the port → **park the GPU**
  (`_park_gpu`) rather than looping on an unkillable process.
- `ensure()` no longer *trusts an open port*: if the listener is a wedged D/Z process it recycles +
  parks instead of dispatching a job into a dead server.

The point of parking is to **stop one wedged GPU from draining the whole node** — the worker on
that GPU quiesces (it does not take jobs that would fail at once), while the other GPUs keep
producing. This contains the *drain* severity. It does **not** and cannot prevent a full
kernel-level "Not responding" crash, which needs an admin reboot and a SLURM `UnkillableStepProgram`
to clean up the D-state step. As of this writing the run is **paused** on that admin dependency
(§8).

**Root cause of the whole-node crashes — confirmed: WekaFS storage fencing (not memory, not the GL
segfault).** Diagnosed 2026-07-15 from login-node evidence (`NODE_FAILURE_EVIDENCE_2026-07-15.md`).
`/scratch` is **WekaFS**, a network filesystem, and pod09/pod17 are *converged* Weka-backend +
compute nodes. `weka events` show each node's Weka process going `NodeUnreachable → FENCING →
Rejoined` at the **exact** SLURM `NODE_FAIL` timestamps (job 167116: pod17 19:10 / pod09 20:22 ↔
NODE_FAIL 19:13–20:23), bracketed by CRITICAL `HangingDriverFrontendIos` alerts. When Weka fences a
node's storage client, `/scratch` I/O dies and every writer wedges in uninterruptible **D-state**
(I/O-wait — which is why SIGKILL cannot reap it, and why `park-on-unkillable` can contain the *drain*
but never the *fence*). The likely trigger is heavy CARLA GL/CPU load on a converged node starving
the Weka process until it misses its cluster heartbeat, with metadata-heavy small-`.npy` writes
adding file-lease pressure. **Memory is excluded**: ~1 TB RAM/node at <5% use, zero `OUT_OF_MEMORY`
states, no OOM traces. This retro-explains the earlier storage-maintenance suspicion — right
subsystem (Weka), even though that specific maintenance window didn't line up. Our-side mitigation:
shard/stage the per-frame writes to cut Weka metadata pressure; the rest is admin-side (weka client
isolation, `UnkillableStepProgram`).

### Failure handling (2026-12-22)

Changes to what happens after a job fails. They were made after a code review and are covered by tests. On
2026-12-24 they also ran with the real CARLA, without graphics, SLURM and Apptainer on one computer
(`tests/README.md`). None has run on the cluster.

**Attempt outcome.** A failed attempt records a `failure_kind` (table in `README.md`). `timeout`,
`simulator`, `no_result` and `killed` are requeued while the job has attempts left; before this,
only timeouts were, so a simulator crash ended the job after the routes it had finished. A retry
still starts the route file from its first route and archives the previous attempt's directory,
so a retried job costs its full runtime again. An attempt that ended within `LAUNCH_FAIL_SEC`
without a route record, or in which the agent failed before it drove any route, is handed back
without using an attempt, at most `JOB_MAX_LAUNCH_FAILURES` times.

*Since 2026-12-24* the second case counts however long the attempt took: a file of twenty routes loads
twenty worlds before it has failed on every one. TCP, NEAT and LAV load their network in the first tick, so
on a broken GPU their routes are recorded as `Agent crashed`; a crash in the first second of driving is
taken for a failure to start as well. A job also remembers on which GPUs it did not start (`launch_failed_on`
in the queue), and is left to other nodes, or to other GPUs of the node, while any of them is at work.
In simulated campaigns with one broken node of two, that node used up the starts of up to two healthy
jobs at the end of the queue; with this rule all healthy jobs completed. An evaluator that dies or hangs
after its last route no longer spoils complete results: they decide.

**Server after a simulator failure.** The check before each job only asks whether the server's
port accepts a connection. A server that hangs without exiting can pass it, and each following job
then waits out the client timeout. A `simulator` or `no_result` failure now writes a restart flag,
and the worker replaces the server with `ensure --force` before the next job. `restart-gpu` and
the stall watchdog use the same flag, which was previously dropped whenever the port still
answered. This case was found by reading the code; it has not been observed in the run logs.

**Server after a killed evaluation (2026-12-24).** A server whose evaluation reached `JOB_TIMEOUT_SEC`
is kept for the next job (see the failure chain above). Its world is in synchronous mode and waits for a
tick that no longer comes. If a traffic manager then runs while the next world is loaded, which is what
the evaluator does, CARLA 0.9.10.1 takes up about 0.5 GB more every second. This was found with the real
server, without graphics, on a machine with 16 GB: the server was killed for lack of memory, and the next
job lost an attempt although nothing was wrong with it. Neither the traffic manager alone nor the loading
alone has this effect. The evaluator now switches the world it finds back to asynchronous mode before it
starts the traffic manager. Memory then stays at 1.5 GB, and positions, speeds and controls of the next
drive equal those on a fresh server. The run logs were not searched for this case.

**Server that ends during a drive (2026-12-24).** The evaluator does not notice it. It waits for an answer
until its client timeout of 600 s is over, and the GPU idles as long. The scheduler now looks at the server's
port every 10 s. When it was closed three times in a row, the evaluation is ended, the failure is a
`simulator` one (exit status 69), and the server is replaced. With the real server, killed in mid-drive, the
next job started 29 s later.

**Checks that made the server crash (2026-12-24).** The check of the port opened a connection and closed it at
once. Of 3,229 such connections to CARLA 0.9.10.1 (without graphics), 4 made the server crash with
`Exception thrown: close: Bad file descriptor` and signal 11; of 4,321 that were closed after 0.05 s, none
did. The pipeline made one of them for each job and two for each start of a server. At this rate, a sweep
like that of July (2,835 jobs, 2,363 server starts) would lose about ten servers in this way. The pipeline
now reads the list of listening ports from the kernel instead. In `logs/carla_*.log`, that line tells these
crashes from the segfaults under *Cluster reliability*.

**Missing maps (2026-12-24).** CARLA's official image has only Town01 to Town05. For any other town
`load_world` raises `RuntimeError: map not found` at once, the server lives on, and the route was recorded as
`Simulation crashed`. Such a job was tried three times, each time on a new server. It now fails once, with
the kind `map` (exit status 78). The route's record is unchanged, so the result tools still count it
as a failure of the infrastructure.

**A town without its roads (2026-12-24).** A CARLA map file only names the meshes of its town, which lie in
folders of their own (`Content/Carla/Static`), and `load_world` loads a town whose meshes are missing without
an error. That is the state of Town07 if only the `Maps` folder of CARLA's additional maps is laid over the
official image, as the pipeline does with `carla_maps/`. The car then falls below the road network, and the
route's score is 0. In a campaign with the real CARLA and a Town03 without its meshes, the car was 11.9 m below
the road one second after its start. The evaluator now compares the car's height with that of the nearest lane
at that moment and ends the job with the kind `map` if they are more than 2 m apart. In Towns 01 to 05 the
difference is at most 0.25 m, at every place where a route of the sweep starts. How to install the additional
towns completely: [`README.md`](README.md#additional-towns).

**A town that crashes the simulator (2026-12-26).** The same incomplete installation can also end the server while
it loads the town. With the real CARLA, Town03 did so without the mesh of one kind of traffic light
(`Static/TrafficLight/Streetlights_01/AmericanLightsTCross`), with signal 11; with that mesh it loaded, although
the other 88 packages that only this town uses were missing. The client reports `failed to connect to newly
created map` when its timeout is over. The scheduler ends such an evaluation after about 30 s, as described under
*Server that ends during a drive*, and the job is tried again like after any crash. If the server ended during the
first route, the worker log now adds that the town's files may be incomplete. A check of the files before the start
was tried and dropped: even the complete towns name 17 to 39 files each that the official image does not have.

**Full dataset disk at the end of a route (2026-12-24).** An error while the results or the last sensor data
were written ended the evaluator as if the simulator had crashed (exit status 255). The server was replaced,
and a job whose results were lost counted as `no_result` and was driven up to three times. The evaluator now
ends with status 74, the job is recorded as `storage`, and the server stays.

**Stall watchdog.** It tracked progress per job directory: new data meant a file count above the
highest count seen for that directory. A retry reuses the directory and starts it empty. When the
same GPU ran the job again without the watchdog seeing the GPU idle in between, the retry's count
stayed below the previous attempt's, and the retry was killed as stalled once `WATCHDOG_STALL` had
passed without it catching up. The watchdog now resets when the attempt id changes. Progress is a change
in the number of the job's files, those waiting on the node included, or a new note of the agent about a
failed write (2026-12-24), so that a drive with nowhere to write its data is not taken for a stalled one.

*Final campaign.* From 2026-07-15 to 2026-11-22 every route of a job numbered its shards from 0 (§6),
so only a route longer than all earlier ones of its job added files, and the watchdog killed jobs that
were still finishing routes. In the exported job intervals of the July sweep, 1,635 of the 1,799 failed
jobs outside Town06/Town10 end on the watchdog's polling clock (a check every 120 s, counted from its
previous kill on that GPU). Of the completed jobs 4.5% do, about as many as by chance. How the other
164 ended is not visible in the export; some of them were probably ended by it too.

The jobs were working, not stuck. All 495 jobs on one- and two-route files outside the illumination
triads completed, in 167 GPU-h; at the failure rate of the other jobs, about 200 of them would have
failed. In 51 of 56 groups of killed jobs (same agent, same file), the number of finished routes fits
the whole duration better than the duration less the 16 minutes without new files. Of the 1,785 jobs
on files with more than two routes, 5 completed, and 12,534 of the 199,920 route evaluations planned
in the six towns that loaded were recorded (6.3%).

Crashed servers do not explain these ends. By the evaluator's code, a server that dies or hangs during
a drive ends the evaluator with a `RuntimeError` within the 600 s client timeout, before the watchdog
acts. The sweep's logs hold 528 of them, and 525 belong to the Town06/Town10 crash records: each is the first
route of its file, for every agent and weather. There the server very probably crashed while it loaded the town
(*A town that crashes the simulator* above). After 526 of 2,308 failed jobs the next job started after about 40 s
instead of 18 s, as it does in July's code when the server is gone: the scheduler finds its port closed, waits
20 s and asks for a new server. *(Corrected on 2026-12-26. This passage took the 525 records for missing maps,
after which the server would have lived on, and the 40 s for a second launch.)*

The accounts of these failures in §8 and in `METRICS_REFRESH_RESULTS_2026-07-21.md` (server segfaults,
job timeout) were written before this was known. On L40S the watchdog restarted TCP once and NEAT
never, so those runs did not have this problem. Whether LAV's 388 restarts there had this cause has
not been checked.

**Worker that cannot run jobs.** A worker whose jobs fail within seconds pauses with exponential
back-off and stops after `FAST_FAIL_MAX_BACKOFFS` pauses (defaults in `README.md`). Without this,
one broken worker took a job every few seconds and marked the queue failed while the other workers
were still on their first jobs. When no worker is left on any node of an allocation and jobs are
pending, the coordinator ends the run instead of idling to the time limit.

*Since 2026-12-24* a worker whose GPU has had no CARLA server for `PARK_GIVE_UP_SEC` (2,700 s; 0 = never)
counts as gone until a server starts. Without this, an allocation on which no server could start, for
example because of a broken image, idled to its limit, since a parked GPU is tried again without end. A node
whose coordinator ends with an error, and a queue file that stays unreadable, do not keep the others waiting
either. The same time limits a run in which nothing moves although workers are left: no job has started or
ended, and none within its own time limit is running. An evaluator in uninterruptible sleep, for example,
cannot be ended; it keeps the lock of its job, and every worker passes that job over. The coordinator adds up
the time between its looks at the queue, and none of these steps counts for more than a quarter of the limit:
otherwise a node that had stood still for an hour, with its file system, would end a healthy run on waking up.

A server that dies between the check of the worker and the start of the evaluation costs no attempt of the
job. When that happens each time, the worker pauses as described above; before, it took the next job every
few seconds without end. After the last pause it does not stop, since no job has failed: it goes on with one
try every `PARK_RETRY_SEC`, like the worker of a parked GPU. The coordinator does not count on that GPU any
more until a job has driven on it (`parked/<node>_gpu<N>.dying`).

The time without a server is counted up to the last try, and not up to the present: after a standstill of the
node, a GPU that has been parked for a few minutes would otherwise be given up just before its next try.

**Servers of other campaigns (2026-12-24).** Every server and every evaluation carries the state directory of
its campaign in its environment (`HPC_CARLA_CAMPAIGN`). A campaign neither uses nor ends a server of another
one, nor a program that it did not start, not even on a port where an earlier run of it had a server; the GPU
is then parked, and the message asks for another `BASE_RPC_PORT`. The stall watchdog ends the evaluation of
the job that it watches, found by the directory it writes to, and leaves the server to the worker. Before, two
campaigns on one node with the default ports drove in the same simulations, and the watchdog killed whatever
had its port.

**Agent that cannot drive (2026-12-23).** The rule above let one broken agent end a run. Its jobs fail
within seconds and do not count towards its coverage quota, so its next job always came first and
every worker met its limit. In a simulation with the scheduler's own code (five agents, one that
cannot be set up, eight workers), all workers had stopped after 83 of its jobs, with 13 other jobs
completed and 2,822 pending. An agent that could not drive its last job now waits `AGENT_REST_SEC`
while other agents have jobs.

**Evaluation that outlives its worker (2026-12-23).** `stop` leaves running evaluations of a local run
to finish. A new run used to start its jobs on the same servers at once, because the servers' ports
answered, and two evaluators then loaded maps into one simulation and ticked it. The scheduler now
takes no job for a GPU while an evaluator uses its port, ends that evaluator at the `JOB_TIMEOUT_SEC`
it was started with (its own worker is gone), and settles its job before it starts the next. The
worker leaves a restart request for that GPU until the evaluation has ended.

**Storage failures.** An I/O error while writing sensor data no longer propagates out of the
agent's `run_step` (where the leaderboard recorded it as `Agent crashed`). The agent counts it,
keeps driving and writes `storage_errors.json` next to the data; the scheduler records the job as
failed with `failure_kind` `storage` and does not retry it.

*Shards (2026-12-23).* A shard that cannot be written is not such an error yet, because the next one
takes its frames along. On a disk that stayed full, though, the dataset directory gained no file,
the watchdog killed the drive after `WATCHDOG_STALL`, and nothing recorded the reason: the job was
driven three times and ended as `killed` or `no_result`. After two failed shards in a row the stager
now writes the error into its `.unpublished` marker, which the scheduler reads when the evaluator
was killed, and the watchdog counts the frames waiting on the node as progress. These frames take up
node-local memory (`/dev/shm`) until the route ends.

*Full disks (2026-12-24).* `cv2.imwrite` and `numpy.save` can leave a file cut short by a full disk without
an error, so the agent now writes the encoded frame itself, notices, and removes what the disk had taken of it.
The other sensors of that tick are still saved. A stage that has run full is
emptied by the next shard; before, no job on that node got as far as writing one. With a full log disk,
`print()` raised in the evaluator, and the leaderboard recorded every route as a crash of the agent
(`leaderboard/utils/log_stream.py` now drops what cannot be logged).

*Frames kept on a node.* The marker `.unpublished` lies in the stage while a shard is being written and stays
if that fails. A stage with the marker is not deleted when the evaluator has ended, but renamed to
`<name>.recovery-<id>` under `HPC_CARLA_STAGE_ROOT`, and the worker log names it; since 2026-12-24 this
includes the last shard of a route, whose frames used to stay behind as `final-*` without a message when the
evaluator was killed in it. Whenever a route starts or a shard fails, the oldest kept stages are deleted
until the rest leave as much room free as they take up. A stage without new files for a day belongs to a job
that was cut off, and is treated the same way. The root can be a directory with other contents, such as `/tmp`:
only a directory that belongs to the user and holds the file `.stage`, which every new stage gets, or
`.unpublished` is ever deleted.

**Agent memory.** The route indexer keeps every route's configuration for the whole route file,
and each configuration kept its route's agent, so the models of all finished routes stayed
allocated. The GPU memory trace of job 1562 (CILRS, `routes_town07_short.xml`, weather 15, 14
routes, A100) shows the evaluator process growing by about 50 MiB per route. The agent now drops
its pipeline and wrapped agent in `destroy()` and the evaluator clears the configuration's
reference in `_cleanup()`. A test drives four routes through the evaluator's loop and finds no
earlier agent alive when the next is built; the effect on GPU memory has not been measured.

### Cross-cutting: stale container bytecode silently ignored source edits

**Symptom:** A correct agent-code edit (the LAV collision fix) kept producing the *old* error, and
the traceback pointed at a **comment line** — the tell-tale of stale compiled bytecode running
against newer source.

**Root cause:** the container's Python did not reliably invalidate `__pycache__` across the
bind-mounted `/workspace`, so edits under `leaderboard/team_code/*` could execute an old `.pyc`.

**Fix (`continuous_cli.py`):** set `PYTHONDONTWRITEBYTECODE=1` in the eval command (container never
writes `.pyc`) + a one-time `__pycache__` purge at run start. **Implication:** any earlier
agent-side fix that "seemed ineffective" may have been masked the same way.

---

## 10. Metrics and Evaluation

### Leaderboard metrics (per run)

The CARLA Leaderboard 1.0 evaluates each route independently and computes:

| Metric | Formula / Description |
|--------|----------------------|
| Route Completion | % of route waypoints reached |
| Driving Score | Route Completion × Infraction Penalty |
| Infraction Penalty | Product of per-category multipliers (0–1 each) |
| Collisions w/ vehicle | Per-km count, multiplier: 0.6 per event |
| Collisions w/ layout | Per-km count, multiplier: 0.65 per event |
| Red light violations | Per-km count, multiplier: 0.7 per event |
| Stop sign violations | Per-km count, multiplier: 0.80 per event |
| Off-road driving | Multiplier: one minus the fraction of distance driven outside route lanes |

These scoring factors follow the [CARLA Leaderboard 1.0 evaluation criteria](https://leaderboard.carla.org/evaluation_v1_0/). Scores are parsed from `results.json._checkpoint.records[].scores` and averaged into
`score_composed` and `score_route` in `completed_jobs.json`.

### Collection-level metrics

Recorded continuously into `collection_state/metrics/`:

| Metric | Location | Frequency |
|--------|----------|-----------|
| Job start/end events | `metrics/events.jsonl` | Per job |
| CARLA server startup time | `metrics/servers/<node>/carla_pool.jsonl` | Per server start |
| GPU utilisation | `metrics/node/<node>/gpu.<SLURM job>.jsonl` | Periodic (`METRICS_INTERVAL`, 2 s) |
| System utilisation | `metrics/node/<node>/system.<SLURM job>.jsonl` | Periodic |
| Node hardware config | `metrics/node/<node>/static.json` | Once |

A GPU or system file that reaches `METRICS_ROTATE_MB` (default 100; 0 = never) is moved aside and compressed
(`gpu.<SLURM job>.part0001.jsonl.gz`), because a node with eight GPUs writes some 0.2 GB a day.
`export_metrics.py`, `tools/paper_artifacts.py`, `tools/plot_gpu_util.py` and
`tools/downsample_gpu_metrics.py` read the parts together with the current file.

### Persistence savings

Each job would otherwise boot a fresh CARLA server (~120 s of UE4 startup) before evaluating. With
one **persistent** server per GPU, a boot is incurred only on first launch and after a crash/park,
not per job. **Measured on the original campaign** (`metrics/servers/<node>/carla_pool.jsonl`): **24
server boots served the 135 jobs that actually executed** → **~83% of the per-job boots a
restart-per-job design would incur were eliminated (~3.7 GPU-h saved on ~100 GPU-h of compute).** The
often-quoted **98.6%** is the *full-sweep projection* — `(1680−24)/1680`, treating every queued job
as if it ran — and must be labelled as such, because the outages left **1,553 of the 1,680 queued
jobs pending/never-executed** (see §10 "Accounting note"). Either way the mechanism is what makes a
slower-than-real-time sweep (§2) tractable, and it compounds with the per-route harvest (§6): the
machinery that keeps servers alive is the same machinery that leaves finished routes on disk when one
crashes.

**Accounting note (GPU-hours — a cross-caption trap).** Three different "job" units are easy to
conflate:
- **Jobs executed = 135** (44 completed + 91 failed), *not* the queue size 1,680 — 1,553 never ran.
- **Actual GPU-compute ≈ 100 GPU-h** = Σ per-job walltime, each capped at the 1 h `JOB_TIMEOUT`
  (mean 0.74 h/job; physical ceiling 135 GPU-h).
- **`duration` mean 3,030 s / median 3,600 s** describes only the **91 failed** jobs (they run to the
  timeout); completed jobs have `duration: null`. Do **not** multiply 3,030 s by the queue size.
- A **1,006 GPU-h** figure = Σ of the 135 jobs' `(start→end)` wall-clock spans; those spans absorb
  node-crash/requeue idle (mean 7.4 h, **median 1.0 h**), so it overcounts compute *and* misses
  non-terminal jobs — an occupancy proxy, not compute. **Report ~100 GPU-h of compute over 135
  executed jobs**, not 1,006 or 1,425.

### Figure generation

```bash
python3 genfig.py --state-root collection_state \
                  --dataset-root dataset \
                  --scores paper_artifacts/per_route_results.csv \
                  --outdir paper_figures
```

`--scores` takes the harvest (§6). A second call draws only what is missing; `--force` draws everything
again. A figure without data is not drawn: the log names what is missing, and the exit status is 1.

The images in `paper_figures/` were drawn on 2025-10-24, from an earlier campaign. Until 2026-12-24 the script
looked for fields and folders that the scheduler and the agent do not write, so Fig. 6 showed one job of an
hour for any number of GPUs, and Fig. 9 and the 3-D map were empty. Those three images have been removed.
Fig. 7 (`fig07_persistence_savings.png`) assumes one minute for every server start. The script now
takes the starts and their durations from `metrics/servers/`. The figures cannot be drawn again from this
repository: that takes the campaign's `collection_state/` and `dataset/`.

---

## 11. Key Findings

Consolidated, paper-facing summary of the results this system produced. Each links back to the
section with the mechanism and the code.

**F1 — Crash-truncated evaluation is recoverable, and recovery is most of the data.** Because CARLA
checkpoints `results.json` per route within a suite, a mid-suite crash still leaves finished routes
on disk. Unioning the queue with completed-jobs and re-reading every checkpoint recovered **≈86% of
1,648 route-evals** from jobs the queue calls "failed." The methodological claim: **report the
route-eval, not the job** — file-level accounting throws away the majority of a distributed CARLA
evaluation's yield under realistic (crashy) infrastructure. (§6, §9)

**F2 — A single scalar difficulty score does not predict agent performance.** Re-validated at
n = 1,648 it washes out (pooled Spearman ≈ 0). The earlier encouraging correlations (n ≈ 204;
InterFuser −0.642, TCP −0.311) were small-sample artifacts — at scale InterFuser collapses to
noise and **TCP's sign flips positive** (its cautious control times out in dense grid towns the
geometry proxy scores "easy"). Difficulty is **agent-relative**, not a scene property. (§7)
**Corrected on 2026-12-24: TCP's positive sign can be chance, and that of all agents together on the full
sweep came from Town07 (note in §7). What stands is that the score does not predict performance.**

**F3 — Two of the scalar's three inputs are structurally degenerate for the routes collected.** The
`_short`/`_tiny` route files — the entire current sweep — store only endpoints; the driven path is
interpolated at runtime by `GlobalRoutePlanner`. Any XML-parsed geometry/scenario term measures
endpoint displacement, i.e. near-noise. Only `_long` files carry real geometry. (§3, §7)

**F4 — The recoverable difficulty signal is illumination + map, near a ~0.65 AUC ceiling.**
Decomposing weather into physical axes and fitting a per-agent noisy-OR
`P(fail)=1−exp(−Σ λ_j x_j)` (Newton MLE + Hessian CIs, validated on synthetic ground truth) shows
the identifiable axis is **illumination — "dark = hard"**. A cross-validated head-to-head puts the
old scalar at AUC ≈ 0.53 and a parsimonious **illumination + geometry** model at ≈ 0.62 — near the
**~0.65 ceiling** a sister AV-scene-scoring project found robust even to reasoning foundation
models (Nvidia Cosmos Reason). Extra weather axes add nothing. This is an **independent
second-domain replication** of that ceiling. (§7) **Withdrawn as far as illumination is concerned
(2026-12-23): the fit had no constant term; see the note in §7. What does help to predict failures on the full
sweep is what lies on the route, its junctions and scenario sites (2026-12-24, B3 and B4 of
[`METRICS_REFRESH_RESULTS_2026-07-21.md`](METRICS_REFRESH_RESULTS_2026-07-21.md)).**

**F5 — Map urban-density is a dominant, previously-missed factor, and it can be computed
map-agnostically.** Fail rates split hard by town (Town02 dense grid 72–100% vs Town05 open
10–19%) while the scalar scored all towns alike. `tools/map_density.py` derives an urban-density
axis (junctions per road-km / per km², segment length, curvature) from **OpenDRIVE** — offline from
a `.xodr` or in-sim via `carla.Map.to_opendrive()` — so **custom user maps score by the same logic
with no hardcoding**. `junctions_per_road_km` ranks Town02 (4.00) > Town01 (2.85) > Town05 (2.27),
matching observed difficulty. (§7)

**F6 — Per-agent nuance matters for the paper's framing.** Difficulty (illumination) predicts
failure for the condition-dependent agents (InterFuser / NEAT / Roach, near the ceiling) but not
CILRS (fails near-uniformly; weak baseline, audited with one open question, §5.4) or TCP
(anti-correlated via the timeout mechanism). A per-agent multi-axis model, not one global scalar, is
the correct object. **Withdrawn as far as illumination is concerned (2026-12-23), see the note in §7.**

**F7 — Persistent servers + resilience are what make the throughput real.** One persistent CARLA per
GPU eliminated ~83% of per-job boots as measured (24 boots served 135 executed jobs; up to 98.6%
projected over a full sweep — §10); the restart-hardening + park-on-unkillable machinery (§9) is what
let the 1,648 route-evals survive intermittent GL segfaults and node drains. The
unresolved ceiling is host-side: whole-node "Not responding" crashes under sustained A100 load,
which no user-space fix reaches. (§9)

**Caveat / open thread.** The camera-only vs LiDAR illumination contrast that motivated the
multi-axis approach cannot be closed from the collected data alone, because the only LiDAR-primary
agent (LAV) is exactly the one A100 cannot serve (§5.2, §9). *(Real per-route map density no longer needs
the simulator: `tools/route_map_density.py` computes it from the road networks, §7.)*

---

## Appendix A — Weather Presets

Order matches `_WEATHER_IDS` in `leaderboard/leaderboard/utils/route_parser.py` (0-indexed).

| Index | Name | Category | Difficulty Score |
|-------|------|----------|-----------------|
| 0 | ClearNoon | Clear / Day | 0.0 |
| 1 | ClearSunset | Clear / Dusk | 0.5 |
| 2 | CloudyNoon | Cloudy / Day | 0.5 |
| 3 | CloudySunset | Cloudy / Dusk | 1.0 |
| 4 | WetNoon | Wet / Day | 1.5 |
| 5 | WetSunset | Wet / Dusk | 2.0 |
| 6 | MidRainyNoon | Rain / Day | 2.5 |
| 7 | MidRainSunset | Rain / Dusk | 3.0 |
| 8 | WetCloudyNoon | Wet+Cloudy / Day | 1.5 |
| 9 | WetCloudySunset | Wet+Cloudy / Dusk | 2.0 |
| 10 | HardRainNoon | Heavy Rain / Day | 3.5 |
| 11 | HardRainSunset | Heavy Rain / Dusk | 4.0 |
| 12 | SoftRainNoon | Light Rain / Day | 2.0 |
| 13 | SoftRainSunset | Light Rain / Dusk | 2.5 |
| 14 | ClearNight | Clear / Night | 3.0 |
| 15 | CloudyNight | Cloudy / Night | 3.5 |
| 16 | WetNight | Wet / Night | 4.0 |
| 17 | WetCloudyNight | Wet+Cloudy / Night | 4.5 |
| 18 | SoftRainNight | Light Rain / Night | 4.5 |
| 19 | MidRainyNight | Rain / Night | 5.0 |
| 20 | HardRainNight | Heavy Rain / Night | 5.5 |

Night presets (14–20) use custom `carla.WeatherParameters` with sun altitude angle −90°.
Standard presets (0–13) use named CARLA constants.

---

## Appendix B — Scenario Type Difficulty Weights

Used in scenario density scoring. Mean weight = **2.64** (across 7 types).

| Scenario | Description | Weight | Rationale |
|----------|-------------|--------|-----------|
| Scenario1 | Slow leading vehicle | 1.0 | Low urgency, predictable |
| Scenario3 | Cut-in vehicle | 3.0 | Lateral reaction required |
| Scenario4 | Stationary obstacle | 2.0 | Lane change or stop |
| Scenario7 | Pedestrian at crosswalk | 2.5 | Right-of-way decision |
| Scenario8 | Jaywalking pedestrian | 3.5 | Unexpected trajectory |
| Scenario9 | Sudden appearance (occluded) | 4.5 | Maximum surprise; minimal reaction time |
| Scenario10 | Slow vehicle + secondary | 2.0 | Complex but not fast-reacting |

All 7 scenario types share identical spawn locations within each town (verified: 0 differing
positions across all type pairs in Town01, 486 unique positions).

---

## Appendix C — Pipeline Module Reference

Quick-reference table of all pipeline stage classes in `pipeline_modules.py`.

| Class | Category | Key args |
|-------|----------|---------|
| `ExtractCameraRGB` | Extraction | sensor_id, out_key, bgr_to_rgb |
| `ExtractSpeed` | Extraction | sensor_id, out_key |
| `ExtractGNSS` | Extraction | sensor_id, out_key, take |
| `ExtractCompass` | Extraction | sensor_id, out_key, nan_as_zero |
| `ExtractLidarXYZ` | Extraction | sensor_id, out_key, flip_y, **num_cols** |
| `RoutePlannerNextCommand` | Routing | gps_key, out_pos/wp/cmd_key, min/max_distance |
| `TargetPointFromNextWaypoint` | Routing | pos_key, compass_key, next_waypoint_key, out_key, nan_as_zero |
| `ImageHWCToTorchCHW` | Image | in_key, resize_wh, resample, center_crop, mean, std |
| `HorizontalCameraConcat` | Image | in_keys, out_key |
| `MultiCameraToTorchBatch` | Image | in_keys, out_key, divide_by_255 |
| `LidarHistogramFromXYZ` | LiDAR/IF | lidar_xyz_key, compass_key, pos_key, crop, reuse_every_n |
| `LidarVehicleBodyFilter` | LiDAR/LAV | lidar_key, out_key, min/max_x/y/z |
| `EKFEgoLocalizer` | LiDAR/LAV | gps_key, compass_key, speed_key, lf, lr, freq |
| `LidarWithPreviousTick` | LiDAR/LAV | lidar_key, out_key |
| `PointPaintingModule` | LiDAR/LAV | lidar_key, seg_key, cam_yaws, lidar_xyz, cam_xyz |
| `TemporalLidarAccumulator` | LiDAR/LAV | lidar_key, pos_key, compass_key, num_frame_stack, gap |
| `BEVHeatmapNMS` | Detection | heatmaps/sizemaps/orimaps_key, kernel_size, min_score, ego_pixel_x/y |
| `ControlFromAccSteer` | Control | acc_key, steer_key, out_key |
| `PIDFromWaypoints` | Control | waypoints_key, speed_key, config |
| `WaypointTrackingPID` | Control/LAV | waypoints_key, aim_point, speed_ratio, pixels_per_meter |
| `ClampControl` | Control | control_key, steer/throttle/brake_clip |
| `BlendControls` | Control | a_key, b_key, out_key, alpha |
| `TCPStateAssemble` | TCP | speed_key, target_point_key, cmd_key, out_key |
| `TCPModelRunner` | TCP | checkpoint_path, img_key, state_key, target_point_key |
| `TCPBetaControl` | TCP | pred_key, out_key |
| `TCPPIDControl` | TCP | pred_key, speed_key, target_point_key, aim_dist, angle_thresh |
| `TurningStatusDetector` | TCP | last_control_key, window, threshold, count_thresh |
| `TCPBlendControl` | TCP | ctrl_key, traj_key, status_key, out_key |
| `LAVRoutePlanner` | LAV | gps_key, out_pos/wp/cmd_key |
| `LAVRGBSegmentationRunner` | LAV | checkpoint_path, in_key, seg_channels |
| `LAVBrakePredictionRunner` | LAV | checkpoint_path, wide_key, tel_key, crop_tel_bottom |
| `LAVLiDARModelRunner` | LAV | checkpoint_path, lidar_key, num_input (=16), num_features |
| `LAVUniPlannerRunner` | LAV | checkpoint_path, bev_checkpoint_path, num_plan, num_cmds |
| `LAVCollisionCheck` | LAV | ego_plan_key, other_cast_key, dist_threshold_static/moving |
| `EmergencyBrakeOverride` | LAV | brake_threshold, max_speed_kmh, stop_limit, force_frames |
| `InterfuserOutputUnpack` | InterFuser | model_output_key, traffic_meta_key, pred_waypoints_key |
| `TrafficMetaTracker` | InterFuser | traffic_meta_key, gps_key, compass_key, momentum, update_every_n |
| `InterfuserControllerModule` | InterFuser | speed/waypoints/junction/traffic_light/stop_sign_key, detect_threshold |
| `NumpyToTorch` | Utility | in_key, out_key, device, dtype, add_batch_dim |
| `TorchModelRunner` | Utility | model spec, checkpoint_path, inputs dict, output_key |
| `WarmupAndFrameSkip` | Scheduling | warmup_steps, every_n |
| `HoldControl` | Scheduling | every_n, warmup_steps |
| `CommandOneHotFromNextCommand` | Glue | cmd_key, num_cmds, one_based, negative_to |
| `NormalizeScalar` | Glue | in_key, out_key, denom |
| `AssembleVector` | Glue | keys, out_key |
| `SetValue` | Glue | key, value |
| `RenameKeys` | Glue | mapping, keep_source |

**Bold** args indicate a non-obvious default or one that differs from the original agent.
