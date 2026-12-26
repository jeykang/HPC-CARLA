# Running on your cluster — the A100 ↔ L40S comparison

This guide gets a contributor from a fresh clone to a comparable collection run on
**different GPU hardware**. The motivating case is **L40S vs A100**: the A100 is a
compute GPU with a weak real-time rasteriser, which makes CARLA render slowly and
segfault intermittently (see [`PAPER_REFERENCE.md`](../PAPER_REFERENCE.md) §9). The
L40S has an RTX-class rasteriser, so CARLA should render **faster and more stably**.
Running the *same* agents / routes / weathers on both lets us quantify that.

Everything below is driven by one script: [`run_cluster.sh`](run_cluster.sh).

---

## 1. What you need

- The repo, on a shared filesystem your compute nodes can read.
- **SLURM** + **Singularity/Apptainer** on the cluster.
- The **CARLA image** `carla_official.sif` (~6 GB). Either copy ours, or build it:
  ```bash
  singularity build carla_official.sif carla_official_u2004.def
  ```
- **Town06, Town07 and Town10HD**, which this image lacks, although the default set of routes includes
  them. Install CARLA's additional maps in the image first, as
  [*Additional towns*](../README.md#additional-towns) in the README describes. **Do not copy only their `Maps`
  folder:** Town07 then has no roads, and every route in it scores 0. The other two very probably crash the
  simulator while it loads them. Without these towns the campaign runs, and the jobs in them fail within a
  minute, as `map`.
- **Agent weights** — fetched automatically from the published model sources by each
  agent's fetch script during setup. For an offline installation or an expired
  public link, set `TCP_WEIGHTS_SOURCE` or `INTERFUSER_WEIGHTS_SOURCE` to a
  local checkpoint file or a direct URL. `LAV_WEIGHTS_SOURCE` accepts a directory
  or base URL containing the five upstream v2 state dictionaries. The TCP default
  is the single-model checkpoint linked by the LangProp baseline authors.

You do **not** need to hand-write SLURM scripts or match our node names — the CLI
generates the job from your config block.

---

## 2. Configure (edit one block)

Open [`run_cluster.sh`](run_cluster.sh) and edit the marked `EDIT THIS BLOCK`
section for your cluster:

| Variable | What to set |
|---|---|
| `CLUSTER_NAME` | a label for your results, e.g. `l40s-siteX` |
| `SLURM_NODES` / `SLURM_GPUS_PER_NODE` | how many nodes × GPUs to grab |
| `SLURM_TIME` | walltime (e.g. `48:00:00`) |
| `SLURM_PARTITION` / `SLURM_ACCOUNT` / `SLURM_QOS` | your scheduler's requirements (leave `""` if not needed) |
| `SLURM_NODELIST` | pin specific nodes, or `""` to let SLURM choose |
| `SLURM_EXTRA` | any other `sbatch` options, one per entry: `(--constraint=l40s --reservation=mine)` |
| `CARLA_SIF` | path to the image if not at the repo root |

**Keep `AGENTS` and `ROUTES_KIND` at their defaults** (`tcp interfuser cilrs neat
roach`, `all`) — that's the A100 baseline, and equal inputs are what make the
comparison fair.

> **GPU driver:** both the CARLA *server* launch and the *evaluator* launch look up
> `libnvidia-gpucomp.so.<version>` on the compute node that starts the container
> (`hpc_metrics.find_gpucomp`: the `ldconfig` cache first, then a few known
> directories), so nodes with different driver versions need no configuration. For the
> evaluator launch, `HPC_CARLA_GPUCOMP_LIB=/path/on/compute/node/libnvidia-gpucomp.so.<version>`
> exported before `run_cluster.sh` names the file instead; a path that a node does not
> have is ignored there in favour of the lookup, and `HPC_CARLA_GPUCOMP_LIB=""` skips the
> bind. The server launch always uses the lookup. (Until 2026-12-22 the evaluator launch
> bound one fixed path, our nodes' driver 575.57.08.)
>
> **GPU numbering:** workers number a node's GPUs `0..N-1` and map that ordinal through the
> `CUDA_VISIBLE_DEVICES` list the scheduler gives the job, so a job that is handed
> devices `4,5,6,7` of a shared node uses those. Without such a list the ordinal is the
> device index, as before. A list that names fewer devices than the node runs workers on
> (a `CUDA_VISIBLE_DEVICES=0` carried over from a login shell, for example) is ignored in
> the same way, and the worker log says so.
>
> **`--gres` vs `--gpus-per-node`:** the CLI emits `--gpus-per-node=N`. If your SLURM
> only accepts `--gres=gpu:N`, put `"--gres=gpu:$SLURM_GPUS_PER_NODE"` into `SLURM_EXTRA`
> (for `continuous_cli.py start`: `--slurm-extra=--gres=gpu:8`). It then replaces the
> `--gpus-per-node` line. The same goes for a GPU type: `"--gres=gpu:a100:4"` or
> `"--gpus-per-node=a100:4"`, with the number from the block.
>
> **From inside an interactive job** (`salloc`, `srun --pty bash`) the script ignores the
> variables `SLURM_NODELIST` and `SLURM_GPUS_PER_NODE`, because SLURM sets them to what that
> job has. Set them in the block instead.

---

## 3. Setup check, then smoke, then run

**First, check the shared filesystem (no GPU needed).** Every node of a run updates one job
queue under a file lock in `collection_state/`. That is only safe if the filesystem makes
`flock` exclusive between nodes and shows a node the file another node has just replaced.
This is a property of the filesystem and its mount options, so measure it once per cluster,
on the filesystem that will hold `collection_state/`, from at least two nodes:

```bash
srun -N2 --ntasks-per-node=4 python3 tools/fs_lock_selftest.py /path/on/that/filesystem/fs_selftest 500
```

```bash
python3 tools/fs_lock_selftest.py /path/on/that/filesystem/fs_selftest --verify 8 500
```

The directory must be new or empty (not `collection_state/` itself). Each of the 8 tasks
prints one line; the filesystem is fine when `flock_overlaps`, `stale_reads`,
`read_errors` and `ledger_went_back` are 0 on every line and `--verify` prints `PASS`.
`other_host_handoffs` must be above 0 on the lines: it counts how often a task took the
lock from a task on another host, and a run in which that never happened says nothing
about locks between nodes. `--verify` takes the number of tasks and the rounds per task.
If the check fails, do not run on more than one node with that filesystem: queue updates
can be lost and jobs can run twice. A single-node run takes the same lock between
processes of one node, which the check also covers when run with `-N1`.

The check needs two hosts that mount the filesystem, not a SLURM allocation. Where nodes
are hard to get, start the same command by hand on two such hosts (two login nodes, or a
login node and any node you can reach) at the same moment, with the same directory and the
same number of tasks on each, and give `--verify` the total number of tasks:

```bash
for i in 1 2 3 4; do python3 tools/fs_lock_selftest.py /path/on/that/filesystem/fs_selftest 500 & done; wait
```

**A multi-node job also makes this check itself**, before it starts any worker, so a cluster
on which two hosts cannot be had for a test is still checked on its first multi-node run. The
job script that `start` generates runs [`tools/fs_preflight.py`](../tools/fs_preflight.py). It
starts the self-test on every node of the allocation (one `srun` step shaped like the one that
starts the coordinators) in a scratch directory inside `collection_state/`, which it removes
afterwards, and prints lines beginning with `[fs-check]` into the job's output file. Two tasks
on every node take the lock up to 100 times each and start no new round after half a minute;
timing stale reads, if there are any, can add up to about a minute.

| What it finds | What happens |
|---|---|
| The lock was never held twice and every lock holder read the file the one before it had put in place | Nothing changes. |
| A node read a replaced file as it was before another node's update | It chooses a pause (half as long again as the longest stale read and as the mount's `dentry_max_age_positive`, between 1 and 10 s), runs the self-test again with that pause (about a minute, on at most four nodes) and stores it in `collection_state/fs_settle.json`. From then on every scheduler process waits that long each time it takes the lock, on every node and for commands on the login node. The job goes on. |
| The lock was held by two tasks at once, or updates were lost | A warning in capitals. The job goes on, and the scheduler halts itself as described below if it sees two holders of its own lock. |
| The check could not run or did not finish, a task did not report, or the lock hardly passed between the nodes | Nothing changes, and the output says why. |

The result is kept in `collection_state/fs_check.json`, and `status` says what the last check
found and which pause is in force. The settings are read where `start` is typed:

- `FS_PREFLIGHT=off` skips the check.
- `FS_PREFLIGHT=strict` stops the job before any worker starts (exit status 78) when the lock
  failed, when the second run still showed stale reads with the pause, or when the pause could
  not be stored or is overridden by a shorter `STATE_FS_SETTLE_SEC`. Without it the check never
  stops a job, also not when the check itself fails.
- `STATE_FS_SETTLE_SEC`, when set, takes precedence over the stored pause (`0` turns it off).
  To drop a stored pause, delete `fs_settle.json`: a later clean check keeps it.

A single-node job has nothing to compare and skips the check. With a pause of 1.5 s in force a
job spends about 3 s more in the scheduler. At the end of a campaign, when most workers are
idle, their polls queue up for the lock, and a job that finishes then waits for its turn
(about the length of the pause for each idle worker) before it is recorded.

The check can also be run by hand inside any allocation of two or more nodes. With `--no-lock`
it is a negative control: the tasks skip the lock, the result must be the warning, and nothing
is stored.

```bash
python3 tools/fs_preflight.py --state-dir collection_state --nodes 2
```

**This check has not run on a cluster's shared filesystem.** With the real SLURM 23.11.4 it worked on
two simulated nodes that shared the disk of one computer. After the first multi-node job, read the
`[fs-check]` lines at the top of the job's output file.

**If `stale_reads` is not 0**, a node that takes the lock right after another node's update
can still open the queue as it was before that update. `longest_stale_ms` says how long
the old file stayed visible. This is the case to expect trouble from on WekaFS: its
documentation describes the client's dentry cache as not strongly consistent across
clients, with a cached entry refreshed after `dentry_max_age_positive` milliseconds
(1000 by default; see `mount | grep weka` for the value in use), and says the cache can be
switched off with `dentry_max_age_positive=0,dentry_max_age_negative=0` at some cost in
performance ([mount modes](https://docs.weka.io/weka-system-overview/weka-client-and-mount-modes),
[mount options](https://docs.weka.io/weka-filesystems-and-object-stores/mounting-filesystems)).
Without a change of mount options, the scheduler can wait out the cache instead: with
`STATE_FS_SETTLE_SEC=<seconds>` in the environment of `start`, every lock holder pauses
that long before it reads the queue. A multi-node job that measures stale reads at its start
chooses and stores such a pause by itself (above). To do it by hand, check the value first
with the self-test, which takes
the same pause as `FS_SELFTEST_SETTLE_SEC`. Use a value above `longest_stale_ms` and fewer
rounds, since each round then takes that long (8 tasks x 25 rounds at 1.5 s is about five
minutes):

```bash
FS_SELFTEST_SETTLE_SEC=1.5 srun -N2 --ntasks-per-node=4 python3 tools/fs_lock_selftest.py /path/on/that/filesystem/fs_selftest2 25
```

```bash
python3 tools/fs_lock_selftest.py /path/on/that/filesystem/fs_selftest2 --verify 8 25
```

If `stale_reads` is 0 with the pause, export the same value as `STATE_FS_SETTLE_SEC` before
`start`. If it is not, keep to one node.

The scheduler also watches for this during a run. If a lock holder finds that another
process held the lock at the same time, it writes `collection_state/lock_violation.json`,
the workers take no more jobs and the coordinators exit; `status` shows a warning and
`start` refuses. After checking the filesystem, remove that file to run again. Jobs that
were running are put back in the queue by the next `start`, as after any interrupted
allocation.

```bash
./examples/run_cluster.sh setup    # verifies SIF + SLURM + singularity, fetches weights, validates configs
./examples/run_cluster.sh smoke    # tiny ~1h validation run — confirm CARLA renders & agents drive
./examples/run_cluster.sh monitor  # watch it (Ctrl-C to stop watching; the run keeps going)
```

Only once the smoke completes cleanly (a few routes per agent, no import/weight
errors) do the real run:

```bash
./examples/run_cluster.sh run
./examples/run_cluster.sh monitor
```

The run collects `agents × routes × weathers` on a shared queue drained by one
CARLA server + one agent per GPU. It's **resumable**: if the allocation ends, continue
with

```bash
./examples/run_cluster.sh resume   # same queue, new allocation
```

Finished jobs stay finished, and jobs that were cut off mid-run are put back in the
queue. Do **not** use `run` for this: `run` builds a fresh queue, so every job would be
scheduled again.

**If a run ends early.** A worker whose jobs fail within seconds or drive no route (a
container that does not start, a GPU that cannot be used) pauses and, after about 45
minutes of that, stops. A GPU on which no CARLA server starts is parked: its worker tries
again every five minutes, and after 45 minutes (`PARK_GIVE_UP_SEC=2700`) it counts as gone
too. So does one whose servers start but die before each job, once its worker has paused as
above. Once no worker of any node can take a job while jobs are still pending, the
coordinator ends the allocation and leaves the queue as it is. The reason is in
`logs/worker_<node>_gpu<N>.log`, and `python3 continuous_cli.py status` shows those GPUs as
`degraded`, `parked` or `failed`. Fix the cause, then `resume`.

**If other people's jobs run on your nodes.** Servers use the ports from
`BASE_RPC_PORT=2000` upwards. A GPU whose port belongs to another campaign or program is
parked, and the worker log says so; nothing of theirs is stopped. Export another
`BASE_RPC_PORT` (3000, for instance) before `run` or `resume`.

---

## 4. Export & compare

**What you're actually collecting.** Each route *file* is a **suite** of many short
routes (a `_tiny` file holds 117 to 442, many of them repeats of each other), run in
sequence and **checkpointed per route**. A job can end before its file is finished, at its
time limit or because its server crashed, but every route completed before that is saved.
**The metric is per-route, not per-file.** `tools/harvest_results.py` pulls those per-route
scores out of every job's `results.json` (including crashed/timed-out files), so your real
yield is the **route-eval count** — far higher than the queue's "completed jobs"
number. Track that, not file-completions.

```bash
./examples/run_cluster.sh summary   # this cluster's numbers (route-evals first)
./examples/run_cluster.sh export    # writes results/<CLUSTER_NAME>/ — share this dir
```

The bundle's **primary artifact is `per_route_results.csv`** (one row per route-eval:
agent, route, weather, driving score, infractions). It also includes
`collection_results.json`, per-agent / outcome / sim-ratio reports, the
difficulty-vs-performance validation (computed at per-route granularity), and
`cluster_meta.txt` (GPU model, node count, config). Send that directory back for the
A100-vs-your-cluster comparison.

---

## 5. What to expect on L40S vs A100 (the interesting part)

*(Written before the L40S campaigns; what they showed is in
[`README.md`](../README.md#l40s-cross-hardware-run).)*

| Dimension | A100 (baseline) | L40S (expected) |
|---|---|---|
| **CARLA server stability** | intermittent `Signal 11` at GL init; the resilience layer (kill/health-check/park) fires often | RTX rasteriser → should boot & render cleanly; parks/restarts rarely if ever |
| **Throughput** | sim ~8–12× slower than real-time; low route-evals/GPU-hr | should be markedly faster |
| **Routes completed per file** | whole files rarely finished, mostly because the stall watchdog ended jobs that were still working (corrected on 2026-11-22), partly because of server crashes; the harvester recovers the per-route data | a stable server can run whole suites → many more route-evals, and actual full-file completions |
| **`LAV`** | crashes the server on `load_world` → excluded | may run — add `lav` to `AGENTS` to test (a real comparison finding) |
| **Agent driving scores** | the baseline `score_composed` per agent/route/weather | should be *similar* (agent skill is hardware-independent); large divergence would flag a rendering-timing artifact worth investigating |

The headline comparison is **infra behaviour** (stability + throughput), and a
**sanity check** that agent scores are consistent across hardware. If L40S is stable
and fast, it also becomes the better platform for future large sweeps.

---

## 6. Handy references
- Full architecture / parameters: [`PAPER_REFERENCE.md`](../PAPER_REFERENCE.md)
- Module/agent internals & the difficulty scheduler: [`PAPER_REFERENCE.md`](../PAPER_REFERENCE.md) §4–§9
- The by-hand SLURM tutorial (to learn the mechanics): [`example_slurm_job.sh`](example_slurm_job.sh)
- Pipeline-module reference (to add/modify an agent): [`../leaderboard/team_code/PIPELINE_MODULES.md`](../leaderboard/team_code/PIPELINE_MODULES.md)
