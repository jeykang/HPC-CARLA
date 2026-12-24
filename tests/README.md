# Tests

Two tiers, so most checks run anywhere (no cluster, no CARLA) and the expensive
ones are opt-in inside the container.

## Tier 1 — fast, dependency-light (runs anywhere, incl. the login node)

Pure-Python pipeline-engine contract, config-contract, sensor-shard, and
queue/results checks. Needs only the stdlib and `pyyaml`. No torch/CARLA/GPU.

```bash
# without pytest:
python3 tests/test_pipeline_engine.py
python3 tests/test_config_schema.py
python3 tests/test_sensor_stager.py
python3 tests/test_queue_and_results.py

# or with pytest (runs tier-1 only by default):
pytest
```

`test_config_schema.py` statically validates every agent YAML (pipeline/sensor
shape) and that each step's class actually exists in `pipeline_modules.py` —
catching typo'd/renamed steps without importing anything heavy.

`test_sensor_stager.py` drives `SensorStager` the way a multi-route job does (one
new stager per route, all writing into one job directory) and checks that later
routes add to the earlier routes' tar shards and manifest instead of replacing them.

`test_queue_and_results.py` covers what a job's on-disk results are taken to mean:
`reclaim` completes an orphaned job only if its whole route file was evaluated, the
harvester labels a job by its latest attempt and finds repeat-variance jobs, and a
simulator crash is classified as an infrastructure failure.

`test_campaign_integrity.py` exercises atomic checkpoints, failure accounting, weather selection,
shard recovery, effective seeds, geometry grouping and launcher errors. It also kills a worker
process while its stand-in evaluator is active and checks recovery on either side of completion.

`test_original_agents.py` gives the original TCP, InterFuser and LAV agents and their pipelines the
same synthetic drive and compares, tick by tick, every network input and every control. The networks
are stand-ins, so it needs neither weights nor a GPU nor CARLA, but it needs torch, torchvision and
OpenCV and is skipped where they are missing. Run it in the container after every change to
`tcp.yaml`, `interfuser.yaml`, `lav.yaml` or `pipeline_modules.py` (about half a minute):

```bash
python -m pytest tests/test_original_agents.py
```

## Scheduler, launcher and command-line checks (`tests/audit/`)

Also tier 1: `pytest` runs them by default, and they need neither CARLA nor SLURM nor a GPU.
Where a shell script is under test, the real script runs in a temporary project directory with
stand-ins for the programs it calls.

| File | What it runs | What it checks |
|---|---|---|
| `test_failure_handling.py` | the scheduler with a stand-in evaluator | how an attempt's exit and route records map to a `failure_kind`, which kinds are retried, attempts handed back unspent, restart requests after a simulator failure, an agent that cannot drive does not get turn after turn while other agents have jobs, `retry` after an outage |
| `test_busy_server.py` | the scheduler with real worker and evaluator processes | an evaluation that outlived its worker: no second one is started on its CARLA server, its job is settled before the next starts, the time limit it was started with still ends it, other campaigns' evaluations are waited for and never ended; an evaluator that ignores the first signal ends with its job |
| `test_worker_loop.py` | `persistent_carla_worker.sh` with a scripted scheduler | pausing and stopping after repeated fast failures, forced server replacement on a restart flag but not under an earlier run's drive, the halt on a recorded lock overlap |
| `test_coordinator.py` | `continuous_collection_persistent.sh` and `launch_metrics_daemon.sh` with stand-in workers | cleanup on exit and on signals, what it tells `start` when it is ready and when it is ending, job markers, ending the run when no worker is left |
| `test_watchdog.py` | `carla_watchdog.sh` with a recording `pkill` | a healthy retry is left alone, so is a job whose later routes are shorter than its first (with the real `sensor_stager.py`), and one whose frames wait on the node because the dataset disk is full; a stalled attempt is still recycled; of two jobs marked as running the one that started last is watched |
| `test_server_pool.py` | `carla_server_manager.py` with a stand-in container runtime | device selection and device lists that do not cover the node's workers, the driver-library bind, the per-GPU `HOME` check, a failed `--home` boot repeated with the previous launch, forced restarts, stopping servers that have clients, reporting a server that an earlier run still uses |
| `test_cli_safety.py` | `continuous_cli.py` with real child processes and a stand-in `scancel`/`sbatch` | which campaign the tools address, what `stop` signals and cancels, `start` with filters on an existing queue or beside a coordinator that runs or is shutting down, `stop` while `start` waits, which queue the example job script uses, `retry` with and without a limit |
| `test_campaign_scope.py` | the scheduler, the harvest and the report tools | results of an earlier campaign in the same dataset directory are left out after a `reset`; for a queue without a campaign id, by the time they were written, in both directory layouts; a result file from before attempts had ids is compared with the attempt of its time, also after its job has been run again or taken again without starting; `reset` keeps the queue and the archive it replaces, and a kept queue's results can still be checked after the next queue's jobs moved its directories aside |
| `test_episode_accounting.py` | the scheduler, the harvest and the report tools | saved routes survive retries, worker deaths and failed writes; the harvest and the outcome tables count each route of a job once over all its attempts, and prefer a route that was driven to a setup error or a simulator crash |
| `test_storage_errors.py` | the agent wrapper and the scheduler | a failed sensor write does not end the drive and is recorded as a `storage` failure, also when the worker was gone by the time the evaluation finished, or when the drive was killed while no shard could be written; it is charged to the attempt and the node it belongs to and does not hide a dead server |
| `test_model_release.py` | the agent wrapper and the evaluator's per-route loop with stand-ins for CARLA | a finished route's agent and model are no longer referenced |
| `test_lock_overlap.py` | the scheduler lock with real processes, `tools/fs_lock_selftest.py` | two holders inside the lock are recorded and stop the run, contention on a working lock is not taken for an overlap, state writes on a filesystem without `fsync`, the optional pause after taking the lock, the self-test reports missing updates, stale reads and whether the lock passed between hosts |
| `test_fs_preflight.py` | `tools/fs_preflight.py` with a stand-in `srun` that starts every node's tasks on this host, the scheduler, a generated job script | the check a multi-node job makes of the shared filesystem before it starts: what it concludes from a measurement (clean, stale reads, a lock that does not exclude, nothing), the pause it stores for stale reads and tries in a second run, that only one exit status of a strict check stops a job and no fault of the check does, that the scheduler takes the stored pause and `status` reports it |
| `test_health_status.py` | `carla_health_manager.py` | workers that paused or stopped stay visible in the health table |
| `test_policy.py` | the agent wrapper and the pipelines' planning and control steps with stand-ins for the networks and for torch | each agent uses its own controller settings and its own rule for throttle and brake; TCP recognises turns; LAV's network gets the route target in front of the car and the command of a turn until the turn ends; what TCP, CILRS and LAV do on the first tick; InterFuser's held controls and its pictures; the points and the pose LAV works with |
| `test_collection.py` | the agent wrapper, the Leaderboard's sensor setup and `sensor_stager.py` | which LiDAR reaches the simulator, with and without settings in the YAML; frames survive a failed shard write; only frames that were saved are counted |
| `test_analysis.py` | the analysis tools on made-up campaigns | the failure model tells an effect of darkness from the general failure rate, and its comparison predicts that rate; infraction rates, boot counts and route geometry |

Of the 355 tests added on 2026-12-22 (here and in `test_pipeline_engine.py` and
`test_config_schema.py`), 307 fail on the code as it was before the fixes, 7 cannot be collected
there because they import a function that did not exist, and 41 pass on both: those check
behaviour that was meant to stay the same, or something the earlier code could not get wrong
(a job script without a filesystem check is not stopped by one). Of the 88 added on 2026-12-23, 69
fail on the code as it was before that day's fixes (10 of them because it lacks a function they use)
and 19 pass on both.

**Python versions.** The whole suite was run with Python 3.13. Many files in `tests/audit/`
use parenthesised `with` blocks, which Python 3.8 does not support (those tests fail there with
`AttributeError: __enter__`), so run the suite with a newer Python than the one the code itself
needs. The code that runs inside the container (`consolidated_agent.py`, `pipeline_engine.py`,
`pipeline_modules.py`, `sensor_stager.py`, `leaderboard_evaluator.py`) has to work on the
container's Python 3.7: the tests that exercise it (`test_pipeline_engine.py`,
`test_sensor_stager.py`, `test_config_schema.py`, `audit/test_model_release.py`,
`audit/test_policy.py`, `audit/test_collection.py` and the agent half of
`audit/test_storage_errors.py`) were also run with Python 3.7.12 and pass there.

### What the tests cannot show

The stand-ins behave the way the code expects the real programs to behave. Whether the real
ones do is only settled on a cluster:

- **Per-GPU `HOME`.** Whether the site's container runtime permits `--home <dir>:/carla_home`.
  The launcher checks this itself before launching a server and falls back if not, so a refusal
  costs nothing new, but the servers then still share the host home. Check without a GPU:
  `singularity exec --home /tmp:/carla_home "$CARLA_SIF" sh -c 'echo $HOME'` should print
  `/carla_home`. Whether CARLA boots with `--home` needs a GPU. No server has been started
  that way, which is why a boot that fails with it is repeated with the previous launch.
- **Model memory.** That GPU memory really stops growing from route to route. The tests show
  that the Python objects are released; what the CUDA allocator and the driver then return is
  only visible in a GPU memory trace of a multi-route job.
- **Locks across nodes.** That `flock` on the state directory's filesystem is exclusive between
  nodes, and that a file replaced on one node is what another node reads next. Run
  `tools/fs_lock_selftest.py` on two nodes (see `examples/CLUSTER_SETUP.md`). The same holds
  for `STATE_FS_SETTLE_SEC`: the tests show that the pause is taken, not that it is long enough
  for a given filesystem, which the self-test measures with `FS_SELFTEST_SETTLE_SEC`.
- **The check at the start of a multi-node job.** `tools/fs_preflight.py` has only run against
  a stand-in for `srun` that starts every node's tasks on one host, where the lock works and
  no read is stale; the other verdicts are tested on prepared measurements. What it reports
  from real nodes, whether the tasks' reports come back intact through the real `srun`, and
  how `srun` ends a step that is stopped after a time-out are only seen in the first
  multi-node job: read the `[fs-check]` lines at the top of its output file.
- **Replacing a hung server.** `ensure --force` is tested against a stand-in. Whether a server
  that is really hung can be killed is a separate matter: a process in uninterruptible I/O wait
  cannot, and that case still ends with the GPU parked.
- **Ending an allocation.** That SLURM ends a multi-node job step the way the coordinator
  expects when every node's coordinator exits after its workers stopped.
- **`scancel` output.** `stop` treats a job as already over when `scancel` reports an invalid or
  completed job id. The wording was not checked against the cluster's Slurm version; with a
  different wording `stop` reports an error for such a job and still cancels the others.
- **How the agents drive.** The changes to LAV, TCP, CILRS and the LiDAR were checked against the
  original agents' code with made-up network output. What they do to the scores only new runs show.
- **A full dataset disk.** Tried on a small RAM disk, not with a project quota or on a shared
  filesystem.
- **Waiting for an earlier evaluation.** The scheduler finds it in the host's process list. The tests
  use a stand-in process there, not an evaluator inside a real container.
- **Node-local storage note.** The agent writes a second copy of its storage-error note to the
  sensor staging root (`/dev/shm` by default) in case the copy next to the data cannot be
  written either. The scheduler reads it on the host, which only works if the container and the
  host see the same directory there.

## Tier 2 — heavy, in-container (`heavy` marker, excluded by default)

Each agent's YAML goes through setup and at least one full inference tick with synthetic
sensor packets and a route plan. The test advances past warm-up and checks steering,
throttle and brake, exercising models that load their weights on the first forward pass.
It requires the configured weights, model dependencies and a CUDA GPU. Missing weight
files on a GPU fail the test.

```bash
singularity exec --nv carla_official.sif bash -lc \
  'cd /workspace && PYTHONPATH=leaderboard pytest -m heavy tests/'
```

Off-cluster it auto-skips (numpy/torch absent), so it never burdens the login node.
A permissive mock `carla` (see `_mock_carla.py`) is installed automatically when
the real egg isn't importable.
