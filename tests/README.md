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

`test_unpack_shards.py` checks that `tools/unpack_shards.py` gives back every frame, or refuses: it
overwrites no file, deletes no shard that it could not unpack whole, and leaves out a speed that was read
before the first tick of its route.

`test_figures.py` draws every figure of `genfig.py` and `topo_map.py` from a small made-up campaign and
checks the numbers in it. It needs matplotlib, pandas and Pillow, like the scripts, and is skipped where
they are missing.

`test_original_agents.py` gives the original TCP, InterFuser and LAV agents and their pipelines the
same synthetic drive and compares, tick by tick, every network input and every control. The networks
are stand-ins, so it needs neither weights nor a GPU nor CARLA, but it needs torch, torchvision and
OpenCV and is skipped where they are missing. It also builds the real networks of all six agents and
checks that none of them asks the internet for weights. Run it in the container after every change to
`tcp.yaml`, `interfuser.yaml`, `lav.yaml` or `pipeline_modules.py` (about half a minute): take the
command of tier 2 below with `tests/test_original_agents.py` in place of `-m heavy tests/`.

## Scheduler, launcher and command-line checks (`tests/audit/`)

Also tier 1: `pytest` runs them by default, and they need neither CARLA nor SLURM nor a GPU.
Tests of the agents' code need numpy, a few also Pillow or `ffmpeg`, and are skipped where these are
missing. Where a shell script is under test, the real script runs in a temporary project directory with
stand-ins for the programs it calls. Settings that are exported in your shell do not reach these tests.

If you name single files on the command line, group those of `tests/` and those of `tests/audit/`:
pytest 9.1 loses the fixtures of `tests/audit/conftest.py` when the two are named alternately
(`fixture 'manager' not found`). Versions 7.4 to 8.4 do not.

| File | What it runs | What it checks |
|---|---|---|
| `test_failure_handling.py` | the scheduler with a stand-in evaluator | how an attempt's exit and route records map to a `failure_kind`, which kinds are retried, attempts handed back unspent, a job that did not start on one GPU is left to the others while they are at work, restart requests after a simulator failure, but not for a map that is missing, an agent that cannot drive does not get turn after turn while other agents have jobs, jobs of dead workers are taken back also while all others are held, a route file that is gone does not stop the rest of an older queue, `retry` after an outage |
| `test_run_faults.py` | `manage_continuous.py run` when something around the evaluation fails | a job that is still held elsewhere, an evaluator that dies after its last route, one that cannot be launched, the order of the log, a full dataset or log disk, a queue that cannot be read for a moment, a setting that is not a number |
| `test_busy_server.py` | the scheduler with real worker and evaluator processes | an evaluation that outlived its worker: no second one is started on its CARLA server, its job is settled before the next starts, the time limit it was started with still ends it, also if it hangs in its container start, other campaigns' evaluations are waited for and never ended, also while they are only starting; an evaluator that ignores the first signal ends with its job, and so does one whose CARLA server has crashed; of two workers at one server one takes a job |
| `test_worker_loop.py` | `persistent_carla_worker.sh` with a scripted scheduler | pausing and stopping after jobs that failed fast or never drove, but not after those whose map is missing, trying now and then if the server is gone each time, forced server replacement on a restart flag but not under an earlier run's drive, what a parked GPU reports, going on when the worker cannot write its log, the halt on a recorded lock overlap |
| `test_coordinator.py` | `continuous_collection_persistent.sh` and `launch_metrics_daemon.sh` with stand-in workers | cleanup on exit and on signals, what it tells `start` when it is ready and when it is ending, job markers, ending the run when no worker is left, no GPU gets a server, nothing moves any more or the queue stays unreadable, but not after a standstill of the node or for a single GPU whose servers die; everything that a run starts carries its name; a run that was started by hand inside a job, a second run that leaves the first alone |
| `test_watchdog.py` | `carla_watchdog.sh` with stand-in evaluations | a healthy retry is left alone, so is a job whose later routes are shorter than its first (with the real `sensor_stager.py`), and one whose frames wait on the node because the dataset disk is full; a stalled attempt is still recycled, with the new server requested before the evaluation is ended, and nothing else on its port is ended; of two jobs marked as running the one that started last is watched, in the directory that the scheduler uses |
| `test_server_pool.py` | `carla_server_manager.py` with a stand-in container runtime | device selection and device lists that do not cover the node's workers, the driver-library bind, the per-GPU `HOME` check, a failed `--home` boot repeated with the previous launch, forced restarts, stopping servers that have clients, reporting a server that an earlier run still uses, stopping those of an earlier run with other ports, leaving the servers and evaluations of other campaigns, other nodes and unknown programs alone, also where this campaign had a server before, ending the workers of a coordinator that is gone, looking at a port without connecting to it, the directories the evaluator writes to are bound into its container |
| `test_cli_safety.py` | `continuous_cli.py` with real child processes and a stand-in `scancel`/`sbatch` | which campaign the tools address, what `stop` signals and cancels, that it spares the session in which a local run was started and leaves what still records a job, that another `stop` ends what is idle by then, and that it does not claim to have cancelled a job that was over, `start` with filters on an existing queue, on damaged records or beside a coordinator that runs or is shutting down, `stop` while `start` waits, settings and scheduler options that `start` refuses, passes on or keeps from the new job, the ports of a job, which queue the example job script uses, the number of GPUs of a local run, `retry` with and without a limit, names that do not exist, commands without a queue or with a damaged file, the log of a job in the logs of all workers |
| `test_campaign_scope.py` | the scheduler, the harvest and the report tools | results of an earlier campaign in the same dataset directory are left out after a `reset`; for a queue without a campaign id, by the time they were written, in both directory layouts; a result file from before attempts had ids is compared with the attempt of its time, also after its job has been run again or taken again without starting; `reset` keeps the queue and the archive it replaces, and a kept queue's results can still be checked after the next queue's jobs moved its directories aside |
| `test_episode_accounting.py` | the scheduler, the harvest and the report tools | saved routes survive retries, worker deaths and failed writes; the harvest and the outcome tables count each route of a job once over all its attempts: the first attempt that drove it, or the last one where none did |
| `test_failure_attribution.py` | the evaluator's own loop and the scheduler | a world that stalls and an agent that raises an error are told apart, a missing map, a town without its roads, a full disk and a crash as well, and a full log disk is blamed on neither; the world left by a killed evaluation is set free first; an evaluator that cannot start shows only the reason; the log shows each line at once |
| `test_recovery_boundaries.py`, `test_operations.py` | the scheduler, the launcher scripts and the report tools where more than one file or process is involved | a write that is lost between two files, weight downloads from a local mirror, node ranges, servers started at the same time, a server that cannot be ended |
| `test_storage_errors.py` | the agent wrapper and the scheduler | a failed sensor write does not end the drive and is recorded as a `storage` failure, also when the worker was gone by the time the evaluation finished, or when the drive was killed while no shard could be written; it is charged to the attempt and the node it belongs to, does not hide a dead server and does not replace a sound one; frames cut short by a full disk are noticed, and those kept on the node make room when it is needed |
| `test_model_release.py` | the agent wrapper and the evaluator's per-route loop with stand-ins for CARLA | a finished route's agent and model are no longer referenced |
| `test_lock_overlap.py` | the scheduler lock with real processes, `tools/fs_lock_selftest.py` | two holders inside the lock are recorded and stop the run, contention on a working lock is not taken for an overlap, state writes on a filesystem without `fsync`, the optional pause after taking the lock, the self-test reports missing updates, stale reads and whether the lock passed between hosts |
| `test_fs_preflight.py` | `tools/fs_preflight.py` with a stand-in `srun` that starts every node's tasks on this host, the scheduler, a generated job script | the check a multi-node job makes of the shared filesystem before it starts: what it concludes from a measurement (clean, stale reads, a lock that does not exclude, nothing), the pause it stores for stale reads and tries in a second run, that only one exit status of a strict check stops a job and no fault of the check does, that the scheduler takes the stored pause and `status` reports it |
| `test_health_status.py` | `carla_health_manager.py` | workers that paused or stopped stay visible in the health table, and the ones that are back or belong to another job do not |
| `test_policy.py` | the agent wrapper and the pipelines' planning and control steps with stand-ins for the networks and for torch | each agent uses its own controller settings and its own rule for throttle and brake; TCP recognises turns; LAV's network gets the route target in front of the car and the command of a turn until the turn ends; what TCP, CILRS and LAV do on the first tick; InterFuser's held controls and its pictures; the points and the pose LAV works with; a control that is not a number brakes |
| `test_agent_setup.py` | the agent wrapper with made-up agents, extensions and checkpoints | a checkpoint that does not fit is reported or refused, mistakes in an agent's class or in an extension are reported as what they are, the summary beside the data counts every route of a job |
| `test_collection.py` | the agent wrapper, the Leaderboard's sensor setup and `sensor_stager.py` | which LiDAR reaches the simulator, with and without settings in the YAML; every tick has its own speed, also from the second route of a file on; frames survive a failed shard write; only frames that were saved are counted; sensors that cannot be built are refused before the drive |
| `test_analysis.py` | the analysis tools on made-up campaigns | the failure model tells an effect of darkness from the general failure rate, and its comparison predicts that rate; p-values of the difficulty score count route files, not routes; infraction rates, boot counts and route geometry; the weather table against CARLA's own presets (where CARLA's Python module is installed) |
| `test_tool_inputs.py` | every analysis tool over the files of a finished campaign | with any one path mistyped, a tool ends with an error and leaves the files of an earlier run as they were; the statistics do not depend on the directory in which a tool is started; the route table can use the road networks in CARLA's image |
| `test_metrics_files.py` | the metrics daemon's writer and the tools that read its files | files that are continued in a new one lose no sample and none is read twice |
| `test_portable_bundle.py` | `examples/run_cluster.sh` | `setup` fetches missing weights, options reach `start`, a bundle is called ready only if every part of it could be made |
| `test_helper_scripts.py` | the weight downloads, the SLURM stand-ins, `ref.sh`, `list_limited.sh`, `make_timelapses.sh`, `tools/generate_scenarios.py` and the tools that take routes from a simulator | a download that breaks off is not installed, the stand-ins take the launcher's options, `ref.sh` deletes nothing under a run, touches no other campaign and does not wait for the job it is typed in, the three tools do what they say |

Of the 355 tests added on 2026-12-22 (here and in `test_pipeline_engine.py` and
`test_config_schema.py`), 307 fail on the code as it was before the fixes, 7 cannot be collected
there because they import a function that did not exist, and 41 pass on both: those check
behaviour that was meant to stay the same, or something the earlier code could not get wrong
(a job script without a filesystem check is not stopped by one). Of the 88 added on 2026-12-23, 69
fail on the code as it was before that day's fixes (10 of them because it lacks a function they use)
and 19 pass on both. From 2026-12-24 to 2026-12-26 the suite grew from 549 tests to 1,021, of which 478 fail on
the code as it was before those fixes, 71 of them because it lacks something they use. `test_figures.py` (14
tests) and `test_original_agents.py` (11) come on top; both were run with the packages they need.

**Python versions.** The whole suite was run with Python 3.13. Many files in `tests/audit/`
use parenthesised `with` blocks, which Python 3.8 does not support (those tests fail there with
`AttributeError: __enter__`), so run the suite with a newer Python than the one the code itself
needs. With the tests rewritten in older syntax, the whole suite passes on Python 3.8.20 as well. The code
that runs inside the container (`consolidated_agent.py`, `pipeline_engine.py`, `pipeline_modules.py`,
`sensor_stager.py`, `leaderboard_evaluator.py`) has to work on the container's Python 3.7: the tests that
exercise it (`test_pipeline_engine.py`, `test_sensor_stager.py`, `test_config_schema.py` and, in
`tests/audit/`, `test_model_release.py`, `test_policy.py`, `test_collection.py`, `test_agent_setup.py`,
`test_failure_attribution.py` and `test_storage_errors.py`) pass on Python 3.7.12.

### Tried with the real programs

The stand-ins behave the way the code expects the real programs to behave. On 2026-12-24 the pipeline also
ran with the real ones: CARLA 0.9.10.1 from its official image, SLURM 23.11.4 and Apptainer 1.6.1, on one
computer that played a cluster of two nodes with two GPUs each. It has no GPU. In the runs of the scheduler
CARLA therefore ran without graphics (`CARLA_RENDER_FLAG=-nullrhi`), and a small agent without cameras drove,
by GPS, compass, speed and LiDAR.

- **Whole campaigns**, on one node (12 jobs, 20 routes) and on two, with the check of the shared filesystem
  at the start. Every job completed in one attempt, and each run ended by itself. The result tools agreed with
  each other and with the records of the simulator.
- **Ways to start and to stop:** `start --slurm` from the login node and from inside an interactive job,
  `start --local`, `stop` and `stop --force` in mid-drive, both scripts in `examples/`, and a batch job that
  SLURM put back in its queue. Interrupted jobs were driven again and completed.
- **Failures:** agents that crash, stand still, stall or are too slow, an evaluation that was killed, a
  coordinator that was killed, a CARLA server that was killed in mid-drive, towns without a map, and a
  dataset disk of 1 MB. Each was recorded as the README says, and the next jobs ran.
- **A town without its roads:** a server that had Town03's level file from `carla_maps/` but not its road
  meshes. Both jobs ended as `map` after one attempt; the car had fallen 11.9 m below the road network. With
  the whole town unpacked as the README describes, `retry` completed them. At the 398 places in Towns 1 to 5
  where a route starts, the road was at most 0.25 m from the height that the check expects.
- **A town that crashes the simulator** (2026-12-26): each of the Towns 1 to 5 with its files in `Maps`, but
  without the other files that only this town uses. Four loaded. Town03 crashed the simulator, for lack of the mesh
  of a traffic light; without that one file it did so every time, and with it never. The job ended as
  `simulator` 31 s after its start, and the worker replaced the server.

**The six agents.** CARLA also drew camera pictures, on the processor (Mesa's Vulkan driver for it), at one
to four seconds a tick. Each agent drove with its own YAML file and its real networks in Town02: NEAT and
CILRS with their released weights on routes of the July sweep, the others through a left and a right turn.
Of these, only LAV had some released weights, for its segmentation and its brake. The other networks had
random weights: they ran on every tick, but their answer was replaced by the path of the route.

- **Inputs:** on every tick the agents got the position within about 1 cm of the car's own (LAV, which reckons
  with another earth radius, within 29 cm), the compass within 3.5°, the speed of that tick, and the targets and
  commands of the route. Roach gets the next route point as seen from the car instead of a position; that was
  within 0.6 m. The pictures, points, GPS and compass values in the shards were those of the same tick, on the
  second route as well. The classes that LAV paints on its LiDAR points fitted the vehicles around it.
- **Driving:** TCP, InterFuser, LAV and Roach completed both turns, at most 1.1 m beside the path (Roach 1.8 m,
  after a collision). LAV's brake stopped the car at a red light and let it go when the light turned green. The
  path that replaced the other answers knows nothing of lights and cars: on the right turn TCP, InterFuser and
  Roach ran a red light, and on the left one Roach hit a car.
- **Three routes of the July sweep** (weather 0) ended as they did then. In `routes_town02_tiny.xml` CILRS got
  100.0 on route 3 and 89.0 on route 5, where it drives straight on instead of turning. NEAT got 100.0 on
  route 0 of `routes_town02_illum.xml`, on which it waited at a red light. That takes the campaign's drawing
  quality: with `CARLA_QUALITY=Low`, which the other four drove with to save time, CILRS did not set off on
  route 3.

Several faults showed only here: speeds that reached the agent one tick late, a server that took up more and
more memory after a killed evaluation, servers that crashed when their port was looked at, evaluations that
waited 10 minutes for a dead server, and missing maps and full disks that were taken for crashes. All are
fixed and have tests with stand-ins now.

### What the tests cannot show

What needs a GPU, a real cluster or its filesystem is still open:

- **Graphics.** The crashes at the creation of the graphics context have no counterpart in a simulator
  without graphics. The pictures that the processor drew, with roads that are almost white, were not compared
  with those of a GPU.
- **Per-GPU `HOME`.** Whether the site's container runtime permits `--home <dir>:/carla_home`.
  Apptainer 1.6.1 does, and CARLA starts with it. The launcher checks this itself before launching a server
  and falls back if not, so a refusal costs nothing new, but the servers then still share the host home.
  Check without a GPU: `singularity exec --home /tmp:/carla_home "$CARLA_SIF" sh -c 'echo $HOME'` should
  print `/carla_home`.
- **Model memory.** That GPU memory really stops growing from route to route. The tests show
  that the Python objects are released; what the CUDA allocator and the driver then return is
  only visible in a GPU memory trace of a multi-route job.
- **Locks across nodes.** That `flock` on the state directory's filesystem is exclusive between
  nodes, and that a file replaced on one node is what another node reads next. Run
  `tools/fs_lock_selftest.py` on two nodes (see `examples/CLUSTER_SETUP.md`). The same holds
  for `STATE_FS_SETTLE_SEC`: the tests show that the pause is taken, not that it is long enough
  for a given filesystem, which the self-test measures with `FS_SELFTEST_SETTLE_SEC`.
- **The check at the start of a multi-node job.** With the real `srun` it ran on two simulated nodes that
  share one disk, where the lock works and no read is stale; the other verdicts are tested on prepared
  measurements. What it reports from your filesystem, and how `srun` ends a step that is stopped after a
  time-out, are only seen in the first multi-node job: read the `[fs-check]` lines at the top of its
  output file.
- **Replacing a hung server.** `ensure --force` is tested against a stand-in. Whether a server
  that is really hung can be killed is a separate matter: a process in uninterruptible I/O wait
  cannot, and that case still ends with the GPU parked.
- **Other versions of SLURM.** `stop` asks `squeue` whether a job still runs, and treats it as over when
  `scancel` reports an invalid or completed job id. Version 23.11.4 answers as expected. Where the wording is
  different, `stop` reports an error for such a job and still cancels the others.
- **How the agents drive.** The changes to TCP, InterFuser and LAV were checked against the original
  agents' code on synthetic drives with made-up network output (`test_original_agents.py`), those to CILRS
  and the LiDAR's settings by reading it. The drives in the simulator (above) show that each agent gets the
  right inputs and that the car follows its answer, not how well TCP, InterFuser, LAV and Roach drive with
  their own weights. What the changes do to the scores only new runs show. InterFuser's strict loading was
  tried with a checkpoint made from its network, not with the released file.
- **A full dataset disk.** Tried on a small RAM disk, not with a project quota or on a shared
  filesystem.
- **Containers that hide things.** The scheduler finds an earlier evaluation in the host's process list, and
  reads the agent's second storage-error note from the sensor staging root (`/dev/shm` by default) on the
  host. Both work with Apptainer 1.6.1. They would not if a site ran its containers with a process list or a
  `/dev/shm` of their own.

## Tier 2 — heavy, in-container (`heavy` marker, excluded by default)

Each agent's YAML goes through setup and at least one full inference tick with synthetic
sensor packets and a route plan (`test_agent_pipelines.py`). The test advances past warm-up and checks steering,
throttle and brake, exercising models that load their weights on the first forward pass.
It requires the configured weights, model dependencies and a CUDA GPU. Missing weight
files on a GPU fail the test.

The first command is needed once: none of the image definitions installs pytest. Start both in the
project directory:

```bash
singularity exec -B "$PWD":/workspace carla_official.sif \
  python3 -m pip install --target /workspace/.container_pytest pytest

singularity exec --nv -B "$PWD":/workspace carla_official.sif bash -lc \
  'cd /workspace && PYTHONPATH="/workspace/.container_pytest:$PYTHONPATH" python3 -m pytest -m heavy tests/'
```

Keep the container's `PYTHONPATH`: LAV's route planner needs CARLA's Python modules, which are on it.

Off-cluster it auto-skips (numpy/torch absent), so it never burdens the login node.
A permissive mock `carla` (see `_mock_carla.py`) is installed automatically when
the real egg isn't importable.
