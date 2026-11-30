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
