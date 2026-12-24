#!/usr/bin/env bash
# Starts over on our two nodes: ends the current run, DELETES logs/ and dataset/, and starts a new one.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

#disable metrics
export HPC_CARLA_SERVER_METRICS=0 HPC_CARLA_WRITE_RUN_META=0 HPC_CARLA_WRITE_STATIC_INFO=0 HPC_CARLA_DISABLE_METRICS_DAEMON=1

# Nothing is deleted under a run that could not be stopped, or that is still shutting down.
jobs=$({ ls collection_state/slurm_jobs 2>/dev/null || true; } | cut -d. -f1 | sort -u | paste -sd, -)
python3 continuous_cli.py stop
while [ -n "$jobs" ] && [ -n "$(squeue -h -j "$jobs" 2>/dev/null)" ]; do sleep 5; done

rm -rf logs dataset

python3 continuous_cli.py reset

python3 continuous_cli.py start --slurm \
  --slurm-nodelist=hpc-pr-a-pod09,hpc-pr-a-pod17 \
  --slurm-nodes=2 --slurm-gpus=8 --slurm-time=336:00:00
