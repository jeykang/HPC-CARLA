#!/usr/bin/env bash
# Starts over on our two nodes: ends the current run, DELETES logs/ and dataset/, and starts a new one.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# The campaign of this checkout, not one that the shell has selected: its results would be deleted
# under it, and the other one ended.
unset PROJECT_ROOT STATE_DIR LOG_DIR DATASET_DIR

#disable metrics
export HPC_CARLA_SERVER_METRICS=0 HPC_CARLA_WRITE_RUN_META=0 HPC_CARLA_WRITE_STATIC_INFO=0 HPC_CARLA_DISABLE_METRICS_DAEMON=1

# Nothing is deleted under a run that could not be stopped, or that is still shutting down.
jobs=$({ ls collection_state/slurm_jobs 2>/dev/null || true; } | cut -d. -f1 | sort -u | paste -sd, -)
python3 continuous_cli.py stop --force
while [ -n "$jobs" ]; do
  if left=$(squeue -h -j "$jobs" 2>&1); then
    [ -n "$left" ] || break
  elif [[ "$left" == *"Invalid job id"* ]]; then
    break    # it ended so long ago that SLURM has forgotten it
  fi
  printf 'Waiting for SLURM job(s) %s to end:\n%s\n' "$jobs" "$left"
  sleep 5
done

# Fails while an evaluation still runs anywhere.
python3 continuous_cli.py reset

rm -rf logs dataset

python3 continuous_cli.py start --slurm \
  --slurm-nodelist=hpc-pr-a-pod09,hpc-pr-a-pod17 \
  --slurm-nodes=2 --slurm-gpus=8 --slurm-time=336:00:00
