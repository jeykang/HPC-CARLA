#!/usr/bin/env bash
# launch_metrics_daemon.sh
set -euo pipefail
: "${PROJECT_ROOT:=$(pwd)}"
: "${STATE_DIR:=${PROJECT_ROOT}/collection_state}"

NODE=${SLURMD_NODENAME:-$(hostname)}
# One pid file per node: the state directory is shared by every node of the
# allocation, and a single file would only ever name the last daemon started.
# The coordinator uses it to stop this node's daemon when it exits.
PID_FILE="${STATE_DIR}/metrics_daemon_${NODE}.pid"

mkdir -p "${STATE_DIR}/metrics"

# Replace a daemon left on this node by an earlier run (one sampler per node;
# its log suffix would also still be the earlier job's).
if [[ -f "$PID_FILE" ]]; then
  old=$(cat "$PID_FILE" 2>/dev/null || true)
  if [[ "$old" =~ ^[0-9]+$ ]] && grep -qa "metrics_daemon.py" "/proc/$old/cmdline" 2>/dev/null; then
    echo "[metrics] stopping previous daemon on ${NODE} (pid $old)"
    kill "$old" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
fi

echo "[metrics] starting on node ${NODE}; state=${STATE_DIR}"
# Prefer python3 from host; fall back to env
# (the daemon reads METRICS_INTERVAL itself)
nohup python3 "${PROJECT_ROOT}/metrics_daemon.py" \
  --state-dir "${STATE_DIR}" --job-id "${SLURM_JOB_ID:-}" \
  >/dev/null 2>&1 &
echo $! > "$PID_FILE"
