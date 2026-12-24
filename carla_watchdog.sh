#!/usr/bin/env bash
# Per-GPU progress watchdog for persistent CARLA collection.
#
# Why this exists:
#   CARLA 0.9.10 servers can occasionally hang (for example during world
#   reloads on large maps) while the Leaderboard's own per-route timeout has
#   not yet fired. When that happens the worker stays blocked inside
#   `manage_continuous.py run` and no sensor data is written, so the GPU sits
#   idle until walltime. There was previously no automatic recovery for this.
#
# What it does:
#   Monitors whether new sensor data is still being written for the job that is
#   currently running on THIS GPU, to its dataset directory or to its stage on
#   this node (sensor_stager.py), or the agent notes that it could not write any
#   (consolidated_agent.py). If neither happens for WATCHDOG_STALL
#   seconds, it writes the restart flag that persistent_carla_worker.sh
#   already consumes and kills the stuck evaluation. The worker then brings
#   up a fresh server and moves on.
#
# Why "data growth" instead of log timestamps:
#   Long routes on big maps can be quiet in the logs for minutes while still
#   progressing, so a log-mtime check produces false positives and kills
#   healthy jobs. New frames on disk are a reliable signal that collection is
#   actually advancing.
set -uo pipefail

GPU_ID=${GPU_ID:?GPU_ID must be set (0..GPUS_PER_NODE-1)}
NODE_NAME=${SLURMD_NODENAME:-$(hostname)}
PROJECT_ROOT=${PROJECT_ROOT:-$(pwd)}
STATE_DIR=${STATE_DIR:-$PROJECT_ROOT/collection_state}
DATASET_DIR=${DATASET_DIR:-$PROJECT_ROOT/dataset}
LOG_DIR=${LOG_DIR:-$PROJECT_ROOT/logs}
QUEUE_FILE="$STATE_DIR/job_queue.json"

PORT_SPACING=${PORT_SPACING:-100}
BASE_RPC_PORT=${BASE_RPC_PORT:-2000}
RPC_PORT=$(( BASE_RPC_PORT + PORT_SPACING * GPU_ID ))

# Tunables (env-overridable)
WATCHDOG_INTERVAL=${WATCHDOG_INTERVAL:-120}   # seconds between checks
WATCHDOG_STALL=${WATCHDOG_STALL:-900}         # no new data for this long => stuck
WATCHDOG_COOLDOWN=${WATCHDOG_COOLDOWN:-90}    # pause after a restart

mkdir -p "$STATE_DIR/restart" "$LOG_DIR"
log="$LOG_DIR/watchdog_${NODE_NAME}_gpu${GPU_ID}.log"

# The stall signal is new sensor files appearing in the job dir. With data
# collection switched off (same env switches consolidated_agent.py honours) a
# healthy job writes nothing but its in-place results.json, so every job would
# look stalled and be killed after WATCHDOG_STALL seconds. Stand down instead.
# (A per-agent YAML `collect_data: false` is not visible from here; run with
# WATCHDOG_ENABLED=0 in that case.)
_falsy() { case "${1,,}" in 0|false|no|n|off) return 0 ;; *) return 1 ;; esac; }
_truthy() { case "${1,,}" in 1|true|yes|y|on) return 0 ;; *) return 1 ;; esac; }
collect_off=0
if _truthy "${DISABLE_DATA_COLLECTION:-}"; then
  collect_off=1
elif _falsy "${HPC_CARLA_COLLECT_DATA:-}"; then
  collect_off=1
elif ! _truthy "${HPC_CARLA_COLLECT_DATA:-}" && _falsy "${COLLECT_DATA:-}"; then
  collect_off=1
fi
if (( collect_off )); then
  echo "[watchdog] node=$NODE_NAME gpu=$GPU_ID: data collection is disabled, so there is no on-disk progress signal; watchdog not started" | tee -a "$log"
  exit 0
fi

# Print "<SAVE_PATH><TAB><attempt id>" of the job currently running on THIS
# node+GPU, or nothing. A job whose worker died can still be listed as running
# next to the current one, which is the one that started last. Path layout
# mirrors manage_continuous.py:
#   <DATASET>/<agent>/weather_<w>/map_<NN>/<route_stem>[_rep<NN>]
_current_job() {
  python3 - "$QUEUE_FILE" "$NODE_NAME" "$GPU_ID" "$DATASET_DIR" <<'PY'
import json, sys, os
qf, node, gpu, ds = sys.argv[1:]
try:
    q = json.load(open(qf))
except Exception:
    sys.exit(0)
mine = [j for j in q.get('jobs', []) if j.get('status') == 'running'
        and str(j.get('node')) == node and str(j.get('gpu')) == str(gpu)]
for j in sorted(mine, key=lambda j: str(j.get('start_time') or ''))[-1:]:
    agent = str(j.get('agent', ''))
    route = str(j.get('route', ''))
    stem = os.path.splitext(os.path.basename(route))[0]
    try:    wlabel = "weather_%d" % int(j.get('weather', 0))
    except Exception: wlabel = "weather_%s" % j.get('weather', 0)
    try:    mlabel = "map_%02d" % int(j.get('town'))
    except Exception: mlabel = "map_%s" % (j.get('town') or 'unknown')
    path = os.path.join(ds, agent, wlabel, mlabel, stem)
    if j.get('repeat') is not None:      # repeat-variance jobs get a suffixed dir
        try:    path = "%s_rep%02d" % (path, int(j['repeat']))
        except Exception: pass
    print("%s\t%s" % (path, j.get('attempt_id') or ''))
PY
}

STAGE_ROOT=${HPC_CARLA_STAGE_ROOT:-/dev/shm/hpc_carla_stage_$(id -u)}      # as node_stage_root() has it

# What changes for as long as a job drives: the number of its files, and the time of
# the agent's last note about a failed write. The frames that wait on the node to be
# packed into a shard belong to the job, and with a full disk there may be nothing but
# the notes. That is a storage failure and not a stalled drive.
_progress() {
  local name       # as _safe_name() in leaderboard/team_code/sensor_stager.py gives it
  name=$(sed 's#^/*##; s#/*$##; s#/#__#g; s# #_#g' <<<"$1")
  echo "$(find "$1" "$STAGE_ROOT/$name" -type f 2>/dev/null | wc -l)" \
       "$(stat -c %Y "$STAGE_ROOT/.storage_errors/$name.json" 2>/dev/null)"
}

echo "[watchdog] start node=$NODE_NAME gpu=$GPU_ID rpc=$RPC_PORT interval=${WATCHDOG_INTERVAL}s stall=${WATCHDOG_STALL}s" | tee -a "$log"

cur=""; cur_attempt=""; last_seen=""; last_change=$(date +%s)
while true; do
  sleep "$WATCHDOG_INTERVAL"
  info="$(_current_job)"
  sp="${info%%$'\t'*}"
  attempt=""
  if [[ "$info" == *$'\t'* ]]; then attempt="${info#*$'\t'}"; fi
  now=$(date +%s)

  # No job running on this GPU -> nothing to watch.
  if [[ -z "$sp" ]]; then cur=""; cur_attempt=""; last_change=$now; continue; fi

  # New job, or a new attempt of the same job -> reset progress tracking. A
  # retried job reuses its directory: the previous attempt's output is moved
  # away and the count starts again from almost nothing, so comparing against
  # the old attempt's count would read a healthy re-run as a stall.
  if [[ "$sp" != "$cur" || "$attempt" != "$cur_attempt" ]]; then
    cur="$sp"; cur_attempt="$attempt"; last_seen=$(_progress "$sp"); last_change=$now; continue
  fi

  # Any change is activity, a drop included (the directory was replaced).
  seen=$(_progress "$sp")
  if [[ "$seen" != "$last_seen" ]]; then
    last_seen=$seen; last_change=$now; continue
  fi

  # No new data since last_change.
  age=$(( now - last_change ))
  if (( age > WATCHDOG_STALL )); then
    echo "[watchdog] $(date -u +%FT%TZ) STALL: no new data for ${age}s on gpu${GPU_ID} (job dir: $sp) -> restarting CARLA" | tee -a "$log"
    # The flag makes the worker replace the server even if its port still answers
    # (ensure --force); its text is the reason logged. It has to be there when the
    # worker's `manage_continuous.py run` returns.
    echo "watchdog: no new data for ${age}s" > "$STATE_DIR/restart/${NODE_NAME}_gpu${GPU_ID}.restart" || true
    # Only the evaluation of this job is ended. The port does not say whose a process is:
    # another campaign can have it by now.
    python3 - "$PROJECT_ROOT" "$sp" <<'PY' 2>&1 | tee -a "$log"
import sys
sys.path.insert(0, sys.argv[1])
from hpc_metrics import evaluators_of, kill_evaluators
pids = sorted(evaluators_of(sys.argv[2]))
kill_evaluators(pids)
print("[watchdog] ended the evaluation, pid(s) %s" % pids if pids else "[watchdog] found no evaluation of this job")
PY
    last_change=$(date +%s)
    sleep "$WATCHDOG_COOLDOWN"
  fi
done
