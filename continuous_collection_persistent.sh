#!/usr/bin/env bash
# Coordinator for persistent mode on a single node.
# Spawns one persistent_carla_worker.sh per local GPU and exits when the queue drains.
set -euo pipefail

: "${PROJECT_ROOT:?set PROJECT_ROOT}"
STATE_DIR=${STATE_DIR:-$PROJECT_ROOT/collection_state}
LOG_DIR=${LOG_DIR:-$PROJECT_ROOT/logs}
mkdir -p "$STATE_DIR/health" "$STATE_DIR/restart" "$STATE_DIR/slurm_jobs" "$STATE_DIR/gave_up" "$LOG_DIR"

PORT_SPACING=${PORT_SPACING:-100}
TM_OFFSET=${TM_OFFSET:-5000}
GPUS_PER_NODE=${GPUS_PER_NODE:-${LOCAL_GPUS:-8}}
NODE_NAME=${SLURMD_NODENAME:-$(hostname)}
NODE_ID=${SLURM_NODEID:-0}

# Derive per-node port base so nodes never collide.
BASE_RPC_PORT=${BASE_RPC_PORT:-$((2000 + NODE_ID * 1000))}

# Workers from overlapping allocations on the same node would share RPC ports.
# (`start --local` sets a time to wait for one that is shutting down.)
exec 9>"$STATE_DIR/coordinator_${NODE_NAME}.lock"
flock -n 9 || { (( ${COORDINATOR_LOCK_WAIT_SEC:-0} > 0 )) && flock -w "$COORDINATOR_LOCK_WAIT_SEC" 9; } \
  || { echo "A coordinator already owns $NODE_NAME" >&2; exit 1; }
# Written by the owner of the lock when it begins to shut down (see cleanup).
ENDING="$STATE_DIR/coordinator_${NODE_NAME}.ending"
rm -f "$ENDING"
echo "[coordinator] node=$NODE_NAME id=$NODE_ID gpus=$GPUS_PER_NODE base_rpc=$BASE_RPC_PORT"

clog="$LOG_DIR/coordinator_${NODE_NAME}.log"
# The run this coordinator belongs to: the SLURM job, or this node alone when
# started by hand (two such runs on different nodes are independent).
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  ALLOCATION=$SLURM_JOB_ID
  ALLOCATION_NODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-${NUM_NODES:-1}}}
else
  ALLOCATION="local-${NODE_NAME}"
  ALLOCATION_NODES=1
fi

# Every allocation that serves this campaign leaves a marker, so `stop` can
# cancel all of them; current_slurm_job.txt alone only names the latest one.
JOB_MARKER=""
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "$SLURM_JOB_ID" > "$STATE_DIR/current_slurm_job.txt" || true
  JOB_MARKER="$STATE_DIR/slurm_jobs/${SLURM_JOB_ID}.${NODE_NAME}"
  : > "$JOB_MARKER" || true
fi
GAVE_UP_MARKER="$STATE_DIR/gave_up/${ALLOCATION}.${NODE_NAME}"
rm -f "$GAVE_UP_MARKER"

# The scheduler writes this record when it finds its lock held by two processes
# at once (manage_continuous.py: _with_lock), which means file locks in
# STATE_DIR are not exclusive between the processes sharing it. No node takes a
# job while it exists; an operator removes it after checking the filesystem.
LOCK_VIOLATION="$STATE_DIR/lock_violation.json"
lock_violation_notice() {
  echo "[coordinator] $1: file locks in $STATE_DIR were found not to be exclusive between the" \
       "processes sharing it (details in $LOCK_VIOLATION). Check the filesystem with" \
       "tools/fs_lock_selftest.py, then remove that file to run again." | tee -a "$clog"
}
if [[ -f "$LOCK_VIOLATION" ]]; then
  lock_violation_notice "not starting"
  if [[ -n "$JOB_MARKER" ]]; then
    rm -f "$JOB_MARKER" "$STATE_DIR/slurm_jobs/${SLURM_JOB_ID}.submitted"
  fi
  exit 1
fi

worker_pids=()
watchdog_pids=()
sleep_pid=""

# Runs on every exit, including a stop request (SIGTERM from `continuous_cli.py
# stop` or scancel). A local run is not inside a scheduler job that would reap
# what it started, so without this the CARLA servers and the metrics daemon of
# a finished or stopped run stay behind and keep their GPUs.
cleanup() {
  local rc=$? pid
  trap - EXIT TERM INT HUP
  set +e
  echo "[coordinator] stopping workers on $NODE_NAME (exit status $rc)" | tee -a "$clog"
  echo "$$" > "$ENDING"        # `start --local` waits for a coordinator that says so
  for pid in ${worker_pids[@]+"${worker_pids[@]}"} ${watchdog_pids[@]+"${watchdog_pids[@]}"} $sleep_pid; do
    kill "$pid" 2>/dev/null
  done

  # This node's metrics daemon (launch_metrics_daemon.sh records its pid).
  local mfile="$STATE_DIR/metrics_daemon_${NODE_NAME}.pid" mpid
  if [[ -f "$mfile" ]]; then
    mpid=$(cat "$mfile" 2>/dev/null)
    if [[ "$mpid" =~ ^[0-9]+$ ]] && grep -qa "metrics_daemon.py" "/proc/$mpid/cmdline" 2>/dev/null; then
      kill "$mpid" 2>/dev/null
    fi
    rm -f "$mfile"
  fi

  # This node's CARLA servers. A server whose evaluator is still running is
  # left up (after a stop request an in-flight job may finish on its own);
  # `continuous_cli.py stop --force` ends those too. KEEP_CARLA_SERVERS=1 keeps
  # the whole pool for the next local run.
  if [[ "${KEEP_CARLA_SERVERS:-0}" != "1" ]]; then
    python3 "$PROJECT_ROOT/carla_server_manager.py" stop --idle-only 9>&- 2>&1 \
      | tee -a "$LOG_DIR/carla_pool_${NODE_NAME}.log"
  fi

  # This node no longer serves the job. Other nodes keep their own markers, so
  # `stop` still finds a job that is running anywhere. (coordinator.pid is left
  # in place: scripts wait on the pid it names, and `stop` checks that pid.)
  if [[ -n "$JOB_MARKER" ]]; then
    rm -f "$JOB_MARKER" "$STATE_DIR/slurm_jobs/${SLURM_JOB_ID}.submitted"
  fi

  # Give the workers a moment to go, without ever hanging the exit on them.
  local deadline=$(( SECONDS + 5 )) alive
  while (( SECONDS < deadline )); do
    alive=0
    for pid in ${worker_pids[@]+"${worker_pids[@]}"} ${watchdog_pids[@]+"${watchdog_pids[@]}"}; do
      kill -0 "$pid" 2>/dev/null && alive=1
    done
    (( alive )) || break
    sleep 0.2
  done
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP

# Reclaim abandoned attempts. A live worker or evaluator holds an attempt
# lock across the entire evaluation, including workers on other nodes.
if [[ "${NODE_ID}" -eq 0 ]]; then
  # Markers left by an earlier start of this same allocation (a requeued job
  # keeps its id) must not count against the nodes it runs on now.
  find "$STATE_DIR/gave_up" -maxdepth 1 -type f -name "${ALLOCATION}.*" -delete 2>/dev/null || true
  echo "[coordinator] reclaiming orphaned 'running' jobs from any prior allocation..."
  python3 "$PROJECT_ROOT/manage_continuous.py" reclaim --stale-hours 0
fi
echo "[coordinator] ready"      # `start --local` waits for this line

# (Best-effort) start/ensure a pool of CARLA servers for all local GPUs so ports are ready.
python3 "$PROJECT_ROOT/carla_server_manager.py" start \
  --gpus auto \
  --base-rpc-port "$BASE_RPC_PORT" \
  --port-spacing "$PORT_SPACING" \
  --tm-offset "$TM_OFFSET" 9>&- | tee -a "$LOG_DIR/carla_pool_${NODE_NAME}.log" || true

# 1) make sure scripts are executable
chmod +x "${PROJECT_ROOT}/launch_metrics_daemon.sh" || true

# 2) start metrics daemon per node
bash "${PROJECT_ROOT}/launch_metrics_daemon.sh" 9>&-

# Spawn workers.
for gpu in $(seq 0 $((GPUS_PER_NODE - 1))); do
  (
    export GPU_ID=$gpu
    export BASE_RPC_PORT
    export PORT_SPACING
    export TM_OFFSET
    exec bash "$PROJECT_ROOT/persistent_carla_worker.sh" 9>&-
  ) &
  worker_pids+=($!)

  # Per-GPU progress watchdog: restarts a stalled CARLA when no new data is
  # written for the running job (reuses the worker's restart-flag mechanism).
  if [[ "${WATCHDOG_ENABLED:-1}" == "1" ]]; then
    (
      export GPU_ID=$gpu
      export BASE_RPC_PORT
      export PORT_SPACING
      exec bash "$PROJECT_ROOT/carla_watchdog.sh" 9>&-
    ) &
    watchdog_pids+=($!)
  fi
done

# Number of this node's workers that are still running.
live_workers() {
  local n=0 pid
  for pid in ${worker_pids[@]+"${worker_pids[@]}"}; do
    kill -0 "$pid" 2>/dev/null && n=$(( n + 1 ))
  done
  echo "$n"
}
reported_workers_gone=0

# Supervisor: exit once the global queue is empty AND nothing is running.
while true; do
  # The scheduler found its lock held by two processes at once: the queue can
  # no longer be trusted to be updated one writer at a time. Stop taking jobs.
  if [[ -f "$LOCK_VIOLATION" ]]; then
    lock_violation_notice "stopping"
    exit 1
  fi
  status=$(python3 - "$NODE_NAME" <<'PY'
import json, os, sys
node = sys.argv[1]
p=os.path.join(os.environ.get('STATE_DIR','collection_state'),'job_queue.json')
try:
  q=json.load(open(p))
  pending=sum(1 for j in q['jobs'] if j['status']=='pending')
  active=[j for j in q['jobs'] if j['status'] in ('running','assigned')]
  here=sum(1 for j in active if str(j.get('node')) == node)
  print(f"{pending},{len(active)},{here}")
except Exception:
  print("NA,NA,NA")
PY
)
  IFS=, read -r pending running running_here <<<"$status"
  echo "[coordinator] pending=${pending} running=${running}" | tee -a "$clog"
  if [[ "$pending" == "0" && "$running" == "0" ]]; then
    echo "[coordinator] queue drained; stopping workers." | tee -a "$clog"
    break
  fi
  # A worker can disappear after startup while its evaluator still owns the
  # job. Once the rest of the queue drains, revisit those leases until all finish.
  if [[ "$NODE_ID" == "0" && "$pending" == "0" && "$running" =~ ^[1-9][0-9]*$ ]]; then
    python3 "$PROJECT_ROOT/manage_continuous.py" reclaim --stale-hours 0
  fi

  # A worker stops itself after repeated fast failures (see the back-off in
  # persistent_carla_worker.sh). With no worker left on this node and jobs still
  # pending, nothing here will ever take them: waiting for the queue to drain
  # would hold the allocation idle until its time limit. Record that this node
  # gave up, and end once every node of the allocation has (the nodes leave
  # together, so one node's early exit cannot take a healthy step down).
  if [[ "$(live_workers)" == "0" ]]; then
    if (( ! reported_workers_gone )); then
      echo "[coordinator] no worker is left running on $NODE_NAME" | tee -a "$clog"
      reported_workers_gone=1
    fi
    if [[ "$running_here" =~ ^[1-9][0-9]*$ ]]; then
      # Rows still marked running here belong either to an evaluator that
      # outlived its worker (its lease protects it) or to one that died with
      # it; reclaim returns the dead ones to the queue.
      python3 "$PROJECT_ROOT/manage_continuous.py" reclaim --stale-hours 0 || true
    elif [[ "$running_here" == "0" && "$pending" =~ ^[1-9][0-9]*$ ]]; then
      : > "$GAVE_UP_MARKER"
    fi
  fi
  gave_up=$( { find "$STATE_DIR/gave_up" -maxdepth 1 -type f -name "${ALLOCATION}.*" 2>/dev/null || true; } | wc -l )
  if (( gave_up >= ALLOCATION_NODES )); then
    echo "[coordinator] every worker of this allocation stopped after repeated fast failures;" \
         "${pending} job(s) are still pending. Ending the run; see the worker logs in $LOG_DIR." | tee -a "$clog"
    exit 1
  fi

  # Sleep in the background so a stop request is handled at once.
  sleep "${COORDINATOR_POLL_SEC:-30}" &
  sleep_pid=$!
  wait "$sleep_pid" || true
done
