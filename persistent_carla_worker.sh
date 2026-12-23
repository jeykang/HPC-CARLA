#!/usr/bin/env bash
# One persistent worker per GPU: ensures a CARLA server, then loops running jobs.
# Writes Leaderboard results to the SAME route directory used by consolidated_agent.py.
set -euo pipefail

# ----- Required/typical env -----
GPU_ID=${GPU_ID:?GPU_ID must be set (0..GPUS_PER_NODE-1)}
NODE_NAME=${SLURMD_NODENAME:-$(hostname)}
PROJECT_ROOT=${PROJECT_ROOT:-$(pwd)}
STATE_DIR=${STATE_DIR:-$PROJECT_ROOT/collection_state}
LOG_DIR=${LOG_DIR:-$PROJECT_ROOT/logs}
DATASET_DIR=${DATASET_DIR:-$PROJECT_ROOT/dataset}   # <- agent also defaults to this

PORT_SPACING=${PORT_SPACING:-100}
BASE_RPC_PORT=${BASE_RPC_PORT:-2000}
TM_OFFSET=${TM_OFFSET:-5000}

mkdir -p "$STATE_DIR/health" "$STATE_DIR/restart" "$LOG_DIR"
log="$LOG_DIR/worker_${NODE_NAME}_gpu${GPU_ID}.log"

# ----- Fast-failure back-off -----
# A job that fails within seconds never ran: the container, the checkout, the
# filesystem or this GPU is broken, and the next job would fail the same way.
# Left alone, one such worker takes a job every few seconds and marks the whole
# queue failed while healthy workers are still on their first jobs. So after
# FAST_FAIL_LIMIT failed jobs in a row that each ended within FAST_FAIL_SEC, the
# worker pauses (FAST_FAIL_BACKOFF_SEC, doubling up to FAST_FAIL_BACKOFF_MAX_SEC)
# and then tries ONE job; a job that runs normally clears the count. After
# FAST_FAIL_MAX_BACKOFFS pauses in a row the worker stops taking jobs and exits,
# and the coordinator ends the allocation once no worker is left, with the queue
# intact. FAST_FAIL_LIMIT=0 turns all of this off; FAST_FAIL_MAX_BACKOFFS=0 keeps
# pausing and probing forever.
FAST_FAIL_LIMIT=${FAST_FAIL_LIMIT:-3}
FAST_FAIL_SEC=${FAST_FAIL_SEC:-120}
FAST_FAIL_BACKOFF_SEC=${FAST_FAIL_BACKOFF_SEC:-60}
FAST_FAIL_BACKOFF_MAX_SEC=${FAST_FAIL_BACKOFF_MAX_SEC:-900}
FAST_FAIL_MAX_BACKOFFS=${FAST_FAIL_MAX_BACKOFFS:-6}
fast_fails=0
backoffs=0

# Derive per-GPU RPC/TM ports
RPC_PORT=$(( BASE_RPC_PORT + PORT_SPACING * GPU_ID ))
TM_PORT=$(( RPC_PORT + TM_OFFSET ))

heartbeat() {
  python3 - "$STATE_DIR/health" "$NODE_NAME" "$GPU_ID" "$RPC_PORT" "$TM_PORT" "$1" "$2" <<'PYBEAT'
import datetime, json, os, pathlib, sys
directory, node, gpu, rpc, tm, status, message = sys.argv[1:]
path = pathlib.Path(directory) / f"{node}_gpu{gpu}.json"
try:
    data = json.loads(path.read_text())
except (OSError, ValueError):
    data = {}
data.update(node=node, gpu_id=int(gpu), rpc_port=int(rpc), tm_port=int(tm),
            status=status, message=message, current_job=None,
            last_heartbeat=datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"))
tmp = path.with_suffix(f".{os.getpid()}.tmp")
tmp.write_text(json.dumps(data))
os.replace(tmp, path)
PYBEAT
}
heartbeat idle "worker started"

# Whether an evaluation drives on this GPU's server that is not this worker's: `stop`
# lets the running ones finish, and the scheduler starts no job beside them.
server_in_use() {
  pgrep -f "leaderboard_evaluator.*--port[ =]${RPC_PORT}($|[^0-9])" >/dev/null
}

echo "[worker] node=$NODE_NAME gpu=$GPU_ID rpc=$RPC_PORT tm=$TM_PORT" | tee -a "$log"

# ----- Common CARLA/Leaderboard env (per-worker, not per-job) -----
export LOCAL_GPUS=${LOCAL_GPUS:-${GPUS_PER_NODE:-8}}
export GPU_ID
export CARLA_HOST=127.0.0.1
export CARLA_PORT=$RPC_PORT
export TM_PORT=$TM_PORT

# (Removed SAVE_PATH/CHECKPOINT_ENDPOINT precomputation; per-job paths are set by manage_continuous.py)
# ================================================================================================

# Stagger first-render across GPUs. Even with servers pre-started, all workers
# would otherwise grab their first job at once -> simultaneous first map load ->
# simultaneous EGL context creation + shader compile, spiking the driver and
# correlating boot lockups. Spread the starts by GPU index.
STAGGER_SEC=${SERVER_STAGGER_SEC:-7}
if [[ "$GPU_ID" -gt 0 && "$STAGGER_SEC" -gt 0 ]]; then
  echo "[worker] startup stagger: sleeping $(( GPU_ID * STAGGER_SEC ))s" | tee -a "$log"
  sleep $(( GPU_ID * STAGGER_SEC ))
fi

# ----- Main job loop -----
while true; do
  RESTART_FLAG="$STATE_DIR/restart/${NODE_NAME}_gpu${GPU_ID}.restart"
  PARK_FLAG="$STATE_DIR/parked/${NODE_NAME}_gpu${GPU_ID}.parked"

  # Re-ensure CARLA on an explicit restart request OR when this GPU is parked.
  # ensure() now kills any lingering/segfaulted server, relaunches with a health
  # check, retries, and parks the GPU if every boot attempt segfaults. A later
  # successful ensure() clears the park. A restart waits for the end of a drive,
  # so the flag stays while an earlier evaluation still uses the server.
  restart=0
  if [[ -f "$RESTART_FLAG" ]] && ! server_in_use; then restart=1; fi
  if (( restart )) || [[ -f "$PARK_FLAG" ]]; then
    # A restart flag is a request to REPLACE the server (operator restart-gpu,
    # the watchdog, or a job that ended with a simulator failure). A hung server
    # still accepts connections, so without --force ensure() would see the open
    # port, keep the server, and the request would be dropped.
    force_flag=""
    if (( restart )); then
      reason=$(head -c 200 "$RESTART_FLAG" 2>/dev/null | tr -d '\n' || true)
      echo "[worker] restart flag detected (${reason:-no reason given}); replacing CARLA..." | tee -a "$log"
      rm -f "$RESTART_FLAG" || true
      force_flag="--force"
    fi
    if [[ -f "$PARK_FLAG" ]]; then
      echo "[worker] gpu parked; attempting recovery ensure..." | tee -a "$log"
    fi
    python3 "$PROJECT_ROOT/carla_server_manager.py" ensure \
      --gpu "$GPU_ID" \
      --base-rpc-port "$BASE_RPC_PORT" \
      --port-spacing "$PORT_SPACING" \
      --tm-offset "$TM_OFFSET" $force_flag | tee -a "$log" || true

    # Still parked after the recovery attempt? Don't pull jobs -- that would
    # just fast-fail (rc=3) and burn the queue for GPUs that CAN serve. Heartbeat
    # 'parked' and back off before retrying.
    if [[ -f "$PARK_FLAG" ]]; then
      echo "[worker] gpu still parked; backing off ${PARK_RETRY_SEC:-300}s" | tee -a "$log"
      heartbeat parked "CARLA failed to boot; GPU parked (auto-retrying)"
      sleep "${PARK_RETRY_SEC:-300}"
      continue
    fi
  fi

  job_started=$SECONDS
  set +e
  python3 "$PROJECT_ROOT/manage_continuous.py" run \
    --host 127.0.0.1 \
    --port "$RPC_PORT" \
    --trafficManagerPort "$TM_PORT" >>"$log" 2>&1
  rc=$?
  set -e
  job_seconds=$(( SECONDS - job_started ))

  case "$rc" in
    0)  echo "[worker] job completed ok" | tee -a "$log"
        fast_fails=0; backoffs=0
        ;;
    2)  echo "[worker] no pending jobs; sleeping and updating heartbeat" | tee -a "$log"
        heartbeat idle "no jobs pending"
        sleep 15
        ;;
    3)  # Server unreachable: the job went back to the queue unspent and a
        # restart was requested; the top of the loop handles it. Or an earlier
        # evaluation still drives on the server: no job was taken.
        echo "[worker] CARLA unreachable or still in use (rc=3); continuing..." | tee -a "$log" ;;
    4)  # The scheduler found its lock held by two processes at once and takes
        # no more jobs (see _with_lock in manage_continuous.py). The reason is
        # in the log just above; the coordinator ends the run on the same record.
        msg="scheduler halted: file locks in $STATE_DIR are not exclusive (see $STATE_DIR/lock_violation.json)"
        echo "[worker] $msg" | tee -a "$log"
        heartbeat failed "$msg" || true
        exit 76
        ;;
    124) # Wall-clock cap: the job did run, however short the cap is set.
        echo "[worker] job hit the wall-clock cap (rc=124); continuing..." | tee -a "$log"
        fast_fails=0; backoffs=0
        ;;
    130) echo "[worker] interrupted"; exit 130 ;;
    *)  echo "[worker] job failed (rc=$rc) after ${job_seconds}s; continuing..." | tee -a "$log"
        if (( FAST_FAIL_LIMIT > 0 )); then
          if (( job_seconds < FAST_FAIL_SEC )); then
            fast_fails=$(( fast_fails + 1 ))
          else
            fast_fails=0; backoffs=0
          fi
          if (( fast_fails >= FAST_FAIL_LIMIT )); then
            if (( FAST_FAIL_MAX_BACKOFFS > 0 && backoffs >= FAST_FAIL_MAX_BACKOFFS )); then
              msg="${fast_fails} jobs in a row failed within ${FAST_FAIL_SEC}s; worker stopped (see $log)"
              echo "[worker] $msg" | tee -a "$log"
              heartbeat failed "$msg" || true
              exit 75
            fi
            pause=$(( FAST_FAIL_BACKOFF_SEC << (backoffs < 16 ? backoffs : 16) ))
            if (( pause > FAST_FAIL_BACKOFF_MAX_SEC )); then pause=$FAST_FAIL_BACKOFF_MAX_SEC; fi
            backoffs=$(( backoffs + 1 ))
            msg="${fast_fails} jobs in a row failed within ${FAST_FAIL_SEC}s; pausing ${pause}s (pause ${backoffs} of ${FAST_FAIL_MAX_BACKOFFS})"
            echo "[worker] $msg" | tee -a "$log"
            heartbeat degraded "$msg" || true
            sleep "$pause"
          fi
        fi
        ;;
  esac
done