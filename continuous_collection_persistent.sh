#!/usr/bin/env bash
# Coordinator for persistent mode on a single node.
# Spawns one persistent_carla_worker.sh per local GPU and exits when the queue drains.
set -euo pipefail

: "${PROJECT_ROOT:?set PROJECT_ROOT}"
STATE_DIR=${STATE_DIR:-$PROJECT_ROOT/collection_state}
LOG_DIR=${LOG_DIR:-$PROJECT_ROOT/logs}
mkdir -p "$STATE_DIR/health" "$STATE_DIR/restart" "$STATE_DIR/slurm_jobs" "$STATE_DIR/gave_up" "$LOG_DIR"
# Everything started from here says whose it is (hpc_metrics.py: CAMPAIGN_ENV).
export HPC_CARLA_CAMPAIGN=$(cd "$STATE_DIR" && pwd -P)

PORT_SPACING=${PORT_SPACING:-100}
TM_OFFSET=${TM_OFFSET:-5000}
# Exported: the server manager and the metrics daemon assign the devices by it.
export GPUS_PER_NODE=${GPUS_PER_NODE:-${LOCAL_GPUS:-8}}
NODE_NAME=${SLURMD_NODENAME:-$(hostname)}
NODE_ID=${SLURM_NODEID:-0}

# To the terminal and the log. A log that cannot be written must not end the run.
clog="$LOG_DIR/coordinator_${NODE_NAME}.log"
say() { echo "[coordinator] $*" || true; echo "[coordinator] $*" >> "$clog" || true; }

# The run this coordinator belongs to: the SLURM job, or this node alone when
# started by hand (two such runs on different nodes are independent), which can be
# inside a job, too: `start --local` says so with COORDINATOR_ALONE. SLURM starts
# a job that it had put back in its queue under the same number, but counts it.
if [[ -n "${SLURM_JOB_ID:-}" && "${COORDINATOR_ALONE:-0}" != "1" ]]; then
  ALLOCATION=$SLURM_JOB_ID
  if [[ "${SLURM_RESTART_COUNT:-0}" != "0" ]]; then ALLOCATION+="r${SLURM_RESTART_COUNT}"; fi
  ALLOCATION_NODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-${NUM_NODES:-1}}}
else
  ALLOCATION="local-${NODE_NAME}"
  ALLOCATION_NODES=1
fi
GAVE_UP_MARKER="$STATE_DIR/gave_up/${ALLOCATION}.${NODE_NAME}"

# Derive per-node port base so nodes never collide.
BASE_RPC_PORT=${BASE_RPC_PORT:-$((2000 + NODE_ID * 1000))}

# Workers from overlapping allocations on the same node would share RPC ports.
# (`start --local` sets a time to wait for one that is shutting down.)
exec 9>"$STATE_DIR/coordinator_${NODE_NAME}.lock"
flock -n 9 || {
  (( ${COORDINATOR_LOCK_WAIT_SEC:-0} > 0 )) &&
    echo "[coordinator] waiting for an earlier coordinator of $NODE_NAME to end" &&
    flock -w "$COORDINATOR_LOCK_WAIT_SEC" 9
} || {
  echo "A coordinator already owns $NODE_NAME" >&2
  # The other nodes of this job end the run when none of them is left to work on it.
  if (( ALLOCATION_NODES > 1 )); then : > "$GAVE_UP_MARKER" || true; fi
  exit 1
}
# Written by the owner of the lock when it begins to shut down (see cleanup).
ENDING="$STATE_DIR/coordinator_${NODE_NAME}.ending"
rm -f "$ENDING"
echo "[coordinator] node=$NODE_NAME id=$NODE_ID gpus=$GPUS_PER_NODE base_rpc=$BASE_RPC_PORT"

# Every allocation that serves this campaign leaves a marker, so `stop` can
# cancel all of them; current_slurm_job.txt alone only names the latest one.
JOB_MARKER=""
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "$SLURM_JOB_ID" > "$STATE_DIR/current_slurm_job.txt" || true
  JOB_MARKER="$STATE_DIR/slurm_jobs/${SLURM_JOB_ID}.${NODE_NAME}"
  : > "$JOB_MARKER" || true
fi
rm -f "$GAVE_UP_MARKER"
# Every GPU gets a new chance, and its time without a server is counted from now.
rm -f "$STATE_DIR/parked/${NODE_NAME}_gpu"*.{parked,dying}

# The scheduler writes this record when it finds its lock held by two processes
# at once (manage_continuous.py: _with_lock), which means file locks in
# STATE_DIR are not exclusive between the processes sharing it. No node takes a
# job while it exists; an operator removes it after checking the filesystem.
LOCK_VIOLATION="$STATE_DIR/lock_violation.json"
lock_violation_notice() {
  say "$1: file locks in $STATE_DIR were found not to be exclusive between the" \
      "processes sharing it (details in $LOCK_VIOLATION). Check the filesystem with" \
      "tools/fs_lock_selftest.py, then remove that file to run again."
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
attended_pid=""

# Runs a command and waits for it. While bash runs a command in the foreground, it puts a
# stop request off until that has ended, and forgets a SIGINT that did not end it; from
# `wait` it answers at once. So everything that takes time is run through this.
attended() {
  "$@" 9>&- &
  attended_pid=$!
  wait "$attended_pid"
}

# Whether a process that this shell started still runs. Its number alone does not say
# so: once it has ended, another program can be given the same one.
still_mine() {
  local key value state=Z parent=""
  while read -r key value _; do
    case "$key" in State:) state=$value ;; PPid:) parent=$value; break ;; esac
  done 2>/dev/null < "/proc/$1/status" || true
  [[ "$state" != Z && "$parent" == "$$" ]]
}

# Runs on every exit, including a stop request (SIGTERM from `continuous_cli.py
# stop` or scancel). A local run is not inside a scheduler job that would reap
# what it started, so without this the CARLA servers and the metrics daemon of
# a finished or stopped run stay behind and keep their GPUs.
cleanup() {
  local rc=$? pid ensures="" children=()
  trap - EXIT TERM INT HUP
  set +e
  say "stopping workers on $NODE_NAME (exit status $rc)"
  echo "$$" > "$ENDING"        # `start --local` waits for a coordinator that says so
  # The other nodes of the job must not wait for one that has failed ("giving up", below).
  if (( rc != 0 && rc != 129 && rc != 130 && rc != 143 )); then : > "$GAVE_UP_MARKER"; fi
  # A worker that is starting a server has a child that goes on without it: it would
  # take the stop below for a failed boot and start the server again. (A `run` child
  # goes on as well, and should: it records its job.) Held first, so that no worker
  # starts another one in between.
  for pid in ${worker_pids[@]+"${worker_pids[@]}"} ${watchdog_pids[@]+"${watchdog_pids[@]}"} $attended_pid; do
    if still_mine "$pid"; then children+=("$pid"); fi
  done
  for pid in ${children[@]+"${children[@]}"}; do
    kill -STOP "$pid" 2>/dev/null
    ensures+=" $(pgrep -P "$pid" -f 'carla_server_manager\.py ensure' | tr '\n' ' ')"
  done
  for pid in ${children[@]+"${children[@]}"} $ensures; do
    kill "$pid" 2>/dev/null
    kill -CONT "$pid" 2>/dev/null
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
  # `stop` still finds a job that is running anywhere. After SIGTERM the marker
  # stays: SLURM also sends it to a job that it puts back in its queue, which will
  # start again under the same number, also if its script calls `start --local`.
  # (`stop` itself removes the marker of a job that it lets go on. coordinator.pid
  # is left in place: scripts wait on the pid it names, and `stop` checks that pid.)
  if [[ -n "$JOB_MARKER" && "$rc" != 143 ]]; then
    rm -f "$JOB_MARKER" "$STATE_DIR/slurm_jobs/${SLURM_JOB_ID}.submitted"
  fi

  # Give the workers a moment to go, without ever hanging the exit on them.
  local deadline=$(( SECONDS + 5 )) alive
  while (( SECONDS < deadline )); do
    alive=0
    for pid in ${children[@]+"${children[@]}"}; do
      still_mine "$pid" && alive=1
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
  # keeps its id) must not count against the nodes it runs on now. Those of this
  # start bear another name; should SLURM not have said that it is a second start,
  # their age tells them apart.
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    find "$STATE_DIR/gave_up" -maxdepth 1 -type f \
      \( -name "${SLURM_JOB_ID}.*" -o -name "${SLURM_JOB_ID}r*.*" \) \
      \( ! -name "${ALLOCATION}.*" -o -mmin +10 \) -delete 2>/dev/null || true
  fi
  echo "[coordinator] reclaiming orphaned 'running' jobs from any prior allocation..."
  attended python3 "$PROJECT_ROOT/manage_continuous.py" reclaim --stale-hours 0
fi
echo "[coordinator] ready"      # `start --local` waits for this line

# (Best-effort) start/ensure a pool of CARLA servers, one for each worker, so ports are ready.
attended python3 "$PROJECT_ROOT/carla_server_manager.py" start \
  --gpus "$(seq -s, 0 $((GPUS_PER_NODE - 1)))" \
  --base-rpc-port "$BASE_RPC_PORT" \
  --port-spacing "$PORT_SPACING" \
  --tm-offset "$TM_OFFSET" > >(tee -a "$LOG_DIR/carla_pool_${NODE_NAME}.log") || true

# 1) make sure scripts are executable
chmod +x "${PROJECT_ROOT}/launch_metrics_daemon.sh" || true

# 2) start metrics daemon per node
bash "${PROJECT_ROOT}/launch_metrics_daemon.sh" 9>&- \
  || say "the metrics daemon could not be started; the run goes on without GPU metrics"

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

# Whether a worker of this node can still take a job: one that is running, and whose GPU
# is not among those (their numbers in $1) that have had no CARLA server for
# PARK_GIVE_UP_SEC, or one that dies before each job. These keep trying, and count again
# once a server starts, or a job has driven on it.
some_worker_is_able() {
  local gpu
  for gpu in ${worker_pids[@]+"${!worker_pids[@]}"}; do
    if [[ " $1 " != *" $gpu "* ]] && still_mine "${worker_pids[$gpu]}"; then return 0; fi
  done
  return 1
}
# Whether an evaluation drives on a CARLA server of this node, with or without its worker.
an_evaluation_runs_here() {
  local gpu ports=""
  for gpu in $(seq 0 $((GPUS_PER_NODE - 1))); do ports+="|$((BASE_RPC_PORT + gpu * PORT_SPACING))"; done
  pgrep -f "leaderboard_evaluator.*--port[ =](${ports#|})($|[^0-9])" >/dev/null
}
PARK_GIVE_UP_SEC=${PARK_GIVE_UP_SEC:-2700}       # 0: never
POLL_SEC=${COORDINATOR_POLL_SEC:-30}
reported_no_worker=0
unreadable=0
failed_reclaims=0
seen=""

# Supervisor: exit once the global queue is empty AND nothing is running.
while true; do
  # The scheduler found its lock held by two processes at once: the queue can
  # no longer be trusted to be updated one writer at a time. Stop taking jobs.
  if [[ -f "$LOCK_VIOLATION" ]]; then
    lock_violation_notice "stopping"
    exit 1
  fi
  # (`read` also answers a stop request at once, see `attended`.)
  IFS=, read -r pending running running_here late_here parked stuck seen < <(
    python3 - "$STATE_DIR" "$NODE_NAME" "$GPUS_PER_NODE" "$PARK_GIVE_UP_SEC" "$POLL_SEC" "$seen" 9>&- <<'PY'
import calendar, json, os, sys, time
state, node, gpus = sys.argv[1], sys.argv[2], int(sys.argv[3])
def when(stamp):
  return calendar.timegm(time.strptime(stamp[:19],'%Y-%m-%dT%H:%M:%S'))
def number(text, usual):
  try:
    return float(text)
  except ValueError:
    return usual
patience, poll = number(sys.argv[4], 2700.0), number(sys.argv[5], 30.0)
def late(j):     # its worker would have ended it by now, see _is_late in manage_continuous.py
  try:
    return time.time()-when(j['start_time']) > float(j.get('timeout_sec') or os.environ.get('JOB_TIMEOUT_SEC') or 3600)+120
  except Exception:
    return True
version, driving = '', False
try:
  with open(os.path.join(state,'job_queue.json')) as f:
    version=f"{os.fstat(f.fileno()).st_ino}/{os.fstat(f.fileno()).st_mtime_ns}"
    q=json.load(f)
  pending=sum(1 for j in q['jobs'] if j['status']=='pending')
  active=[j for j in q['jobs'] if j['status'] in ('running','assigned')]
  here=[j for j in active if str(j.get('node')) == node]
  driving=any(not late(j) for j in active)
  jobs=f"{pending},{len(active)},{len(here)},{sum(map(late, here))}"
except Exception:
  jobs="NA,NA,NA,NA"
parked, retrying = [], False     # GPUs that have had no server for so long, and any that has none yet
for gpu in range(gpus):
  note=os.path.join(state,'parked',f"{node}_gpu{gpu}.")
  if os.path.exists(note + 'dying'):
    parked.append(str(gpu))
    continue
  try:
    record=json.load(open(note + 'parked'))
    # Up to the last try, not up to now: after a standstill of the node it is about to try again.
    tried=when(record['at'])
    if 0 < patience <= tried - record['since']: parked.append(str(gpu))
    elif time.time() - tried < patience: retrying=True
  except Exception:
    pass
# For how long no job has been driven and the queue has not changed: for too long? Of the time
# since the last look only a part counts. It can be an hour, if SLURM suspends the job or the
# filesystem hangs. All jobs are over their time then, and the workers are about to go on.
before, idle, looked = (sys.argv[6].split('@') + ['', ''])[:3]
now=time.monotonic()
most=max(patience/4, 2*poll)
idle=0.0 if driving or not looked or version != before else float(idle) + min(now-float(looked), most)
stuck=int(0 < patience <= idle and not retrying)
print(f"{jobs},{' '.join(parked)},{stuck},{version}@{idle}@{now}")
PY
  ) || { pending=NA running=NA running_here=NA late_here=NA parked="" stuck=0 seen=""; }
  say "pending=${pending} running=${running}"
  if [[ "$pending" == "0" && "$running" == "0" ]]; then
    say "queue drained; stopping workers."
    break
  fi
  able=1
  some_worker_is_able "$parked" || able=0

  # A worker can disappear while its evaluator still owns the job (the job's lock
  # protects it), or together with it. Reclaim returns the dead ones to the queue,
  # and ends an evaluation on this node that is beyond its time limit. While jobs are
  # pending, a worker that finds none to start does that; otherwise every node does,
  # because the one that would have done it for all may be gone.
  if [[ "$pending" == "0" || "$late_here" =~ ^[1-9] || ( "$able" == 0 && "$running_here" =~ ^[1-9] ) ]]; then
    if attended python3 "$PROJECT_ROOT/manage_continuous.py" reclaim --stale-hours 0 --quiet; then
      failed_reclaims=0
    else
      failed_reclaims=$(( failed_reclaims + 1 ))
    fi
  fi

  # A worker stops itself after repeated fast failures (see the back-off in
  # persistent_carla_worker.sh), and one whose GPU cannot start a CARLA server takes
  # no job. With no other worker on this node and jobs still pending, nothing here
  # will ever take them: waiting for the queue to drain would hold the allocation
  # idle until its time limit. Record that this node gave up, and end once every
  # node of the allocation has (the nodes leave together, so one node's early exit
  # cannot take a healthy step down). A queue that stays unreadable is no reason to
  # wait either, nor are rows that nothing drives and that cannot be reclaimed.
  giving_up=0
  if [[ "$pending" == "NA" ]]; then unreadable=$(( unreadable + 1 )); else unreadable=0; fi
  if (( ! able )); then
    if (( ! reported_no_worker )); then
      say "no worker on $NODE_NAME can take a job${parked:+ (no usable CARLA server on gpu $parked)}"
      reported_no_worker=1
    fi
    if [[ "$running_here" == "0" && "$pending" =~ ^[1-9][0-9]*$ ]] || (( unreadable >= 5 )) ||
       { (( failed_reclaims >= 5 )) && ! an_evaluation_runs_here; }; then
      giving_up=1
    fi
  elif (( reported_no_worker )); then
    say "a worker on $NODE_NAME can take jobs again"
    reported_no_worker=0
  fi
  # The workers can also wait for something that never comes: an evaluator that nothing
  # can end (it hangs in the kernel) keeps its job, and perhaps its CARLA server.
  if [[ "$stuck" == 1 ]]; then giving_up=1; fi
  if (( giving_up )); then
    : > "$GAVE_UP_MARKER" || true
  else
    rm -f "$GAVE_UP_MARKER"        # also one from a second start on this node, which found it taken
  fi
  gave_up=0
  for marker in "$STATE_DIR/gave_up/${ALLOCATION}."*; do
    if [[ -f "$marker" ]]; then gave_up=$(( gave_up + 1 )); fi
  done
  if (( gave_up >= ALLOCATION_NODES )); then
    why="every worker of this allocation stopped after repeated fast failures, or has no CARLA server"
    if [[ "$stuck" == 1 ]]; then
      why="no job has started or ended for ${PARK_GIVE_UP_SEC}s or more, and none within its time limit is running"
    fi
    say "$why; ${pending} job(s) are still pending and ${running} marked running." \
        "Ending the run; see the worker logs in $LOG_DIR."
    exit 1
  fi

  attended sleep "$POLL_SEC" || true
done
