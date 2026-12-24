#!/usr/bin/env bash
# =============================================================================
# run_cluster.sh — one-file launcher for running HPC-CARLA collection on YOUR
# cluster. Purpose: reproduce the collection on different GPU hardware (e.g.
# L40S) so results can be compared against the A100 baseline.
#
#   ./examples/run_cluster.sh setup     # check prerequisites (SIF, weights, configs)
#   ./examples/run_cluster.sh smoke     # tiny ~1h validation run  <-- DO THIS FIRST
#   ./examples/run_cluster.sh run       # the real comparison run (builds a NEW queue)
#   ./examples/run_cluster.sh resume    # continue the existing queue in a new allocation
#   ./examples/run_cluster.sh monitor   # watch progress (from the login node)
#   ./examples/run_cluster.sh summary   # print this cluster's comparison metrics
#   ./examples/run_cluster.sh export    # write a labeled results bundle to share
#
# `start --slurm` submits the SLURM job for you — do NOT `sbatch` this file.
# See examples/CLUSTER_SETUP.md for the full walkthrough.
# =============================================================================
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # repo root

# Inside an allocation (salloc, srun --pty) SLURM sets two of the names below to what that
# allocation has. They would tie the new job to its nodes, which it still holds.
if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_NODELIST:-}${SLURM_GPUS_PER_NODE:-}" ]; then
  echo "[note] inside SLURM job $SLURM_JOB_ID: its SLURM_NODELIST and SLURM_GPUS_PER_NODE are ignored; set them in $0" >&2
  unset SLURM_NODELIST SLURM_GPUS_PER_NODE
fi

# ╔══════════════════ EDIT THIS BLOCK FOR YOUR CLUSTER ══════════════════╗
CLUSTER_NAME="${CLUSTER_NAME:-l40s-example}"   # label for your results bundle, e.g. "l40s-siteX"
SLURM_NODES="${SLURM_NODES:-1}"                # number of nodes to acquire
SLURM_GPUS_PER_NODE="${SLURM_GPUS_PER_NODE:-8}" # GPUs/node: one CARLA server + one agent each
SLURM_TIME="${SLURM_TIME:-48:00:00}"           # walltime
SLURM_PARTITION="${SLURM_PARTITION:-}"         # e.g. "gpu"  ("" = cluster default)
SLURM_ACCOUNT="${SLURM_ACCOUNT:-}"             # e.g. "myproj" ("" = not required)
SLURM_QOS="${SLURM_QOS:-}"                     # e.g. "normal" ("" = skip)
SLURM_NODELIST="${SLURM_NODELIST:-}"           # pin nodes e.g. "gpu[01-02]" ("" = SLURM picks)
SLURM_EXTRA=()                                 # any other sbatch options, e.g. (--constraint=l40s). For a SLURM
                                               # that takes only --gres: ("--gres=gpu:$SLURM_GPUS_PER_NODE")
CARLA_SIF="${CARLA_SIF:-$PWD/carla_official.sif}"  # path to the ~6 GB CARLA image
JOB_TIMEOUT_SEC="${JOB_TIMEOUT_SEC:-3600}"     # per-job cap. NOTE: a route FILE is a SUITE of many
                                               # routes run in sequence (checkpointed per route); a
                                               # stable GPU banks routes until this cap, then cycles.

# What to collect. KEEP THESE EQUAL ACROSS CLUSTERS for a fair comparison.
AGENTS=(tcp interfuser cilrs neat roach)       # A100 baseline set (LAV excluded — see note below)
ROUTES_KIND="${ROUTES_KIND:-all}"       # short_tiny | short | tiny | all  (all = published roster)
# ╚══════════════════════════════════════════════════════════════════════╝
#
# NOTE on LAV: LAV is excluded from the A100 baseline because it crashes the
# CARLA server on A100 (a GPU-raster/driver issue — see PAPER_REFERENCE §9). On
# L40S (RTX-class rasteriser) it may well run — if you want that comparison data
# point, add `lav` to AGENTS. Just note the sets then differ across clusters.

export CARLA_SIF PROJECT_ROOT="$PWD"

_slurm_args() {
  local a=(--slurm-nodes "$SLURM_NODES" --slurm-gpus "$SLURM_GPUS_PER_NODE"
           --slurm-time "$SLURM_TIME" --job-timeout "$JOB_TIMEOUT_SEC" --sif "$CARLA_SIF")
  [ -n "$SLURM_PARTITION" ] && a+=(--slurm-partition "$SLURM_PARTITION")
  [ -n "$SLURM_ACCOUNT"   ] && a+=(--slurm-account   "$SLURM_ACCOUNT")
  [ -n "$SLURM_QOS"       ] && a+=(--slurm-qos       "$SLURM_QOS")
  [ -n "$SLURM_NODELIST"  ] && a+=(--slurm-nodelist  "$SLURM_NODELIST")
  local option
  for option in ${SLURM_EXTRA[@]+"${SLURM_EXTRA[@]}"}; do a+=("--slurm-extra=$option"); done
  printf '%s\n' "${a[@]}"
}
_routes() {   # emit the route-file basenames for ROUTES_KIND (empty => all)
  local folder=leaderboard/data/training_routes          # the one that queues are built from
  case "$ROUTES_KIND" in
    short_tiny) find $folder \( -name 'routes_*_short.xml' -o -name 'routes_*_tiny.xml' \) ;;
    short)      find $folder -name 'routes_*_short.xml' ;;
    tiny)       find $folder -name 'routes_*_tiny.xml' ;;
    all)        : ;;
    *) echo "unknown ROUTES_KIND=$ROUTES_KIND" >&2; exit 2 ;;
  esac | sed 's#.*/##' | sort -u | tr '\n' ' '
}
show() {      # show <title> <command...>: one part of `summary`; the others follow whatever becomes of it
  echo "-- $1 --"; shift
  "$@" || echo "   (no result: '$*' ended with status $?)"
}
save() {      # save <file> <command...>: one file of the export; says why when it cannot be made
  local file="$OUT/$1"; shift
  if ! "$@" > "$file.part" 2>&1; then
    echo "  [FAILED] $*" >&2
    tail -n 5 "$file.part" | sed 's/^/      /' >&2
    rm -f "$file.part"
    return 1
  fi
  mv "$file.part" "$file"
}

case "${1:-help}" in
  setup)
    echo "== prerequisite check for '$CLUSTER_NAME' =="
    missing=0
    for executable in singularity sbatch; do
      if command -v "$executable" >/dev/null; then echo "  [ok] $executable"
      else echo "  [MISSING] $executable"; missing=1; fi
    done
    if [ -e "$CARLA_SIF" ]; then echo "  [ok] CARLA image: $CARLA_SIF"
    else echo "  [MISSING] CARLA image at $CARLA_SIF"; missing=1; fi
    echo "  -- agent weights (fetched from public sources if absent) --"
    check_weights() {
      python3 - "$1" <<'PYWEIGHTS'
import sys
from pathlib import Path
import yaml

agent = sys.argv[1]
config = yaml.safe_load(Path(f"leaderboard/team_code/configs/{agent}.yaml").read_text())
missing = []
for step in config["pipeline"]:
    for key, value in step.get("args", {}).items():
        if key in ("checkpoint_path", "encoder_checkpoint", "decoder_checkpoint", "bev_checkpoint_path"):
            path = Path(value)
            if path.parts[:2] == ("/", "workspace"):
                path = Path(*path.parts[2:])
            if not path.is_file():
                missing.append(str(path))
for path in missing:
    print("    [MISSING]", path)
sys.exit(bool(missing))
PYWEIGHTS
    }
    for ag in "${AGENTS[@]}"; do
      if check_weights "$ag"; then
        echo "    [ok] $ag"
      elif [ -f "leaderboard/team_code/$ag/fetch_weights.sh" ]; then
        echo "    [fetch] $ag"
        if ! bash "leaderboard/team_code/$ag/fetch_weights.sh" || ! check_weights "$ag"; then missing=1; fi
      else
        missing=1
      fi
    done
    python3 continuous_cli.py validate-config --all
    if ((missing)); then exit 1; fi
    echo "== setup check done. Next: ./examples/run_cluster.sh smoke =="
    ;;

  smoke)
    mapfile -t SA < <(_slurm_args)
    echo "== SMOKE on '$CLUSTER_NAME' ($SLURM_NODES node × $SLURM_GPUS_PER_NODE GPU) =="
    python3 continuous_cli.py start --slurm --reset --smoke \
      --agents "${AGENTS[@]}" "${SA[@]}"
    echo "watch with: ./examples/run_cluster.sh monitor"
    ;;

  run)
    mapfile -t SA < <(_slurm_args)
    R="$(_routes)"
    if [ "$ROUTES_KIND" != all ] && [ -z "$R" ]; then     # without --routes every route file would be queued
      echo "no route files of kind '$ROUTES_KIND' in leaderboard/data/training_routes" >&2; exit 2
    fi
    echo "== RUN on '$CLUSTER_NAME': agents=[${AGENTS[*]}] routes=$ROUTES_KIND nodes=$SLURM_NODES gpus/node=$SLURM_GPUS_PER_NODE =="
    # shellcheck disable=SC2086
    python3 continuous_cli.py start --slurm --reset \
      --agents "${AGENTS[@]}" ${R:+--routes $R} "${SA[@]}"
    echo "watch with: ./examples/run_cluster.sh monitor"
    ;;

  resume)
    # `run` rebuilds the queue (--reset) and so forgets which jobs are done. To
    # carry on after an allocation ends, submit again WITHOUT a reset: finished
    # jobs stay finished and jobs cut off mid-run are requeued by the coordinator.
    mapfile -t SA < <(_slurm_args)
    echo "== RESUME on '$CLUSTER_NAME' (existing queue; $SLURM_NODES node × $SLURM_GPUS_PER_NODE GPU) =="
    python3 continuous_cli.py start --slurm "${SA[@]}"
    echo "watch with: ./examples/run_cluster.sh monitor"
    ;;

  monitor)
    python3 continuous_cli.py monitor
    ;;

  summary)
    echo "== '$CLUSTER_NAME' comparison metrics =="
    show "queue" python3 continuous_cli.py summary
    show "per-ROUTE evals harvested (the real metric: routes done, incl. from crashed/timed-out files)" \
         python3 tools/harvest_results.py
    show "per-agent score & pass-rate"                python3 tools/verification_report.py
    show "outcome taxonomy (agent-result vs infra)"   python3 tools/classify_outcomes.py
    show "sim-vs-realtime speed"                      python3 tools/parse_sim_ratio.py "${LOG_DIR:-logs}/worker_*.log"
    show "difficulty vs performance"                  python3 tools/difficulty_validation.py
    ;;

  export)
    OUT="results/${CLUSTER_NAME}"; mkdir -p "$OUT"
    echo "== exporting labeled bundle to $OUT/ =="
    # per-ROUTE harvest is the primary comparison artifact (-> $OUT/per_route_results.csv). A campaign
    # without results ends here, and the bundle of an earlier one stays as it is. Otherwise that one's
    # files go, so that none is taken for this campaign's if a step below fails.
    save harvest_summary.txt       python3 tools/harvest_results.py --out-dir "$OUT"
    for file in cluster_meta.txt collection_results.json verification_report.txt outcomes.txt sim_ratio.txt \
                difficulty_validation.md; do rm -f "$OUT/$file"; done
    # hardware/run metadata for the comparison
    { echo "cluster_name: $CLUSTER_NAME"
      echo "nodes: $SLURM_NODES   gpus_per_node: $SLURM_GPUS_PER_NODE"
      echo "agents: ${AGENTS[*]}"
      echo "routes_kind: $ROUTES_KIND   job_timeout_sec: $JOB_TIMEOUT_SEC"
      echo "gpu_model:"; command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort -u | sed 's/^/  /' || echo "  (nvidia-smi unavailable on login node — fill in your GPU model)"
    } > "$OUT/cluster_meta.txt"
    python3 continuous_cli.py export --output "$OUT/collection_results.json"
    save verification_report.txt   python3 tools/verification_report.py
    save outcomes.txt              python3 tools/classify_outcomes.py
    save sim_ratio.txt             python3 tools/parse_sim_ratio.py "${LOG_DIR:-logs}/worker_*.log" \
      || echo "  (the bundle goes without the simulation speed: that needs the worker logs)" >&2
    save difficulty_validation.md  python3 tools/difficulty_validation.py --no-write --per-route "$OUT/per_route_results.csv"
    echo "bundle ready: $OUT/  (share this directory for A100-vs-$CLUSTER_NAME comparison)"
    ;;

  *)
    sed -n '2,19p' "$0"   # print the header/usage
    ;;
esac
