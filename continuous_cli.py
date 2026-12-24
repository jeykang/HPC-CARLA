#!/usr/bin/env python3
"""
Unified command-line interface for the continuous collection system.

Runs one persistent CARLA server per GPU and a worker per GPU draining a shared
job queue; generates and submits the SLURM job for it.
"""

import fcntl
import os
import sys
import json
import subprocess
import signal
import shlex
import shutil
import time
import argparse
import re
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List

# Settings that the scripts on the compute nodes read as numbers. Bash takes one that
# is not a number for a syntax error or for 0, in the middle of the run and on every
# node, so `start` refuses it. Those in the first group must be whole.
WHOLE_SETTINGS = (
    'JOB_TIMEOUT_SEC', 'JOB_MAX_ATTEMPTS', 'JOB_MAX_LAUNCH_FAILURES', 'AGENT_GPU_PIN', 'AGENT_GPU_OFFSET',
    'RUN_SEED', 'COVERAGE_QUOTA', 'CARLA_BOOT_ATTEMPTS', 'CARLA_BOOT_TIMEOUT_SEC',
    'CARLA_HOME_CHECK_TIMEOUT_SEC', 'SERVER_STAGGER_SEC', 'HPC_CARLA_SHARD_SIZE', 'FAST_FAIL_LIMIT',
    'FAST_FAIL_SEC', 'FAST_FAIL_BACKOFF_SEC', 'FAST_FAIL_BACKOFF_MAX_SEC', 'FAST_FAIL_MAX_BACKOFFS',
    'WATCHDOG_STALL', 'GPUS_PER_NODE', 'BASE_RPC_PORT', 'PORT_SPACING', 'TM_OFFSET',
)
DECIMAL_SETTINGS = (
    'LAUNCH_FAIL_SEC', 'AGENT_REST_SEC', 'DEAD_SERVER_BACKOFF_SEC', 'PARK_RETRY_SEC', 'PARK_GIVE_UP_SEC',
    'COORDINATOR_POLL_SEC', 'STATE_FS_SETTLE_SEC', 'WATCHDOG_INTERVAL', 'WATCHDOG_COOLDOWN', 'METRICS_INTERVAL',
    'METRICS_ROTATE_MB',
)


def malformed_settings(env=os.environ) -> List[str]:
    """What is wrong with the numbers among the settings. Empty counts as not set."""
    wrong = []
    for names, pattern, kind in ((WHOLE_SETTINGS, r'-?(0|[1-9]\d*)', 'a whole number'),
                                 (DECIMAL_SETTINGS, r'\d+(\.\d*)?|\.\d+', 'a number of seconds')):
        for name in names:
            value = env.get(name)
            if value and not re.fullmatch(pattern, value):
                wrong.append(f"{name}={value} is not {kind}")
            elif value and value.startswith('-') and name != 'AGENT_GPU_OFFSET':
                wrong.append(f"{name}={value} is negative")
    return wrong


def submission_environment(env=os.environ):
    """What `sbatch` may hand on to the job that it submits.

    It hands on every SLURM_* variable, whatever its --export says. Inside a job they describe
    that one. SLURM replaces the ones that it sets for the new job, and `srun` takes the others
    for its options there: with the SLURM_NTASKS=1 of an interactive job it starts one
    coordinator for all nodes, and SLURM_MEM_PER_CPU contradicts --mem.
    """
    def of_another_job(name):
        if 'SLURM_JOB_ID' in env and (name.startswith('SLURM_') or name == 'CUDA_VISIBLE_DEVICES'):
            return name not in ('SLURM_CONF', 'SLURM_CLUSTERS', 'SLURM_JWT')       # how to reach SLURM
        return name in ('SLURM_GPUS_PER_NODE', 'SLURM_GPUS_ON_NODE', 'SLURM_RESTART_COUNT')

    return {name: value for name, value in env.items() if not of_another_job(name)}


def _gpus_asked_for(value):
    """GPUs in "8", "gpu:8", "a100:4" or "gpu:3090:4". Without a number at the end SLURM gives one."""
    return sum(int(item.split(':')[-1]) if item.split(':')[-1].isdigit() else 1 for item in value.split(','))


class SLURMConfig:
    """SLURM job configuration"""
    def __init__(self):
        self.job_name = None
        self.nodes = None
        self.nodelist = None
        self.exclude = None
        self.gpus_per_node = None
        self.typed_gpus = None      # the value of a --gpus-per-node given as an extra option ("a100:4")
        self.gres = None
        self.time = None
        self.partition = None
        self.qos = None
        self.account = None
        self.mail_type = None
        self.mail_user = None
        self.mem = None
        self.cpus_per_task = None
        self.exclusive = True
        self.output = None
        self.error = None
        self.array = None
        self.dependency = None
        self.extra_directives = []
    
    def to_directives(self):
        """Convert configuration to SBATCH directives"""
        directives = []
        
        if self.job_name:
            directives.append(f"#SBATCH --job-name={self.job_name}")
        if self.nodes:
            directives.append(f"#SBATCH --nodes={self.nodes}")
        if self.nodelist:
            directives.append(f"#SBATCH --nodelist={self.nodelist}")
        if self.exclude:
            directives.append(f"#SBATCH --exclude={self.exclude}")
        if self.gres:
            directives.append(f"#SBATCH --gres={self.gres}")
        if self.typed_gpus or (self.gpus_per_node and not self.gpus_in_gres()):
            directives.append(f"#SBATCH --gpus-per-node={self.typed_gpus or self.gpus_per_node}")
        if self.time:
            directives.append(f"#SBATCH --time={self.time}")
        if self.partition:
            directives.append(f"#SBATCH --partition={self.partition}")
        if self.qos:
            directives.append(f"#SBATCH --qos={self.qos}")
        if self.account:
            directives.append(f"#SBATCH --account={self.account}")
        if self.mail_type:
            directives.append(f"#SBATCH --mail-type={self.mail_type}")
        if self.mail_user:
            directives.append(f"#SBATCH --mail-user={self.mail_user}")
        if self.mem:
            directives.append(f"#SBATCH --mem={self.mem}")
        if self.cpus_per_task:
            directives.append(f"#SBATCH --cpus-per-task={self.cpus_per_task}")
        if self.exclusive:
            directives.append("#SBATCH --exclusive")
        if self.output:
            directives.append(f"#SBATCH --output={self.output}")
        if self.error:
            directives.append(f"#SBATCH --error={self.error}")
        if self.array:
            directives.append(f"#SBATCH --array={self.array}")
        if self.dependency:
            directives.append(f"#SBATCH --dependency={self.dependency}")
        
        # Add any extra custom directives
        for directive in self.extra_directives:
            if not directive.startswith("#SBATCH"):
                directive = f"#SBATCH {directive}"
            directives.append(directive)
        
        return directives

    def gpus_in_gres(self):
        """The part of --gres that asks for GPUs; it can ask for other things too ("nvme:1,gpu:8")."""
        return ','.join(item for item in (self.gres or '').split(',') if item.split(':')[0] == 'gpu')

    def gpu_count(self):
        """GPUs per node, or None if no option asks for any. Refuses options that contradict each other."""
        asked = {"--slurm-gpus": str(self.gpus_per_node or ''), f"--gres={self.gres}": self.gpus_in_gres(),
                 f"--gpus-per-node={self.typed_gpus}": self.typed_gpus}
        counts = {option: _gpus_asked_for(value) for option, value in asked.items() if value}
        if len(set(counts.values())) > 1 or 0 in counts.values():
            raise ValueError("; ".join(f"{option} asks for {n} GPU(s) per node" for option, n in counts.items()))
        return next(iter(counts.values()), None)
    
    @classmethod
    def from_args(cls, args):
        """Create SLURMConfig from argparse arguments"""
        config = cls()
        
        # Map CLI arguments to config attributes
        if hasattr(args, 'slurm_nodes') and args.slurm_nodes:
            config.nodes = args.slurm_nodes
        if hasattr(args, 'slurm_nodelist') and args.slurm_nodelist:
            config.nodelist = args.slurm_nodelist
        if hasattr(args, 'slurm_exclude') and args.slurm_exclude:
            config.exclude = args.slurm_exclude
        if hasattr(args, 'slurm_gpus') and args.slurm_gpus:
            config.gpus_per_node = args.slurm_gpus
        if hasattr(args, 'slurm_time') and args.slurm_time:
            config.time = args.slurm_time
        if hasattr(args, 'slurm_partition') and args.slurm_partition:
            config.partition = args.slurm_partition
        if hasattr(args, 'slurm_qos') and args.slurm_qos:
            config.qos = args.slurm_qos
        if hasattr(args, 'slurm_account') and args.slurm_account:
            config.account = args.slurm_account
        if hasattr(args, 'slurm_mem') and args.slurm_mem:
            config.mem = args.slurm_mem
        if hasattr(args, 'slurm_cpus') and args.slurm_cpus:
            config.cpus_per_task = args.slurm_cpus
        if hasattr(args, 'slurm_exclusive') and not args.slurm_exclusive:
            config.exclusive = False
        if hasattr(args, 'slurm_mail_type') and args.slurm_mail_type:
            config.mail_type = args.slurm_mail_type
        if hasattr(args, 'slurm_mail_user') and args.slurm_mail_user:
            config.mail_user = args.slurm_mail_user
        for option in getattr(args, 'slurm_extra', None) or ():
            # A request for GPUs, for a certain type or for a SLURM that takes only --gres, goes in
            # place of our own, not beside it. Of two --gres lines SLURM would use only the last.
            given = re.fullmatch(r'(?:#SBATCH\s+)?--(gres|gpus-per-node)(?:=|\s+)(\S+)', option.strip())
            if not given:
                config.extra_directives.append(option)
            elif given.group(1) == 'gres':
                config.gres = ','.join(filter(None, (config.gres, given.group(2))))
            else:
                config.typed_gpus = given.group(2)
        
        return config


class ContinuousCLI:
    def __init__(self, project_root: str = None, create_dirs: bool = True):
        self.project_root = Path(project_root or os.environ.get('PROJECT_ROOT', os.getcwd())).resolve()
        # An explicit root selects its own campaign. Otherwise honor the same
        # environment paths as the workers, harvester and reporting commands.
        def campaign_dir(key, default):
            return self.project_root / default if project_root else Path(
                os.environ.get(key) or self.project_root / default).resolve()

        self.state_dir = campaign_dir("STATE_DIR", "collection_state")
        self.log_dir = campaign_dir("LOG_DIR", "logs")
        self.dataset_dir = campaign_dir("DATASET_DIR", "dataset")

        # Set environment variables for child processes
        os.environ['PROJECT_ROOT'] = str(self.project_root)
        os.environ['STATE_DIR'] = str(self.state_dir)
        os.environ['LOG_DIR'] = str(self.log_dir)
        os.environ['DATASET_DIR'] = str(self.dataset_dir)
        
        # Script paths
        self.coordinator_script = self.project_root / 'continuous_collection_persistent.sh'
        self.monitor_script = self.project_root / 'carla_health_manager.py'
        self.worker_script = self.project_root / 'persistent_carla_worker.sh'
        self.manager_script = self.project_root / 'manage_continuous.py'
        
        if create_dirs:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.state_dir / 'health').mkdir(parents=True, exist_ok=True)
    
    def check_prerequisites(self) -> bool:
        """Check if the required files exist"""
        image = Path(os.environ.get('CARLA_SIF') or self.project_root / 'carla_official.sif').expanduser().resolve()
        required_files = [
            'leaderboard/team_code/consolidated_agent.py',
            self.manager_script,
            'continuous_collection_persistent.sh',
            'persistent_carla_worker.sh',
            'carla_server_manager.py',
            'carla_health_manager.py',
        ]
        
        missing = [] if image.exists() else [image]       # an unpacked image (sandbox) is a directory
        for file in required_files:
            if not (self.project_root / file).is_file():
                missing.append(file)
        
        if missing:
            print("❌ Missing required files:")
            for file in missing:
                print(f"  - {file}")
            return False
        
        print("✓ All prerequisites found")
        return True
    
    def generate_slurm_script(self, slurm_config: SLURMConfig, 
                        agents: list = None, weather: list = None, 
                        routes: list = None) -> Path:
        """Generate a dynamic SLURM submission script."""
        
        # Kept in the job/file names so `stop` and existing logs still match.
        mode_str = "persistent"
        
        if not slurm_config.job_name:
            slurm_config.job_name = f"carla_collection_{mode_str}"
        
        if not slurm_config.output:
            slurm_config.output = f"{self.log_dir}/collection_{mode_str}_%A_%N.out"
        
        if not slurm_config.error:
            slurm_config.error = f"{self.log_dir}/collection_{mode_str}_%A_%N.err"
        
        # Default time if not specified
        if not slurm_config.time:
            slurm_config.time = "72:00:00"
        
        # GPUs per node, 8 if not specified
        gpus_per_node = slurm_config.gpu_count()
        if gpus_per_node is None:
            gpus_per_node = 8
            slurm_config.gres = ','.join(filter(None, (slurm_config.gres, "gpu:8")))
        
        # Calculate number of nodes and total GPUs
        num_nodes = 1
        if slurm_config.nodes:
            # Parse nodes specification (could be "2", "2-4", etc.)
            nodes_str = str(slurm_config.nodes)
            if '-' in nodes_str:
                # Range specified, use minimum for calculation
                num_nodes = int(nodes_str.split('-')[0])
            else:
                num_nodes = int(nodes_str)
        elif slurm_config.nodelist:
            # Count nodes in nodelist
            # Parse nodelist like "node[01-04]" or "node01,node02"
            if ',' in slurm_config.nodelist:
                num_nodes = len(slurm_config.nodelist.split(','))
            elif '[' in slurm_config.nodelist and ']' in slurm_config.nodelist:
                # Extract range
                match = re.search(r'\[(\d+)-(\d+)\]', slurm_config.nodelist)
                if match:
                    start, end = int(match.group(1)), int(match.group(2))
                    num_nodes = end - start + 1
                else:
                    # Single node in brackets
                    num_nodes = 1
            else:
                # Single node
                num_nodes = 1
        
        # Calculate total GPUs
        total_gpus = gpus_per_node * num_nodes
        
        print(f"Configuring for {num_nodes} nodes with {gpus_per_node} GPUs per node = {total_gpus} total GPUs")

        # First RPC port of the first node. Each further node starts 1000 higher.
        first_port = int(os.environ.get('BASE_RPC_PORT') or 2000)
        highest = (first_port + 1000 * (num_nodes - 1) + (gpus_per_node - 1) * int(os.environ.get('PORT_SPACING') or 100)
                   + int(os.environ.get('TM_OFFSET') or 5000))
        if highest > 65535:
            raise ValueError(f"with BASE_RPC_PORT={first_port}, {num_nodes} nodes and {gpus_per_node} GPUs per node "
                             f"the ports go up to {highest}, and 65535 is the highest there is")
        
        # Read the base coordinator script
        with open(self.coordinator_script, 'r') as f:
            base_script = f.read()
        
        # Extract the main logic (skip the SBATCH directives)
        script_lines = base_script.split('\n')
        main_logic_start = 0
        for i, line in enumerate(script_lines):
            if not line.startswith('#SBATCH') and not line.startswith('#!/bin/bash'):
                if line.strip() and not line.startswith('#'):
                    main_logic_start = i
                    break
        
        main_logic = '\n'.join(script_lines[main_logic_start:])
        
        # Build the new script
        script_parts = [
            "#!/bin/bash",
            "# Dynamically generated SLURM submission script",
            f"# Generated at: {datetime.now().isoformat()}",
            f"# Mode: {mode_str}",
            ""
        ]
        
        # Add SLURM directives
        script_parts.extend(slurm_config.to_directives())
        script_parts.append("")
        
        # Add environment setup with proper multi-node support
        script_parts.extend([
            "# Environment setup",
            f"export PROJECT_ROOT={shlex.quote(str(self.project_root))}",
            f"export STATE_DIR={shlex.quote(str(self.state_dir))}",
            f"export LOG_DIR={shlex.quote(str(self.log_dir))}",
            f"export DATASET_DIR={shlex.quote(str(self.dataset_dir))}",
            "",
            "# Multi-node GPU configuration",
            f"export GPUS_PER_NODE={gpus_per_node}",
            f"export NUM_NODES={num_nodes}",
            f"export NUM_GPUS={total_gpus}  # Total across all nodes",
            "",
            "# Detect if running under SLURM and adjust if needed",
            'if [ -n "$SLURM_JOB_ID" ]; then',
            '    # Get actual values from SLURM environment',
            '    if [ -n "$SLURM_NNODES" ]; then',
            '        export NUM_NODES=$SLURM_NNODES',
            '    fi',
            '    # Fewer GPUs than asked for above, if the script was submitted again with other options.',
            '    # (More are not ours to use: an exclusive node can come with all of its GPUs. And',
            '    # SLURM_GPUS_PER_NODE can be that of the job from inside which this one was submitted.)',
            '    if [[ "$SLURM_GPUS_ON_NODE" =~ ^[1-9][0-9]*$ ]] && (( SLURM_GPUS_ON_NODE < GPUS_PER_NODE )); then',
            '        export GPUS_PER_NODE=$SLURM_GPUS_ON_NODE',
            '    fi',
            '    # Recalculate total GPUs based on actual SLURM allocation',
            '    export NUM_GPUS=$((GPUS_PER_NODE * NUM_NODES))',
            '    echo "SLURM allocated: $NUM_NODES nodes × $GPUS_PER_NODE GPUs/node = $NUM_GPUS total GPUs"',
            'fi',
            "",
            f"export CAMPAIGN_RPC_PORT={first_port}",
            ""
        ])

        # Forward optional runtime knobs from the submit environment so every
        # node's workers see them. sbatch --export=ALL already propagates the
        # submit env, but baking the values in is robust to --export changes and
        # documents what the run was configured with. (Port bases are computed
        # per-node below, so they are intentionally not forwarded here.)
        _passthrough = [
            'JOB_TIMEOUT_SEC', 'JOB_MAX_ATTEMPTS', 'AGENT_GPU_PIN', 'AGENT_GPU_OFFSET',
            'DEAD_SERVER_BACKOFF_SEC', 'CARLA_SIF', 'RUN_SEED', 'COVERAGE_QUOTA',
            # CARLA server render/quality/logging knobs (segfault debugging).
            'CARLA_RENDER_FLAG', 'CARLA_QUALITY', 'CARLA_UE4_STDOUT',
            # Server boot-hardening: retry/park + parked-worker backoff + stagger.
            'CARLA_BOOT_ATTEMPTS', 'CARLA_BOOT_TIMEOUT_SEC', 'PARK_RETRY_SEC', 'PARK_GIVE_UP_SEC',
            'SERVER_STAGGER_SEC',
            # Ports of one node (the base itself is computed below).
            'PORT_SPACING', 'TM_OFFSET', 'CARLA_ADOPT_SERVERS',
            # WekaFS-friendly sensor sharding (node-local staging + tar shards).
            'HPC_CARLA_SHARD_SENSORS', 'HPC_CARLA_SHARD_SIZE', 'HPC_CARLA_STAGE_ROOT',
            # Whether agents save sensor data, what the run is called, its samplers.
            'HPC_CARLA_COLLECT_DATA', 'COLLECT_DATA', 'DISABLE_DATA_COLLECTION',
            'HPC_CARLA_RUN_ID', 'HPC_CARLA_RUN_TAG', 'METRICS_INTERVAL', 'METRICS_ROTATE_MB',
            'WATCHDOG_ENABLED', 'WATCHDOG_INTERVAL', 'WATCHDOG_STALL', 'WATCHDOG_COOLDOWN',
            # Failure handling: launch-failure budget, fast-failure back-off,
            # server restart after a simulator failure, per-GPU HOME mode.
            'JOB_MAX_LAUNCH_FAILURES', 'LAUNCH_FAIL_SEC', 'RESTART_SERVER_ON_SIM_FAILURE',
            'FAST_FAIL_LIMIT', 'FAST_FAIL_SEC', 'FAST_FAIL_BACKOFF_SEC', 'FAST_FAIL_BACKOFF_MAX_SEC',
            'FAST_FAIL_MAX_BACKOFFS', 'AGENT_REST_SEC', 'CARLA_HOME_MODE', 'CARLA_HOME_CHECK_TIMEOUT_SEC',
            'COORDINATOR_POLL_SEC', 'KEEP_CARLA_SERVERS',
            # Pause after taking the scheduler lock, for filesystems whose
            # clients see a replaced file late (see tools/fs_lock_selftest.py),
            # and the check that measures it at the start of a multi-node job.
            'STATE_FS_SETTLE_SEC', 'FS_PREFLIGHT',
        ]
        _fwd = [f"export {k}={shlex.quote(os.environ[k])}" for k in _passthrough if os.environ.get(k)]
        # An empty value is meaningful for this one ("do not bind the library").
        if 'HPC_CARLA_GPUCOMP_LIB' in os.environ:
            _fwd.append(f"export HPC_CARLA_GPUCOMP_LIB={shlex.quote(os.environ['HPC_CARLA_GPUCOMP_LIB'])}")
        if _fwd:
            script_parts.append("# Forwarded runtime knobs (from launcher env)")
            script_parts.extend(_fwd)
            script_parts.append("")

        # agents/weather/routes are not exported: nothing on the compute node
        # reads them. The filters select jobs when the queue is built (reset);
        # the workers then run whatever the queue holds.
        script_parts.append("")
        
        # Add node information logging
        script_parts.extend([
            "# Log node information",
            'echo "=========================================="',
            'echo "SLURM JOB INFORMATION"',
            'echo "=========================================="',
            'echo "Job ID: $SLURM_JOB_ID"',
            'echo "Node list: $SLURM_JOB_NODELIST"',
            'echo "Node name: $SLURMD_NODENAME"',
            'echo "Node ID: ${SLURM_NODEID:-0}"',
            'echo "Number of nodes: $NUM_NODES"',
            'echo "Partition: $SLURM_JOB_PARTITION"',
            'echo "GPUs per node: $GPUS_PER_NODE"',
            'echo "Total GPUs: $NUM_GPUS"',
            'echo "=========================================="',
            'echo ""',
            "",
            '# For multi-node coordination',
            'export NODE_ID=${SLURM_NODEID:-0}',
            'export NODE_NAME=${SLURMD_NODENAME:-$(hostname)}',
            'export IS_MASTER=$([[ ${NODE_ID} -eq 0 ]] && echo "true" || echo "false")',
            "",
            '# Adjust port ranges per node to avoid conflicts',
            '# Each node gets a different port range',
            'export BASE_RPC_PORT=$((CAMPAIGN_RPC_PORT + NODE_ID * 1000))',
            'export BASE_TM_PORT=$((8000 + NODE_ID * 1000))',
            'echo "This node will use RPC ports ${BASE_RPC_PORT}-$((BASE_RPC_PORT + (GPUS_PER_NODE - 1) * ${PORT_SPACING:-100}))"',
            "",
        ])
        
        # Multi-node CARLA server management
        script_parts.extend([
            '# Multi-node persistent CARLA server management',
            'if [ "$IS_MASTER" == "true" ]; then',
            '    echo "Master node: Will coordinate multi-node setup"',
            'else',
            '    echo "Worker node $NODE_ID: Waiting for master initialization"',
            '    sleep 10',
            'fi',
            "",
        ])
        
        # Add the main logic
        # If multi-node, launch one coordinator per node via srun; else inline
        if num_nodes > 1 or (slurm_config.nodes and '-' in str(slurm_config.nodes)):
            script_parts.extend([
                '# The nodes share the state directory. Before any worker starts, measure',
                '# from all of them whether its filesystem keeps them apart: a lock held on',
                '# one node must exclude the others, and a file replaced on one node must be',
                '# what the next lock holder reads (tools/fs_preflight.py). A fault in the',
                '# check never stops the job; only FS_PREFLIGHT=strict lets a failed check',
                '# stop it. FS_PREFLIGHT=off skips the check.',
                'fs_mode=$(printf "%s" "${FS_PREFLIGHT:-on}" | tr "[:upper:]" "[:lower:]")',
                'case "$fs_mode" in',
                '  off|no|false|0) echo "Shared-filesystem check skipped (FS_PREFLIGHT=$FS_PREFLIGHT)." ;;',
                '  *)',
                '    fs_check=0',
                '    python3 "$PROJECT_ROOT/tools/fs_preflight.py" --state-dir "$STATE_DIR" \\',
                '        --nodes "$NUM_NODES" --mode "$fs_mode" || fs_check=$?',
                '    if [ "$fs_check" -eq 78 ]; then',
                '        echo "FS_PREFLIGHT=strict and the shared-filesystem check failed: not starting the coordinators."',
                '        rm -f "$STATE_DIR/slurm_jobs/${SLURM_JOB_ID:-none}.submitted"',
                '        exit 78',
                '    fi',
                '    ;;',
                'esac',
                '',
                f"export COORDINATOR_SCRIPT={shlex.quote(str(self.coordinator_script))}",
                'echo "Launching per-node coordinators with srun..."',
                '# (The number of tasks is said as well: srun would take it from SLURM_NTASKS, which can be',
                '# that of the job from inside which this one was submitted.)',
                'srun --nodes=$NUM_NODES --ntasks=$NUM_NODES --ntasks-per-node=1 bash -c \'',
                '  set -e',
                '  export NODE_ID=${SLURM_NODEID:-0}',
                '  export NODE_NAME=${SLURMD_NODENAME:-$(hostname)}',
                '  export GPU_ID_OFFSET=$(( ${SLURM_NODEID:-0} * ${GPUS_PER_NODE} ))',
                '  export TOTAL_GPUS=${NUM_GPUS}',               # keep global for scheduler files                
                '  export NUM_GPUS=${GPUS_PER_NODE}',
                '  export LOCAL_GPUS=${GPUS_PER_NODE}',        # local count on this node
                '  export BASE_RPC_PORT=$((CAMPAIGN_RPC_PORT + ${SLURM_NODEID:-0} * 1000))',
                '  export BASE_TM_PORT=$((8000 + ${SLURM_NODEID:-0} * 1000))',
                '  bash "$COORDINATOR_SCRIPT"',
                '\'',
                ''
            ])
        else:
            script_parts.append(main_logic)
        
        # Create temporary script file
        script_content = '\n'.join(script_parts)
        
        # Save to a persistent location for debugging/review
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        script_path = self.log_dir / f"slurm_submission_{mode_str}_{timestamp}.sh"
        
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        # Make executable
        script_path.chmod(0o755)
        
        return script_path
    
    def _setup_eval_env(self):
        """Set up the container env the evaluator needs (formerly start_job.sh).

        Exports the Singularity/Apptainer binds (project tree -> /workspace),
        context vars, and EVAL_CMD_TEMPLATE. The libnvidia-gpucomp workaround is
        added per job on the compute node (see below).
        These propagate to the SLURM job via sbatch --export=ALL and on to the
        per-GPU workers, so `manage_continuous.py run` launches the leaderboard
        evaluator inside the container with /workspace bound and the GL stack
        usable. Idempotent; safe to call repeatedly.
        """
        sif = str(Path(os.environ.get('CARLA_SIF') or self.project_root / 'carla_official.sif').expanduser().resolve())
        os.environ['CARLA_SIF'] = sif
        if not Path(sif).exists():
            print(f"[start][WARN] CARLA image not found: {sif}")

        # Purge stale Python bytecode so the container recompiles agent code from
        # the bind-mounted source this run. The container's Python did not
        # reliably invalidate __pycache__ across the bind mount, so edits to
        # leaderboard/team_code could silently have no effect (old .pyc ran).
        # With PYTHONDONTWRITEBYTECODE=1 in EVAL_CMD_TEMPLATE, no stale .pyc
        # re-accumulates after this one-time purge.
        _purged = 0
        for base in ('leaderboard', 'scenario_runner'):
            for pc in (self.project_root / base).rglob('__pycache__'):
                shutil.rmtree(pc, ignore_errors=True); _purged += 1
        if _purged:
            print(f"[start] purged {_purged} stale __pycache__ dir(s)")

        # libnvidia-gpucomp carries the driver version in its name and its
        # directory differs between node types, and neither is visible from the
        # login node. It is therefore not bound here: manage_continuous.py looks
        # it up on the compute node for every evaluator launch (the same lookup
        # the CARLA server launch uses) and fills {GPUCOMP_BIND} below. A path
        # fixed here would stop the container from starting on any node whose
        # driver differs. HPC_CARLA_GPUCOMP_LIB still names the file explicitly,
        # and HPC_CARLA_GPUCOMP_LIB="" still disables the bind.
        binds = [f"{self.project_root}:/workspace"]
        for var in ('SINGULARITY_BINDPATH', 'APPTAINER_BINDPATH'):
            cur = [b for b in os.environ.get(var, '').split(',') if b]
            for b in binds:
                if b not in cur:
                    cur.append(b)
            os.environ[var] = ','.join(cur)

        for prefix in ('SINGULARITYENV_', 'APPTAINERENV_'):
            os.environ[prefix + 'PROJECT_ROOT'] = str(self.project_root)
            os.environ[prefix + 'CARLA_SIF'] = sif
            # Forward WekaFS sharding overrides INTO the container (the agent
            # reads them). Default-on needs no forwarding — only pass what's set.
            for _k in ('HPC_CARLA_SHARD_SENSORS', 'HPC_CARLA_SHARD_SIZE', 'HPC_CARLA_STAGE_ROOT'):
                if os.environ.get(_k):
                    os.environ[prefix + _k] = os.environ[_k]

        # The {{...}} are escaped braces (literal shell ${...}); {NAME} are
        # str.format placeholders filled per-job by manage_continuous.run_next_job
        # (which supplies CHECKPOINT so each job writes its own results.json).
        os.environ['EVAL_CMD_TEMPLATE'] = (
            'singularity exec --nv --pwd /workspace {GPUCOMP_BIND} \\\n'
            '  "${{CARLA_SIF}}" bash -lc \'\n'
            '  set -euo pipefail\n'
            '  export PYTHONPATH="/workspace:/workspace/leaderboard:/workspace/scenario_runner:${{PYTHONPATH:-}}"\n'
            '  export PYTHONFAULTHANDLER=1   # dump a Python stack on fatal signals (SIGSEGV) to the worker log\n'
            '  export PYTHONDONTWRITEBYTECODE=1  # never write .pyc: bound /workspace source edits must take effect (stale __pycache__ silently ran old agent code)\n'
            '  python3 -m leaderboard.leaderboard_evaluator \\\n'
            '    --routes "{ROUTES_FILE}" \\\n'
            '    --scenarios "{SCENARIOS_FILE}" \\\n'
            '    --agent "{AGENT_CODE}" \\\n'
            '    --agent-config "{AGENT_CFG}" \\\n'
            '    --checkpoint "{CHECKPOINT}" \\\n'
            '    --trafficManagerSeed "{TM_SEED}" --carlaProviderSeed "{PROVIDER_SEED}" \\\n'
            '    --host "{HOST}" --port "{PORT}" --trafficManagerPort "{TM_PORT}"\n'
            "'"
        )

    def start(self, use_slurm: bool = None, agents: list = None,
             weather: list = None, routes: list = None,
             slurm_config: SLURMConfig = None, reset_queue=False, smoke=False, limit=None):
        """Start continuous collection"""
        if not self.check_prerequisites():
            print("\nPlease ensure all required files are in place.")
            return False
        wrong = malformed_settings()
        if wrong:
            print("Cannot start: the environment holds settings that cannot be used:", file=sys.stderr)
            for line in wrong:
                print(f"    {line}", file=sys.stderr)
            return False
        
        sbatch = shutil.which('sbatch')
        if use_slurm and not sbatch:
            print("Cannot submit the job because sbatch was not found on PATH.", file=sys.stderr)
            return False
        if use_slurm is None:
            use_slurm = sbatch is not None

        # The scheduler stops a run when it finds its lock held by two
        # processes at once, and no node takes a job while that record exists.
        # Say so here instead of submitting a job that would end at once.
        violation = self.state_dir / 'lock_violation.json'
        if violation.exists():
            print(f"Cannot start: {violation} records that file locks in {self.state_dir} were not "
                  f"exclusive between the processes sharing it, so the job queue cannot be updated "
                  f"safely.\nCheck the filesystem with tools/fs_lock_selftest.py (see "
                  f"examples/CLUSTER_SETUP.md), then remove that file to start again.",
                  file=sys.stderr)
            return False
        self._setup_eval_env()

        if use_slurm:
            # Always submit a generated script. The coordinator carries no #SBATCH
            # header of its own, so submitting it raw would request no GPUs; the
            # generator applies every --slurm-* option on top of its defaults.
            slurm_config = slurm_config or SLURMConfig()
            try:
                script_to_submit = self.generate_slurm_script(slurm_config, agents, weather, routes)
            except ValueError as exc:       # before a --reset replaces the queue
                print(f"Cannot start: {exc}", file=sys.stderr)
                return False

        # Initialize queue if needed
        if reset_queue or smoke or limit is not None or not (self.state_dir / 'job_queue.json').exists():
            print("Initializing job queue...")
            ready = self.reset(agents, weather, routes, smoke=smoke, limit=limit)
        else:
            ready = self._records_are_readable() and self._filters_match_queue(agents, weather, routes)
        if not ready:
            if use_slurm:
                script_to_submit.unlink()       # it would run on whatever queue there is
            return False

        if use_slurm:
            print("Starting collection with SLURM...")
            print(f"Generated script: {script_to_submit}")
            
            # Show configuration
            print("\nSLURM Configuration:")
            for directive in slurm_config.to_directives():
                print(f"  {directive}")
            print()
            
            # Submit the job
            result = subprocess.run(['sbatch', str(script_to_submit)], 
                                  capture_output=True, text=True, env=submission_environment())
            if result.returncode == 0:
                job_id = result.stdout.strip().split()[-1]
                print(f"✓ Job submitted: {job_id}")
                print("Monitor with: python continuous_cli.py monitor")
                
                # Save job ID for tracking. current_slurm_job.txt names the
                # latest submission (monitoring reads it); the marker lets
                # `stop` find this job as well as any earlier one still running.
                job_file = self.state_dir / 'current_slurm_job.txt'
                job_file.write_text(job_id)
                try:
                    markers = self.state_dir / 'slurm_jobs'
                    markers.mkdir(parents=True, exist_ok=True)
                    (markers / f'{job_id}.submitted').write_text(datetime.now().isoformat())
                except OSError as e:
                    print(f"[start][WARN] could not record the job marker: {e}")
                
                return True
            else:
                print(f"✗ Failed to submit job: {result.stderr}")
                return False
        else:
            from hpc_metrics import local_gpus

            print("Starting collection locally...")
            log_file = self.log_dir / f'continuous_{datetime.now():%Y%m%d_%H%M%S}.log'
            
            # The coordinator starts one worker per GPU from GPUS_PER_NODE;
            # --slurm-gpus sets it for a local run too.
            if slurm_config and slurm_config.gpus_per_node:
                os.environ['GPUS_PER_NODE'] = str(slurm_config.gpus_per_node)
            gpus, source = local_gpus()
            os.environ['GPUS_PER_NODE'] = str(gpus)
            print(f"Using {gpus} GPU{'s' if gpus > 1 else ''} ({source}); `--slurm-gpus N` sets another number")
            
            # A coordinator that was told to stop, or whose queue is done, keeps the
            # node until it has shut its CARLA servers down, which can take half a
            # minute. Wait for that, but not for one that goes on running.
            try:
                recorded = int((self.state_dir / 'coordinator.pid').read_text().split()[0])
                verdict = 'gone' if self._coordinator_ending(recorded) else self._coordinator_check(recorded)[0]
            except (OSError, ValueError, IndexError):
                verdict = 'gone'
            patience = 0 if verdict == 'ours' else 60
            # COORDINATOR_ALONE: it is the only one also inside a job that has more nodes.
            with open(log_file, 'w') as log:
                process = subprocess.Popen(['bash', str(self.coordinator_script)],
                                         env=dict(os.environ, COORDINATOR_LOCK_WAIT_SEC=str(patience),
                                                  COORDINATOR_ALONE='1'),
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            # On record while it waits, so that `stop` finds it even if this command
            # is ended. The record of a coordinator that may be running stays until
            # this one has taken over: `stop` needs it.
            if verdict not in ('ours', 'elsewhere'):
                self._record_coordinator(process.pid)
            try:
                gave_up = self._coordinator_gave_up(process, log_file, patience + 10)
            except KeyboardInterrupt:
                os.killpg(process.pid, signal.SIGTERM)      # it would start the run later
                self._forget_coordinator(process.pid)
                raise
            if gave_up:
                self._forget_coordinator(process.pid)
                print(f"✗ Not started: the coordinator ended at once (exit status {process.returncode}):",
                      file=sys.stderr)
                said = log_file.read_text(errors='replace')
                for line in said.splitlines()[-5:]:
                    print(f"    {line}", file=sys.stderr)
                if 'A coordinator already owns' in said:
                    print("  Another run owns this machine. Stop it first.", file=sys.stderr)
                return False
            print(f"✓ Started with PID: {process.pid}")
            print(f"✓ Log file: {log_file}")
            print("Monitor with: python continuous_cli.py monitor")
            self._record_coordinator(process.pid)
        
        return True

    def _record_coordinator(self, pid: int) -> None:
        """Put the local coordinator on record for `stop`.

        The pid file stays a bare number (scripts read it); the side file records
        which process that number meant, so `stop` never signals an unrelated
        program that was later given the same PID, or a process on another host.
        """
        (self.state_dir / 'coordinator.pid').write_text(str(pid))
        try:
            (self.state_dir / 'coordinator.meta.json').write_text(json.dumps({
                'pid': pid,
                'host': os.uname().nodename,
                'node': os.environ.get('SLURMD_NODENAME') or os.uname().nodename,
                'slurm_job': os.environ.get('SLURM_JOB_ID'),        # `start --local` inside an allocation
                'slurm_restarts': os.environ.get('SLURM_RESTART_COUNT') or '0',
                'start_ticks': self._proc_start_ticks(pid),
                'script': str(self.coordinator_script),
                'started_at': datetime.now().isoformat(),
            }))
        except OSError as e:
            print(f"[start][WARN] could not record coordinator details: {e}")

    def _forget_coordinator(self, pid: int) -> None:
        """Remove the record of the local coordinator if it names this one."""
        try:
            if (self.state_dir / 'coordinator.pid').read_text().split() == [str(pid)]:
                for name in ('coordinator.pid', 'coordinator.meta.json'):
                    (self.state_dir / name).unlink()
        except OSError:
            pass

    def _coordinator_ending(self, pid: int) -> bool:
        """Whether this coordinator is shutting down. It says so itself, in cleanup()."""
        node = os.environ.get('SLURMD_NODENAME') or os.uname().nodename
        try:
            return (self.state_dir / f'coordinator_{node}.ending').read_text().split() == [str(pid)]
        except OSError:
            return False

    @staticmethod
    def _coordinator_gave_up(process, log_file: Path, patience: float) -> bool:
        """Whether a coordinator that was just launched has ended without a run.

        It ends when another coordinator does not let go of the node's lock, or
        when it cannot read the queue. It reports `[coordinator] ready` in its log
        once both are done, and before that whether it has to wait for the lock.
        One that does neither within `patience` seconds counts as started.
        """
        began, told = time.monotonic(), False
        while True:
            ended = process.poll() is not None
            said = log_file.read_text(errors='replace')
            if '[coordinator] ready' in said:
                return False
            if ended or time.monotonic() - began > patience:
                return ended
            if not told and '[coordinator] waiting' in said:
                print("Waiting for an earlier coordinator on this machine to end...", flush=True)
                told = True
            time.sleep(0.05)

    def _records_are_readable(self) -> bool:
        """Refuse a start on a damaged queue or history. A job would end as soon as it has its nodes."""
        # Without the scheduler's lock, for which `start` could wait without end: these files are
        # replaced as a whole, and nothing is changed here.
        from manage_continuous import ContinuousManager, DamagedRecord
        manager = ContinuousManager(self.state_dir)
        for read in (manager._read_queue, manager._read_history, manager._read_commit):
            try:
                read()
            except FileNotFoundError:
                pass                        # there need not be a history or a commit that was cut off
            except (DamagedRecord, OSError) as exc:
                print(f"✗ Cannot start: {exc}", file=sys.stderr)
                if not isinstance(exc.__cause__ or exc, OSError):
                    print("  With --reset, `start` begins with a new queue and keeps the old files.", file=sys.stderr)
                return False
        return True

    def _filters_match_queue(self, agents, weather, routes) -> bool:
        """Refuse a start whose filters the existing queue would silently ignore.

        --agents/--weather/--routes choose jobs when the queue is BUILT. Starting
        on an existing queue runs that queue as it is, so a filter that does not
        describe it would be dropped without a word (e.g. `start --agents tcp`
        running every agent already queued).
        """
        requested = {'--agents': agents, '--weather': weather, '--routes': routes}
        if not any(requested.values()):
            return True
        try:
            jobs = json.loads((self.state_dir / 'job_queue.json').read_text())['jobs']
            present = {'--agents': {str(j['agent']) for j in jobs},
                       '--weather': {str(j['weather']) for j in jobs},
                       '--routes': {str(j['route']) for j in jobs}}
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"[start][WARN] could not compare the filters with the existing queue: {e}")
            return True
        mismatched = [(flag, sorted(present[flag]), sorted({str(v) for v in values}))
                      for flag, values in requested.items()
                      if values and {str(v) for v in values} != present[flag]]
        if not mismatched:
            return True
        print("✗ A job queue already exists and does not match the filters given:", file=sys.stderr)
        for flag, have, want in mismatched:
            print(f"    {flag}: queue has {' '.join(have) or '(nothing)'}; requested {' '.join(want)}",
                  file=sys.stderr)
        print("  Filters only apply when the queue is built. Add --reset to rebuild the queue with\n"
              "  them (the current queue and its recorded progress are replaced), or start without\n"
              "  filters to continue the existing queue.", file=sys.stderr)
        return False

    # -- process identity (Linux /proc) -------------------------------------------
    @staticmethod
    def _proc_cmdline(pid: int) -> Optional[str]:
        """Command line of a process; None when it does not exist."""
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                return f.read().replace(b'\0', b' ').decode(errors='replace').strip()
        except FileNotFoundError:
            return None
        except OSError:
            return ''

    @staticmethod
    def _proc_start_ticks(pid: int) -> Optional[int]:
        """Start time of a process in clock ticks since boot (stat field 22)."""
        try:
            with open(f'/proc/{pid}/stat') as f:
                data = f.read()
            return int(data[data.rfind(')') + 2:].split()[19])
        except (OSError, ValueError, IndexError):
            return None

    def _coordinator_check(self, pid: int):
        """Whether `pid` is still the coordinator this campaign recorded.

        Returns (verdict, detail) with verdict one of:
          'ours'      - safe to signal
          'gone'      - no such process
          'elsewhere' - it was started on another host (detail = that host)
          'other'     - the PID now belongs to a different program
        """
        meta = {}
        try:
            meta = json.loads((self.state_dir / 'coordinator.meta.json').read_text())
        except (OSError, ValueError):
            pass
        if not isinstance(meta, dict) or meta.get('pid') != pid:
            meta = {}
        if meta.get('host') and meta['host'] != os.uname().nodename:
            return 'elsewhere', str(meta['host'])
        if not os.path.isdir('/proc/self'):
            return 'ours', 'not verified: no /proc on this system'
        cmdline = self._proc_cmdline(pid)
        if cmdline is None:
            return 'gone', ''
        started = self._proc_start_ticks(pid)
        if meta.get('start_ticks') is not None and started is not None:
            # Same PID and same start time: the very process `start` recorded.
            # (Its command line is not consulted: it reads empty for an instant
            # while a program is being loaded.)
            return ('ours', '') if started == meta['start_ticks'] else ('other', cmdline[:80])
        if self.coordinator_script.name not in cmdline:
            return 'other', cmdline[:80]
        return 'ours', ''

    def _recorded_slurm_jobs(self) -> List[str]:
        """Every SLURM job recorded for this campaign (latest submission first).

        current_slurm_job.txt is kept when the job ends (reports read it), while the
        markers are removed. So a job that is named there but has no marker has
        nothing to do with the campaign any more. It may still be running: a session
        opened with `salloc`, in which `start --local` did its work.
        """
        markers = self.state_dir / 'slurm_jobs'
        marked = sorted(m.name.split('.', 1)[0] for m in markers.iterdir() if m.is_file()) if markers.is_dir() else None
        ids = []
        try:
            latest = (self.state_dir / 'current_slurm_job.txt').read_text().strip()
            if marked is None or latest in marked:
                ids.append(latest)
        except OSError:
            pass
        ids.extend(marked or [])
        seen, out = set(), []
        for job_id in ids:
            if re.fullmatch(r'\d+(_\d+)?', job_id) and job_id not in seen:
                seen.add(job_id)
                out.append(job_id)
        return out

    @staticmethod
    def _slurm_state(job_id: str) -> Optional[List[str]]:
        """What SLURM says about a job: its state and how often it was started over, such as
        ['R', '0'], [] if the job has ended, and None without an answer."""
        try:
            reply = subprocess.run(['squeue', '-h', '-j', job_id, '-O', 'statecompact,restartcnt'],
                                   capture_output=True, text=True)
        except OSError:
            return None
        if reply.returncode == 0:
            return (reply.stdout or '').split()
        return [] if 'invalid job id' in (reply.stderr or '').lower() else None

    def _nodes_of_slurm_job(self, job_id: str) -> set:
        """The nodes on which a coordinator works in this SLURM job, by their markers."""
        markers = (self.state_dir / 'slurm_jobs').glob(f'{job_id}.*')
        return {marker.name.split('.', 1)[1] for marker in markers} - {'submitted'}

    def _forget_slurm_job(self, job_id: str, is_over: bool = True) -> None:
        job_file = self.state_dir / 'current_slurm_job.txt'
        try:
            if is_over and job_file.read_text().strip() == job_id:
                job_file.unlink()
        except OSError:
            pass
        markers = self.state_dir / 'slurm_jobs'
        if markers.is_dir():
            for marker in markers.glob(f'{job_id}.*'):
                try:
                    marker.unlink()
                except OSError:
                    pass
    
    def stop(self, force: bool = False):
        """Stop continuous collection.

        Signals the local coordinator this campaign recorded (after checking the
        PID still is that coordinator) and cancels every SLURM job recorded for
        it, but not the one that this coordinator was started in (`start --local`
        in an `salloc` session, or in a job script of one's own), unless other nodes
        of that job work on the campaign, too, or SLURM is about to start it again.
        A problem with one of them is reported and the rest still runs; the result
        is False if anything could not be stopped.

        Without --force a local coordinator stops taking jobs, stops the idle
        CARLA servers and the metrics daemon, and leaves evaluations that are
        already running (and their servers) to finish. --force ends those too.
        What is left on this machine without a coordinator is ended here: the
        workers of one that was killed, and servers whose evaluation has ended
        since an earlier `stop`.
        """
        from hpc_metrics import end_orphaned_workers, servers_of_campaign

        ok = True
        found = False
        signalled = False
        elsewhere = None
        session = None
        cancelled = 0
        pid_file = self.state_dir / 'coordinator.pid'
        meta_file = self.state_dir / 'coordinator.meta.json'
        node = os.environ.get('SLURMD_NODENAME') or os.uname().nodename
        try:
            meta = json.loads(meta_file.read_text())
            job_of_coordinator, restarts = meta.get('slurm_job'), str(meta.get('slurm_restarts') or '0')
            node = meta.get('node') or node
        except (OSError, ValueError, AttributeError):
            job_of_coordinator = restarts = None

        def forget_pid():
            for path in (pid_file, meta_file):
                try:
                    path.unlink()
                except OSError:
                    pass

        # Local coordinator first
        if pid_file.exists():
            found = True
            try:
                pid = int(pid_file.read_text().split()[0])
            except (OSError, ValueError, IndexError):
                pid = None
                print(f"Ignoring unreadable {pid_file}")
                forget_pid()
            if pid is not None:
                verdict, detail = self._coordinator_check(pid)
                if verdict != 'elsewhere':
                    session = job_of_coordinator
                if verdict == 'ours':
                    try:
                        if not force:       # it ends the others, but not what records a running job
                            os.kill(pid, signal.SIGTERM)
                        elif os.getpgid(pid) == pid:
                            os.killpg(pid, signal.SIGKILL)
                        else:
                            os.kill(pid, signal.SIGKILL)
                        print(f"Sent stop signal to coordinator {pid}")
                        signalled = True
                        if not force:
                            print("  Evaluations already running are left to finish, with their CARLA "
                                  "servers; use `stop --force` to end them now. Another `stop` ends the "
                                  "servers that are idle by then.")
                        forget_pid()
                    except ProcessLookupError:
                        print("Process not running")
                        forget_pid()
                    except Exception as e:
                        print(f"Error stopping process: {e}")
                        ok = False
                elif verdict == 'gone':
                    print(f"Coordinator {pid} is not running")
                    forget_pid()
                elif verdict == 'other':
                    print(f"PID {pid} no longer belongs to the coordinator (now: {detail or 'unknown'}); "
                          f"not signalling it. Removing the stale pid file.")
                    forget_pid()
                else:
                    elsewhere = detail
                    print(f"Coordinator {pid} was started on {detail}; it cannot be signalled from "
                          f"{os.uname().nodename}.")

        orphans = end_orphaned_workers(self.state_dir, force)
        for group in orphans:
            found = True
            print(f"Stopped workers that went on without their coordinator (process group {group})")

        # Every SLURM job recorded for this campaign
        over = set()
        for job_id in self._recorded_slurm_jobs():
            found = True
            state = self._slurm_state(job_id)
            # If SLURM has put the job back in its queue, or has started it once more, then
            # its script calls `start --local` again.
            if (job_id == session and self._nodes_of_slurm_job(job_id) <= {node}
                    and state in (None, ['R', restarts], ['S', restarts])):
                print(f"  SLURM job {job_id}, in which it was started, goes on.")
                self._forget_slurm_job(job_id, is_over=False)
                continue
            try:
                result = subprocess.run(['scancel', job_id], capture_output=True, text=True)
            except Exception as e:
                print(f"Error cancelling SLURM job {job_id}: {e}")
                ok = False
                continue
            err = (getattr(result, 'stderr', '') or '').strip()
            if result.returncode == 0 and state != []:
                print(f"✓ Cancelled SLURM job {job_id}")
                cancelled += 1
                over.add(job_id)
                self._forget_slurm_job(job_id)
            elif (result.returncode == 0        # SLURM 23.11 does not complain about a job that is over
                  or 'invalid job id' in err.lower() or 'already completing or completed' in err.lower()):
                print(f"SLURM job {job_id} has already ended")
                over.add(job_id)
                self._forget_slurm_job(job_id)
            else:
                print(f"Error cancelling SLURM job {job_id}: {err or 'scancel exited %s' % result.returncode}")
                ok = False

        if elsewhere and job_of_coordinator in over:
            print(f"  It ran in SLURM job {job_of_coordinator} and ended with it.")
            forget_pid()
        elif elsewhere and not cancelled:
            print(f"  Run `continuous_cli.py stop` on {elsewhere} to stop it.")
            ok = False

        # On a forced stop, also end what is left on this host and clear the
        # per-GPU health state
        here = (os.environ.get('SLURMD_NODENAME') or os.uname().nodename) if elsewhere else node
        if force:
            ok = self._stop_local_processes(here) and ok
            print("Cleaning up persistent CARLA instances...")
            self.cleanup_carla()
        elif (orphans or servers_of_campaign(self.state_dir)) and not signalled and not self._has_coordinator(here):
            found = True
            ok = self._stop_local_processes(here, '--idle-only') and ok
        if not found:
            print(f"Nothing to stop: no coordinator or SLURM job is recorded in {self.state_dir}")
        
        return ok

    def _has_coordinator(self, node: str) -> bool:
        """Whether a coordinator works on this node. It holds this lock until its end, when it stops
        its servers itself (see continuous_collection_persistent.sh)."""
        path = self.state_dir / f'coordinator_{node}.lock'
        if not path.exists():
            return False
        with open(path, 'a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return False
            except BlockingIOError:
                return True

    def _stop_local_processes(self, node: str, servers: str = '--kill-clients') -> bool:
        """Stop this host's metrics daemon and CARLA servers, with the evaluations on
        them or (`--idle-only`) only those without one. False if one is still there.

        Uses what the campaign recorded for this host (the server state file and
        the metrics pid file are per node), and the evaluators and servers that carry
        its name. On the login node of a SLURM run there is neither and nothing is
        done: cancelling the job ended those processes.
        """
        from hpc_metrics import evaluators_of_campaign, servers_of_campaign

        ok = True
        if ((self.state_dir / f'carla_servers_{node}.json').exists()
                or evaluators_of_campaign(self.state_dir)       # on a server that was started by hand
                or servers_of_campaign(self.state_dir)):
            print(f"Stopping {'idle' if servers == '--idle-only' else 'evaluators and'} CARLA servers on {node}...")
            try:
                ok = subprocess.run(['python3', str(self.project_root / 'carla_server_manager.py'), 'stop', servers],
                                    env=dict(os.environ, SLURMD_NODENAME=node), timeout=600).returncode == 0
            except Exception as e:
                print(f"Could not stop the CARLA servers on {node}: {e}")
                ok = False
        metrics_pid = self.state_dir / f'metrics_daemon_{node}.pid'
        if metrics_pid.exists():
            try:
                pid = int(metrics_pid.read_text().split()[0])
                if 'metrics_daemon.py' in (self._proc_cmdline(pid) or ''):
                    os.kill(pid, signal.SIGTERM)
                    print(f"✓ Stopped metrics daemon {pid}")
            except (OSError, ValueError, IndexError):
                pass
            try:
                metrics_pid.unlink()
            except OSError:
                pass
        return ok
    
    def cleanup_carla(self):
        """Clean up the per-GPU health state of the persistent CARLA instances"""
        # Try to use health manager if available
        health_manager = self.project_root / 'carla_health_manager.py'
        if health_manager.exists():
            subprocess.run(['python3', str(health_manager), 'cleanup'])
        
        # Clean up health files
        health_dir = self.state_dir / 'health'
        if health_dir.exists():
            for health_file in health_dir.glob('*.json'):
                health_file.unlink()
            print("✓ Cleaned up health files")
    
    def monitor(self, once: bool = False):
        """Launch the per-GPU health dashboard"""
        cmd = ['python3', str(self.monitor_script)]
        if once:
            cmd.append('status')
        else:
            cmd.extend(['monitor', '--interval', '30'])
        try:
            subprocess.run(cmd)
        except KeyboardInterrupt:
            pass
    
    def status(self) -> int:
        """Show current status"""
        rc = subprocess.run(['python3', str(self.manager_script), 'status']).returncode
        
        # Show current SLURM job if exists
        job_file = self.state_dir / 'current_slurm_job.txt'
        if job_file.exists():
            job_id = job_file.read_text().strip()
            print(f"\nCurrent SLURM job: {job_id}")
            
            # Get job details including node info
            try:
                result = subprocess.run(['scontrol', 'show', 'job', job_id],
                                    capture_output=True, text=True)
            except FileNotFoundError:   # no SLURM on this machine
                result = None
            if result is not None and result.returncode == 0:
                # Parse and show key details
                for line in result.stdout.split('\n'):
                    if any(keyword in line for keyword in ['JobState=', 'RunTime=', 'TimeLimit=', 'NodeList=']):
                        print(f"  {line.strip()}")
        
        # Per-GPU health, with nodes
        print("\n" + "="*40)
        print("CARLA INSTANCE HEALTH:")
        print("="*40)
        health_manager = self.project_root / 'carla_health_manager.py'
        if health_manager.exists():
            subprocess.run(['python3', str(health_manager), 'status'])
        return rc
    
    def reset(self, agents: list = None, weather: list = None, routes: list = None,
              smoke: bool = False, limit: int = None):
        """Reset job queue"""
        cmd = ['python3', str(self.manager_script), 'reset']
        if agents:
            cmd.extend(['--agents'] + agents)
        if weather:
            cmd.extend(['--weather'] + [str(w) for w in weather])
        if routes:
            cmd.extend(['--routes'] + routes)
        if smoke:
            cmd.append('--smoke')
        if limit:
            cmd.extend(['--limit', str(limit)])

        return subprocess.run(cmd).returncode == 0

    def reclaim(self, stale_hours: float = 6.0):
        """Recover jobs stuck in 'running' after a worker crash."""
        return subprocess.run(['python3', str(self.manager_script), 'reclaim',
                               '--stale-hours', str(stale_hours)]).returncode

    def prune(self, dry_run: bool = False):
        """Report pruning policy (retain all conditions)."""
        cmd = ['python3', str(self.manager_script), 'prune']
        if dry_run:
            cmd.append('--dry-run')
        return subprocess.run(cmd).returncode

    def validate_config(self, config: str = None, all_: bool = False):
        """Validate/introspect an agent pipeline YAML (delegates to tools/validate_config.py)."""
        tool = self.project_root / 'tools' / 'validate_config.py'
        cmd = ['python3', str(tool)]
        if all_ or not config:
            cmd.append('--all')
        else:
            cmd.append(config)
        return subprocess.run(cmd).returncode

    def new_agent(self, name: str, force: bool = False):
        """Scaffold a starter pipeline config at configs/<name>.yaml.

        Reuses an existing config's sensors (so they're valid) and a trivial
        FixedControl pipeline, giving a runnable skeleton to extend. Validates
        the result.
        """
        import yaml
        cfg_dir = self.project_root / 'leaderboard' / 'team_code' / 'configs'
        out = cfg_dir / f'{name}.yaml'
        if out.exists() and not force:
            print(f"✗ {out} already exists (use --force to overwrite)")
            return 1
        template = cfg_dir / 'tcp.yaml'
        sensors = []
        if template.exists():
            base = yaml.safe_load(open(template))
            for s in base.get('sensors', []):
                if s.get('id') in ('rgb', 'speed', 'imu', 'gps'):
                    sensors.append(s)
        scaffold = {
            'sensors': sensors or [{'type': 'sensor.speedometer', 'id': 'speed'}],
            'pipeline': [
                {'module': 'team_code.pipeline_modules', 'class': 'ExtractSpeed',
                 'args': {'sensor_id': 'speed', 'out_key': 'speed'}},
                {'module': 'team_code.pipeline_engine', 'class': 'FixedControl',
                 'args': {'throttle': 0.3, 'steer': 0.0, 'brake': 0.0}},
            ],
        }
        with open(out, 'w') as f:
            f.write(f"# Starter pipeline for agent '{name}'.\n"
                    f"# Extend the pipeline with stages from team_code.pipeline_modules;\n"
                    f"# see leaderboard/team_code/PIPELINE_MODULES.md and the tcp/lav/interfuser configs.\n"
                    f"# Validate with: python3 continuous_cli.py validate-config {out}\n\n")
            yaml.safe_dump(scaffold, f, sort_keys=False)
        print(f"✓ wrote {out}")
        return self.validate_config(str(out))
    
    def retry(self, max_attempts: Optional[int] = None):
        """Retry failed jobs"""
        limit = [] if max_attempts is None else ['--max-attempts', str(max_attempts)]
        return subprocess.run(['python3', str(self.manager_script), 'retry', *limit]).returncode
    
    def add_jobs(self, agent: str, weather: list = None, routes: list = None):
        """Add new jobs"""
        cmd = ['python3', str(self.manager_script), 'add', agent]
        if weather:
            cmd.extend(['--weather'] + [str(w) for w in weather])
        if routes:
            cmd.extend(['--routes'] + routes)
        
        return subprocess.run(cmd).returncode
    
    def cancel(self, agent: str = None):
        """Cancel pending jobs"""
        cmd = ['python3', str(self.manager_script), 'cancel']
        if agent:
            cmd.extend(['--agent', agent])
        
        return subprocess.run(cmd).returncode
    
    def export(self, output: str = 'collection_results.json'):
        """Export results"""
        return subprocess.run(['python3', str(self.manager_script), 'export',
                               '--output', output]).returncode
    
    def optimize(self):
        """Optimize runtime estimates"""
        return subprocess.run(['python3', str(self.manager_script), 'optimize']).returncode
    
    def analyze(self):
        """Show runtime analysis"""
        return subprocess.run(['python3', str(self.manager_script), 'analyze']).returncode
    
    def health(self, gpu_id: Optional[int] = None):
        """Show CARLA health status"""
        health_manager = self.project_root / 'carla_health_manager.py'
        if not health_manager.exists():
            print("Health manager (carla_health_manager.py) not found")
            return
        
        if gpu_id is not None:
            subprocess.run(['python3', str(health_manager), 'log', str(gpu_id)])
        else:
            subprocess.run(['python3', str(health_manager), 'status'])
    
    def restart_gpu(self, gpu_id: int, node: Optional[str] = None):
        """Request a CARLA restart for one GPU"""
        health_manager = self.project_root / 'carla_health_manager.py'
        if health_manager.exists():
            args = ['python3', str(health_manager), 'restart', str(gpu_id)]
            if node:
                args.extend(['--node', node])
            return subprocess.run(args).returncode == 0
        else:
            print("Health manager not found")
    
    def logs(self, tail: bool = False, job_id: Optional[int] = None, 
        gpu_id: Optional[int] = None):
        """View logs. False if there is nothing to show."""
        # The worker logs of a GPU, on every node, the latest first (persistent_carla_worker.sh
        # writes worker_<NODE>_gpu<id>.log), falling back to any log for that GPU.
        def _gpu_logs(gid):
            for pattern in (f'worker_*_gpu{gid}.log', f'*gpu{gid}*.log'):
                matches = sorted(self.log_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
                if matches:
                    return matches
            return []

        if job_id is not None:
            # A job can have been tried several times, each time by another worker.
            searched = _gpu_logs('*' if gpu_id is None else gpu_id)
            found = False
            for log in reversed(searched):
                shown = False
                with open(log, errors='replace') as lines:
                    for line in lines:
                        heading = re.search(r'Starting Job #(\d+)', line)
                        if heading:                     # of this job, or of the one after it
                            shown = int(heading.group(1)) == job_id
                            if shown:
                                found = True
                                print(f"\n=== Job {job_id} in {log.name} ===")
                        if shown and line.strip('=\n'):      # without the rules around the headings
                            print(line, end='')
            if not found:
                print(f"Job {job_id} not found in {', '.join(log.name for log in searched) or self.log_dir}")
            return found

        elif gpu_id is not None:
            logs = _gpu_logs(gpu_id)
            if not logs:
                print(f"No log found for GPU {gpu_id}")
                return False
            # The last portion, or what is added from now on
            subprocess.run(['tail', *(['-f'] if tail else ['-n', '100']), str(logs[0])])
        
        else:
            # Show summary of all GPU logs (covers both naming schemes)
            gpu_logs = sorted(self.log_dir.glob('*gpu*.log'))
            
            if gpu_logs:
                print("Available GPU logs:")
                for log in gpu_logs:
                    size = log.stat().st_size / (1024 * 1024)  # Size in MB
                    print(f"  {log.name}: {size:.1f} MB")
                print("\nUse --gpu <id> to view a specific GPU log")
            else:
                print("No GPU logs found")
                return False
        return True
    
    def summary(self):
        """Generate and display summary report. False if there is none."""
        from manage_continuous import ContinuousManager
        manager = ContinuousManager(self.state_dir)
        try:
            queue_data = manager._read_queue()
            completed_data = manager._read_history() if manager.completed_file.exists() else {'jobs': []}
            gpu_status = manager._load_gpu_status()
            
            print("\n" + "="*60)
            print("CONTINUOUS COLLECTION SUMMARY")
            print("="*60)

            # Overall statistics — derive from job statuses (the stored
            # 'total'/'completed' counters are never updated after reset).
            jobs = queue_data.get('jobs', [])
            total = len(jobs)
            def _n(*st):
                return sum(1 for j in jobs if j.get('status') in st)
            completed = _n('completed')
            failed = _n('failed')
            pending = _n('pending')
            running = _n('assigned', 'running')

            print("\nOverall Statistics:")
            print(f"  Total jobs: {total}")
            if total > 0:
                print(f"  Completed: {completed} ({100*completed/total:.1f}%)")
            else:
                print("  Completed: 0")
            print(f"  Failed:    {failed}")
            print(f"  Running:   {running}")
            print(f"  Pending:   {pending}")

            # Time statistics
            avg_time = None
            durations = [j['duration'] for j in completed_data.get('jobs', []) if j.get('duration')]
            if durations:
                total_time = sum(durations)
                avg_time = total_time / len(durations)
                print("\nTime Statistics:")
                print(f"  Total job runtime: {timedelta(seconds=int(total_time))}")
                print(f"  Average duration:  {timedelta(seconds=int(avg_time))}")
                print(f"  Min/Max:           {timedelta(seconds=int(min(durations)))} - "
                      f"{timedelta(seconds=int(max(durations)))}")

            # GPU statistics — gpu_status.json is the v2 namespaced format
            # {"nodes": {node: {gpu: {jobs_completed, total_runtime}}}};
            # fall back to a legacy flat {gpu: {...}} map.
            nodes = gpu_status.get('nodes') if isinstance(gpu_status, dict) else None
            if not isinstance(nodes, dict) or not nodes:
                flat = {k: v for k, v in (gpu_status or {}).items() if isinstance(v, dict) and 'jobs_completed' in v}
                nodes = {'(local)': flat} if flat else {}
            total_gpu_time = 0
            rows = []
            # total_runtime holds the failed attempts as well, so the average comes from
            # the history of the completed ones.
            finished = {}
            for j in completed_data.get('jobs', []):
                if j.get('status') == 'completed' and j.get('duration'):
                    finished.setdefault((str(j.get('node')), str(j.get('gpu'))), []).append(j['duration'])
            for node in sorted(nodes):
                for gpu_id in sorted(nodes[node], key=lambda x: int(x) if str(x).isdigit() else 0):
                    gi = nodes[node][gpu_id]
                    jobs_done = gi.get('jobs_completed', 0)
                    runtime = gi.get('total_runtime', 0)
                    total_gpu_time += runtime
                    if jobs_done > 0:
                        times = finished.get((str(node), str(gpu_id)))
                        rows.append((node, gpu_id, jobs_done, times and sum(times) / len(times)))
            if rows:
                print("\nGPU Performance:")
                for node, gpu_id, jobs_done, avg in rows:
                    print(f"  {node} GPU {gpu_id}: {jobs_done} jobs"
                          + (f", avg {timedelta(seconds=int(avg))}" if avg else ""))

            # Efficiency: useful GPU-time (sum of completed-job durations) over
            # total GPU busy-time. Only meaningful with both numbers present.
            completed_durations = [j['duration'] for j in completed_data.get('jobs', [])
                                   if j.get('duration') and j.get('status') == 'completed']
            if total_gpu_time > 0 and completed_durations:
                efficiency = sum(completed_durations) / total_gpu_time * 100
                print(f"\nEfficiency: {efficiency:.1f}% (completed-job time / total GPU busy-time)")

            print("="*60)
            return True
            
        except FileNotFoundError:
            print("No collection data found. Start a collection first.")
        except Exception as e:
            print(f"Error generating summary: {e}")
        return False
    
    def check_mode(self):
        """Display the current configuration"""
        print("\nCurrent Configuration:")
        print(f"  Project root: {self.project_root}")
        print(f"  Coordinator script: {self.coordinator_script.name}")
        print("\nPersistent CARLA servers:")
        print("  ✓ One CARLA instance per GPU")
        print("  ✓ No restarts between jobs")
        print("  ✓ Health monitoring via shared files (heartbeats)")
        print("  ✓ Recovery via `reclaim` (stuck jobs) and `restart-gpu` (manual)")


def add_slurm_arguments(parser):
    """Add SLURM configuration arguments to a parser"""
    slurm_group = parser.add_argument_group('SLURM configuration')
    
    slurm_group.add_argument('--slurm-nodes', type=str,
                            help='Number of nodes (e.g., "2" or "2-4")')
    slurm_group.add_argument('--slurm-nodelist', type=str,
                            help='Specific nodes (e.g., "node[01-04]")')
    slurm_group.add_argument('--slurm-exclude', type=str,
                            help='Nodes to exclude')
    slurm_group.add_argument('--slurm-gpus', type=int,
                            help='GPUs per node (default: 8)')
    slurm_group.add_argument('--slurm-time', type=str,
                            help='Time limit (e.g., "72:00:00")')
    slurm_group.add_argument('--slurm-partition', type=str,
                            help='Partition/queue name')
    slurm_group.add_argument('--slurm-qos', type=str,
                            help='Quality of service')
    slurm_group.add_argument('--slurm-account', type=str,
                            help='Account for billing')
    slurm_group.add_argument('--slurm-mem', type=str,
                            help='Memory per node (e.g., "128G")')
    slurm_group.add_argument('--slurm-cpus', type=int,
                            help='CPUs per task')
    slurm_group.add_argument('--slurm-no-exclusive', '--slurm-exclusive',
                            dest='slurm_exclusive', action='store_false',
                            help='Disable exclusive node allocation '
                                 '(--slurm-exclusive is the old spelling of the same switch)')
    slurm_group.add_argument('--slurm-mail-type', type=str,
                            help='Mail notifications (e.g., "BEGIN,END,FAIL")')
    slurm_group.add_argument('--slurm-mail-user', type=str,
                            help='Email address for notifications')
    slurm_group.add_argument('--slurm-extra', nargs='+', action='extend', metavar='OPTION',
                            help='Extra sbatch option, written with "=": --slurm-extra=--constraint=v100. '
                                 'Give it once for each option')


def main():
    sys.stdout.reconfigure(line_buffering=True)     # in a file, too, before what the programs it starts say
    parser = argparse.ArgumentParser(
        description='Unified CLI for continuous data collection with dynamic SLURM support',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start with custom SLURM configuration
  python continuous_cli.py start --slurm \\
      --slurm-nodes 2 --slurm-gpus 4 --slurm-time 48:00:00
  
  # Use specific nodes
  python continuous_cli.py start --slurm \\
      --slurm-nodelist "node[01-02]" --slurm-partition gpu_large
  
  # Start with email notifications
  python continuous_cli.py start --slurm \\
      --slurm-mail-type "BEGIN,END,FAIL" --slurm-mail-user me@example.com
  
  # Custom memory and CPU allocation
  python continuous_cli.py start --slurm \\
      --slurm-mem 256G --slurm-cpus 32
  
  # Add extra SLURM directives
  python continuous_cli.py start --slurm \\
      --slurm-extra=--constraint=v100 --slurm-extra=--gres-flags=enforce-binding
        """
    )
    
    # Global options
    # No default: without the flag the campaign follows $PROJECT_ROOT (else the
    # current directory) and $STATE_DIR / $LOG_DIR / $DATASET_DIR, like the
    # workers and the result tools. Giving the flag selects that root's own
    # collection_state/, logs/ and dataset/ instead.
    parser.add_argument('--project-root', default=None,
                       help='Project root directory. Default: $PROJECT_ROOT or the current directory, '
                            'with $STATE_DIR, $LOG_DIR and $DATASET_DIR honoured; when given, '
                            'those three are taken from inside this root')
    # Persistent CARLA (one server per GPU) is the only mode. The flag that used
    # to select it is still accepted, before or after the subcommand, so existing
    # commands and scripts keep working; it has no effect.
    parser.add_argument('--persistent', action='store_true', help=argparse.SUPPRESS)
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Start command with SLURM options
    start_parser = subparsers.add_parser('start', help='Start collection')
    start_parser.add_argument('--slurm', action='store_true', help='Use SLURM')
    start_parser.add_argument('--local', action='store_true', help='Run locally')
    start_parser.add_argument('--agents', nargs='+', help='Agents to include, such as tcp')
    start_parser.add_argument('--weather', nargs='+', type=int, help='Weather indices, 0 to 20')
    start_parser.add_argument('--routes', nargs='+', help='Route files, such as routes_town01_tiny.xml')
    # Queue control at start time (a reset runs only if one of these is given).
    start_parser.add_argument('--reset', action='store_true', help='Reset the queue before starting')
    start_parser.add_argument('--smoke', action='store_true', help='Reset to the tiny validation queue (implies --reset)')
    start_parser.add_argument('--limit', type=int, default=None, help='Cap the queue at N jobs on reset (implies --reset)')
    # Runtime knobs (forwarded to the workers on every node).
    start_parser.add_argument('--sif', help='Path to CARLA Singularity image (sets CARLA_SIF)')
    start_parser.add_argument('--job-timeout', type=int, help='Per-job wall-clock cap, seconds (JOB_TIMEOUT_SEC)')
    start_parser.add_argument('--agent-gpu-offset', type=int, help='Offset agent GPU from its CARLA GPU (AGENT_GPU_OFFSET; 0=co-locate)')
    start_parser.add_argument('--agent-gpu-pin', type=int, help='Force all agents onto one GPU (AGENT_GPU_PIN; benchmark)')
    start_parser.add_argument('--dead-server-backoff', type=int, help='Sleep seconds after skipping a dead server (DEAD_SERVER_BACKOFF_SEC)')
    start_parser.add_argument('--seed', type=int, help='Fixed RNG seed for scenario spawns + traffic manager (RUN_SEED; reproducible eval)')

    # Add SLURM configuration options to start command
    add_slurm_arguments(start_parser)
    
    # Stop command
    stop_parser = subparsers.add_parser('stop', help='Stop collection')
    stop_parser.add_argument('--force', action='store_true',
                             help='Also end running evaluations, CARLA servers and the metrics daemon on this host')
    
    # Monitor command
    monitor_parser = subparsers.add_parser('monitor', help='Monitor progress')
    monitor_parser.add_argument('--once', action='store_true', help='Show once and exit')
    
    # Status command
    subparsers.add_parser('status', help='Show status')
    
    # Check-mode command
    subparsers.add_parser('check-mode', help='Show current configuration')
    
    # Health command
    health_parser = subparsers.add_parser('health', help='Show CARLA health')
    health_parser.add_argument('gpu_id', nargs='?', type=int, help='GPU ID for detailed info')
    
    # Restart-gpu command
    restart_parser = subparsers.add_parser('restart-gpu', help='Request a CARLA restart for one GPU')
    restart_parser.add_argument('gpu_id', type=int, help='GPU ID to restart')
    
    restart_parser.add_argument('--node', help='Compute node owning the local GPU ordinal')

    # Reset command
    reset_parser = subparsers.add_parser('reset', help='Reset queue')
    reset_parser.add_argument('--agents', nargs='+', help='Agents to include, such as tcp')
    reset_parser.add_argument('--weather', nargs='+', type=int, help='Weather indices, 0 to 20')
    reset_parser.add_argument('--routes', nargs='+', help='Route files, such as routes_town01_tiny.xml')
    reset_parser.add_argument('--smoke', action='store_true',
                              help='Tiny validation queue (single-route files + weather 0)')
    reset_parser.add_argument('--limit', type=int, default=None,
                              help='Cap total jobs, interleaved across agents')

    # Reclaim command (recover stuck 'running' jobs after a worker crash)
    reclaim_parser = subparsers.add_parser('reclaim', help='Recover jobs stuck running after a worker crash')
    reclaim_parser.add_argument('--stale-hours', type=float, default=6.0,
                                help='Hours before a running job is considered stale (default 6)')

    # Compatibility command retained for existing workflows.
    prune_parser = subparsers.add_parser('prune', help='Report pruning policy (retain all conditions)')
    prune_parser.add_argument('--dry-run', action='store_true', help='Report without modifying the queue')

    # Validate-config command (offline pipeline validation + introspection)
    vc_parser = subparsers.add_parser('validate-config', help='Validate/introspect an agent pipeline YAML (no CARLA)')
    vc_parser.add_argument('config', nargs='?', help='Path to an agent config (default: all in configs/)')
    vc_parser.add_argument('--all', action='store_true', help='Validate every config')

    # New-agent command (scaffold a starter pipeline config)
    na_parser = subparsers.add_parser('new-agent', help='Scaffold a starter agent pipeline config')
    na_parser.add_argument('name', help='Agent name (creates configs/<name>.yaml)')
    na_parser.add_argument('--force', action='store_true', help='Overwrite if the config exists')
    
    # Retry command
    retry_parser = subparsers.add_parser('retry', help='Retry failed')
    retry_parser.add_argument('--max-attempts', type=int, default=None,
                              help='Only jobs with fewer attempts than this (default: every failed job)')
    
    # Add command
    add_parser = subparsers.add_parser('add', help='Add jobs')
    add_parser.add_argument('agent', help='Agent name')
    add_parser.add_argument('--weather', nargs='+', type=int, help='Weather indices, 0 to 20')
    add_parser.add_argument('--routes', nargs='+', help='Route files, such as routes_town01_tiny.xml')
    
    # Cancel command
    cancel_parser = subparsers.add_parser('cancel', help='Cancel jobs')
    cancel_parser.add_argument('--agent', help='Specific agent')
    
    # Export command
    export_parser = subparsers.add_parser('export', help='Export results')
    # Accept both `export results.json` (positional) and `export --output results.json`
    # (matches manage_continuous.py and the common convention).
    export_parser.add_argument('output', nargs='?', default='results.json')
    export_parser.add_argument('--output', '-o', dest='output_flag', default=None,
                               help='Output file (overrides the positional argument)')
    
    # Optimize command
    subparsers.add_parser('optimize', help='Optimize estimates')
    
    # Analyze command
    subparsers.add_parser('analyze', help='Analyze runtimes')
    
    # Logs command
    logs_parser = subparsers.add_parser('logs', help='View logs')
    logs_parser.add_argument('--tail', '-f', action='store_true', help='Follow log')
    logs_parser.add_argument('--job', type=int, help='Job ID')
    logs_parser.add_argument('--gpu', type=int, help='GPU ID')
    
    # Summary command
    subparsers.add_parser('summary', help='Show summary')
    
    # Cleanup command
    subparsers.add_parser('cleanup', help='Clear per-GPU CARLA health state')
    
    # Accept the no-op --persistent after the subcommand too (see above).
    # SUPPRESS keeps a subparser from adding/resetting the attribute.
    for sub_parser in subparsers.choices.values():
        sub_parser.add_argument('--persistent', action='store_true',
                                default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # These two only look at or write configuration files.
    cli = ContinuousCLI(args.project_root, create_dirs=args.command not in ('validate-config', 'new-agent'))
    
    # Execute commands
    if args.command == 'start':
        use_slurm = args.slurm if args.slurm or args.local else None
        if args.local:
            use_slurm = False

        # Apply runtime knobs / SIF to the env so they reach the workers.
        if getattr(args, 'sif', None):
            os.environ['CARLA_SIF'] = args.sif
        for attr, env_name in (('job_timeout', 'JOB_TIMEOUT_SEC'),
                               ('agent_gpu_offset', 'AGENT_GPU_OFFSET'),
                               ('agent_gpu_pin', 'AGENT_GPU_PIN'),
                               ('dead_server_backoff', 'DEAD_SERVER_BACKOFF_SEC'),
                               ('seed', 'RUN_SEED')):
            v = getattr(args, attr, None)
            if v is not None:
                os.environ[env_name] = str(v)

        # Always build the SLURM config: SLURM may still be auto-detected in
        # start() (neither --slurm nor --local given), and a local run reads the
        # GPU count from it.
        slurm_config = SLURMConfig.from_args(args)

        started = cli.start(use_slurm, args.agents, args.weather, args.routes, slurm_config,
                            reset_queue=args.reset, smoke=args.smoke, limit=args.limit)
        sys.exit(0 if started else 1)
    
    elif args.command == 'stop':
        sys.exit(0 if cli.stop(args.force) else 1)
    
    elif args.command == 'monitor':
        cli.monitor(args.once)
    
    elif args.command == 'status':
        sys.exit(cli.status())
    
    elif args.command == 'check-mode':
        cli.check_mode()
    
    elif args.command == 'health':
        cli.health(args.gpu_id if 'gpu_id' in args else None)
    
    elif args.command == 'restart-gpu':
        sys.exit(0 if cli.restart_gpu(args.gpu_id, args.node) else 1)
    
    elif args.command == 'reset':
        sys.exit(0 if cli.reset(args.agents, args.weather, args.routes, smoke=args.smoke, limit=args.limit) else 1)

    elif args.command == 'reclaim':
        sys.exit(cli.reclaim(args.stale_hours))

    elif args.command == 'prune':
        sys.exit(cli.prune(getattr(args, 'dry_run', False)))

    elif args.command == 'validate-config':
        sys.exit(cli.validate_config(getattr(args, 'config', None), getattr(args, 'all', False)))

    elif args.command == 'new-agent':
        sys.exit(cli.new_agent(args.name, getattr(args, 'force', False)))
    
    elif args.command == 'retry':
        sys.exit(cli.retry(args.max_attempts))
    
    elif args.command == 'add':
        sys.exit(cli.add_jobs(args.agent, args.weather, args.routes))
    
    elif args.command == 'cancel':
        sys.exit(cli.cancel(args.agent))
    
    elif args.command == 'export':
        sys.exit(cli.export(getattr(args, 'output_flag', None) or args.output))
    
    elif args.command == 'optimize':
        sys.exit(cli.optimize())
    
    elif args.command == 'analyze':
        sys.exit(cli.analyze())
    
    elif args.command == 'logs':
        sys.exit(0 if cli.logs(args.tail, args.job, args.gpu) else 1)
    
    elif args.command == 'summary':
        sys.exit(0 if cli.summary() else 1)
    
    elif args.command == 'cleanup':
        cli.cleanup_carla()


if __name__ == '__main__':
    main()