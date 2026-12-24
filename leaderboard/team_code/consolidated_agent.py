"""
Universal, modular agent wrapper for HPC-CARLA.

This module implements a four-stage pipeline around arbitrary CARLA
Leaderboard agents (InterFuser, LAV, TCP, ...):

    Stage 1  (Sensor specification):
        - Build sensor specs from a YAML config or the underlying agent's
          own `sensors()` definition.
        - Create per-sensor output directories for standardized dataset
          collection.

    Stage 2  (Data collection):
        - Save raw sensor streams from CARLA into the standardized
          directory layout, irrespective of the underlying agent.

    Stage 3  (Agent inference):
        - Dynamically import and instantiate the real driving agent as
          specified in the YAML config.
        - Delegate control decisions to its original `run_step`.

    Stage 4  (Control post-processing):
        - Apply optional global safety / sanity constraints to the
          returned `carla.VehicleControl`.

The intent is to keep the wrapper maximally agent-agnostic while
preserving near-original behaviour for InterFuser, LAV, TCP, etc.
"""

import gc
import inspect
import io
import math
import os
import json
import datetime
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import importlib
import importlib.util

import numpy as np
import cv2
import yaml

import carla
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track

try:
    # Preferred when imported as team_code.consolidated_agent
    from .pipeline_engine import PipelineEngine, build_sensor, config_problems, instantiate
except ImportError:
    # The Leaderboard imports the agent by its file name, as a module without a package.
    from team_code.pipeline_engine import PipelineEngine, build_sensor, config_problems, instantiate

STORAGE_ERRORS_FILE = "storage_errors.json"
storage_error_note = None  # type: ignore
try:
    from .sensor_stager import SensorStager, STORAGE_ERRORS_FILE, storage_error_note  # type: ignore
except Exception:  # pragma: no cover
    try:
        from sensor_stager import SensorStager, STORAGE_ERRORS_FILE, storage_error_note  # type: ignore
    except Exception:
        try:
            from team_code.sensor_stager import (  # type: ignore
                SensorStager, STORAGE_ERRORS_FILE, storage_error_note)
        except Exception:
            SensorStager = None  # type: ignore


# -------------------------------------------------------------------------
# Helper utilities
# -------------------------------------------------------------------------


def get_entry_point() -> str:
    """Entrypoint name expected by the CARLA Leaderboard."""
    return "ConsolidatedAgent"


def _dynamic_import(module_path: str, class_name: str):
    """
    Import a class dynamically from a module path.

    Parameters
    ----------
    module_path : str
        Dotted Python module path, e.g. "team_code.interfuser_agent_orig".
    class_name : str
        Name of the class inside that module.

    Returns
    -------
    type
        The imported class object.
    """
    module = importlib.import_module(module_path)
    try:
        cls = getattr(module, class_name)
    except AttributeError as exc:
        raise ImportError(
            f"Class '{class_name}' not found in module '{module_path}'"
        ) from exc
    return cls


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _accepts(fn, *args) -> bool:
    """Whether `fn` can be called with these arguments, as far as its signature tells.

    Trying the call and catching its TypeError cannot tell a refused argument from a
    mistake inside the function, which then ran a second time.
    """
    try:
        inspect.signature(fn).bind(*args)
    except TypeError:
        return False
    except ValueError:                  # no signature to read
        pass
    return True


def _now_string() -> str:
    now = datetime.datetime.now()
    return "_".join(f"{x:02d}" for x in (now.month, now.day, now.hour, now.minute, now.second))


# -------------------------------------------------------------------------
# ConsolidatedAgent
# -------------------------------------------------------------------------


class ConsolidatedAgent(AutonomousAgent):
    """
    Agent-agnostic wrapper with a four-stage modular pipeline.

    The wrapper is configured by a YAML file whose path is provided either
    via the Leaderboard `--agent-config` argument or via the AGENT_CONFIG
    environment variable.

    Expected YAML schema (minimal):

        agent:
          name: interfuser          # For directory naming / metadata
          module: team_code.interfuser_agent_orig
          class_name: InterfuserAgent
          config_file: path/to/interfuser_conf.py   # Passed to agent.setup(...)

        # Optional: explicit sensor definitions. If omitted, the wrapper
        # will fall back to `agent.sensors()`.
        sensors:
          - id: rgb
            type: sensor.camera.rgb
            x: 1.5
            y: 0.0
            z: 2.0
            roll: 0.0
            pitch: 0.0
            yaw: 0.0
            width: 800
            height: 600
            fov: 90

        # Optional: external config exclusively for the wrapper or downstream
        # consumers. The format is intentionally generic.
        external_config:
          format: python    # or "yaml"
          path: path/to/config.py
          class_name: GlobalConfig
          attribute: null

        # Optional data collection toggle
        collect_data: true

    The intent is that adding a new agent is done by:
        1) placing its original code somewhere on PYTHONPATH,
        2) creating a YAML file pointing to its module/class/config,
        3) (optionally) defining a sensor list and external_config.
    """

    # The Leaderboard expects each agent to define this
    track = Track.SENSORS

    def __init__(self, path_to_conf_file: str = "") -> None:
        # NOTE: The CARLA Leaderboard instantiates agents as:
        #   agent = AgentClass(args.agent_config)
        # and the base `AutonomousAgent.__init__` immediately calls `setup()`.
        # Therefore, we must:
        #   1) accept `path_to_conf_file` here,
        #   2) initialize our own fields BEFORE calling `super().__init__`,
        #      because `setup()` relies on them.

        # Runtime config (from YAML)
        self._config: Optional[Dict[str, Any]] = None
        self._config_path: Optional[str] = None

        # Optional "external_config" loaded by the wrapper
        self.external_config: Optional[Any] = None

        # Underlying "real" agent (InterFuser/LAV/TCP/...)
        self._inner_agent: Optional[Any] = None

        # Optional config-defined pipeline for *new* agents
        self._pipeline: Optional[Any] = None

        # Last output control (for pipeline warmup / frame skipping)
        self._pipeline_last_control: Optional[carla.VehicleControl] = None

        # Data collection
        self.collect_data: bool = False
        self.save_root: Optional[str] = None
        self.save_path: Optional[str] = None
        self.sensor_data_paths: Dict[str, str] = {}
        self._global_step: int = -1

        # Per-run collection counters (used for coverage plots)
        self._frames_saved_by_sensor: Dict[str, int] = {}
        self._data_collection_started_at: Optional[str] = None

        # WekaFS-friendly sensor writer (node-local staging + tar shards).
        # Created in _initialize_data_collection once save_path is known.
        self._stager = None

        # Dataset writes that failed with an I/O error (see _note_storage_error).
        self._storage_errors: int = 0
        self._storage_errors_before: Optional[int] = None
        self._storage_first_error: Optional[Dict[str, Any]] = None
        self._storage_last_error: Optional[str] = None

        # Cached sensor list built in Stage 1
        self._sensor_list: Optional[List[Dict[str, Any]]] = None

        # Cache sensor types by id (used for stable dataset folder naming)
        self._sensor_type_by_id: Dict[str, str] = {}

        # Optional extension hooks (all no-op unless configured)
        self._extensions_loaded: bool = False
        self._extensions: List[Any] = []

        super().__init__(path_to_conf_file)

    # ------------------------------------------------------------------
    # Configuration / setup
    # ------------------------------------------------------------------

    def setup(self, path_to_conf_file: str) -> None:
        """
        Leaderboard-standard setup entrypoint.

        The Leaderboard calls:
            agent = ConsolidatedAgent()
            agent.setup(path_to_conf_file)

        In our case, `path_to_conf_file` is expected to be the YAML file
        described above. If not provided, we fall back to AGENT_CONFIG.
        """
        # Ensure AGENT_CONFIG is available for `sensors()`-before-setup cases.
        if path_to_conf_file:
            os.environ.setdefault("AGENT_CONFIG", path_to_conf_file)

        # Stage 0: load wrapper config & initialize inner agent / dataset.
        self._ensure_config_loaded(path_hint=path_to_conf_file)
        self._ensure_extensions_loaded()
        self._ensure_pipeline_or_inner_loaded()
        self._initialize_data_collection()

        # Allow extensions to do any late initialization.
        self._call_extension_hook("on_setup")

    # ------------------------------------------------------------------
    # Stage 1 – Sensor specification
    # ------------------------------------------------------------------

    def sensors(self) -> List[Dict[str, Any]]:
        """
        Stage 1: build the list of CARLA sensors.

        Priority:
            1. Use explicit `sensors:` from the YAML config if present.
            2. Otherwise, query the underlying agent's `sensors()` method.
        """
        if self._sensor_list is not None:
            return self._sensor_list

        # Make sure we have a config (needed even for sensors)
        self._ensure_config_loaded(path_hint=None)
        self._ensure_extensions_loaded()
        self._ensure_pipeline_or_inner_loaded()

        sensor_specs = self._config.get("sensors", None)

        if sensor_specs is None and self._pipeline is None and hasattr(self._inner_agent, "sensors"):
            # Directly reuse underlying agent's sensors definition
            sensors = self._inner_agent.sensors()
        else:
            # Build sensors from YAML's generic list
            sensors = self._build_sensors_from_config(sensor_specs)

        if not isinstance(sensors, list):
            raise TypeError(f"Agent sensors() must return a list, got {type(sensors)!r}")

        # Allow extensions to modify the sensor list (opt-in).
        sensors = self._call_extension_hook_chain("on_sensors", sensors) or sensors
        if not isinstance(sensors, list):
            raise TypeError(f"Extension on_sensors must return a list, got {type(sensors)!r}")

        # Cache sensor types by id for stable folder naming later.
        try:
            self._sensor_type_by_id = {
                s.get("id"): s.get("type")
                for s in sensors
                if isinstance(s, dict) and s.get("id") and s.get("type")
            }
        except Exception:
            self._sensor_type_by_id = {}

        # Attach per-sensor output directories
        self._setup_sensor_directories(sensors)

        self._sensor_list = sensors
        return sensors

    def _build_sensors_from_config(self, sensor_specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert YAML sensor specs into the Leaderboard-compatible list.

        YAML entries look like:

            - id: rgb
              type: sensor.camera.rgb
              x: 1.5
              y: 0.0
              z: 2.0
              roll: 0.0
              pitch: 0.0
              yaw: 0.0
              width: 800
              height: 600
              fov: 90

        See build_sensor for what may be left out. The LiDAR settings a YAML does not
        give are the Leaderboard's to set (agent_wrapper.py), so that the agents get the
        LiDAR of its benchmark.
        """
        if not isinstance(sensor_specs, list) or not sensor_specs:
            raise ValueError("'sensors' must be a non-empty list, not %r" % (sensor_specs,))
        return [build_sensor(spec) for spec in sensor_specs]

    def _setup_sensor_directories(self, sensors: List[Dict[str, Any]]) -> None:
        """
        Create per-sensor directories under `self.save_path`.

        This is part of Stage 1 logically, but depends on dataset path
        which is initialized once the YAML is available.
        """
        if not self.collect_data or self.save_path is None:
            return

        for sensor in sensors:
            sensor_id = sensor["id"]
            folder_name = self._get_sensor_folder_name(sensor["type"], sensor_id)
            try:
                self.sensor_data_paths[sensor_id] = self._sensor_dir(folder_name)
            except OSError as exc:
                # Not a reason to reject the agent's sensors; the directory is
                # created again on the first frame (see _save_sensor_data).
                self._note_storage_error("creating the %s directory" % folder_name, exc)

    def _sensor_dir(self, folder_name: str) -> str:
        """Directory a per-frame sensor file is written to.

        When the WekaFS-friendly stager is active this is a NODE-LOCAL staging
        dir (frames are later rolled into tar shards on /scratch); otherwise it
        is the legacy per-sensor subdir directly under save_path on /scratch.
        """
        if self._stager is not None and getattr(self._stager, "enabled", False):
            return self._stager.dir_for(folder_name)
        sensor_path = os.path.join(self.save_path, folder_name)
        os.makedirs(sensor_path, exist_ok=True)
        return sensor_path

    @staticmethod
    def _get_sensor_folder_name(sensor_type: str, sensor_id: str) -> str:
        """
        Map a sensor (type, id) to a folder name.

        This is intentionally simple but stable; if you have an existing
        dataset layout, you can adjust this mapping to match.
        """
        if "camera" in sensor_type:
            return f"rgb_{sensor_id}"
        if "lidar" in sensor_type:
            return f"lidar_{sensor_id}"
        if "gnss" in sensor_type or "gps" in sensor_id.lower():
            return "gps"
        if "imu" in sensor_type:
            return "imu"
        if "speedometer" in sensor_type or sensor_id.lower() == "speed":
            return "measurements"
        return sensor_id

    # ------------------------------------------------------------------
    # Stage 2 – Data collection
    # ------------------------------------------------------------------

    def run_step(self, input_data: Dict[str, Tuple[int, Any]], timestamp: float) -> carla.VehicleControl:
        """
        The main control loop called by the Leaderboard.

        Stage 2: Save raw sensor data.
        Stage 3: Delegate to underlying agent.
        Stage 4: Apply global control post-processing.
        """
        self._global_step += 1

        # Ensure full initialization (for the first call when run_step is
        # invoked before setup() for any reason).
        self._ensure_config_loaded(path_hint=None)
        self._ensure_extensions_loaded()
        self._ensure_pipeline_or_inner_loaded()
        self._initialize_data_collection()

        # Stage 2: standardized dataset output. A failed write is a storage
        # problem, not the agent's: raised from here it would be recorded as
        # "Agent crashed". It is noted for the scheduler and driving goes on.
        if self.collect_data:
            try:
                self._save_sensor_data(input_data, timestamp)
            except OSError as exc:
                self._note_storage_error("saving sensor data", exc)

        # Optional: allow extensions to transform the input before inference.
        input_data = self._call_extension_hook_chain("on_before_run_step", input_data, timestamp) or input_data
        if not isinstance(input_data, dict):
            raise TypeError(
                f"Extension on_before_run_step must return a dict, got {type(input_data)!r}"
            )

        # Stage 3: inference
        if self._pipeline is not None:
            ctx = {
                "agent": self,
                "input_data": input_data,
                "timestamp": timestamp,
                "global_step": self._global_step,
                "last_control": self._pipeline_last_control,
                "config": self._config,
                "external_config": self.external_config,
            }
            ctx = self._pipeline.run(ctx)
            control = ctx.get("control")
        else:
            control = self._inner_agent.run_step(input_data, timestamp)

        control = self._coerce_control(control)
        if self._pipeline is not None:
            control = self._brake_on_nan(control)
            # A copy: an extension may change the control it is given in place,
            # and some pipelines give out the previous control once more.
            self._pipeline_last_control = carla.VehicleControl(
                throttle=control.throttle, steer=control.steer, brake=control.brake,
                hand_brake=control.hand_brake, reverse=control.reverse,
                manual_gear_shift=control.manual_gear_shift, gear=control.gear,
            )

        # Optional: allow extensions to postprocess control with access to inputs.
        control = (
            self._call_extension_hook_chain("on_after_run_step", control, input_data, timestamp)
            or control
        )

        # Stage 4: global safety / sanity adjustments
        control = self._postprocess_control(control)

        return control

    def set_global_plan(self, global_plan_gps, global_plan_world_coord) -> None:
        """Propagate the global plan to both wrapper and inner agent.

        Many agents (notably TCP) expect `self._global_plan` to be set via
        the Leaderboard calling `set_global_plan(...)` on the agent instance.
        Since we delegate `run_step` to an inner agent object, we must forward
        the plan as well.
        """
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

        self._ensure_config_loaded(path_hint=None)

        # Pipeline mode: RoutePlannerNextCommand reads _global_plan directly from
        # context['agent'] (= this object), which super() already updated above.
        if self._config is not None and self._config.get("pipeline") is not None:
            return

        self._ensure_inner_agent_loaded()

        if hasattr(self._inner_agent, "set_global_plan"):
            self._inner_agent.set_global_plan(global_plan_gps, global_plan_world_coord)
        else:
            # Best-effort: mirror the downsampled plan into the inner agent
            try:
                setattr(self._inner_agent, "_global_plan", getattr(self, "_global_plan", None))
                setattr(
                    self._inner_agent,
                    "_global_plan_world_coord",
                    getattr(self, "_global_plan_world_coord", None),
                )
            except Exception:
                pass

    def destroy(self) -> None:
        """Write a small run summary (best-effort), forward destroy() and let
        go of the models (see _release_models)."""
        try:
            # Flush the final partial shard + write the shard manifest to /scratch
            # before anything else, so staged sensor data is persisted even if the
            # inner agent's destroy() raises.
            if self._stager is not None:
                try:
                    self._stager.finalize()
                except OSError as exc:
                    # Noted for the scheduler, then raised as before: the
                    # evaluator ends the job here, which also keeps later
                    # routes from stranding their frames in node-local memory.
                    self._note_storage_error("final sensor flush", exc)
                    raise

            # Best-effort run summary for plotting / joining dataset to job logs.
            if self.collect_data and self.save_path is not None:
                try:
                    self._write_run_summary()
                except OSError as exc:
                    self._note_storage_error("writing run_summary.json", exc)
                except Exception:
                    pass

        finally:
            try:
                # The route is over and its result known. An error in here would end the
                # evaluator as if the simulator had failed, and the job be driven again.
                for finish in (lambda: self._call_extension_hook("on_destroy"),
                               getattr(self._inner_agent, "destroy", None)):
                    try:
                        if finish is not None:
                            finish()
                    except Exception:
                        print("[consolidated_agent] the agent failed to clean up after the route; "
                              "the route's result stands:", flush=True)
                        traceback.print_exc()
            finally:
                self._write_storage_note()
                self._release_models()

    # What the routes that this process has finished add up to, by job directory.
    _finished_routes: Dict[str, Dict[str, Any]] = {}

    def _write_run_summary(self) -> None:
        """Write run_summary.json: the counts of all routes of the job so far.

        Every route of a route file has an agent of its own, but one directory and one
        evaluator process serve them all.
        """
        total = self._finished_routes.setdefault(self.save_path, {
            "routes": 0, "global_steps": 0, "storage_errors": 0, "frames": {},
            "started_at": self._data_collection_started_at,
        })
        total["routes"] += 1
        total["global_steps"] += max(0, int(self._global_step))
        total["storage_errors"] += int(getattr(self, "_storage_errors", 0) or 0)
        for sensor, frames in self._frames_saved_by_sensor.items():
            total["frames"][sensor] = total["frames"].get(sensor, 0) + frames
        summary = {
            "run_id": os.environ.get("HPC_CARLA_RUN_ID") or os.environ.get("SLURM_JOB_ID"),
            "job_id": os.environ.get("HPC_CARLA_JOB_ID"),
            "run_tag": os.environ.get("HPC_CARLA_RUN_TAG") or Path(self.save_path).name,
            "node": os.environ.get("SLURMD_NODENAME") or os.uname().nodename,
            "gpu_id": os.environ.get("GPU_ID"),
            "routes": total["routes"],
            "global_steps": total["global_steps"],
            "frames_saved_by_sensor": total["frames"],
            "storage_errors": total["storage_errors"],
            "data_collection_started_at": total["started_at"],
            "data_collection_ended_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        with open(os.path.join(self.save_path, "run_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    def _release_models(self) -> None:
        """Let go of this route's pipeline / wrapped agent and their networks.

        The leaderboard builds a new agent for every route of a route file, in
        one process, and each agent loads its own copy of the model. Anything a
        destroyed agent still references stays allocated for as long as the
        agent object itself is reachable, which can be the whole job (the
        route's configuration object keeps a reference to it). Dropping the
        references here makes the memory reclaimable as soon as the route ends,
        whoever still holds the agent object.
        """
        self._pipeline = None
        self._pipeline_last_control = None
        self._inner_agent = None
        try:
            gc.collect()  # the pipeline context refers back to this agent
            import sys
            torch = sys.modules.get("torch")  # only if the agent loaded it
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Storage failures while writing the dataset
    # ------------------------------------------------------------------

    def _note_storage_error(self, where: str, exc: BaseException) -> None:
        """Record a failed dataset write instead of failing the drive.

        An I/O error while saving (quota, a full filesystem, a full node-local
        stage) says nothing about the driving agent. The error is counted,
        reported once in the log and written to a small note; the scheduler
        reads the note when the job ends and records the job as failed for
        storage, while the route records stay records of the driving.
        """
        count = int(getattr(self, "_storage_errors", 0) or 0) + 1
        self._storage_errors = count
        message = "%s: %s" % (where, exc)
        if getattr(self, "_storage_first_error", None) is None:
            self._storage_first_error = {
                "message": message,
                "global_step": int(getattr(self, "_global_step", -1)),
            }
        self._storage_last_error = message
        if count == 1 or count % 1000 == 0:
            print("[consolidated_agent] STORAGE ERROR #%d (%s). The sensor data of this job is "
                  "incomplete; driving continues and the job will be recorded as a storage failure."
                  % (count, message), flush=True)
        if count == 1:
            self._write_storage_note()
        elif storage_error_note is not None and getattr(self, "save_path", None):
            # When nothing can be saved at all, only a note that keeps changing
            # tells carla_watchdog.sh that the drive goes on.
            try:
                os.utime(storage_error_note(self.save_path))
            except OSError:
                pass

    def _write_storage_note(self) -> None:
        """Write the storage-error note (best-effort); nothing when there were none.

        Two copies: next to the data, as the record, and on node-local storage
        (beside the sensor stage, which the scheduler on this node can read),
        because a note written to the failing filesystem may not land either.
        A full disk often still takes an empty file: the note then says that
        writes failed, only not which.
        """
        count = int(getattr(self, "_storage_errors", 0) or 0)
        save_path = getattr(self, "save_path", None)
        if not count or not save_path:
            return
        paths = [os.path.join(save_path, STORAGE_ERRORS_FILE)]
        if storage_error_note is not None:
            try:
                paths.append(storage_error_note(save_path))
            except Exception:
                pass
        # One job directory serves every route of the job (one agent each):
        # continue the count an earlier route left.
        if getattr(self, "_storage_errors_before", None) is None:
            before = 0
            for path in paths:
                try:
                    with open(path) as f:
                        before = max(before, int((json.load(f) or {}).get("errors") or 0))
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
            self._storage_errors_before = before
        note = {
            "errors": self._storage_errors_before + count,
            "first_error": getattr(self, "_storage_first_error", None),
            "last_error": getattr(self, "_storage_last_error", None),
            "node": os.environ.get("SLURMD_NODENAME") or os.uname().nodename,
            "gpu_id": os.environ.get("GPU_ID"),
            "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        for path in paths:
            tmp = "%s.%d.tmp" % (path, os.getpid())
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "a").close()
                with open(tmp, "w") as f:
                    json.dump(note, f, indent=2)
                os.replace(tmp, path)
            except OSError:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def _coerce_control(self, control) -> carla.VehicleControl:
        """Coerce pipeline/agent output into carla.VehicleControl.

        Supported inputs:
        - carla.VehicleControl
        - dict with keys:
            - {steer, throttle, brake} (preferred)
            - {steer, acc} where acc>=0 -> throttle, acc<0 -> brake
            - {steer, throttle} (brake defaults to 0)
        - tuple/list length 3 (order configurable via YAML):
            pipeline_control_tuple_order: [steer, throttle, brake] (default)
        """
        if isinstance(control, carla.VehicleControl):
            return control
        if isinstance(control, (tuple, list)) and len(control) == 3:
            order = None
            try:
                if isinstance(self._config, dict):
                    order = self._config.get("pipeline_control_tuple_order")
            except Exception:
                order = None

            if not order:
                order = ["steer", "throttle", "brake"]
            if not isinstance(order, list) or len(order) != 3:
                raise ValueError(
                    "pipeline_control_tuple_order must be a list of 3 strings, e.g. [steer, throttle, brake]"
                )

            as_dict = {str(order[i]): control[i] for i in range(3)}
            return self._coerce_control(as_dict)
        if isinstance(control, dict):
            steer = float(control.get("steer", 0.0))

            # Preferred explicit keys
            if "throttle" in control or "brake" in control:
                throttle = float(control.get("throttle", 0.0))
                brake = float(control.get("brake", 0.0))
                return carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)

            # Alternative common convention: acceleration + steer
            if "acc" in control:
                acc = float(control.get("acc", 0.0))
                if acc >= 0.0:
                    return carla.VehicleControl(steer=steer, throttle=min(1.0, acc), brake=0.0)
                return carla.VehicleControl(steer=steer, throttle=0.0, brake=min(1.0, abs(acc)))

            # Last-resort: only steer
            return carla.VehicleControl(steer=steer, throttle=0.0, brake=0.0)
        if control is None:
            return carla.VehicleControl()
        raise TypeError(f"Unsupported control type: {type(control)!r}")

    def _initialize_data_collection(self) -> None:
        """
        Initialize dataset output directories and metadata.

        The base directory is chosen by the following priority:

            1. HPC_CARLA_DATASET_ROOT
            2. SAVE_PATH
            3. current working directory (fallback; mainly for debugging)

        The final layout is:

            <root> / <agent_name> / <weather> / <route_stem> / ...

        where <agent_name> is taken from YAML's `agent.name`, <weather>
        and <route_stem> come from environment variables typically set
        by the orchestrator.
        """
        if self.save_path is not None:
            # Already initialized
            return

        self.collect_data = bool(self._config.get("collect_data", True))

        # Global override to disable data collection (useful on low-storage nodes).
        # Keeps evaluation metrics/checkpoints intact.
        # Accepted env vars:
        # - HPC_CARLA_COLLECT_DATA=0/1
        # - COLLECT_DATA=0/1
        # - DISABLE_DATA_COLLECTION=1
        def _env_bool(name: str) -> Optional[bool]:
            raw = os.environ.get(name)
            if raw is None:
                return None
            v = str(raw).strip().lower()
            if v in ("1", "true", "yes", "y", "on"):
                return True
            if v in ("0", "false", "no", "n", "off"):
                return False
            return None

        if _env_bool("DISABLE_DATA_COLLECTION") is True:
            self.collect_data = False
        else:
            forced = _env_bool("HPC_CARLA_COLLECT_DATA")
            if forced is None:
                forced = _env_bool("COLLECT_DATA")
            if forced is not None:
                self.collect_data = bool(forced)

        if not self.collect_data:
            return

        if self._data_collection_started_at is None:
            try:
                self._data_collection_started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
            except Exception:
                self._data_collection_started_at = datetime.datetime.now().isoformat()

        project_root = os.environ.get("PROJECT_ROOT") or os.getcwd()

        # Prefer the repo's dedicated dataset directory by default.
        # Priority:
        #   1) HPC_CARLA_DATASET_ROOT (explicit override)
        #   2) DATASET_DIR (docker-compose sets this to /workspace/dataset)
        #   3) <PROJECT_ROOT>/dataset if it exists
        #   4) SAVE_PATH (legacy)
        #   5) cwd
        dataset_dir = os.environ.get("DATASET_DIR")
        default_repo_dataset = os.path.join(project_root, "dataset")
        base_root = (
            os.environ.get("HPC_CARLA_DATASET_ROOT")
            or dataset_dir
            or (default_repo_dataset if os.path.isdir(default_repo_dataset) else None)
            or os.environ.get("SAVE_PATH")
            or os.getcwd()
        )
        self.save_root = base_root

        agent_cfg = self._config.get("agent", {}) or {}
        legacy_agent_cfg = self._config.get("agent_config", {}) or {}
        agent_name = (
            os.environ.get("HPC_CARLA_AGENT_NAME")
            or agent_cfg.get("name")
            or agent_cfg.get("id")
            or self._config.get("model_type")
            or legacy_agent_cfg.get("agent_class")
            or "agent"
        )

        routes_path = os.environ.get("ROUTES", "route_unknown.xml")
        route_stem = Path(routes_path).stem

        # Weather name or index – depends on orchestration.
        weather = (
            os.environ.get("WEATHER_INDEX")
            or os.environ.get("WEATHER")
            or os.environ.get("WEATHERS")
            or "unknown"
        )
        # Normalize a bare integer index to "weather_N" to match manage_continuous labels.
        try:
            weather = f"weather_{int(weather)}"
        except (ValueError, TypeError):
            pass

        # If the orchestrator (manage_continuous.py) pre-computed the full leaf
        # path, honour it directly so sensor data and leaderboard checkpoint land
        # in the same directory tree (weather_N/map_NN/route_name/).
        explicit_save_path = os.environ.get("SAVE_PATH")
        if explicit_save_path:
            self.save_path = explicit_save_path
            run_tag = os.environ.get("HPC_CARLA_RUN_TAG") or Path(explicit_save_path).name
        else:
            run_tag = os.environ.get("HPC_CARLA_RUN_TAG") or _now_string()
            self.save_path = os.path.join(self.save_root, agent_name, weather, f"{route_stem}_{run_tag}")
        try:
            os.makedirs(self.save_path, exist_ok=True)
        except OSError as exc:
            # The dataset directory is unusable. That is not the agent failing
            # to set up: drive the route without saving, and leave the note.
            self._note_storage_error("creating the dataset directory", exc)
            self.collect_data = False
            return

        # Initialize metadata file
        meta = {
            "agent_name": agent_name,
            "agent_module": agent_cfg.get("module") or legacy_agent_cfg.get("agent_file"),
            "agent_class": agent_cfg.get("class_name") or legacy_agent_cfg.get("agent_class"),
            "route": routes_path,
            "weather": weather,
            "created_at": datetime.datetime.now().isoformat(),
            "run_id": os.environ.get("HPC_CARLA_RUN_ID") or os.environ.get("SLURM_JOB_ID"),
            "job_id": os.environ.get("HPC_CARLA_JOB_ID"),
            "run_tag": run_tag,
            "node": os.environ.get("SLURMD_NODENAME") or os.uname().nodename,
            "gpu_id": os.environ.get("GPU_ID"),
        }
        meta_path = os.path.join(self.save_path, "metadata.json")
        try:
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
        except OSError as exc:
            self._note_storage_error("writing metadata.json", exc)

        # WekaFS-friendly sensor writer: stage per-frame files node-locally and
        # roll them into tar shards on /scratch, instead of writing tens of
        # thousands of tiny files (which drives Weka file-lease/metadata hangs —
        # see NODE_FAILURE_EVIDENCE_2026-07-15.md). Opt-out with
        # HPC_CARLA_SHARD_SENSORS=0; tune with HPC_CARLA_SHARD_SIZE /
        # HPC_CARLA_STAGE_ROOT. Fails safe to legacy direct writes.
        self._stager = None
        shard_enabled = os.environ.get("HPC_CARLA_SHARD_SENSORS", "1").strip().lower() \
            not in ("0", "false", "no", "off")
        if self.collect_data and shard_enabled and SensorStager is not None:
            try:
                try:
                    shard_size = int(os.environ.get("HPC_CARLA_SHARD_SIZE", "64"))
                except (TypeError, ValueError):
                    shard_size = 64
                stager = SensorStager(self.save_path, shard_size=shard_size, logger=print)
                self._stager = stager if getattr(stager, "enabled", False) else None
            except Exception as exc:  # never let staging break collection
                print("[consolidated_agent] sensor staging disabled (%s)" % exc)
                self._stager = None

    def _save_sensor_data(self, input_data: Dict[str, Tuple[int, Any]], timestamp: float) -> None:
        """
        Save all sensor streams for the current step.

        `input_data` uses the Leaderboard convention:
            input_data[sensor_id] = (frame_number, raw_data)

        where raw_data is:
            - a numpy array for camera and lidar,
            - a dict for the speedometer,
            - a CARLA measurement object for GNSS/IMU, etc.
        """
        if not self.collect_data or self.save_path is None:
            return

        failed = None
        try:
            for sensor_id, (frame, raw) in input_data.items():
                try:
                    if sensor_id not in self.sensor_data_paths:
                        # This can happen if the sensor list was overridden by the
                        # agent; in that case, we lazily create a directory.
                        sensor_type = self._sensor_type_by_id.get(sensor_id, "")
                        folder_name = self._get_sensor_folder_name(sensor_type, sensor_id)
                        self.sensor_data_paths[sensor_id] = self._sensor_dir(folder_name)

                    sensor_dir = self.sensor_data_paths[sensor_id]
                    self._save_single_sensor(sensor_id, sensor_dir, frame, raw, timestamp)
                    self._frames_saved_by_sensor[sensor_id] = self._frames_saved_by_sensor.get(sensor_id, 0) + 1

                    # Optional: extensions can save additional representations.
                    self._call_extension_hook("on_save_sensor", sensor_id, sensor_dir, frame, raw, timestamp)
                except OSError as exc:      # where an image does not fit, a speed still may
                    failed = failed or exc
            if failed is not None:
                raise failed
        finally:
            # One tick complete: let the stager roll a tar shard to /scratch every
            # shard_size ticks (turns the per-frame small-file storm into a few large
            # sequential writes — WekaFS-friendly; see sensor_stager.py). Also after
            # a tick that could not be saved: a full stage is emptied by nothing else.
            if self._stager is not None:
                self._stager.after_tick()

    def _save_single_sensor(
        self,
        sensor_id: str,
        sensor_dir: str,
        frame: int,
        raw: Any,
        timestamp: float,
    ) -> None:
        """
        Save a single sensor observation, or raise OSError.

        - RGB: PNG
        - LIDAR: NPY (float32)
        - Speedometer / dict-like: JSON
        - GNSS/IMU: JSON (position / compass / accel/gyro)
        - Fallback: NPY via numpy.array(raw)

        cv2.imwrite and numpy.save given a file name can leave a file that a full
        disk cut short without a word, so the encoded frame is written here.
        """
        def write(extension: str, data) -> None:
            path = os.path.join(sensor_dir, base_name + extension)
            try:
                with open(path, "wb") as f:
                    f.write(data)
            except OSError:     # part of a frame would go into the dataset like a whole one
                try:
                    os.unlink(path)
                except OSError:
                    pass
                raise

        def as_npy(array) -> bytes:
            encoded = io.BytesIO()
            np.save(encoded, array)
            return encoded.getvalue()

        # Use frame number in filename for easier alignment; timestamp is
        # kept in a small JSON sidecar if needed.
        base_name = f"{frame:06d}"

        # Camera-like: numpy array with shape (H, W, C)
        if isinstance(raw, np.ndarray) and raw.ndim == 3:
            # CARLA gives BGRA; drop alpha. OpenCV expects BGR — no conversion needed.
            encoded, png = cv2.imencode(".png", raw[:, :, :3])
            if not encoded:
                raise OSError("no PNG could be made of %s" % sensor_id)
            write(".png", png)

        # LIDAR: we assume an (N, 3 or 4) numpy array
        elif isinstance(raw, np.ndarray) and raw.ndim == 2:
            write(".npy", as_npy(raw.astype(np.float32)))

        # Dict-like measurements (speedometer etc.)
        elif isinstance(raw, dict):
            write(".json", json.dumps(dict(raw, _timestamp=float(timestamp))).encode())

        # CARLA GNSS / IMU types
        elif isinstance(raw, carla.GnssMeasurement):
            payload = {
                "lat": raw.latitude,
                "lon": raw.longitude,
                "alt": raw.altitude,
                "_timestamp": float(timestamp),
            }
            write(".json", json.dumps(payload).encode())

        elif isinstance(raw, carla.IMUMeasurement):
            payload = {
                "accel": [raw.accelerometer.x, raw.accelerometer.y, raw.accelerometer.z],
                "gyro": [raw.gyroscope.x, raw.gyroscope.y, raw.gyroscope.z],
                "compass": raw.compass,
                "_timestamp": float(timestamp),
            }
            write(".json", json.dumps(payload).encode())

        # Fallback: try to cast to numpy and save
        else:
            try:
                extension, data = ".npy", as_npy(np.array(raw))
            except Exception:
                # Last resort: write repr() for debugging
                extension, data = ".txt", repr(raw).encode()
            write(extension, data)

    # ------------------------------------------------------------------
    # Stage 3 – Inner agent loading and inference
    # ------------------------------------------------------------------

    def _ensure_config_loaded(self, path_hint: Optional[str]) -> None:
        """
        Ensure the wrapper YAML config is loaded.

        Priority:
            1. Already loaded -> return.
            2. `path_hint` (from Leaderboard setup()) if provided.
            3. AGENT_CONFIG env var.
        """
        if self._config is not None:
            return

        cfg_path = path_hint or os.environ.get("AGENT_CONFIG")
        if cfg_path is None:
            raise RuntimeError(
                "ConsolidatedAgent config not set. Provide a YAML path either "
                "via Leaderboard --agent-config or AGENT_CONFIG env var."
            )

        config = _load_yaml(cfg_path)
        problems = config_problems(config)
        if problems:
            raise ValueError("%s: %s" % (cfg_path, "; ".join(problems)))
        self._config_path = cfg_path
        self._config = config

        # Optional external config block (for advanced use).
        ext_cfg_spec = self._config.get("external_config")
        if ext_cfg_spec:
            self.external_config = self._load_external_config(ext_cfg_spec)
        else:
            self.external_config = None

    # ------------------------------------------------------------------
    # Extension hooks (optional, opt-in)
    # ------------------------------------------------------------------

    def _ensure_extensions_loaded(self) -> None:
        """Load optional extensions from config.

        This keeps compatibility by defaulting to no extensions.

        YAML schema:

            extensions:
              - module: some_pkg.some_mod
                class_name: SomeExtension
                args: { ... }

        Each extension may implement any of these methods (all optional; one that
        takes one argument more is given this agent first):
            - on_setup(self)
            - on_sensors(self, sensors) -> sensors
            - on_before_run_step(self, input_data, timestamp) -> input_data
            - on_after_run_step(self, control, input_data, timestamp) -> control
            - on_save_sensor(self, sensor_id, sensor_dir, frame, raw, timestamp)
            - on_destroy(self)
        """
        if self._extensions_loaded:
            return
        self._extensions_loaded = True

        if self._config is None:
            return

        specs = self._config.get("extensions") or []
        if not specs:
            return

        if not isinstance(specs, list):
            raise ValueError("'extensions' must be a list")

        loaded: List[Any] = []
        for spec in specs:
            if not isinstance(spec, dict):
                raise ValueError(f"Invalid extension spec (expected dict): {spec!r}")
            module_path = spec.get("module")
            class_name = spec.get("class_name") or spec.get("class")
            args = spec.get("args") or {}
            if not module_path or not class_name:
                raise ValueError(f"Extension spec must include module and class_name: {spec!r}")
            if not isinstance(args, dict):
                raise ValueError(f"Extension args must be a dict: {spec!r}")

            ExtClass = _dynamic_import(module_path, class_name)
            # Arguments must fit the constructor (a misspelled name used to
            # build the extension with defaults); an extension without a
            # constructor of its own is still configured by attribute.
            loaded.append(instantiate(ExtClass, args, what="extension"))

        self._extensions = loaded

    def _call_extension_hook(self, hook_name: str, *args):
        if not self._extensions:
            return None
        for ext in self._extensions:
            fn = getattr(ext, hook_name, None)
            if callable(fn):
                fn(self, *args) if _accepts(fn, self, *args) else fn(*args)
        return None

    def _call_extension_hook_chain(self, hook_name: str, value, *args):
        """Call hook sequentially where each hook can transform `value`."""
        if not self._extensions:
            return value
        out = value
        for ext in self._extensions:
            fn = getattr(ext, hook_name, None)
            if not callable(fn):
                continue
            res = fn(self, out, *args) if _accepts(fn, self, out, *args) else fn(out, *args)
            if res is not None:
                out = res
        return out

    def _ensure_inner_agent_loaded(self) -> None:
        """
        Dynamically import and set up the underlying driving agent.

        The agent is loaded exactly once and then reused for the entire
        episode. Its own `setup()` is called with the `config_file`
        provided in the YAML (if any); otherwise we pass the wrapper
        YAML path as a fallback.
        """
        if self._inner_agent is not None:
            return

        if self._config is None:
            self._ensure_config_loaded(path_hint=None)

        # Support two schemas:
        #   (A) New schema:
        #       agent:
        #         module: team_code.interfuser_agent_orig
        #         class_name: InterfuserAgent
        #         config_file: /path/to/conf
        #   (B) Existing HPC-CARLA schema:
        #       agent_config:
        #         agent_file: /workspace/leaderboard/team_code/interfuser_agent.py
        #         agent_class: InterfuserAgent
        #         config_path: /workspace/leaderboard/team_code/interfuser/interfuser_config.py

        agent_cfg = self._config.get("agent") or self._config.get("agent_config") or {}

        module_path = agent_cfg.get("module")
        class_name = agent_cfg.get("class_name") or agent_cfg.get("class")
        agent_file = agent_cfg.get("agent_file")
        agent_class = agent_cfg.get("agent_class")

        if module_path and class_name:
            AgentClass = _dynamic_import(module_path, class_name)
            inner_conf = agent_cfg.get("config_file") or self._config_path
        elif agent_file and agent_class:
            agent_file = self._resolve_agent_file_path(agent_file)
            module = self._import_module_from_path(agent_file)
            try:
                AgentClass = getattr(module, agent_class)
            except AttributeError as exc:
                raise ImportError(
                    f"Class '{agent_class}' not found in agent_file '{agent_file}'"
                ) from exc
            inner_conf = agent_cfg.get("config_path") or self._config_path
        else:
            raise ValueError(
                "YAML must define either (agent.module + agent.class_name) or "
                "(agent_config.agent_file + agent_config.agent_class)."
            )

        # Let the inner agent perform its own configuration. We keep this
        # very close to original semantics to preserve leaderboard-level
        # behaviour.
        # Some provided configs historically point at a non-existent 'config.py'
        # while shipping 'interfuser_config.py'. If the requested config path
        # doesn't exist, try a small, safe fallback.
        inner_conf = self._resolve_config_path(inner_conf)

        # Instantiate the inner agent.
        # Prefer passing the config path first since most Leaderboard agents
        # inherit AutonomousAgent and require it in __init__.
        if _accepts(AgentClass, inner_conf):
            self._inner_agent = AgentClass(inner_conf)
        else:
            self._inner_agent = AgentClass()
            if hasattr(self._inner_agent, "setup"):
                self._inner_agent.setup(inner_conf)

        # If the underlying agent defines its own track, respect it; fall
        # back to SENSORS otherwise.
        if hasattr(self._inner_agent, "track"):
            self.track = self._inner_agent.track
        else:
            self.track = Track.SENSORS

        # Optionally pass the wrapper's external_config object if the
        # inner agent knows how to use it.
        if self.external_config is not None:
            setattr(self._inner_agent, "external_config", self.external_config)

    def _ensure_pipeline_or_inner_loaded(self) -> None:
        """Choose pipeline mode (new agents) or legacy inner-agent proxy mode."""
        if self._pipeline is not None or self._inner_agent is not None:
            return

        if self._config is None:
            self._ensure_config_loaded(path_hint=None)

        pipeline_specs = self._config.get("pipeline")

        # Avoid ambiguous configs: either you define a pipeline (new agent)
        # or you point at a legacy agent implementation.
        if pipeline_specs is not None:
            if self._config.get("agent") is not None or self._config.get("agent_config") is not None:
                raise ValueError(
                    "Config must use either 'pipeline' (composed agent) OR 'agent/agent_config' (legacy), not both."
                )

        # If 'pipeline' is present, we treat this config as a composed/new agent.
        # Otherwise we preserve existing behavior and load the legacy agent.
        if pipeline_specs is not None:
            self._pipeline = PipelineEngine(pipeline_specs)
            self._pipeline.setup(self, self._config)
            return

        self._ensure_inner_agent_loaded()

    # ------------------------------------------------------------------
    # Stage 4 – Global control post-processing
    # ------------------------------------------------------------------

    def _brake_on_nan(self, control: carla.VehicleControl) -> carla.VehicleControl:
        """The control itself, or a full stop when a part of it is not a number.

        No range check catches such a value, and nobody can say what the simulator
        makes of it. The car stands until the agent gives numbers again.
        """
        if any(math.isnan(float(v)) for v in (control.steer, control.throttle, control.brake)):
            self._nan_controls = count = getattr(self, "_nan_controls", 0) + 1
            if count == 1 or count % 1000 == 0:
                print("[consolidated_agent] control #%d that is not a number (steer %s, throttle %s, "
                      "brake %s) at step %d: braking instead" % (
                          count, control.steer, control.throttle, control.brake, self._global_step), flush=True)
            control.steer, control.throttle, control.brake = 0.0, 0.0, 1.0
        return control

    def _postprocess_control(self, control: Optional[carla.VehicleControl]) -> carla.VehicleControl:
        """
        Apply global safety/sanity adjustments to the returned control.

        The idea is to preserve the underlying agent's behaviour as much
        as possible while guarding against NaNs and out-of-range values.
        Throttle and brake may both be positive: each agent has its own rule
        for that (TCP drops the throttle above a brake of 0.5, for example).
        """
        if control is None:
            control = carla.VehicleControl()
        control = self._brake_on_nan(control)

        # Clamp basic ranges
        control.steer = float(np.clip(control.steer, -1.0, 1.0))
        control.throttle = float(np.clip(control.throttle, 0.0, 1.0))
        control.brake = float(np.clip(control.brake, 0.0, 1.0))

        # Ensure automatic gear
        control.manual_gear_shift = False

        return control

    # ------------------------------------------------------------------
    # External config loading helpers
    # ------------------------------------------------------------------

    def _load_external_config(self, spec: Dict[str, Any]) -> Any:
        """
        Load an optional external configuration object as described in the YAML.

        Supported formats:

            format: "python"
                path: path/to/module_or_file.py
                class_name: GlobalConfig
                attribute: optional attribute name to extract from the class
                           instance (e.g., "cfg" if you want obj.cfg)

            format: "yaml"
                path: path/to/file.yaml
                (returns a dict)
        """
        if not spec:
            return None

        # Shorthand: allow external_config: /path/to/file.py (or .yaml)
        # Used by existing configs in this repo.
        if isinstance(spec, str):
            path = self._resolve_config_path(spec)
            if path.endswith((".yaml", ".yml")):
                return _load_yaml(path)
            if path.endswith(".py"):
                return self._import_module_from_path(path)
            # Fallback: try import as module path
            return importlib.import_module(path)

        fmt = spec.get("format") or spec.get("type") or "python"
        path = spec.get("path")
        if not path:
            raise ValueError("external_config must specify a 'path'.")

        path = self._resolve_config_path(path)

        if fmt.lower() in ("yaml", "yml"):
            return _load_yaml(path)

        if fmt.lower() == "python":
            class_name = spec.get("class_name")
            attribute = spec.get("attribute")
            if not class_name:
                raise ValueError("external_config.python requires 'class_name'.")

            # Load module from an arbitrary file path if needed
            if path.endswith(".py") and not self._is_module_path(path):
                module_name = Path(path).stem + "_extcfg"
                spec_obj = importlib.util.spec_from_file_location(module_name, path)
                if spec_obj is None or spec_obj.loader is None:
                    raise ImportError(f"Cannot load external config module from {path}")
                module = importlib.util.module_from_spec(spec_obj)
                spec_obj.loader.exec_module(module)
            else:
                module = importlib.import_module(path)

            cfg_cls = getattr(module, class_name)
            cfg_obj = cfg_cls()

            if attribute:
                return getattr(cfg_obj, attribute)
            return cfg_obj

        raise ValueError(f"Unsupported external_config format: {fmt!r}")

    def _import_module_from_path(self, path: str):
        """Import either a Python file path or a dotted module path."""
        # If it looks like a file path (or exists), load from file.
        if path.endswith(".py"):
            if not os.path.exists(path):
                raise ImportError(f"Python file not found: {path}")

            module_name = Path(path).stem + "_dynmod"
            spec_obj = importlib.util.spec_from_file_location(module_name, path)
            if spec_obj is None or spec_obj.loader is None:
                raise ImportError(f"Cannot load module from {path}")
            module = importlib.util.module_from_spec(spec_obj)
            spec_obj.loader.exec_module(module)
            return module
        return importlib.import_module(path)

    def _resolve_config_path(self, path: Optional[str]) -> Optional[str]:
        """Best-effort fixups for config paths inside /workspace mounts."""
        if not path:
            return path
        if os.path.exists(path):
            return path

        # Common InterFuser config typo in provided YAMLs.
        base_dir = os.path.dirname(path)
        if os.path.basename(path) == "config.py":
            candidate = os.path.join(base_dir, "interfuser_config.py")
            if os.path.exists(candidate):
                return candidate

        return path

    def _resolve_agent_file_path(self, path: str) -> str:
        """Resolve legacy agent_file paths like /team_code/foo_agent.py -> /team_code/foo/foo_agent.py."""
        if os.path.exists(path):
            return path

        base_dir = os.path.dirname(path)
        base_name = os.path.basename(path)

        if base_name.endswith("_agent.py"):
            prefix = base_name[: -len("_agent.py")]
            candidate = os.path.join(base_dir, prefix, base_name)
            if os.path.exists(candidate):
                return candidate

        return path

    @staticmethod
    def _is_module_path(path: str) -> bool:
        """
        Heuristic: treat strings without directory separators as module paths.
        """
        return ("/" not in path) and ("\\" not in path)
