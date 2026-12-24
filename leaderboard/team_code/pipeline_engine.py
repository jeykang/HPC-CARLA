"""Lightweight, config-defined pipeline engine for new agents.

This module is intentionally minimal: it provides a way to compose a new agent
from a list of modules declared in YAML, without writing a new Leaderboard agent
class.

Legacy agents (InterFuser/LAV/TCP/...) should continue to run through the
compatibility proxy path in `consolidated_agent.py`.

Pipeline modules are regular Python classes with optional:
- setup(agent, full_config)
- run(context) -> context or any value

A step's YAML `args` are passed to its constructor by name and must match it:
an argument the constructor does not declare is an error, not a default (see
`instantiate`).

The pipeline is executed per-tick. By convention, modules can write:
- context['control'] as either a carla.VehicleControl or a dict with keys
  {steer, throttle, brake}.

The engine does not import heavy deps (torch/carla) to keep import-time light.
"""
import importlib
import inspect
import math
import numbers
from typing import Any, Dict, List, Optional


PIPELINE_STOP_KEY = "__pipeline_stop__"


def dynamic_import(module_path: str, class_name: str):
    module = importlib.import_module(module_path)
    try:
        return getattr(module, class_name)
    except AttributeError as exc:
        raise ImportError(f"Class '{class_name}' not found in module '{module_path}'") from exc


def _declares_constructor(cls) -> bool:
    """True when the class, or a base other than object, defines a constructor."""
    return cls.__init__ is not object.__init__ or cls.__new__ is not object.__new__


def step_arg_problems(cls, args: Dict[str, Any]) -> List[str]:
    """Why `cls(**args)` cannot be what the config meant, read off the signature.

    Returns the problems as text: argument names the constructor does not
    declare, and required arguments that are missing. Empty when the arguments
    fit, or when there is nothing to check them against (a class without a
    constructor of its own, a signature Python cannot introspect, **kwargs).
    """
    if not _declares_constructor(cls):
        return []
    try:
        params = list(inspect.signature(cls).parameters.values())
    except (TypeError, ValueError):
        return []
    by_name = [p for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    problems = []
    if not any(p.kind is p.VAR_KEYWORD for p in params):
        accepted = [p.name for p in by_name]
        unknown = sorted(str(k) for k in args if k not in accepted)
        if unknown:
            problems.append("unknown argument%s %s (accepted: %s)" % (
                "" if len(unknown) == 1 else "s", ", ".join(repr(k) for k in unknown),
                ", ".join(accepted) or "none"))
    missing = [p.name for p in by_name if p.default is p.empty and p.name not in args]
    if missing:
        problems.append("missing required argument%s %s" % (
            "" if len(missing) == 1 else "s", ", ".join(repr(k) for k in missing)))
    return problems


def instantiate(cls, args: Dict[str, Any], what: str = "pipeline step"):
    """Build one configured class from its YAML `args`.

    The arguments must fit the constructor. An earlier version fell back to
    `cls()` plus `setattr` for every argument whenever `cls(**args)` raised
    TypeError, so one misspelled name silently built the step with its
    defaults (and the correctly spelled arguments were only applied where the
    class happened to store them under the same attribute name). Now a name
    the constructor does not declare raises ValueError, and so does a missing
    required argument; a TypeError raised inside a constructor propagates.

    A class without a constructor of its own has no declared arguments to
    check against. It is built with no arguments and configured by attribute,
    as before.
    """
    problems = step_arg_problems(cls, args)
    if problems:
        raise ValueError("%s %s.%s: %s" % (what, cls.__module__, cls.__name__, "; ".join(problems)))
    if _declares_constructor(cls):
        return cls(**args)
    obj = cls()
    for k, v in args.items():
        setattr(obj, k, v)
    return obj


def config_problems(config: Dict[str, Any]) -> List[str]:
    """Values anywhere in a config that Python takes for something else than they say."""
    if not isinstance(config, dict):
        return ["the file has no settings, or is not a mapping of them"]
    problems = []
    if config.get("collect_data", True) not in (True, False):
        problems.append("collect_data is %r, not true or false" % (config["collect_data"],))

    def search(value: Any, where: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                search(item, "%s.%s" % (where, key) if where else str(key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                search(item, "%s[%d]" % (where, index))
        elif isinstance(value, str) and value.lower() in ("true", "false") and where != "collect_data":
            problems.append("%s is the text %r, and any text counts as true; leave out the quotes" % (where, value))

    search(config, "")
    return problems


_POSE = ("x", "y", "z", "roll", "pitch", "yaw")
_LIDAR = ("channels", "range", "points_per_second", "rotation_frequency", "upper_fov", "lower_fov")
# The sensors of the Leaderboard (agent_wrapper.py) by the start of their type: the settings
# that a config has to give, those it may leave out with the value used then, and those that
# are the Leaderboard's when they are left out.
_SENSORS = (
    ("sensor.camera", ("x", "y", "z"), {"width": 800, "height": 600, "fov": 90}, ()),
    ("sensor.lidar.ray_cast_semantic", ("x", "y", "z"), {}, _LIDAR),
    ("sensor.lidar", ("x", "y", "z"), {}, _LIDAR + (
        "atmosphere_attenuation_rate", "dropoff_general_rate",
        "dropoff_intensity_limit", "dropoff_zero_intensity")),
    ("sensor.other.radar", ("x", "y", "z", "fov"), {}, ()),
    ("sensor.other", (), {}, ()),
    ("sensor.speedometer", (), {}, ("reading_frequency",)),
    ("sensor.opendrive_map", ("reading_frequency",), {}, ()),
)
# The Leaderboard waits for every sensor (but the map) on every step of the simulation, so
# none can be slower: a slower LiDAR ended the first route like a simulator crash, and the
# other sensors were read on every step whatever their setting said.
STEPS_PER_SECOND = 20       # frame_rate in leaderboard_evaluator.py


def _value_problem(kind: str, key: str, value: Any) -> Optional[str]:
    """What is wrong with the value of one sensor setting."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        return "%s is %r, not a number" % (key, value)
    if key in ("width", "height", "channels", "points_per_second") and (value < 1 or value != int(value)):
        return "%s is %r, not a positive whole number" % (key, value)
    if key in ("fov", "range", "rotation_frequency", "reading_frequency") and value <= 0:
        return "%s is %r, not above 0" % (key, value)
    if key == "fov" and value >= 180 and kind.startswith("sensor.camera"):
        return "fov is %r, not below 180" % (value,)
    if key == "sensor_tick" and value > 1.0 / STEPS_PER_SECOND:
        return "sensor_tick is %r, but every sensor is needed on every step of %s s" % (value, 1.0 / STEPS_PER_SECOND)
    if key == "reading_frequency" and value < STEPS_PER_SECOND and kind.startswith("sensor.speedometer"):
        return "reading_frequency is %r, but the speed is read on every step, %d times a second" % (
            value, STEPS_PER_SECOND)
    return None


def build_sensor(spec: Any) -> Dict[str, Any]:
    """The Leaderboard's specification of a sensor that a config describes.

    A pose that is not given is zero, except where a camera, a LiDAR or a radar stands:
    nothing can be assumed there. Raises ValueError for a sensor that cannot be built as it
    is described, and for a setting it does not have: a misspelled one had no effect, and
    the agent drove with the default instead.
    """
    given = {str(k): v for k, v in spec.items() if v is not None} if isinstance(spec, dict) else {}
    if "type" not in given or "id" not in given:
        raise ValueError("a sensor needs a type and an id: %r" % (spec,))
    kind, name = str(given.pop("type")), given.pop("id")
    rules = next((rules for start, *rules in _SENSORS if kind.startswith(start)), None)
    if rules is None:
        raise ValueError("sensor %r: there is no sensor of type %r" % (name, kind))
    required, defaults, optional = rules
    known = list(dict.fromkeys(_POSE + ("sensor_tick",) + required + tuple(defaults) + optional))
    problems = []
    unknown = sorted(k for k in given if k not in known)
    if unknown:
        problems.append("no such setting: %s (known: %s)" % (", ".join(unknown), ", ".join(known)))
    missing = [k for k in required if k not in given]
    if missing:
        problems.append("%s missing" % ", ".join(missing))
    problems += filter(None, (_value_problem(kind, key, given[key]) for key in sorted(set(given) - set(unknown))))
    if problems:
        raise ValueError("sensor %r (%s): %s" % (name, kind, "; ".join(problems)))
    return dict(dict.fromkeys(_POSE, 0.0), **dict(defaults, type=kind, id=name, **given))


class PipelineEngine:
    def __init__(self, specs: List[Dict[str, Any]]):
        if not isinstance(specs, list) or not specs:
            raise ValueError("pipeline must be a non-empty list")
        self._specs = specs
        self._modules: List[Any] = []

    def build(self) -> None:
        modules: List[Any] = []
        for index, spec in enumerate(self._specs):
            if not isinstance(spec, dict):
                raise ValueError(f"Invalid pipeline step (expected dict): {spec!r}")

            module_path = spec.get("module")
            class_name = spec.get("class_name") or spec.get("class")
            args = spec.get("args") or {}

            if not module_path or not class_name:
                raise ValueError(f"Pipeline step must include module and class_name: {spec!r}")
            if not isinstance(args, dict):
                raise ValueError(f"Pipeline step args must be a dict: {spec!r}")

            StepClass = dynamic_import(module_path, class_name)
            modules.append(instantiate(StepClass, args, what="pipeline step %d" % index))

        self._modules = modules

    def setup(self, agent: Any, full_config: Dict[str, Any]) -> None:
        if not self._modules:
            self.build()
        for step in self._modules:
            fn = getattr(step, "setup", None)
            if callable(fn):
                fn(agent, full_config)

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        if not self._modules:
            raise RuntimeError("PipelineEngine not built")

        ctx = context
        for step in self._modules:
            fn = getattr(step, "run", None)
            if not callable(fn):
                raise TypeError(f"Pipeline step has no run(context): {step!r}")
            out = fn(ctx)
            if out is None:
                continue
            if isinstance(out, dict):
                ctx = out
                if ctx.get(PIPELINE_STOP_KEY):
                    break
            else:
                # Allow a module to directly return a control-like object.
                ctx["control"] = out
        return ctx


# ---------------------------------------------------------------------------
# Minimal built-in modules (for testing / templates)
# ---------------------------------------------------------------------------


class FixedControl:
    """Always returns the same control dict.

    Useful to validate the pipeline wiring end-to-end.
    """

    def __init__(self, steer: float = 0.0, throttle: float = 0.0, brake: float = 0.0):
        self.steer = float(steer)
        self.throttle = float(throttle)
        self.brake = float(brake)

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        context = dict(context)
        context["control"] = {"steer": self.steer, "throttle": self.throttle, "brake": self.brake}
        return context
