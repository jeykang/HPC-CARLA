"""Setting an agent up and letting it go: its checkpoint, its own class, its extensions, and
what is noted beside its data."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml
from audit_support import ROOT, ROUTE, checkpoint, evaluate, expect, read_jobs


def bare_agent(agent_type, **attributes):
    """An agent whose constructor has done nothing but set these."""
    agent = object.__new__(agent_type)
    state = dict(_config={}, _config_path="agent.yaml", external_config=None, _extensions=[], _pipeline=None,
                 _inner_agent=None, _stager=None, _global_step=-1, _frames_saved_by_sensor={},
                 _data_collection_started_at=None, collect_data=False, save_path=None)
    for name, value in dict(state, **attributes).items():
        setattr(agent, name, value)
    return agent


# --------------------------------------------------------------- the checkpoint


class Model:
    """A network of three layers, as far as loading weights goes (torch's own rules)."""

    layers = ("encoder", "neck", "head")

    def __init__(self, **options):
        self.weights = {name: "random" for name in self.layers}

    def state_dict(self):
        return self.weights

    def load_state_dict(self, weights, strict=True):
        missing = [name for name in self.layers if name not in weights]
        unexpected = [name for name in weights if name not in self.layers]
        if strict and (missing or unexpected):
            raise RuntimeError(f"Missing key(s): {missing}. Unexpected key(s): {unexpected}.")
        self.weights.update({name: value for name, value in weights.items() if name in self.layers})
        return SimpleNamespace(missing_keys=missing, unexpected_keys=unexpected)

    def to(self, device):
        return self

    def eval(self):
        return self


def load_checkpoint(weights, **options):
    pytest.importorskip("numpy")
    from team_code.pipeline_modules import TorchModelRunner

    runner = TorchModelRunner(model={"module": "a", "class_name": "b"}, checkpoint_path="weights.pth", **options)
    with patch.dict(sys.modules, torch=SimpleNamespace(load=lambda *args, **kwargs: {"state_dict": weights})), \
            patch("team_code.pipeline_modules._import_symbol", return_value=Model):
        runner.setup(None, {})
    return runner._model.weights


# What a checkpoint lacks keeps its random start value. Unless the configuration asks
# for strict loading, that went without a word.
def test_checkpoint_that_fits_only_in_part_is_reported(capsys):
    weights = load_checkpoint({"encoder": 1, "neck": 2, "old_head": 3})
    expect(weights, {"encoder": 1, "neck": 2, "head": "random"}, "what the network drives with")
    said = capsys.readouterr().out
    assert "weights.pth does not fit" in said and "1 of the model's 3" in said, said
    assert "(head)" in said and "(old_head)" in said, said


# For example one saved from a DataParallel model: every name begins with "module.".
def test_checkpoint_of_which_nothing_fits_is_refused():
    with pytest.raises(ValueError, match="does not fit.*3 of the model's 3"):
        load_checkpoint({f"module.{name}": 1 for name in Model.layers})
    prefixed = {f"module.{name}": 1 for name in Model.layers}
    expect(load_checkpoint(prefixed, checkpoint_prefix_strip="module."), dict.fromkeys(Model.layers, 1),
           "weights with the prefix taken off")


def test_checkpoint_that_fits_is_loaded_without_a_word(capsys):
    expect(load_checkpoint(dict.fromkeys(Model.layers, 1)), dict.fromkeys(Model.layers, 1), "loaded weights")
    expect(capsys.readouterr().out, "", "output")


# InterFuser's own agent builds the same network and loads the same file strictly.
def test_interfusers_checkpoint_has_to_fit():
    config = yaml.safe_load((ROOT / "leaderboard/team_code/configs/interfuser.yaml").read_text())
    options = next(step["args"] for step in config["pipeline"] if step["class"] == "TorchModelRunner")
    with pytest.raises(RuntimeError, match="Missing"):
        load_checkpoint({"encoder": 1, "neck": 2}, strict=options["strict"])


# ------------------------------------------------------------- the agent's class


class NeedsConfig:
    """Built like every Leaderboard agent: with the path of its configuration."""

    built = 0

    def __init__(self, path):
        type(self).built += 1
        raise TypeError("unsupported operand in the agent's own setup")


# A TypeError out of the constructor was taken for "wants no configuration": the class was
# built again without one, and that error, a missing argument, was the one reported.
def test_mistake_in_an_agents_constructor_is_the_error_reported(agent_type):
    agent = bare_agent(agent_type, _config={"agent": {"module": "their.agent", "class_name": "NeedsConfig"}})
    with patch("team_code.consolidated_agent._dynamic_import", return_value=NeedsConfig), \
            pytest.raises(TypeError, match="the agent's own setup"):
        agent._ensure_inner_agent_loaded()
    expect(NeedsConfig.built, 1, "times the agent was built")


def test_agent_whose_constructor_takes_no_configuration_is_set_up(agent_type):
    class Plain:
        def __init__(self):
            self.path = None

        def setup(self, path):
            self.path = path

    agent = bare_agent(agent_type, _config={"agent": {
        "module": "their.agent", "class_name": "Plain", "config_file": __file__}})
    with patch("team_code.consolidated_agent._dynamic_import", return_value=Plain):
        agent._ensure_inner_agent_loaded()
    expect(agent._inner_agent.path, __file__, "configuration given to setup()")


# ------------------------------------------------------------- the configuration


# Any text counts as true. The validator reports it too (test_config_schema.py), but nobody has to run that.
@pytest.mark.parametrize("text, complaint", [
    ('collect_data: "false"', "collect_data is 'false'"),
    ('pipeline: [{args: {nan_as_zero: "False"}}]', "nan_as_zero is the text 'False'"),
])
def test_quoted_boolean_is_refused(agent_type, tmp_path, text, complaint):
    (tmp_path / "agent.yaml").write_text(text)
    with pytest.raises(ValueError, match=complaint):
        bare_agent(agent_type, _config=None)._ensure_config_loaded(str(tmp_path / "agent.yaml"))


# Without any, the pipeline drove blind.
@pytest.mark.parametrize("config", [{}, {"sensors": []}, {"sensors": "default"}])
def test_pipeline_has_to_have_sensors(agent_type, config):
    agent = bare_agent(agent_type, _config=config, _pipeline=object(), _sensor_list=None, _extensions_loaded=True)
    with pytest.raises(ValueError, match="'sensors' must be a non-empty list"):
        agent.sensors()


# ---------------------------------------------------------------- the extensions


# The hooks are documented with and without the agent as the first argument.
def test_hooks_with_and_without_the_agent(agent_type):
    calls = []

    class WithAgent:
        def on_setup(self, agent):
            calls.append(("setup", agent))

        def on_before_run_step(self, agent, data, timestamp):
            return dict(data, seen_by=agent)

    class Without:
        def on_setup(self):
            calls.append(("setup", None))

        def on_before_run_step(self, data, timestamp):
            return dict(data, at=timestamp)

    agent = bare_agent(agent_type, _extensions=[WithAgent(), Without()])
    agent._call_extension_hook("on_setup")
    expect(calls, [("setup", agent), ("setup", None)], "on_setup of both extensions")
    expect(agent._call_extension_hook_chain("on_before_run_step", {"rgb": 1}, 0.5),
           {"rgb": 1, "seen_by": agent, "at": 0.5}, "input after both extensions")


# A TypeError inside a hook made it run a second time with one argument less; the error
# reported was then that argument's.
@pytest.mark.parametrize("call", ["_call_extension_hook", "_call_extension_hook_chain"])
def test_mistake_in_a_hook_is_reported_and_not_repeated(agent_type, call):
    calls = []

    class Broken:
        def on_save(self, agent, value):
            calls.append(value)
            raise TypeError("the hook's own mistake")

    agent = bare_agent(agent_type, _extensions=[Broken()])
    with pytest.raises(TypeError, match="the hook's own mistake"):
        getattr(agent, call)("on_save", 3)
    expect(calls, [3], "calls of the hook")


# ------------------------------------------------------------------ after a route


# The evaluator records the route before it destroys the agent. An error raised from there
# ended it with the exit code of a simulator crash: the server was replaced and the whole
# job driven again.
def test_failure_to_clean_up_costs_nobody_the_result(agent_type, capsys):
    extension = SimpleNamespace(on_destroy=Mock(side_effect=RuntimeError("extension failed")))
    inner = SimpleNamespace(destroy=Mock(side_effect=AttributeError("no attribute 'net'")))
    agent = bare_agent(agent_type, _extensions=[extension], _inner_agent=inner)
    agent.destroy()
    expect((extension.on_destroy.call_count, inner.destroy.call_count), (1, 1), "both were asked to clean up")
    output = capsys.readouterr()
    assert "the route's result stands" in output.out, output.out
    assert "extension failed" in output.err and "no attribute 'net'" in output.err, output.err


# Each route of a route file has an agent of its own, and each wrote the summary anew:
# the job's only summary told of its last route.
def test_summary_counts_every_route_of_the_job(agent_type, tmp_path):
    for steps, frames in ((400, {"rgb": 401, "gps": 401}), (-1, {}), (250, {"rgb": 251, "imu": 9})):
        bare_agent(agent_type, collect_data=True, save_path=str(tmp_path), _global_step=steps,
                   _frames_saved_by_sensor=frames, _data_collection_started_at=f"after {steps}").destroy()
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    expect({key: summary[key] for key in ("routes", "global_steps", "frames_saved_by_sensor",
                                          "data_collection_started_at")},
           {"routes": 3, "global_steps": 650, "frames_saved_by_sensor": {"rgb": 652, "gps": 401, "imu": 9},
            "data_collection_started_at": "after 400"}, "summary of three routes")


# The scheduler gave the evaluator these under other names than the agent reads. Every
# metadata.json said agent "agent", route "route_unknown.xml" and job null.
def test_agent_notes_which_job_it_drives(manager, agent_type, monkeypatch):
    environment = {}
    evaluate(manager, checkpoint(1, 1), environment=environment)
    job, = read_jobs(manager.queue_file)
    for name in ("ROUTES", "HPC_CARLA_AGENT_NAME", "HPC_CARLA_JOB_ID", "SAVE_PATH"):
        expect(environment["SINGULARITYENV_" + name], environment[name], f"{name} inside the container")
        monkeypatch.setenv(name, environment[name])
    agent = bare_agent(agent_type)
    agent._initialize_data_collection()
    agent.destroy()
    directory = Path(environment["SAVE_PATH"])
    metadata = json.loads((directory / "metadata.json").read_text())
    expect((metadata["agent_name"], Path(metadata["route"]).name, metadata["job_id"], metadata["run_tag"]),
           ("tcp", ROUTE, str(job["id"]), directory.name), "agent, route, job and tag in metadata.json")
    summary = json.loads((directory / "run_summary.json").read_text())
    expect((summary["job_id"], summary["run_tag"]), (str(job["id"]), directory.name), "job and tag in the summary")
