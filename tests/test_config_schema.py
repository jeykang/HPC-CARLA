"""Tier-1 config-contract tests — yaml + ast only, no torch/carla.

Delegates to tools/validate_config.py (the same validator behind
`continuous_cli.py validate-config`) so the test and the dev CLI never drift.
Asserts every agent YAML is structurally valid and that each pipeline step's
class actually exists in pipeline_modules.py (static, no import, no torch).

Run directly:   python3 tests/test_config_schema.py
Or via pytest:  pytest tests/test_config_schema.py
"""
import glob
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "tools"))

import validate_config as vc  # noqa: E402

_CONFIGS = sorted(glob.glob(os.path.join(_REPO, "leaderboard", "team_code", "configs", "*.yaml")))


def test_all_agent_configs_valid():
    assert _CONFIGS, "no agent configs found"
    defined = vc.defined_classes()
    for path in _CONFIGS:
        res = vc.validate_config(path, defined)
        assert res["ok"], f"{os.path.basename(path)}: {res['errors']}"


def _validate_variant(change, whole=False):
    """Validate a copy of the shipped TCP config after `change(steps)` edited its pipeline,
    or `change(config)` all of it."""
    import tempfile

    import yaml

    source = os.path.join(_REPO, "leaderboard", "team_code", "configs", "tcp.yaml")
    with open(source) as handle:
        config = yaml.safe_load(handle)
    change(config if whole else config["pipeline"])
    with tempfile.TemporaryDirectory() as scratch:
        path = os.path.join(scratch, "variant.yaml")
        with open(path, "w") as handle:
            yaml.safe_dump(config, handle)
        return vc.validate_config(path, vc.defined_classes())


def _step(steps, class_name):
    return next(s for s in steps if (s.get("class_name") or s.get("class")) == class_name)


def test_misspelled_step_argument_is_reported():
    # The agent refuses such a step at start-up; the validator has to say so
    # before a job is submitted. (It used to pass, and the step ran on defaults.)
    def misspell(steps):
        args = _step(steps, "TCPPIDControl")["args"]
        args["aim_dst"] = args.pop("aim_dist")

    res = _validate_variant(misspell)
    assert not res["ok"], "a misspelled argument must fail validation"
    assert any("TCPPIDControl has no argument 'aim_dst'" in e and "aim_dist" in e for e in res["errors"]), res["errors"]


def test_unchanged_copy_of_a_shipped_config_is_valid():
    res = _validate_variant(lambda steps: None)
    assert res["ok"], res["errors"]


def _errors_after(**changes):
    return _validate_variant(lambda config: config.update(changes), whole=True)["errors"]


def test_sensors_are_checked_as_the_agent_and_the_leaderboard_do():
    # An example with a sensor.radar, and one that made the Leaderboard fail, passed.
    camera = {"type": "sensor.camera.rgb", "id": "rgb", "x": 1.3, "y": 0.0, "z": 2.3}
    cases = [
        ([dict(camera, widht=900)], "no such setting: widht"),
        ([{"type": "sensor.camera.rgb", "id": "rgb"}], "x, y, z missing"),
        ([dict(camera, type="sensor.radar")], "no sensor of type 'sensor.radar'"),
        ([dict(camera, type="sensor.camera.thermal")], "the Leaderboard has no sensor of type"),
        ([camera, camera], "'rgb' is used 2 times"),
        ([dict(camera, id=str(i)) for i in range(11)], "11 of type sensor.camera.rgb, the Leaderboard allows 10"),
        ([{"type": "sensor.opendrive_map", "id": "map", "reading_frequency": 1}], "only to agents of its MAP track"),
    ]
    for sensors, complaint in cases:
        errors = _errors_after(sensors=sensors)
        assert len(errors) == 1 and complaint in errors[0], (complaint, errors)


def test_extensions_are_checked_like_steps():
    engine = "team_code.pipeline_engine"
    good = {"module": engine, "class_name": "FixedControl", "args": {"throttle": 0.1}}
    assert _errors_after(extensions=[good]) == []
    for wrong, complaint in (({"class_name": "FixedContrl"}, "class 'FixedContrl' not found"),
                             ({"args": {"trottle": 0.1}}, "has no argument 'trottle'"),
                             ({"module": "no.such.module"}, "cannot locate module")):
        errors = _errors_after(extensions=[dict(good, **wrong)])
        assert len(errors) == 1 and errors[0].startswith("extension[0]") and complaint in errors[0], errors


def test_quoted_booleans_are_reported():
    # Text counts as true, whatever it says: `collect_data: "false"` saved every frame.
    assert _errors_after(collect_data=False) == _errors_after(collect_data=0) == []
    for wrong in ("false", "no", None, 5):
        assert _errors_after(collect_data=wrong) == [f"collect_data is {wrong!r}, not true or false"]
    res = _validate_variant(lambda steps: _step(steps, "ExtractCameraRGB")["args"].update(bgr_to_rgb="False"))
    assert len(res["errors"]) == 1 and "args.bgr_to_rgb is the text 'False'" in res["errors"][0], res["errors"]


def test_empty_args_are_none():
    # `args:` with nothing behind it, which the agent accepts.
    res = _validate_variant(lambda steps: _step(steps, "ExtractSpeed").update(args=None))
    assert res["ok"], res["errors"]


def test_template_is_valid_and_has_only_keys_the_agent_reads():
    res = vc.validate_config(os.path.join(os.path.dirname(_CONFIGS[0]), "template.yaml.dev"))
    assert res["ok"], res["errors"]
    assert res["notes"] == [], res["notes"]
    res = _validate_variant(lambda config: config.update(colect_data=False), whole=True)
    assert res["ok"] and "colect_data" in res["notes"][0], res


def _recipe(path):
    """The config that the header of `path` describes for driving with the original class."""
    import re

    import yaml

    with open(path) as handle:
        text = handle.read()
    config = yaml.safe_load(text)
    header = text.split("# To revert to legacy mode, ")[1].split("\n\n")[0]
    instruction, _, block = header.partition("#   agent_config:")
    for key in re.findall(r"`(\w+):`", instruction):
        del config[key]
    config.update(yaml.safe_load("agent_config:" + block.replace("\n#   ", "\n")))
    return config


def test_recipes_for_the_original_agents():
    # They kept the pipeline's sensors, which lack a view that TCP's own class reads.
    recipes = [path for path in _CONFIGS if "To revert to legacy mode" in open(path).read()]
    assert [os.path.basename(path) for path in recipes] == ["interfuser.yaml", "lav.yaml", "tcp.yaml"]
    for path in recipes:
        config = _recipe(path)
        assert sorted(config) == ["agent_config"], (path, sorted(config))

        def replace(shipped):
            shipped.clear()
            shipped.update(config)

        res = _validate_variant(replace, whole=True)
        assert res["ok"], (path, res["errors"])

        def misspell(shipped):
            replace(shipped)
            shipped["agent_config"] = dict(config["agent_config"], agent_class="Agent")

        assert "class 'Agent' not found" in _validate_variant(misspell, whole=True)["errors"][0]
    both = _errors_after(agent_config=config["agent_config"])
    assert both == ["either 'pipeline' or 'agent'/'agent_config', not both"], both


def test_constructor_signatures_are_read_from_source():
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        source = os.path.join(scratch, "steps.py")
        with open(source, "w") as handle:
            handle.write(
                "class Base:\n"
                "    def __init__(self, checkpoint, device='cuda', *, half=False):\n"
                "        pass\n"
                "class Child(Base):\n"
                "    pass\n"
                "class Open:\n"
                "    def __init__(self, **options):\n"
                "        pass\n"
                "class Plain:\n"
                "    gain = 1.0\n"
            )
        expected = (["checkpoint", "device", "half"], ["checkpoint"], False)
        assert vc.constructor_args(source, "Base") == expected, vc.constructor_args(source, "Base")
        assert vc.constructor_args(source, "Child") == expected, "constructor inherited within the file"
        assert vc.constructor_args(source, "Open") == ([], [], True)
        assert vc.constructor_args(source, "Plain") is None, "no constructor: nothing to check against"
        missing = vc._arg_errors("step[3]", "Base", {"device": "cpu", "hlaf": True}, expected)
        assert missing == [
            "step[3]: Base has no argument 'hlaf' (accepted: checkpoint, device, half)",
            "step[3]: Base requires 'checkpoint'",
        ], missing


def _run_all():
    if not _CONFIGS:
        print("  FAIL: no agent configs found")
        return 1
    defined = vc.defined_classes()
    failed = 0
    for path in _CONFIGS:
        res = vc.validate_config(path, defined)
        name = os.path.basename(path)
        if res["ok"]:
            print(f"  PASS {name:16} ({len(res['steps'])} steps, {res['sensors']} sensors)")
        else:
            failed += 1
            print(f"  FAIL {name:16} {res['errors']}")
    print(f"\n{len(_CONFIGS)-failed}/{len(_CONFIGS)} configs valid")
    for fn in (test_misspelled_step_argument_is_reported, test_unchanged_copy_of_a_shipped_config_is_valid,
               test_sensors_are_checked_as_the_agent_and_the_leaderboard_do, test_extensions_are_checked_like_steps,
               test_quoted_booleans_are_reported,
               test_empty_args_are_none, test_template_is_valid_and_has_only_keys_the_agent_reads,
               test_recipes_for_the_original_agents, test_constructor_signatures_are_read_from_source):
        try:
            fn()
            print(f"  PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  FAIL {fn.__name__}: {type(e).__name__}: {e}")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
