"""Campaign regressions that exercise the real scheduler and file formats without CARLA."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scenario_runner"))


def test_weather_resolved_when_parsing_route(tmp_path, monkeypatch):
    import importlib.util
    from unittest.mock import MagicMock

    # Only the CARLA bindings and the navigation library need stand-ins here.
    import carla
    weather_type = MagicMock()
    weather_type.side_effect = lambda *args, **kw: SimpleNamespace(
        sun_altitude_angle=args[5] if args else kw.get("sun_altitude_angle", 0))
    monkeypatch.setattr(carla, "WeatherParameters", weather_type)
    monkeypatch.setattr(carla, "Location", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setitem(sys.modules, "agents.navigation.local_planner", SimpleNamespace(RoadOption=Mock()))
    spec = importlib.util.spec_from_file_location("test_route_parser", ROOT / "leaderboard/leaderboard/utils/route_parser.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    route = tmp_path / "route.xml"
    route.write_text('<routes><route id="0" town="Town07"><weather sun_altitude_angle="50"/>'
                     '<waypoint x="1" y="2" z="0"/></route></routes>')
    parser = module.RouteParser
    for key in ("WEATHER_INDEX", "WEATHER", "WEATHERS"):
        monkeypatch.delenv(key, raising=False)
    assert parser.parse_routes_file(route, "")[0].weather.sun_altitude_angle == 50
    monkeypatch.setenv("WEATHER_INDEX", "20")
    assert parser.parse_routes_file(route, "")[0].weather.sun_altitude_angle == -90
    monkeypatch.setenv("WEATHER_INDEX", "21")
    with pytest.raises(ValueError, match="out of range"):
        parser.parse_routes_file(route, "")
    with pytest.raises(ValueError, match="No scenario annotations for Town07"):
        parser.scan_route_for_scenarios("Town07", [], {"Town02": []})
    assert parser.scan_route_for_scenarios("Town07", [], {}) == ({}, {})
