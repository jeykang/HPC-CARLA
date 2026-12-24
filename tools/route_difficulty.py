"""Shared, dependency-free difficulty terms for queue construction and analysis."""
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

_WEATHER_DIFF = [
    0.0, 0.5, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 1.5, 2.0, 3.5,
    4.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 4.5, 5.0, 5.5,
]
_TYPE_WEIGHT = {'Scenario1': 1.0, 'Scenario3': 3.0, 'Scenario4': 2.0,
                'Scenario7': 2.5, 'Scenario8': 3.5, 'Scenario9': 4.5, 'Scenario10': 2.0}


class NoScenarios(ValueError):
    """The scenario file names none for the town."""


class DifficultyModel:
    """`strict` refuses a route without scenarios; otherwise its scenario part is 0. A file
    that is missing or damaged is an error in both cases."""

    def __init__(self, routes_dir, scenarios_dir, strict=False):
        self.routes_dir = Path(routes_dir)
        self.scenarios_dir = Path(scenarios_dir)
        self.strict = strict
        self._routes = {}
        self._episode_sites = {}
        self._towns = {}

    def _triggers(self, town, annotation_file):
        key = (town, annotation_file)
        if key not in self._towns:
            with annotation_file.open() as src:
                groups = json.load(src)['available_scenarios']
            scenarios = [s for group in groups for s in group.get(town, [])]
            if not scenarios:
                raise NoScenarios(f"{annotation_file} has no scenarios for {town}")
            positions = {(round(float(e['transform']['x']), 1), round(float(e['transform']['y']), 1))
                         for s in scenarios for e in s['available_event_configurations']}
            if not positions:
                raise NoScenarios(f"{annotation_file} has no triggers for {town}")
            weight = sum(_TYPE_WEIGHT.get(s['scenario_type'], 2.0) for s in scenarios) / len(scenarios)
            self._towns[key] = positions, weight
        return self._towns[key]

    def _measure(self, route_name):
        routes = ET.parse(self.routes_dir / route_name).getroot().findall('route')
        match = re.search(r'town(\d+)', route_name, re.IGNORECASE)
        if not routes or (self.strict and not match):
            raise ValueError(f"Invalid or empty route file: {route_name}")
        annotation_file = (self.scenarios_dir / f"town{match.group(1).zfill(2)}_all_scenarios.json"
                           if match else None)
        geom = scen = 0.0
        for route in routes:
            wps = route.findall('waypoint')
            xy = [(float(w.get('x', 0)), float(w.get('y', 0))) for w in wps]
            yaw = [float(w.get('yaw', 0)) % 360 for w in wps]
            path = sum(math.hypot(x2 - x1, y2 - y1) for (x1, y1), (x2, y2) in zip(xy, xy[1:]))
            turns = [abs((b - a + 180) % 360 - 180) for a, b in zip(yaw, yaw[1:])]
            geom += sum(d > 45 for d in turns) * 2.0 + path / 500.0 + sum(turns) / 180.0
            if annotation_file is None:
                continue
            try:
                positions, weight = self._triggers(route.attrib['town'], annotation_file)
            except NoScenarios:
                if self.strict:
                    raise
                continue
            cells = {(int(x // 20), int(y // 20)) for x, y in positions
                     if any(math.hypot(x - wx, y - wy) <= 25.0 for wx, wy in xy)}
            self._episode_sites[(route_name, route.get("id"))] = len(cells)
            scen += len(cells) * weight * 0.25
        return geom / len(routes), scen / len(routes)

    def route_terms(self, route_name):
        if route_name not in self._routes:
            self._routes[route_name] = self._measure(route_name)
        return self._routes[route_name]

    def waypoint_trigger_sites(self, route_name, route_id):
        """Approximate exposure from annotated sites near this episode's XML waypoints."""
        self.route_terms(route_name)
        return self._episode_sites.get((route_name, route_id))

    def route_difficulty(self, route_name):
        return self.route_terms(route_name)[0]

    def scenario_difficulty(self, route_name):
        return self.route_terms(route_name)[1]

    @staticmethod
    def weather_difficulty(weather):
        index = int(weather)
        return _WEATHER_DIFF[index] if 0 <= index < len(_WEATHER_DIFF) else 2.5

    def components(self, job):
        geom, scen = self.route_terms(job.get('route', ''))
        return {'route': geom, 'scenario': scen, 'weather': self.weather_difficulty(job.get('weather', 0))}

    def job_difficulty(self, job):
        return sum(self.components(job).values())
