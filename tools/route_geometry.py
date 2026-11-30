"""Identify the ordered XYZ trajectory consumed by RouteParser, including its town."""
import hashlib
import json
import xml.etree.ElementTree as ET
from functools import lru_cache


@lru_cache(maxsize=None)
def geometry_ids(path):
    try:
        routes = ET.parse(path).getroot().iter('route')
    except FileNotFoundError:
        return {}
    result = {}
    for route in routes:
        points = [[float(w.attrib[axis]) or 0.0 for axis in ('x', 'y', 'z')]
                  for w in route.iter('waypoint')]
        trajectory = json.dumps([route.attrib['town'], points], separators=(',', ':'))
        key = 'RouteScenario_' + route.attrib['id']
        result[key] = hashlib.sha256(trajectory.encode('utf-8')).hexdigest()
    return result
