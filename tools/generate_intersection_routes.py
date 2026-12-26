import argparse
import random
import xml.etree.ElementTree as ET
from xml.dom import minidom

import carla

SAMPLING_DISTANCE = [100]


def add_intersection(transform, root, route_id, share=1.0):
    """
    Add the routes from 100 m beside the grid's centre, along the x axis, to 100 m from it along the y axis: four of them
    Args:
        transform: carla transform of the grid center (position of traffic light)
        root: root of the xml tree structure
        route_id: route counter
        share: probability with which each of the routes is taken
    """
    x, y, yaw = transform.location.x, transform.location.y, transform.rotation.yaw
    req_yaw = yaw + 180.0  # the vehicle should be opposite the traffic light
    for dist in SAMPLING_DISTANCE:
        for start, end in [(-1, -1), (-1, 1), (1, 1), (1, -1)]:
            if random.random() >= share:
                continue
            route = ET.SubElement(root, "route", id="%d" % route_id, town=args.town)
            for wp_x, wp_y in [(x + start * dist, y), (x, y + end * dist)]:
                ET.SubElement(
                    route,
                    "waypoint",
                    x="%f" % wp_x,
                    y="%f" % wp_y,
                    z="0.0",
                    pitch="0.0",
                    roll="0.0",
                    yaw="%f" % req_yaw,
                )
            route_id += 1

    return root, route_id


def main():
    client = carla.Client("localhost", args.port)
    client.set_timeout(200.0)
    world = client.load_world(args.town)
    print("loaded world")

    actors = world.get_actors()
    traffic_lights_list = actors.filter("*traffic_light")
    print("got %d traffic lights" % len(traffic_lights_list))

    # each traffic light group at an intersection counted once
    count = 0
    route_id = 0
    root = ET.Element("routes")
    traffic_light_visited = []
    for traffic_light in traffic_lights_list:
        if traffic_light.id not in traffic_light_visited:
            traffic_light_visited.append(traffic_light.id)
            count += 1
            root, route_id = add_intersection(
                traffic_light.get_transform(), root, route_id, 0.25 if args.subsample else 1.0
            )
            for adjacent_traffic_light in traffic_light.get_group_traffic_lights():
                traffic_light_visited.append(adjacent_traffic_light.id)
    print("unique intersections: ", count)

    if args.save_file is not None:
        with open(args.save_file, "w") as out:
            out.write(minidom.parseString(ET.tostring(root)).toprettyxml(indent="  "))

    print("total routes: ", len(root))


if __name__ == "__main__":
    global args

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--save_file",
        type=str,
        required=False,
        default=None,
        help="xml file path to save the route waypoints",
    )
    parser.add_argument(
        "--town", type=str, default="Town05", help="town for generating routes"
    )
    parser.add_argument(
        "--subsample",
        action="store_true",
        default=False,
        help="take each route with a probability of 25%%",
    )
    parser.add_argument(
        "--port",
        type=int,
        required=True,
        help="RPC port of a CARLA server on this computer that nothing else uses: other maps are loaded into it",
    )

    args = parser.parse_args()

    main()
