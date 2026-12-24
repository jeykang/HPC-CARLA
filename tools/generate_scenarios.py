"""Write a scenario file with denser trigger points: around each point of the given file, points up to 10 m
away along x and y, each in four directions, and at every one of them every scenario that the expert handles."""
import argparse
import copy
import json


def dense_triggers(scenarios):
    """The trigger points of one town's scenarios, and those added around them."""
    transforms = []
    for scenario in scenarios:
        for trigger in scenario["available_event_configurations"]:
            transform = {name: float(value) for name, value in trigger["transform"].items()}
            transform["z"] = 0.0
            if transform not in transforms:
                transforms.append(transform)

    offsets = [(0, 0)]
    for dist in (-10, -5, 5, 10):  # sample extra points along each axis
        offsets += [(dist, 0), (0, dist)]
    dense = []
    for transform in transforms:
        for x, y in offsets:
            for turn in range(4):  # trigger points can have any orientation
                added = copy.deepcopy(transform)
                added["x"] += x
                added["y"] += y
                added["yaw"] += turn * 90.0
                dense.append({"transform": added})
    print(f"{len(transforms)} trigger points, {len(dense)} with the added ones")
    return dense


def main(args):
    with open(args.scenarios_file, "r") as f:
        given = {}
        for by_town in json.load(f)["available_scenarios"]:
            given.update(by_town)
    towns = sorted(given) if args.towns == "all" else [args.towns]

    json_list_data = {"available_scenarios": []}
    for town in towns:
        if town not in given:
            raise SystemExit(f"{args.scenarios_file} has no scenarios for {town}, only for {', '.join(sorted(given))}")
        print(town, end=": ")
        triggers = dense_triggers(given[town])
        # lane changing scenarios (2, 5, 6) left out since expert is not configured for it
        json_list_data["available_scenarios"].append({town: [
            {"available_event_configurations": triggers, "scenario_type": "Scenario%d" % index}
            for index in (1, 3, 4, 7, 8, 9, 10)]})

    with open(args.save_file, "w") as f:
        json.dump(json_list_data, f, indent=4)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenarios_file",
        type=str,
        required=True,
        help="original file reference scenarios",
    )
    parser.add_argument(
        "--save_file", type=str, required=True, help="output file with dense scenarios"
    )
    parser.add_argument(
        "--towns",
        type=str,
        required=True,
        help="a town of the scenarios file, e.g. Town01, or all",
    )

    args = parser.parse_args()

    main(args)
