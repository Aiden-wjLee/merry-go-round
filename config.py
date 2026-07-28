"""YAML config loading and coordinate scaling."""

import yaml


def detect_env_type(instance_path):
    """Infer environment type (rect/circle/free) from the config path."""
    if "Rect" in instance_path:
        return "rect"
    elif "Circle" in instance_path:
        return "circle"
    return "free"


def load_config(instance_path):
    with open(instance_path, "r") as f:
        return yaml.safe_load(f)


def scale_coordinates(data, env_type, scale_factor=10):
    """Multiply all coordinates by scale_factor (circle and rect obstacles)."""
    scaled_data = data.copy()

    scaled_data["goalPoints"] = [
        [point[0] * scale_factor, point[1] * scale_factor]
        for point in data["goalPoints"]
    ]

    if env_type != "free":
        scaled_obstacles = []
        for obstacle in data["obstacles"]:
            scaled_obstacle = {
                "center": [
                    obstacle["center"][0] * scale_factor,
                    obstacle["center"][1] * scale_factor,
                ]
            }
            if "radius" in obstacle:  # circle
                scaled_obstacle["radius"] = obstacle["radius"] * scale_factor
            elif "width" in obstacle and "height" in obstacle:  # rect
                scaled_obstacle["width"] = obstacle["width"] * scale_factor
                scaled_obstacle["height"] = obstacle["height"] * scale_factor
            scaled_obstacles.append(scaled_obstacle)
        scaled_data["obstacles"] = scaled_obstacles

    scaled_data["startPoints"] = [
        [point[0] * scale_factor, point[1] * scale_factor]
        for point in data["startPoints"]
    ]

    return scaled_data
