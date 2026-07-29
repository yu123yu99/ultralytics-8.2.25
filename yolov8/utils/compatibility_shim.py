import torch
import yaml
from packaging.version import InvalidVersion, Version


def yaml_load(file="data.yaml", append_filename=False):
    """
    Load YAML data from a file.
    Args:
        file (str, optional): File name. Default is 'data.yaml'.
        append_filename (bool): Add the filename to the YAML dictionary. Default is False.
    Returns:
        (dict): YAML data and file name.
    """
    import os

    if isinstance(file, str) and os.path.exists(file):
        with open(file, errors="ignore", encoding="utf-8") as f:
            s = f.read()  # string
            data = yaml.safe_load(s) or {}  # always return a dict
            if append_filename:
                data["yaml_file"] = str(file)
            return data
    return {}


def is_torch_version_at_least(
    required: str,
    *,
    installed: str | None = None,
) -> bool:
    """Compare Torch versions using PEP 440 semantics, including local CUDA tags."""
    try:
        return Version(installed or torch.__version__) >= Version(required)
    except InvalidVersion:
        return False


# Torch version check
TORCH_1_10 = is_torch_version_at_least("1.10.0")


def yaml_save(file="data.yaml", data=None):
    """
    Save YAML data to a file.
    Args:
        file (str, optional): File name. Default is 'data.yaml'.
        data (dict): Data to save in YAML format.
    """
    if data is None:
        data = {}
    file = str(file)
    try:
        with open(file, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    except Exception as e:
        print(f"Error saving YAML file {file}: {e}")


def events(args=None):
    """
    No-op placeholder for ultralytics.hub.utils.events
    """
    del args
    return None


class Silence(torch.nn.Module):
    """
    Silence module to suppress output, used in newer YOLO architectures.
    Shimmed for compatibility.
    """

    def __init__(self):
        super(Silence, self).__init__()

    def forward(self, x):
        return x


def make_divisible(x, divisor):
    """
    Returns nearest x divisible by divisor.
    """
    import math

    if isinstance(divisor, torch.Tensor):
        divisor = int(divisor.max())  # to int
    return math.ceil(x / divisor) * divisor
