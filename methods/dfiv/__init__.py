from typing import Any, Dict, Tuple

import torch.nn as nn

from .bsuite_network import make_value_func_bsuite
from .learner import DFIVLearner

__all__ = ["make_ope_networks", "DFIVLearner"]


def make_ope_networks(
    task_id: str,
    environment_spec: Dict[str, Any],
    value_layer_sizes: str,
    instrumental_layer_sizes: str,
    device: str = "cpu",
) -> Tuple[nn.Module, nn.Module]:
    if task_id.startswith("bsuite"):
        value_func, instrumental_feature = make_value_func_bsuite(
            environment_spec, value_layer_sizes, instrumental_layer_sizes, device
        )
    else:
        raise ValueError(f"task id {task_id} not supported (only bsuite in Torch version).")
    return value_func, instrumental_feature
