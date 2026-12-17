from typing import Any, Dict, Tuple

import torch.nn as nn

from .bsuite_network import make_network_bsuite
from .learner import F2BMLDLearner

__all__ = ["make_ope_networks", "F2BMLDLearner"]


def make_ope_networks(
    environment_spec: Dict[str, Any],
    treatment_layer_sizes: str,
    instrument_layer_sizes: str,
    device: str = "cpu",
) -> Tuple[nn.Module, nn.Module, nn.Module]:
    treatment_net, instrumental_net, instrument_tilde_net = make_network_bsuite(
        environment_spec, treatment_layer_sizes, instrument_layer_sizes, device
    )
    return treatment_net, instrumental_net, instrument_tilde_net
