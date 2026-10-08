"""4SM: a selective diagonal state-space model with spiking gates.

Public API::

    from four_sm import SelectiveSSMSpiking, SelectiveSSMSpikingWithConv
    from four_sm import SpikingSSMBlock, StackedSpikingSSM
"""

from .blocks import SpikingSSMBlock, StackedSpikingSSM
from .core import SelectiveSSMSpiking, SelectiveSSMSpikingWithConv, event_time_scale
from .readout import SpikingReadout

__version__ = "0.2.0"

__all__ = [
    "SelectiveSSMSpiking",
    "SelectiveSSMSpikingWithConv",
    "SpikingSSMBlock",
    "StackedSpikingSSM",
    "SpikingReadout",
    "event_time_scale",
]
