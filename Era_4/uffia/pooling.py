# Original source: https://github.com/FishMaster93/U-FFIA (commit 48a96e4)
# Paper: Cui et al., "Multimodal Fish Feeding Intensity Assessment in Aquaculture",
#        IEEE T-ASE, arXiv:2309.05058v3
# Modifications for Fish-Feeding-Intensity-Assessment repo listed in methods/m4_uffia/README.md
#
# NOTE: The original Pooling.py imports from models.specpool2d (SpectralPool2d) which is
# not in the released U-FFIA repo. This module is provided as a stub; SimPF is not
# used by the core Unified_Model pipeline.

import torch
import torch.nn as nn
import torch.nn.functional as F


class Pooling_layer(nn.Module):
    """
    Spectral pooling layer (from original Pooling.py).
    Requires SpectralPool2d which is not in the released repo.
    This stub raises a clear error if used.
    """

    def __init__(self, factor=0.75):
        super(Pooling_layer, self).__init__()
        self.factor = factor
        raise ImportError(
            "Pooling_layer requires SpectralPool2d (models.specpool2d) "
            "which is not included in the released U-FFIA repo. "
            "This module is not used by the core Unified_Model pipeline."
        )

    def forward(self, x):
        raise NotImplementedError
