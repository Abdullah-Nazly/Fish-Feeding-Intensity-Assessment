# Original source: https://github.com/FishMaster93/U-FFIA (commit 48a96e4)
# Paper: Cui et al., "Multimodal Fish Feeding Intensity Assessment in Aquaculture",
#        IEEE T-ASE, arXiv:2309.05058v3
# Modifications for Fish-Feeding-Intensity-Assessment repo listed in methods/m4_uffia/README.md
#
# Changes from original:
#  - Fixed import: models.model_zoo.S3D -> .model_zoo.S3D
#  - Removed models.model_zoo.ResNet3D import (not needed for core pipeline)
#  - Hard-coded pretrained weight paths removed; weights are loaded externally via config.yaml
#  - VideoModel_Pre_S3D no longer loads weights in __init__;
#    weight loading is done by the caller (train_teachers.py / train_uffia.py)
#  - Bug fix: original main_kl_unified.py imports from models.VideoModel (wrong module name)
#    -> correct class is VideoModel_Pre_S3D from this file (video_model.py)

import torch
import torch.nn as nn
from einops import rearrange, repeat, reduce


class VideoModel_Pre_S3D(nn.Module):
    """
    Video teacher model wrapping the S3D backbone.
    Returns {'clipwise_output': logits} dict.
    Pretrained weights are loaded externally via config.yaml video_teacher_ckpt.
    """

    def __init__(self, backbone, **kwargs):
        super().__init__(**kwargs)
        self.encoder = backbone

    def forward(self, input):
        """
        Input: (batch_size, T, C, H, W) — frames in time-first format
        S3D.forward() does its own transpose to (B, C, T, H, W) internally.
        """
        out = self.encoder(input)
        # S3D.forward returns (logits, video_embed); keep only the logits
        clipwise_output = out[0] if isinstance(out, tuple) else out
        output_dict = {'clipwise_output': clipwise_output}
        return output_dict
