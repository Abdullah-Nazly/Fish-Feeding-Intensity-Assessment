# Original source: https://github.com/FishMaster93/U-FFIA (commit 48a96e4)
# Paper: Cui et al., "Multimodal Fish Feeding Intensity Assessment in Aquaculture",
#        IEEE T-ASE, arXiv:2309.05058v3
# Modifications for Fish-Feeding-Intensity-Assessment repo listed in methods/m4_uffia/README.md
#
# This file merges models/UnifiedModel.py and Unified.py from U-FFIA.
# Changes from original:
#  - Fixed imports: Unified -> .model_zoo.Unified_model, models.Audio_model -> .audio_model,
#    models.model_zoo.revised_mobilenet -> removed (MV2 is used instead)
#  - Hard-coded weight paths removed; pretrained loading done externally via config.yaml
#  - AudioModel_MV2 no longer loads weights in __init__ (see audio_model.py)
#  - Unified_Model.forward returns {'clipwise_output': ...} dict consistently

import torch
from torch import nn
from .model_zoo.Unified_model import Unified_model
from .audio_model import Audio_Frontend, AudioModel_MV2
from .model_zoo.MobileNetV2 import MobileNetV2


class Unified_Model(nn.Module):
    """
    Top-level U-FFIA student model.

    Wraps:
      - Audio_Frontend: waveform -> log-mel spectrogram
      - MobileNetV2: mel -> audio features (clipwise_output, audio_embed)
      - AudioModel_MV2: combines frontend + MobileNetV2
      - Unified_model: audio/video/AV transformer head

    Args:
        frontend: Audio_Frontend instance
        classes_num: number of output classes (4 for our dataset)
        frames: number of video frames (default 4, paper setting)
        dim: transformer hidden dim (default 768)
        depth: transformer depth (default 6)
        heads: transformer heads (default 8)
        mlp_dim: transformer MLP dim (default 1024)
    """

    def __init__(self, frontend, classes_num, frames=4, dim=768, depth=6, heads=8,
                 mlp_dim=1024, dropout=0.1, emb_dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.frontend = frontend
        self.classes_num = classes_num

        self.unified_model = Unified_model(
            image_size=224,
            image_patch_size=16,
            frames=frames,
            frame_patch_size=1,
            num_classes=classes_num,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dropout=dropout,
            emb_dropout=emb_dropout,
            cross_attention=True,
        )

        # MobileNetV2 audio backbone (512 token output used by unified_model)
        self.MV2 = MobileNetV2(classes_num=classes_num)
        self.AudioModel_MV2 = AudioModel_MV2(frontend_pre=self.frontend, backbone_pre=self.MV2)

    def forward(self, audio, video, modality):
        """
        Args:
            audio: (batch, samples) waveform, or None if modality=='v'
            video: (batch, T, C, H, W) video frames, or None if modality=='a'
                   Note: video must be transposed to (batch, C, T, H, W) for Unified_model
            modality: 'a', 'v', or 'av'
        Returns:
            dict with key 'clipwise_output': (batch, num_classes)
        """
        if modality == 'a':
            # audio_features: (clipwise_output, audio_embed)
            _, audio_features = self.AudioModel_MV2(audio)
            out = self.unified_model(audio_features, None, 'a')
        elif modality == 'v':
            # video: (B, T, C, H, W) -> transpose to (B, C, T, H, W) for patch embedding
            video_input = video.transpose(2, 1)
            out = self.unified_model(None, video_input, 'v')
        elif modality == 'av':
            _, audio_features = self.AudioModel_MV2(audio)
            video_input = video.transpose(2, 1)
            out = self.unified_model(audio_features, video_input, 'av')
        else:
            raise ValueError(f"Unknown modality: {modality!r}. Expected 'a', 'v', or 'av'.")

        clipwise_output = out
        output_dict = {'clipwise_output': clipwise_output}
        return output_dict
