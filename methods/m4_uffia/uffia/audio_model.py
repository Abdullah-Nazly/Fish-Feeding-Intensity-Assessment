# Original source: https://github.com/FishMaster93/U-FFIA (commit 48a96e4)
# Paper: Cui et al., "Multimodal Fish Feeding Intensity Assessment in Aquaculture",
#        IEEE T-ASE, arXiv:2309.05058v3
# Modifications for Fish-Feeding-Intensity-Assessment repo listed in methods/m4_uffia/README.md
#
# Changes from original:
#  - Merged Audio_front.py and Audio_model.py into one file
#  - Fixed imports: models.model_zoo.modules -> .model_zoo.modules
#                   transformer.SubLayers -> .transformer.SubLayers
#  - Hard-coded pretrained weight paths removed; weights are loaded externally via config.yaml
#  - AudioModel_MV2 and AudioModel_pre_Cnn10 no longer load weights in __init__;
#    weight loading is done by the caller (train_teachers.py / train_uffia.py)

import torch
import torch.nn as nn
from torchlibrosa.augmentation import SpecAugmentation
from torchlibrosa.stft import Spectrogram, LogmelFilterBank
from .model_zoo.modules import init_bn
import torch.nn.functional as F


class Audio_Frontend(nn.Module):
    """
    Wav2Mel transformation frontend.
    Input: (batch_size, data_length) waveform at sample_rate
    Output: (batch_size, 1, time_steps, mel_bins) log-mel spectrogram
    """

    def __init__(self, sample_rate, window_size, hop_size, mel_bins, fmin, fmax, **kwargs):
        super(Audio_Frontend, self).__init__()

        window = 'hann'
        center = True
        pad_mode = 'reflect'
        ref = 1.0
        amin = 1e-10
        top_db = None
        self.mel_bins = mel_bins

        # Spectrogram extractor
        self.spectrogram_extractor = Spectrogram(n_fft=window_size, hop_length=hop_size,
                                                 win_length=window_size, window=window, center=center,
                                                 pad_mode=pad_mode,
                                                 freeze_parameters=True)

        # Logmel feature extractor
        self.logmel_extractor = LogmelFilterBank(sr=sample_rate, n_fft=window_size,
                                                 n_mels=mel_bins, fmin=fmin, fmax=fmax, ref=ref, amin=amin,
                                                 top_db=top_db,
                                                 freeze_parameters=True)

        # Spec augmenter
        self.spec_augmenter = SpecAugmentation(time_drop_width=64, time_stripes_num=2,
                                               freq_drop_width=8, freq_stripes_num=2)

        self.bn0 = nn.BatchNorm2d(self.mel_bins)
        init_bn(self.bn0)

    def forward(self, input):
        """
        Input: (batch_size, data_length)
        """
        x = self.spectrogram_extractor(input)  # (batch_size, 1, time_steps, freq_bins)
        x = self.logmel_extractor(x)  # (batch_size, 1, time_steps, mel_bins)
        # Pad time dimension from 126 to 128
        m = nn.ZeroPad2d((0, 0, 2, 0))
        x = m(x)

        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        if self.training:
            x = self.spec_augmenter(x)

        return x


class AudioModel(nn.Module):
    def __init__(self, frontend, backbone, **kwargs):
        super().__init__(**kwargs)
        self.frontend = frontend
        self.backbone = backbone

    def forward(self, input):
        """Input: (batch_size, data_length)"""
        clipwise_output = self.backbone(self.frontend(input))
        output_dict = {'clipwise_output': clipwise_output}
        return output_dict


class AudioModel_MV2(nn.Module):
    """
    Audio model using MobileNetV2 backbone.
    Returns (clipwise_output, audio_embed) tuple.
    Pretrained weights are loaded externally via config.yaml audio_pretrained.
    """

    def __init__(self, frontend_pre, backbone_pre, **kwargs):
        super().__init__(**kwargs)
        self.audio_encoder = backbone_pre
        self.audio_frontend = frontend_pre

    def forward(self, input):
        """Input: (batch_size, data_length)"""
        output = self.audio_encoder(self.audio_frontend(input))
        return output


class AudioModel_pre_Cnn10(nn.Module):
    """
    Audio teacher model using CNN10 backbone (PANNs).
    Returns clipwise_output dict.
    Pretrained weights are loaded externally via config.yaml audio_teacher_ckpt.
    """

    def __init__(self, frontend, backbone, **kwargs):
        super().__init__(**kwargs)
        self.audio_encoder = backbone
        self.audio_frontend = frontend

    def forward(self, input):
        """Input: (batch_size, data_length)"""
        clipwise_output = self.audio_encoder(self.audio_frontend(input))
        output_dict = {'clipwise_output': clipwise_output}
        return output_dict
