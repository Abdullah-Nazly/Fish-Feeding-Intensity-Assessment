# Original source: https://github.com/FishMaster93/U-FFIA (commit 48a96e4)
# Paper: Cui et al., "Multimodal Fish Feeding Intensity Assessment in Aquaculture",
#        IEEE T-ASE, arXiv:2309.05058v3
# Modifications for Fish-Feeding-Intensity-Assessment repo listed in methods/m4_uffia/README.md

from .unified_model import Unified_Model
from .audio_model import Audio_Frontend, AudioModel_MV2, AudioModel_pre_Cnn10
from .video_model import VideoModel_Pre_S3D
from .losses import get_loss_func
