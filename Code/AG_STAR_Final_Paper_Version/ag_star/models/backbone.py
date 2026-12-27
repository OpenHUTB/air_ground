"""Frozen appearance encoders used by the baseline and CVSR."""
import timm
import torch
from torch import nn
from torch.nn import functional as F

from ag_star.runtime import torch_read
from models.stan_fc import STAN_FC


class ImageNetViT(nn.Module):
    width = 384
    crop_hw = (224, 224)
    resize = "opencv"

    def __init__(self, weights):
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_224.augreg_in1k", pretrained=False)
        self.vit.load_state_dict(torch_read(weights), strict=True)
        self.mean = self.vit.pretrained_cfg["mean"]
        self.std = self.vit.pretrained_cfg["std"]

    def token_features(self, normalized):
        sequence = self.vit.forward_features(normalized)
        if sequence.shape[1:] != (197, self.width):
            raise ValueError(f"Unexpected ImageNet ViT output: {tuple(sequence.shape)}")
        return sequence[:, 0], sequence[:, 1:]

    def global_features(self, normalized):
        return self.vit.forward_features(normalized)[:, 0]

    def inference_parameter_count(self):
        return sum(param.numel() for name, param in self.vit.named_parameters() if not name.startswith("head."))


class LensViT(nn.Module):
    width = 768
    crop_hw = (256, 128)
    resize = "pil"
    mean = std = (0.5, 0.5, 0.5)

    def __init__(self, weights):
        super().__init__()
        from types import SimpleNamespace
        from reid.models.networks import ReID

        config = SimpleNamespace(IMG_SIZE=self.crop_hw, PATCH_SIZE=16, STRIDE_SIZE=16,
                                 NUM_HEADS=12, DEPTH=12, get=lambda _: None)
        self.reid = ReID(config, num_classes=1)
        self.reid.load_checkpoint(weights)

    def token_features(self, normalized):
        reid = self.reid
        sequence = reid.base.forward_tokens(normalized, camera_id=None)
        if sequence.shape[1:] != (131, self.width):
            raise ValueError(f"Unexpected 3D-LENS ViT output: {tuple(sequence.shape)}")
        global_embedding = reid.heads(sequence[:, 0, :, None, None])
        patches = sequence[:, 3:].transpose(1, 2).reshape(-1, self.width, 16, 8)
        patches = F.interpolate(patches, size=(14, 14), mode="bilinear", align_corners=False)
        return global_embedding, patches.flatten(2).transpose(1, 2)

    def global_features(self, normalized):
        sequence = self.reid.base.forward_tokens(normalized, camera_id=None)
        return self.reid.heads(sequence[:, 0, :, None, None])

    def inference_parameter_count(self):
        return sum(param.numel() for module in (self.reid.base, self.reid.heads.bottleneck)
                   for param in module.parameters())


class FrozenAppearance(nn.Module):
    def __init__(self, kind, appearance_weights, stan_seed):
        super().__init__()
        encoder = {"imagenet": ImageNetViT, "3d-lens": LensViT}[kind]
        self.backbone = encoder(appearance_weights)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(stan_seed)
            self.stan = STAN_FC()

    @property
    def width(self):
        return self.backbone.width

    def token_features(self, normalized):
        return self.backbone.token_features(normalized)

    def global_features(self, normalized):
        return self.backbone.global_features(normalized)

    def norms(self, device):
        return tuple(torch.tensor(values, device=device).view(1, 3, 1, 1)
                     for values in (self.backbone.mean, self.backbone.std))

