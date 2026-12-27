"""Frozen ViT-S/16 token extraction with strict checkpoint loading."""
import timm
import torch
from torch import nn


class ViTBackbone(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_224.augreg_in1k", pretrained=False)
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.vit.load_state_dict(state, strict=True)
        self.loaded_tensors = len(state)
        self.has_classifier_weights = "head.weight" in state
        self.dim = self.vit.num_features
        self.patches = self.vit.patch_embed.num_patches
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, images):
        if not len(images):
            return images.new_empty((0, self.dim)), images.new_empty((0, self.patches, self.dim))
        tokens = self.vit.forward_features(images)
        return tokens[:, 0], tokens[:, self.vit.num_prefix_tokens:]
