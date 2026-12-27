"""Random ViT-S/16 + masked pixel reconstruction; no downloaded initialization."""
from pathlib import Path
import sys

import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F
from timm.models.vision_transformer import Block

from common import LITE

ARCH = 'vit_small_patch16_224.augreg_in1k'


def position_embedding(grid, width):
    if width % 4:
        raise ValueError('Position embedding width must be divisible by four.')
    y, x = np.meshgrid(np.arange(grid), np.arange(grid), indexing='ij')
    frequency = np.power(10000., -np.arange(width//4, dtype=np.float64)/(width//4))
    horizontal = x.reshape(-1, 1)*frequency
    vertical = y.reshape(-1, 1)*frequency
    patches = np.concatenate([np.sin(horizontal), np.cos(horizontal),
                              np.sin(vertical), np.cos(vertical)], axis=1)
    return torch.from_numpy(np.vstack([np.zeros((1, width)), patches])).float().unsqueeze(0)


def random_vit():
    # 'pretrained=False' is intentional. No load_state_dict or URL fetch occurs here.
    vit = timm.create_model(ARCH, pretrained=False)
    # The ImageNet classification head is not part of feature extraction/pretraining.
    # Store explicit zeros, rather than advertising a randomly trained classifier.
    nn.init.zeros_(vit.head.weight)
    nn.init.zeros_(vit.head.bias)
    vit.head.requires_grad_(False)
    return vit


class MaskedPretrainer(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config['architecture'] != ARCH or config['image_size'] != 224 or config['patch_size'] != 16:
            raise ValueError('This Lite-compatible implementation requires ViT-S/16 and 224x224 input.')
        self.vit = random_vit()
        self.ratio = float(config['mask_ratio'])
        if not 0 < self.ratio < 1:
            raise ValueError('mask_ratio must be between zero and one.')
        width = int(config['decoder_dim'])
        self.vit.pos_embed.data.copy_(position_embedding(14, 384))
        self.vit.pos_embed.requires_grad_(False)
        self.projection = nn.Linear(384, width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.mask_token, std=.02)
        self.register_buffer('decoder_position', position_embedding(14, width))
        self.decoder = nn.Sequential(*[
            Block(width, num_heads=int(config['decoder_heads']), mlp_ratio=4., qkv_bias=True)
            for _ in range(int(config['decoder_depth']))
        ])
        self.decoder_norm = nn.LayerNorm(width)
        self.pixels = nn.Linear(width, 16*16*3)

    @staticmethod
    def patch_targets(images):
        n, c, h, w = images.shape
        if (c, h, w) != (3, 224, 224):
            raise ValueError(f'Expected RGB 224x224, got {images.shape}')
        patches = images.reshape(n, 3, 14, 16, 14, 16)
        patches = patches.permute(0, 2, 4, 3, 5, 1).reshape(n, 196, 768)
        return (patches-patches.mean(-1, keepdim=True))/torch.sqrt(patches.var(-1, unbiased=False, keepdim=True)+1e-6)

    def forward(self, images):
        patches = self.vit.patch_embed(images) + self.vit.pos_embed[:, 1:]
        n, count, width = patches.shape
        kept = max(1, int(count*(1-self.ratio)))
        shuffle = torch.rand(n, count, device=images.device).argsort(dim=1)
        inverse = shuffle.argsort(dim=1)
        visible = patches.gather(1, shuffle[:, :kept, None].expand(-1, -1, width))
        cls = (self.vit.cls_token+self.vit.pos_embed[:, :1]).expand(n, -1, -1)
        encoded = self.vit.norm(self.vit.blocks(self.vit.norm_pre(self.vit.pos_drop(torch.cat([cls, visible], dim=1)))))
        projected = self.projection(encoded)
        mask_tokens = self.mask_token.expand(n, count-kept, -1)
        shuffled = torch.cat([projected[:, 1:], mask_tokens], dim=1)
        restored = shuffled.gather(1, inverse[:, :, None].expand(-1, -1, shuffled.shape[-1]))
        decoded = torch.cat([projected[:, :1], restored], dim=1)+self.decoder_position
        predicted = self.pixels(self.decoder_norm(self.decoder(decoded)))[:, 1:]
        mask = torch.ones(n, count, device=images.device)
        mask[:, :kept] = 0
        mask = mask.gather(1, inverse)
        error = (predicted.float()-self.patch_targets(images.float())).square().mean(-1)
        loss = (error*mask).sum()/mask.sum()
        return loss, {'masked_patches': int(count-kept), 'visible_patches': kept}


class TrainableBackbone(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.vit = random_vit()
        self.vit.load_state_dict(state, strict=True)
        self.dim = 384

    def forward(self, images):
        tokens = self.vit.forward_features(images)
        return tokens[:, 0], tokens[:, 1:]


class TrainableLite(nn.Module):
    def __init__(self, backbone_state):
        super().__init__()
        sys.path.insert(0, str(LITE))
        from models.stan_fc import STAN_FC
        self.backbone = TrainableBackbone(backbone_state)
        self.stan = STAN_FC()

    def forward(self, images):
        cls, _ = self.backbone(images)
        return F.normalize(cls, dim=-1)

    def set_stage(self, train_backbone, last_blocks):
        self.train()
        self.stan.requires_grad_(True)
        self.backbone.requires_grad_(False)
        if train_backbone:
            if not 1 <= last_blocks <= len(self.backbone.vit.blocks):
                raise ValueError('unfreeze_last_blocks must be in 1..12')
            for block in self.backbone.vit.blocks[-last_blocks:]:
                block.requires_grad_(True)
            self.backbone.vit.norm.requires_grad_(True)
        else:
            self.backbone.eval()

    def eventual_backbone_parameters(self, last_blocks):
        return [p for block in self.backbone.vit.blocks[-last_blocks:] for p in block.parameters()] + list(self.backbone.vit.norm.parameters())
