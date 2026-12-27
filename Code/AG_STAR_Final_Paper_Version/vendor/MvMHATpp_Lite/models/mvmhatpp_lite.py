from torch import nn
from torch.nn import functional as F
from models.stan_fc import STAN_FC
from models.vit_backbone import ViTBackbone


class Lite(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.backbone = ViTBackbone(weights)
        self.stan = STAN_FC()

    def identity(self, cls, patches):
        return F.normalize(cls, dim=-1)

    def forward(self, images):
        return self.identity(*self.backbone(images))
