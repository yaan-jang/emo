import torch
from torch import nn
from einops.layers.torch import Rearrange


class MixerLayer(nn.Module):
    def __init__(self, dim: int, dim_hidden: int, dropout: float = 0.0) -> None:
        super(MixerLayer, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(dim, dim_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_hidden, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MixerBlock(nn.Module):
    def __init__(self, dim: int, num_patch: int, dim_token: int, dim_channel: int, dropout: float = 0.) -> None:
        super(MixerBlock, self).__init__()

        self.token_mix = nn.Sequential(
            nn.LayerNorm(dim),
            Rearrange('b n d -> b d n'),
            MixerLayer(num_patch, dim_token, dropout),
            Rearrange('b d n -> b n d')
        )

        self.channel_mix = nn.Sequential(
            nn.LayerNorm(dim),
            MixerLayer(dim, dim_channel, dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.token_mix(x)
        x = x + self.channel_mix(x)
        return x


class MLPMixer(nn.Module):
    def __init__(self,
                 img_size: int, img_channels: int, num_classes: int,
                 dim: int, patch_size: int, depth: int = 12,
                 dim_token: int = 256, dim_channel: int = 2048,
                 dropout: float = 0.1) -> None:
        super(MLPMixer, self).__init__()
        img_h, img_w = img_size if isinstance(img_size, tuple) else (img_size, img_size)
        assert (img_h % patch_size) == 0 and (img_w % patch_size) == 0, 'Image dimensions must be divisible by the patch size!'
        self.num_patch =  num_patches = (img_h // patch_size) * (img_w // patch_size) # (img_size// patch_size) ** 2
        self.to_patch_embedding = nn.Sequential(
            nn.Conv2d(img_channels, dim, patch_size, patch_size),
            Rearrange('b c h w -> b (h w) c'),
        )

        self.mixer_blocks = nn.ModuleList([])
        for _ in range(depth):
            self.mixer_blocks.append(MixerBlock(dim, self.num_patch, dim_token, dim_channel, dropout))

        self.layer_norm = nn.LayerNorm(dim)

        self.mlp_head = nn.Sequential(
            nn.Linear(dim, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.to_patch_embedding(x)
        for mixer_block in self.mixer_blocks:
            x = mixer_block(x)
        x = self.layer_norm(x)
        x = x.mean(dim=1)
        x = self.mlp_head(x)
        return x


