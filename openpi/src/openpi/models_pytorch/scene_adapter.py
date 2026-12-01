# Adapted from the VersaCamVLA research SceneAdapter V2.
import torch
from torch import nn
import torch.utils.checkpoint


class SceneAdapter(nn.Module):
    """Compress three learned scene latent grids into policy prefix tokens."""

    def __init__(
        self,
        num_views: int = 3,
        input_hw: int = 32,
        input_dim: int = 768,
        latent_dim: int = 1152,
        output_hw: int = 8,
        output_dim: int = 2048,
    ):
        super().__init__()
        self.num_views = num_views
        self.input_hw = input_hw
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.output_hw = output_hw
        self.output_dim = output_dim

        self.input_tokens = num_views * input_hw * input_hw
        self.output_tokens = num_views * output_hw * output_hw

        # Compute in latent_dim at 32x32, then project to output_dim after downsampling.
        latent_norm_groups = 32 if latent_dim % 32 == 0 else 1
        output_norm_groups = 32 if output_dim % 32 == 0 else 1
        self.channel_fusion = nn.Sequential(
            nn.Conv2d(input_dim, latent_dim, kernel_size=1, bias=False),
            nn.GroupNorm(latent_norm_groups, latent_dim),
            nn.GELU(),
        )

        # Lightweight local aggregation to capture neighborhood structure before downsampling.
        self.local_agg = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, kernel_size=3, padding=1, groups=latent_dim, bias=True),
            nn.Conv2d(latent_dim, latent_dim, kernel_size=1, bias=False),
            nn.GELU(),
        )

        # Learnable downsampling in latent_dim space.
        self.spatial_downsample = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim, kernel_size=5, stride=2, padding=4, bias=False),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((self.output_hw, self.output_hw)),
        )

        self.output_proj = nn.Sequential(
            nn.Conv2d(latent_dim, output_dim, kernel_size=1, bias=False),
            nn.GroupNorm(output_norm_groups, output_dim),
            nn.GELU(),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _reshape_and_project(self, latent_tokens):
        """
        Step 1:
            [B, 3*32*32, 768] -> [B, 3, 32, 32, 768] -> [B*3, 1152, 32, 32]
        """
        b, n, d = latent_tokens.shape
        if n != self.input_tokens or d != self.input_dim:
            raise ValueError(
                f"Expected latent_tokens shape [B, {self.input_tokens}, {self.input_dim}], but got [B, {n}, {d}]."
            )
        x = latent_tokens.reshape(b, self.num_views, self.input_hw, self.input_hw, self.input_dim)  # B, 3, 32, 32, 768
        x = (
            x.permute(0, 1, 4, 2, 3)
            .contiguous()
            .reshape(b * self.num_views, self.input_dim, self.input_hw, self.input_hw)
        )
        x = self.channel_fusion(x)  # [B*3, 1152, 32, 32]
        return x + self.local_agg(x)

    def _downsample(self, x):
        """
        Step 2:
            [B*3, 1152, 32, 32] -> [B*3, 2048, 8, 8]
        """
        x = self.spatial_downsample(x)
        return self.output_proj(x)

    def _flatten_tokens(self, x, batch_size):
        """Step 3: [B*3, 2048, 8, 8] -> [B, 3*8*8, 2048]"""
        x = x.reshape(batch_size, self.num_views, self.output_dim, self.output_hw, self.output_hw)
        x = x.permute(0, 1, 3, 4, 2).contiguous()  # [B, 3, 8, 8, 2048]
        return x.reshape(batch_size, self.output_tokens, self.output_dim)  # [B, 192, 2048]

    def forward(self, latent_tokens):
        """
        Args:
            latent_tokens: [B, 3*32*32, 768]
        Returns:
            [B, 3*8*8, 2048]
        """
        b = latent_tokens.shape[0]
        if self.training and torch.is_grad_enabled():
            x = torch.utils.checkpoint.checkpoint(self._reshape_and_project, latent_tokens, use_reentrant=False)
            x = torch.utils.checkpoint.checkpoint(self._downsample, x, use_reentrant=False)
        else:
            x = self._reshape_and_project(latent_tokens)
            x = self._downsample(x)
        return self._flatten_tokens(x, b)


def zero_module(module):
    for param in module.parameters():
        nn.init.zeros_(param)
    return module


class PluckerEncoder(nn.Module):
    def __init__(
        self,
        input_channels: int = 6,
        out_channels: int = 1152,
        image_size: int = 224,
        patch_size: int = 14,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.out_channels = out_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2  # 256

        self.patch_embedding = nn.Sequential(
            nn.Conv2d(
                input_channels,
                out_channels,
                kernel_size=patch_size,
                stride=patch_size,
                padding=0,
            ),
            nn.GroupNorm(out_channels // 8, out_channels),
            nn.SiLU(),
        )
        self.output_proj = zero_module(nn.Conv2d(out_channels, out_channels, kernel_size=1))

    def forward(self, plucker: torch.Tensor) -> torch.Tensor:
        """
        Args:
            plucker (torch.Tensor): B, 6, H, W

        Returns:
            torch.Tensor: B, num_patches, out_channels
        """
        x = self.patch_embedding(plucker)  # [B, 6, H, W] -> [B, out_channels, H', W']
        x = self.output_proj(x)  #
        return x.flatten(2).transpose(1, 2).contiguous()
