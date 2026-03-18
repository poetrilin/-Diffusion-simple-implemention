import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.embedding_dim // 2
        exponent = -math.log(10000.0) / max(half_dim - 1, 1)
        frequencies = torch.exp(torch.arange(half_dim, device=timesteps.device) * exponent)
        angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
        embedding = torch.cat([angles.sin(), angles.cos()], dim=1)
        if self.embedding_dim % 2 == 1:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=1)
        return embedding


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, time_dim: int, dilation: int = 1) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)

        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, channels))

        self.norm2 = nn.GroupNorm(8, channels)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, inputs: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        residual = inputs
        hidden = self.conv1(self.act1(self.norm1(inputs)))
        hidden = hidden + self.time_proj(time_embedding).unsqueeze(-1).unsqueeze(-1)
        hidden = self.conv2(self.act2(self.norm2(hidden)))
        return hidden + residual


class SimpleDenoiser(nn.Module):
    """教学用轻量噪声预测网络，保留时间步条件但不追求大模型性能。"""

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 64,
        time_dim: int = 128,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.input_proj = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        dilations = [1, 2, 4, 1][:num_blocks]
        self.blocks = nn.ModuleList(
            [ResidualBlock(base_channels, time_dim, dilation=dilation) for dilation in dilations]
        )
        self.output = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        inputs: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """_summary_

        Args:
            inputs (torch.Tensor):  输入t步的   ，形状为 (B, C, H, W)
            timesteps (torch.Tensor):  时间步，形状为 (B,)

        Returns:
            torch.Tensor:   
        """
        time_embedding = self.time_mlp(timesteps)
        hidden = self.input_proj(inputs)
        for block in self.blocks:
            hidden = block(hidden, time_embedding)
        return self.output(hidden)


class ConditionalSimpleDenoiser(nn.Module):
    """Label-conditional convolutional backbone for Flow Matching."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        base_channels: int = 64,
        time_dim: int = 128,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.null_label = num_classes

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.class_embedding = nn.Embedding(num_classes + 1, time_dim)
        self.input_proj = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        dilations = [1, 2, 4, 1][:num_blocks]
        self.blocks = nn.ModuleList(
            [ResidualBlock(base_channels, time_dim, dilation=dilation) for dilation in dilations]
        )
        self.output = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        inputs: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        time_embedding = self.time_mlp(timesteps)
        if labels is None:
            labels = torch.full(
                (inputs.size(0),),
                self.null_label,
                dtype=torch.long,
                device=inputs.device,
            )
        condition_embedding = time_embedding + self.class_embedding(labels)
        hidden = self.input_proj(inputs)
        for block in self.blocks:
            hidden = block(hidden, condition_embedding)
        return self.output(hidden)


class DiTBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 4),
        )

    def _modulate(self, inputs: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return inputs * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift_attn, scale_attn, shift_mlp, scale_mlp = self.modulation(condition).chunk(4, dim=-1)
        attn_inputs = self._modulate(self.norm1(tokens), shift_attn, scale_attn)
        attn_output, _ = self.attn(attn_inputs, attn_inputs, attn_inputs, need_weights=False)
        tokens = tokens + attn_output

        mlp_inputs = self._modulate(self.norm2(tokens), shift_mlp, scale_mlp)
        tokens = tokens + self.mlp(mlp_inputs)
        return tokens


class ConditionalDiT(nn.Module):
    """Small DiT-like backbone for 28x28 conditional Flow Matching experiments."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        image_size: int = 28,
        patch_size: int = 4,
        hidden_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        time_dim: int = 256,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")

        self.in_channels = in_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.null_label = num_classes
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.patch_area = patch_size * patch_size

        self.patch_embed = nn.Conv2d(in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_dim))

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.class_embedding = nn.Embedding(num_classes + 1, hidden_dim)
        self.blocks = nn.ModuleList([DiTBlock(hidden_dim, num_heads=num_heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, in_channels * self.patch_area)

    def _unpatchify(self, patch_values: torch.Tensor) -> torch.Tensor:
        batch_size = patch_values.size(0)
        patch_values = patch_values.view(
            batch_size,
            self.grid_size,
            self.grid_size,
            self.in_channels,
            self.patch_size,
            self.patch_size,
        )
        patch_values = patch_values.permute(0, 3, 1, 4, 2, 5).contiguous()
        return patch_values.view(batch_size, self.in_channels, self.image_size, self.image_size)

    def forward(
        self,
        inputs: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = inputs.size(0)
        if labels is None:
            labels = torch.full(
                (batch_size,),
                self.null_label,
                dtype=torch.long,
                device=inputs.device,
            )

        tokens = self.patch_embed(inputs).flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed

        condition = self.time_mlp(timesteps) + self.class_embedding(labels)
        for block in self.blocks:
            tokens = block(tokens, condition)

        tokens = self.final_norm(tokens)
        patch_values = self.output_proj(tokens)
        return self._unpatchify(patch_values)
