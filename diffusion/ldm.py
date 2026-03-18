from dataclasses import dataclass

import torch
from torch import nn

from .autoencoder import ConvAutoencoder
from .ddpm import DDPM


@dataclass
class LatentShape:
    channels: int
    height: int 
    width: int


class LatentDiffusionModel(nn.Module): 

    def __init__(self, autoencoder: ConvAutoencoder, diffusion: DDPM) -> None:
        super().__init__()
        self.autoencoder = autoencoder
        self.diffusion = diffusion

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.autoencoder.encode(images)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.autoencoder.decode(latents)

    @torch.no_grad()
    def sample(self, batch_size: int, latent_shape: LatentShape, device: torch.device) -> torch.Tensor:
        latents = self.diffusion.sample(
            (batch_size, latent_shape.channels, latent_shape.height, latent_shape.width),
            device,
        )
        return self.decode(latents)
