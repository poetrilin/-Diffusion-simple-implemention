import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from diffusion import ConvAutoencoder, DDPM, LatentDiffusionModel, SimpleDenoiser
from diffusion.ldm import LatentShape


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample images from a trained latent diffusion checkpoint.")
    parser.add_argument("--checkpoint", default="outputs/ldm/ldm.pt")
    parser.add_argument("--save-path", default="outputs/ldm/generated.png")
    parser.add_argument("--num-samples", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint["config"]

    autoencoder = ConvAutoencoder(in_channels=1, latent_channels=config["latent_channels"]).to(device)
    diffusion = DDPM(
        SimpleDenoiser(in_channels=config["latent_channels"], base_channels=96),
        timesteps=config["timesteps"],
    ).to(device)

    autoencoder.load_state_dict(checkpoint["autoencoder_state"])
    diffusion.load_state_dict(checkpoint["diffusion_state"])

    ldm = LatentDiffusionModel(autoencoder=autoencoder, diffusion=diffusion).to(device)
    ldm.eval()

    latent_shape = LatentShape(
        channels=config["latent_channels"],
        height=config["latent_height"],
        width=config["latent_width"],
    )
    samples = ldm.sample(args.num_samples, latent_shape=latent_shape, device=device)
    samples = (samples.clamp(-1.0, 1.0) + 1.0) / 2.0

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(samples, str(save_path), nrow=4)


if __name__ == "__main__":
    main()
