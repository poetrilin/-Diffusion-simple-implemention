import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from diffusion import DDPM, SimpleDenoiser


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample images from a trained DDPM checkpoint.")
    parser.add_argument("--checkpoint", default="outputs/ddpm/ddpm.pt")
    parser.add_argument("--save-path", default="outputs/ddpm/generated.png")
    parser.add_argument("--num-samples", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    timesteps = checkpoint["config"]["timesteps"]

    model = DDPM(SimpleDenoiser(in_channels=1, base_channels=64), timesteps=timesteps).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    samples = model.sample((args.num_samples, 1, 28, 28), device=device)
    samples = (samples.clamp(-1.0, 1.0) + 1.0) / 2.0

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(samples, str(save_path), nrow=4)


if __name__ == "__main__":
    main()
