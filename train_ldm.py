import argparse
import random
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from diffusion import ConvAutoencoder, DDPM, LatentDiffusionModel, SimpleDenoiser
from diffusion.ldm import LatentShape


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataset(name: str, root: Path):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    dataset_cls = {"mnist": datasets.MNIST, "fashionmnist": datasets.FashionMNIST}[name.lower()]
    return dataset_cls(root=str(root), train=True, transform=transform, download=True)


@torch.no_grad()
def save_reconstructions(
    autoencoder: ConvAutoencoder,
    images: torch.Tensor,
    save_path: Path,
) -> None:
    reconstructions = autoencoder(images)
    visual = torch.cat([images[:8], reconstructions[:8]], dim=0)
    visual = (visual.clamp(-1.0, 1.0) + 1.0) / 2.0
    save_image(visual, str(save_path), nrow=8)


@torch.no_grad()
def save_samples(
    ldm: LatentDiffusionModel,
    save_path: Path,
    latent_shape: LatentShape,
    device: torch.device,
    num_samples: int = 16,
) -> None:
    samples = ldm.sample(num_samples, latent_shape=latent_shape, device=device)
    samples = (samples.clamp(-1.0, 1.0) + 1.0) / 2.0
    save_image(samples, str(save_path), nrow=4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a simple latent diffusion model on MNIST/FashionMNIST.")
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "fashionmnist"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--save-dir", default="outputs/ldm")
    parser.add_argument("--ae-epochs", type=int, default=8)
    parser.add_argument("--diffusion-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--latent-channels", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(args.dataset, data_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    autoencoder = ConvAutoencoder(in_channels=1, latent_channels=args.latent_channels).to(device)
    ae_optimizer = optim.Adam(autoencoder.parameters(), lr=args.lr)
    reconstruction_loss = nn.MSELoss()

    for epoch in range(1, args.ae_epochs + 1):
        autoencoder.train()
        running_loss = 0.0
        progress = tqdm(dataloader, desc=f"AE Epoch {epoch}/{args.ae_epochs}")
        last_batch = None
        for images, _ in progress:
            images = images.to(device)
            last_batch = images
            reconstructions = autoencoder(images)
            loss = reconstruction_loss(reconstructions, images)

            ae_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            ae_optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        average_loss = running_loss / len(dataloader)
        print(f"AE Epoch {epoch}: loss={average_loss:.4f}")
        if last_batch is not None:
            autoencoder.eval()
            save_reconstructions(autoencoder, last_batch, save_dir / f"recon_epoch_{epoch:03d}.png")

    denoiser = SimpleDenoiser(in_channels=args.latent_channels, base_channels=96)
    diffusion = DDPM(denoise_model=denoiser, timesteps=args.timesteps).to(device)
    diffusion_optimizer = optim.Adam(diffusion.parameters(), lr=args.lr)
    latent_shape = LatentShape(channels=args.latent_channels, height=7, width=7)

    for parameter in autoencoder.parameters():
        parameter.requires_grad_(False)
    autoencoder.eval()

    for epoch in range(1, args.diffusion_epochs + 1):
        diffusion.train()
        running_loss = 0.0
        progress = tqdm(dataloader, desc=f"LDM Epoch {epoch}/{args.diffusion_epochs}")
        for images, _ in progress:
            images = images.to(device)
            with torch.no_grad():
                latents = autoencoder.encode(images)

            timesteps = torch.randint(0, diffusion.timesteps, (latents.size(0),), device=device).long()
            loss = diffusion.p_losses(latents, timesteps)

            diffusion_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            diffusion_optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        average_loss = running_loss / len(dataloader)
        print(f"LDM Epoch {epoch}: loss={average_loss:.4f}")

        ldm = LatentDiffusionModel(autoencoder=autoencoder, diffusion=diffusion)
        ldm.eval()
        save_samples(ldm, save_dir / f"samples_epoch_{epoch:03d}.png", latent_shape, device=device)
        torch.save(
            {
                "autoencoder_state": autoencoder.state_dict(),
                "diffusion_state": diffusion.state_dict(),
                "config": {
                    "timesteps": args.timesteps,
                    "dataset": args.dataset,
                    "latent_channels": args.latent_channels,
                    "latent_height": latent_shape.height,
                    "latent_width": latent_shape.width,
                },
            },
            save_dir / "ldm.pt",
        )


if __name__ == "__main__":
    main()
