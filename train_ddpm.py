import argparse
import random
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from diffusion import DDPM, SimpleDenoiser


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
def save_samples(model: DDPM, save_path: Path, device: torch.device, num_samples: int = 16) -> None:
    samples = model.sample((num_samples, 1, 28, 28), device=device)
    samples = (samples.clamp(-1.0, 1.0) + 1.0) / 2.0
    save_image(samples, str(save_path), nrow=4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a simple DDPM on MNIST/FashionMNIST.")
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "fashionmnist"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--save-dir", default="outputs/ddpm")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--timesteps", type=int, default=200)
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

    denoiser = SimpleDenoiser(in_channels=1, base_channels=64)
    model = DDPM(denoise_model=denoiser, timesteps=args.timesteps).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(dataloader, desc=f"DDPM Epoch {epoch}/{args.epochs}")
        for images, _ in progress:
            images = images.to(device) # (B, C, H, W)
            timesteps = torch.randint(0, model.timesteps, (images.size(0),), device=device).long()

            loss = model.p_losses(images, timesteps)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        average_loss = running_loss / len(dataloader)
        print(f"Epoch {epoch}: loss={average_loss:.4f}")

        model.eval()
        save_samples(model, save_dir / f"samples_epoch_{epoch:03d}.png", device=device)
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": {
                    "timesteps": args.timesteps,
                    "dataset": args.dataset,
                },
            },
            save_dir / "ddpm.pt",
        )


if __name__ == "__main__":
    main()
