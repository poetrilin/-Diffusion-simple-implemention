import argparse
import random
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

from diffusion import ConditionalDiT, ConditionalSimpleDenoiser, FlowMatching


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


def build_velocity_model(args: argparse.Namespace) -> torch.nn.Module:
    if args.model == "simple":
        return ConditionalSimpleDenoiser(
            in_channels=1,
            num_classes=args.num_classes,
            base_channels=args.base_channels,
        )

    return ConditionalDiT(
        in_channels=1,
        num_classes=args.num_classes,
        image_size=28,
        patch_size=args.patch_size,
        hidden_dim=args.dit_hidden_dim,
        depth=args.dit_depth,
        num_heads=args.dit_heads,
        time_dim=args.dit_time_dim,
    )


def apply_cfg_dropout(labels: torch.Tensor, drop_prob: float, null_label: int) -> torch.Tensor:
    if drop_prob <= 0.0:
        return labels
    keep_mask = torch.rand(labels.size(0), device=labels.device) > drop_prob
    dropped = labels.clone()
    dropped[~keep_mask] = null_label
    return dropped


@torch.no_grad()
def save_samples(
    model: FlowMatching,
    save_path: Path,
    device: torch.device,
    num_classes: int,
    num_samples: int = 16,
    steps: int = 64,
    solver: str = "heun",
    guidance_scale: float = 3.0,
) -> None:
    labels = torch.arange(num_samples, device=device) % num_classes
    samples = model.sample(
        (num_samples, 1, 28, 28),
        device=device,
        steps=steps,
        labels=labels,
        guidance_scale=guidance_scale,
        null_label=num_classes,
        solver=solver,
    )
    samples = (samples.clamp(-1.0, 1.0) + 1.0) / 2.0
    save_image(samples, str(save_path), nrow=4)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a conditional Flow Matching model with switchable Simple/DiT backbone."
    )
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "fashionmnist"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--save-dir", default="outputs/cfm")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--model", choices=["simple", "dit"], default="simple")
    parser.add_argument("--cfg-dropout-prob", type=float, default=0.1)
    parser.add_argument("--sample-steps", type=int, default=64)
    parser.add_argument("--sample-solver", choices=["euler", "heun"], default="heun")
    parser.add_argument("--sample-guidance-scale", type=float, default=3.0)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--dit-hidden-dim", type=int, default=256)
    parser.add_argument("--dit-depth", type=int, default=6)
    parser.add_argument("--dit-heads", type=int, default=8)
    parser.add_argument("--dit-time-dim", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=4)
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

    velocity_model = build_velocity_model(args)
    model = FlowMatching(velocity_model=velocity_model).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(dataloader, desc=f"Flow Matching Epoch {epoch}/{args.epochs}")
        for images, labels in progress:
            images = images.to(device)
            labels = labels.to(device).long()
            labels = apply_cfg_dropout(labels, args.cfg_dropout_prob, null_label=args.num_classes)

            loss = model.p_losses(images, labels=labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        average_loss = running_loss / len(dataloader)
        print(f"Epoch {epoch}: loss={average_loss:.4f}")

        model.eval()
        save_samples(
            model,
            save_dir / f"samples_epoch_{epoch:03d}.png",
            device=device,
            num_classes=args.num_classes,
            steps=args.sample_steps,
            solver=args.sample_solver,
            guidance_scale=args.sample_guidance_scale,
        )
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": {
                    "dataset": args.dataset,
                    "num_classes": args.num_classes,
                    "model": args.model,
                    "cfg_dropout_prob": args.cfg_dropout_prob,
                    "base_channels": args.base_channels,
                    "dit_hidden_dim": args.dit_hidden_dim,
                    "dit_depth": args.dit_depth,
                    "dit_heads": args.dit_heads,
                    "dit_time_dim": args.dit_time_dim,
                    "patch_size": args.patch_size,
                },
            },
            save_dir / "cfm.pt",
        )


if __name__ == "__main__":
    main()
