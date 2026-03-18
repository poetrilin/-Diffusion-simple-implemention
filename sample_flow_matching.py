import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from diffusion import ConditionalDiT, ConditionalSimpleDenoiser, FlowMatching


def build_velocity_model(config: dict) -> torch.nn.Module:
    model_type = config.get("model", "simple")
    num_classes = int(config.get("num_classes", 10))
    if model_type == "simple":
        return ConditionalSimpleDenoiser(
            in_channels=1,
            num_classes=num_classes,
            base_channels=int(config.get("base_channels", 64)),
        )

    return ConditionalDiT(
        in_channels=1,
        num_classes=num_classes,
        image_size=28,
        patch_size=int(config.get("patch_size", 4)),
        hidden_dim=int(config.get("dit_hidden_dim", 256)),
        depth=int(config.get("dit_depth", 6)),
        num_heads=int(config.get("dit_heads", 8)),
        time_dim=int(config.get("dit_time_dim", 256)),
    )


def parse_labels(label_text: str | None, num_samples: int, num_classes: int, device: torch.device) -> torch.Tensor:
    if label_text is None:
        return torch.arange(num_samples, device=device) % num_classes

    parts = [item.strip() for item in label_text.split(",") if item.strip()]
    labels = torch.tensor([int(item) for item in parts], device=device, dtype=torch.long)
    if labels.numel() == 1:
        labels = labels.repeat(num_samples)
    if labels.numel() != num_samples:
        raise ValueError("labels count must be 1 or equal to num-samples")
    if (labels < 0).any() or (labels >= num_classes).any():
        raise ValueError("labels must be in [0, num_classes-1]")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample images from a trained conditional Flow Matching checkpoint.")
    parser.add_argument("--checkpoint", default="outputs/cfm/cfm.pt")
    parser.add_argument("--save-path", default="outputs/cfm/generated.png")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--solver", choices=["euler", "heun"], default="heun")
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    parser.add_argument("--labels", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get("config", {})
    num_classes = int(config.get("num_classes", 10))

    velocity_model = build_velocity_model(config)
    model = FlowMatching(velocity_model).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    labels = parse_labels(args.labels, args.num_samples, num_classes, device)
    samples = model.sample(
        (args.num_samples, 1, 28, 28),
        device=device,
        steps=args.steps,
        labels=labels,
        guidance_scale=args.guidance_scale,
        null_label=num_classes,
        solver=args.solver,
    )
    samples = (samples.clamp(-1.0, 1.0) + 1.0) / 2.0

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(samples, str(save_path), nrow=4)


if __name__ == "__main__":
    main()
