import torch
from torch import nn
from torch.nn import functional as F


class FlowMatching(nn.Module): 

    def __init__(self, velocity_model: nn.Module) -> None:
        super().__init__()
        self.velocity_model = velocity_model

    def p_losses(self, x_data: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        """Rectified flow objective on straight interpolation paths."""
        batch_size = x_data.size(0)
        x_noise = torch.randn_like(x_data)
        t = torch.rand(batch_size, device=x_data.device)

        # Straight path from Gaussian noise to data sample.
        x_t = (1.0 - t).view(-1, 1, 1, 1) * x_noise + t.view(-1, 1, 1, 1) * x_data
        target_velocity = x_data - x_noise # 

        # Reuse sinusoidal embedding by mapping continuous t to [0, 999].
        model_t = t * 999.0
        predicted_velocity = self.velocity_model(x_t, model_t, labels)
        return F.mse_loss(predicted_velocity, target_velocity)

    def _predict_velocity(
        self,
        inputs: torch.Tensor,
        model_t: torch.Tensor,
        labels: torch.Tensor | None,
        guidance_scale: float,
        null_label: int | None,
    ) -> torch.Tensor:
        if labels is None or guidance_scale == 1.0:
            return self.velocity_model(inputs, model_t, labels)

        if null_label is None:
            raise ValueError("null_label must be provided when using classifier-free guidance")

        unconditional_labels = torch.full_like(labels, fill_value=null_label)
        velocity_uncond = self.velocity_model(inputs, model_t, unconditional_labels)
        velocity_cond = self.velocity_model(inputs, model_t, labels)
        return velocity_uncond + guidance_scale * (velocity_cond - velocity_uncond)

    @torch.no_grad()
    def _sample_euler(
        self,
        x: torch.Tensor,
        steps: int,
        labels: torch.Tensor | None,
        guidance_scale: float,
        null_label: int | None,
    ) -> torch.Tensor:
        dt = 1.0 / steps
        batch_size = x.size(0)
        device = x.device

        for step in range(steps):
            t = torch.full((batch_size,), step / steps, device=device)
            model_t = t * 999.0 
            velocity = self._predict_velocity(x, model_t, labels, guidance_scale, null_label)
            x = x + dt * velocity

        return x

    @torch.no_grad()
    def _sample_heun(
        self,
        x: torch.Tensor,
        steps: int,
        labels: torch.Tensor | None,
        guidance_scale: float,
        null_label: int | None,
    ) -> torch.Tensor:
        dt = 1.0 / steps
        batch_size = x.size(0)
        device = x.device

        for step in range(steps):
            t = torch.full((batch_size,), step / steps, device=device)
            model_t = t * 999.0
            velocity_t = self._predict_velocity(x, model_t, labels, guidance_scale, null_label)
            predictor = x + dt * velocity_t

            next_t = torch.full((batch_size,), min((step + 1) / steps, 1.0), device=device)
            next_model_t = next_t * 999.0
            velocity_next = self._predict_velocity(
                predictor,
                next_model_t,
                labels,
                guidance_scale,
                null_label,
            )
            x = x + 0.5 * dt * (velocity_t + velocity_next)

        return x

    @torch.no_grad()
    def sample(
        self,
        shape: tuple[int, ...],
        device: torch.device,
        steps: int = 50,
        labels: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        null_label: int | None = None,
        solver: str = "euler",
    ) -> torch.Tensor:
        """ODE sampling from noise to data space with optional conditional guidance."""
        x = torch.randn(shape, device=device)
        if labels is not None:
            labels = labels.to(device)

        if solver == "euler":
            return self._sample_euler(x, steps, labels, guidance_scale, null_label)
        if solver == "heun":
            return self._sample_heun(x, steps, labels, guidance_scale, null_label)
        raise ValueError(f"Unsupported solver: {solver}")
