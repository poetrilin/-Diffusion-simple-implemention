import torch
from torch import nn
from torch.nn import functional as F

from .schedules import extract, linear_beta_schedule


class DDPM(nn.Module):
    def __init__(
        self,
        denoise_model: nn.Module,
        timesteps: int = 200,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
    ) -> None:
        super().__init__()
        self.denoise_model = denoise_model
        self.timesteps = timesteps

        betas = linear_beta_schedule(timesteps, beta_start=beta_start, beta_end=beta_end)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([ torch.ones(1), alphas_cumprod[:-1]], dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1.0 - alphas_cumprod),
        )
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )

    def q_sample(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, timesteps, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape
        )
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)

        noisy_inputs = self.q_sample(x_start=x_start, timesteps=timesteps, noise=noise)
        predicted_noise = self.denoise_model(noisy_inputs, timesteps)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def p_sample(self, inputs: torch.Tensor, timesteps: torch.Tensor, step_index: int) -> torch.Tensor:
        betas_t = extract(self.betas, timesteps, inputs.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, inputs.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, timesteps, inputs.shape)

        predicted_noise = self.denoise_model(inputs, timesteps)
        model_mean = sqrt_recip_alphas_t * (
            inputs - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )

        if step_index == 0:
            return model_mean

        posterior_variance_t = extract(self.posterior_variance, timesteps, inputs.shape)
        noise = torch.randn_like(inputs)
        return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        sample = torch.randn(shape, device=device)
        for step_index in reversed(range(self.timesteps)):
            timesteps = torch.full((shape[0],), step_index, device=device, dtype=torch.long)
            sample = self.p_sample(sample, timesteps, step_index)
        return sample
