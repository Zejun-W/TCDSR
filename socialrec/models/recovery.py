import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion import timestep_embedding


class _ConditionMixin:
    def _init_condition(self, cond_dim: int):
        self.cond_dim = cond_dim
        if cond_dim > 0:
            self.null_cond = nn.Parameter(torch.zeros(1, cond_dim))
            nn.init.normal_(self.null_cond, mean=0.0, std=0.02)
        else:
            self.null_cond = None

    def _prepare_condition(self, x, cond_emb=None):
        if self.cond_dim <= 0:
            return x.new_zeros((x.shape[0], 0))
        if cond_emb is None:
            return self.null_cond.expand(x.shape[0], -1)
        return cond_emb


class ConditionalOneStepDenoiser(nn.Module, _ConditionMixin):
    """One-step residual MLP denoiser used as a controlled alternative to diffusion."""

    def __init__(self, dim: int, cond_dim: int, time_emb_dim: int, hidden_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.time_emb_dim = time_emb_dim
        self._init_condition(cond_dim)
        hidden = max(dim, dim * hidden_mult)
        input_dim = dim + cond_dim + time_emb_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, timesteps, cond_emb=None):
        cond = self._prepare_condition(x, cond_emb)
        t_emb = timestep_embedding(timesteps, self.time_emb_dim).to(x.device)
        delta = self.net(torch.cat([x, cond, t_emb], dim=-1))
        return x + delta


class ConditionalAutoEncoder(nn.Module, _ConditionMixin):
    """Conditional denoising autoencoder with an explicit bottleneck."""

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        time_emb_dim: int,
        hidden_mult: int = 2,
        bottleneck: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.time_emb_dim = time_emb_dim
        self._init_condition(cond_dim)
        hidden = max(dim, dim * hidden_mult)
        bottleneck = max(1, min(bottleneck, hidden))
        input_dim = dim + cond_dim + time_emb_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, bottleneck),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck + cond_dim + time_emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, timesteps, cond_emb=None):
        cond = self._prepare_condition(x, cond_emb)
        t_emb = timestep_embedding(timesteps, self.time_emb_dim).to(x.device)
        z = self.encoder(torch.cat([x, cond, t_emb], dim=-1))
        return self.decoder(torch.cat([z, cond, t_emb], dim=-1))
