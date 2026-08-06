import enum
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelMeanType(enum.Enum):
    START_X = enum.auto()
    EPSILON = enum.auto()


class DiffusionMLP(nn.Module):
    def __init__(self, in_dims, out_dims, emb_size, cond_dim=0, time_type='cat', norm=False, dropout=0.0):
        super().__init__()
        self.in_dims = in_dims
        self.out_dims = out_dims
        self.time_type = time_type
        self.time_emb_dim = emb_size
        self.norm = norm
        self.cond_dim = cond_dim

        if self.time_type != 'cat':
            raise ValueError(f'Unsupported timestep embedding type: {self.time_type}')

        self.emb_layer = nn.Sequential(
            nn.Linear(self.time_emb_dim, self.time_emb_dim * 2),
            nn.SiLU(),
            nn.Linear(self.time_emb_dim * 2, self.time_emb_dim),
        )

        if self.cond_dim > 0:
            self.null_cond = nn.Parameter(torch.zeros(1, self.cond_dim))
            self.cond_layer = nn.Sequential(
                nn.Linear(self.cond_dim, self.cond_dim),
                nn.SiLU(),
                nn.Linear(self.cond_dim, self.cond_dim),
            )
        else:
            self.null_cond = None
            self.cond_layer = None

        self.ctx_dim = self.time_emb_dim + self.cond_dim
        self.in_layers = nn.ModuleList([
            nn.Linear(d_in, d_out) for d_in, d_out in zip(self.in_dims[:-1], self.in_dims[1:])
        ])
        self.out_layers = nn.ModuleList([
            nn.Linear(d_in, d_out) for d_in, d_out in zip(self.out_dims[:-1], self.out_dims[1:])
        ])
        self.in_cond_projs = nn.ModuleList([nn.Linear(self.ctx_dim, d_out) for d_out in self.in_dims[1:]])
        self.out_cond_projs = nn.ModuleList([nn.Linear(self.ctx_dim, d_out) for d_out in self.out_dims[1:-1]])
        self.in_gates = nn.ModuleList([nn.Linear(self.ctx_dim, d_out) for d_out in self.in_dims[1:]])
        self.out_gates = nn.ModuleList([nn.Linear(self.ctx_dim, d_out) for d_out in self.out_dims[1:-1]])
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                fan_out, fan_in = module.weight.size(0), module.weight.size(1)
                std = np.sqrt(2.0 / (fan_in + fan_out))
                module.weight.data.normal_(0.0, std)
                if module.bias is not None:
                    module.bias.data.normal_(0.0, 0.001)
        if self.null_cond is not None:
            nn.init.normal_(self.null_cond, mean=0.0, std=0.02)
        # FIXED_CONTEXT_GATE_V1:
        # Keep the condition residual initially small, but ensure that both
        # the projection and gating branches receive non-zero gradients.
        for proj, gate in zip(self.in_cond_projs, self.in_gates):
            nn.init.normal_(proj.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(proj.bias)
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -2.0)

        for proj, gate in zip(self.out_cond_projs, self.out_gates):
            nn.init.normal_(proj.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(proj.bias)
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -2.0)

    def _prepare_condition(self, batch_size, device, cond_emb=None, cond_drop_prob=0.0, force_uncond=False):
        if self.cond_dim <= 0:
            return None
        if force_uncond or cond_emb is None:
            cond = self.null_cond.expand(batch_size, -1)
        else:
            cond = cond_emb.to(device)
            if cond_drop_prob > 0.0:
                drop_mask = torch.rand(batch_size, 1, device=device) < cond_drop_prob
                null_cond = self.null_cond.expand(batch_size, -1)
                cond = torch.where(drop_mask, null_cond, cond)
        return self.cond_layer(cond)

    def forward(self, x, timesteps, cond_emb=None, cond_drop_prob=0.0, force_uncond=False):
        time_emb = timestep_embedding(timesteps, self.time_emb_dim).to(x.device)
        time_emb = self.emb_layer(time_emb)
        if self.norm:
            x = F.normalize(x, p=2, dim=-1)
        hidden = self.dropout(x)
        cond_vec = self._prepare_condition(x.shape[0], x.device, cond_emb, cond_drop_prob, force_uncond)
        context = time_emb if cond_vec is None else torch.cat([time_emb, cond_vec], dim=-1)

        for layer, proj, gate in zip(self.in_layers, self.in_cond_projs, self.in_gates):
            hidden = torch.tanh(layer(hidden) + torch.sigmoid(gate(context)) * proj(context))
        for idx, layer in enumerate(self.out_layers):
            if idx != len(self.out_layers) - 1:
                hidden = torch.tanh(layer(hidden) + torch.sigmoid(self.out_gates[idx](context)) * self.out_cond_projs[idx](context))
            else:
                hidden = layer(hidden)
        return hidden


class GaussianDiffusion(nn.Module):
    def __init__(self, noise_schedule, noise_scale, noise_min, noise_max, steps, device):
        super().__init__()
        self.noise_schedule = noise_schedule
        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps
        self.device = device
        self.mean_type = ModelMeanType.START_X

        if noise_schedule == 'linear-var':
            betas = np.linspace(noise_min, noise_max, steps, dtype=np.float64)
        else:
            raise ValueError(f'Unknown noise schedule: {noise_schedule}')

        betas = torch.tensor(betas, dtype=torch.float32, device=device)
        if noise_scale != 1.0:
            betas = betas * noise_scale

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), alphas_cumprod[:-1]], dim=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer(
            'posterior_variance',
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod + 1e-12),
        )
        self.register_buffer(
            'posterior_log_variance_clipped',
            torch.log(torch.clamp(betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod + 1e-12), min=1e-20)),
        )
        self.register_buffer(
            'posterior_mean_coef1',
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod + 1e-12),
        )
        self.register_buffer(
            'posterior_mean_coef2',
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod + 1e-12),
        )

    @staticmethod
    def _extract_into_tensor(arr, timesteps, broadcast_shape):
        result = arr.gather(0, timesteps).float()
        while len(result.shape) < len(broadcast_shape):
            result = result.unsqueeze(-1)
        return result.expand(broadcast_shape)

    def q_sample(self, x_start, t, noise=None):
        noise = torch.randn_like(x_start) if noise is None else noise
        return (
            self._extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def q_posterior_mean_variance(self, x_start, x_t, t):
        posterior_mean = (
            self._extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + self._extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = self._extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = self._extract_into_tensor(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def _predict_xstart(
        self,
        model,
        x,
        t,
        cond_emb=None,
        use_cfg=False,
        cfg_scale=1.0,
        legacy_cfg_rescale=False,
    ):
        if use_cfg and cond_emb is not None and cfg_scale != 1.0:
            pred_cond = model(x, t, cond_emb=cond_emb, cond_drop_prob=0.0, force_uncond=False)
            pred_uncond = model(x, t, cond_emb=cond_emb, cond_drop_prob=0.0, force_uncond=True)
            # Standard classifier-free guidance, Eq.(13) of the paper:
            # pred = pred_uncond + omega * (pred_cond - pred_uncond)
            cfg_pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
            if legacy_cfg_rescale:
                # EXPERIMENTAL/LEGACY path (not the paper): std-based CFG rescale
                # followed by 0.7/0.3 blending with the standard CFG output.
                std_cond = torch.std(pred_cond, dim=-1, keepdim=True, unbiased=False)
                std_cfg = torch.std(cfg_pred, dim=-1, keepdim=True, unbiased=False)
                rescaled_pred = cfg_pred * (std_cond / (std_cfg + 1e-5))
                pred_xstart = 0.7 * rescaled_pred + 0.3 * cfg_pred
            else:
                pred_xstart = cfg_pred
        else:
            pred_xstart = model(x, t, cond_emb=cond_emb, cond_drop_prob=0.0, force_uncond=False)
        return pred_xstart

    def p_mean_variance(
        self,
        model,
        x,
        t,
        cond_emb=None,
        use_cfg=False,
        cfg_scale=1.0,
        legacy_cfg_rescale=False,
    ):
        pred_xstart = self._predict_xstart(
            model,
            x,
            t,
            cond_emb=cond_emb,
            use_cfg=use_cfg,
            cfg_scale=cfg_scale,
            legacy_cfg_rescale=legacy_cfg_rescale,
        )
        model_mean, _, model_log_variance = self.q_posterior_mean_variance(pred_xstart, x, t)
        return {'mean': model_mean, 'log_variance': model_log_variance, 'pred_xstart': pred_xstart}

    def p_sample(
        self,
        model,
        x_start_like,
        steps=0,
        sampling_noise=False,
        cond_emb=None,
        use_cfg=False,
        cfg_scale=1.0,
        legacy_cfg_rescale=False,
        initial_noise=None,
    ):
        """Run a matched forward-noise and reverse-recovery process.

        The input representation is first mapped to x_t through q_sample.
        The reverse process then starts from the same diffusion time.

        When sampling_noise=False, zero initial noise and deterministic
        posterior means are used, making validation and testing repeatable.
        """
        if steps <= 0:
            steps = self.steps

        if steps > self.steps:
            raise ValueError(
                f"sampling steps={steps} exceeds "
                f"trained diffusion steps={self.steps}."
            )

        if steps <= 0:
            raise ValueError("sampling steps must be positive.")

        start_step = steps - 1

        start_t = torch.full(
            (x_start_like.shape[0],),
            start_step,
            device=x_start_like.device,
            dtype=torch.long,
        )

        if initial_noise is None:
            if sampling_noise:
                initial_noise = torch.randn_like(x_start_like)
            else:
                initial_noise = torch.zeros_like(x_start_like)

        if initial_noise.shape != x_start_like.shape:
            raise ValueError(
                f"initial_noise shape={initial_noise.shape} does not "
                f"match input shape={x_start_like.shape}."
            )

        # Match inference input with the forward process used in training.
        x_t = self.q_sample(
            x_start_like,
            start_t,
            initial_noise,
        )

        for step in reversed(range(steps)):
            t = torch.full(
                (x_t.shape[0],),
                step,
                device=x_t.device,
                dtype=torch.long,
            )

            if legacy_cfg_rescale:
                # EXPERIMENTAL/LEGACY: step-dependent CFG ramp.
                ratio = step / max(1, steps - 1)
                current_cfg_scale = 1.0 + (cfg_scale - 1.0) * ratio
            else:
                # Official paper path: constant omega = cfg_scale (Eq.(13)).
                current_cfg_scale = cfg_scale

            out = self.p_mean_variance(
                model,
                x_t,
                t,
                cond_emb=cond_emb,
                use_cfg=use_cfg,
                cfg_scale=current_cfg_scale,
                legacy_cfg_rescale=legacy_cfg_rescale,
            )

            if step > 0 and sampling_noise:
                posterior_noise = torch.randn_like(x_t)
                x_t = (
                    out["mean"]
                    + torch.exp(
                        0.5 * out["log_variance"]
                    ) * posterior_noise
                )
            else:
                x_t = out["mean"]

        return x_t

    def calculate_losses(self, model, x_start, reweight=False, cond_emb=None, cond_drop_prob=0.0):
        batch_size = x_start.shape[0]
        t = torch.randint(0, self.steps, (batch_size,), device=x_start.device).long()
        x_t = self.q_sample(x_start, t, torch.randn_like(x_start))
        pred_xstart = model(x_t, t, cond_emb=cond_emb, cond_drop_prob=cond_drop_prob, force_uncond=False)
        mse = F.mse_loss(pred_xstart, x_start, reduction='none').mean(dim=-1)
        loss = mse * (1.0 + t.float() / float(self.steps)) if reweight else mse
        return {'loss': loss, 'pred_xstart': pred_xstart}


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / max(half, 1)
    ).to(timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding
