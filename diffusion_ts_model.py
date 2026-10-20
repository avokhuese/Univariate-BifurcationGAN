"""
diffusion_ts_model.py - Official Diffusion-TS baseline for univariate time series generation
Paper: "Diffusion-TS: Interpretable Diffusion for General Time Series Generation" (ICLR 2024)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List, Dict, Any


# ==============================================================================
#  Positional Encoding
# ==============================================================================
class PositionalEncoding(nn.Module):
    """Inject position information into transformer inputs."""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


# ==============================================================================
#  Decomposition Denoiser (Encoder + Interpretable Decoder)
# ==============================================================================
class DecompositionDenoiser(nn.Module):
    """
    Transformer encoder and a decomposition-based decoder that explicitly
    models trend + seasonal components.
    """
    def __init__(self, config: Any):
        super().__init__()
        self.hidden_dim = config.generator_hidden
        self.seq_len = config.seq_len
        self.num_layers = config.num_layers
        self.n_heads = 8

        # Input projection for noisy time series
        self.input_proj = nn.Linear(1, self.hidden_dim)

        # Learnable time embedding for diffusion step t
        self.time_embedding = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(self.hidden_dim * 4, self.hidden_dim),
        )

        # Positional encoding
        self.pos_encoder = PositionalEncoding(self.hidden_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.n_heads,
            dim_feedforward=self.hidden_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)

        # ------ Interpretable Decoder: Trend + Seasonal decomposition ------
        # Trend branch: polynomial regression (order 2)
        self.trend_linear = nn.Linear(3, 1)       # maps (t, t^2) to trend value

        # Seasonal branch: Fourier basis (5 frequencies)
        self.register_buffer('freqs', torch.arange(1, 6).float())
        self.seasonal_linear = nn.Linear(2 * len(self.freqs), 1)

        # Final combination
        self.output_proj = nn.Linear(self.hidden_dim + 1 + 1, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, 1) – noisy time series at diffusion step t
        t: (batch,)              – diffusion time step (0 … T-1)
        """
        batch, seq_len, _ = x.shape

        # 1. Project to hidden dimension & add time embedding
        h = self.input_proj(x)                     # (batch, seq_len, hidden)
        t_emb = self.time_embedding(self._get_timestep_embedding(t, self.hidden_dim))
        t_emb = t_emb.unsqueeze(1).expand(-1, seq_len, -1)
        h = h + t_emb

        # 2. Add positional encoding & transformer encoding
        h = self.pos_encoder(h)
        h = self.transformer_encoder(h)            # (batch, seq_len, hidden)

        # 3. Trend component: polynomial (normalized position, squared, constant)
        positions = torch.arange(seq_len, device=x.device).float()
        pos_norm = positions / seq_len             # [0,1]
        poly_features = torch.stack([pos_norm, pos_norm**2, torch.ones_like(pos_norm)], dim=-1)  # (seq_len,3)
        trend = self.trend_linear(poly_features).unsqueeze(0).expand(batch, -1, -1)  # (batch,seq_len,1)

        # 4. Seasonal component: Fourier basis (sin & cos for each frequency)
        freqs = self.freqs  # (n_freqs,)
        fourier_features = []
        for f in freqs:
            fourier_features.append(torch.sin(2 * math.pi * f * pos_norm))
            fourier_features.append(torch.cos(2 * math.pi * f * pos_norm))
        # fourier_features: list of (seq_len,) tensors, length = 2 * len(freqs)
        fourier_features = torch.stack(fourier_features, dim=1)  # (seq_len, 2*n_freqs)
        seasonal = self.seasonal_linear(fourier_features).unsqueeze(0).expand(batch, -1, -1)  # (batch,seq_len,1)

        # 5. Combine transformer output + trend + seasonal
        combined = torch.cat([h, trend, seasonal], dim=-1)
        out = self.output_proj(combined)           # (batch, seq_len, 1)
        return out

    @staticmethod
    def _get_timestep_embedding(t: torch.Tensor, embed_dim: int) -> torch.Tensor:
        """Sinusoidal time embeddings (same as in DDPM)."""
        half_dim = embed_dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if embed_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


# ==============================================================================
#  Diffusion Probabilistic Model (DDPM) Wrapper
# ==============================================================================
class DiffusionTSModel(nn.Module):
    """
    Full Diffusion-TS model: forward diffusion + reverse sampling.
    """
    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.seq_len = config.seq_len
        self.batch_size = config.batch_size
        self.device = config.device
        self.n_diffusion_steps = 200          # T in the paper
        self.beta_start = 1e-4
        self.beta_end = 0.02

        # Learned denoiser (interpretable decomposition encoder)
        self.denoiser = DecompositionDenoiser(config)

        # Pre‑compute noise schedule (β_t) and cumulative product ᾱ_t
        betas = self._linear_beta_schedule(self.n_diffusion_steps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # Register buffers for fast sampling
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / alphas))

        # Pre‑computed coefficients for the reverse step (Equation 17 in the paper)
        self.register_buffer('posterior_mean_coef1',
                             betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))

    def _linear_beta_schedule(self, n_steps: int) -> torch.Tensor:
        return torch.linspace(self.beta_start, self.beta_end, n_steps, device=self.device)

    # --------------------------------------------------------------------------
    #  Training: add noise and predict the denoised sample (Direct Sample Prediction)
    # --------------------------------------------------------------------------
    def forward(self, x0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x0: (batch, seq_len, 1) – clean data
        Returns: loss, MSE between predicted and true x0.
        """
        batch = x0.shape[0]
        # Random diffusion step t ∈ [0, T-1]
        t = torch.randint(0, self.n_diffusion_steps, (batch,), device=self.device).long()

        # Sample noise
        noise = torch.randn_like(x0)

        # Add noise to x0 according to the forward process:
        #   x_t = sqrt(ᾱ_t) * x0 + sqrt(1-ᾱ_t) * ε
        sqrt_alphas_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1. - sqrt_alphas_cumprod_t)
        x_t = sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise

        # Predict the denoised sample
        predicted_x0 = self.denoiser(x_t, t)

        # Loss: MSE between predicted and true x0 (Direct Sample Prediction)
        loss = F.mse_loss(predicted_x0, x0)
        return loss, loss

    # --------------------------------------------------------------------------
    #  Sampling (generation) from pure noise (p(x_T) = N(0, I))
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, n_samples: int, seq_len: Optional[int] = None) -> torch.Tensor:
        """
        Generate new time series of length `seq_len` using the reverse diffusion chain.
        """
        if seq_len is None:
            seq_len = self.seq_len

        # Start from pure noise
        x_t = torch.randn(n_samples, seq_len, 1, device=self.device)

        for t in reversed(range(self.n_diffusion_steps)):
            # Time step tensor (same for whole batch)
            t_batch = torch.full((n_samples,), t, device=self.device, dtype=torch.long)

            # Predict denoised version of x_t
            predicted_x0 = self.denoiser(x_t, t_batch)

            # Compute the posterior mean μ̃_t (Eq. 17)
            coef1 = self.posterior_mean_coef1[t]
            coef2 = self.posterior_mean_coef2[t]
            mean = coef1 * predicted_x0 + coef2 * x_t

            if t > 0:
                noise = torch.randn_like(x_t)
                sigma_t = torch.sqrt(self.betas[t])
                x_t = mean + sigma_t * noise
            else:
                x_t = mean

        return x_t


# ==============================================================================
#  GAN‑compatible wrapper (to unify with the existing `create_gan_framework`)
# ==============================================================================
class DiffusionTSWrapper:
    """
    Wraps the Diffusion‑TS model so that it can be used in the same way as GAN
    models in the benchmarking framework.
    """
    def __init__(self, model: DiffusionTSModel, config: Any):
        self.model = model
        self.config = config
        self.generator = model        # alias for `create_gan_framework`
        self.discriminator = None     # diffusion models do not use a discriminator

        # Optimizers (same as for GAN)
        self.optimizer = torch.optim.AdamW(self.model.parameters(),
                                           lr=config.generator_lr,
                                           weight_decay=config.weight_decay)

        # Scheduler (optional)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=10, factor=0.5
        )

        self.training_stats = {'losses': []}

    def train_step(self, real_batch: torch.Tensor) -> Dict[str, float]:
        """Single training step: forward diffusion -> loss -> backward."""
        self.model.train()
        real_batch = real_batch.to(self.config.device)

        self.optimizer.zero_grad()
        loss, _ = self.model(real_batch)
        loss.backward()
        self.optimizer.step()

        self.training_stats['losses'].append(loss.item())
        return {'g_loss': loss.item(), 'd_loss': 0.0}

    def generate_samples(self, n_samples: int, seq_len: Optional[int] = None) -> torch.Tensor:
        """Generate n_samples new time series."""
        self.model.eval()
        with torch.no_grad():
            samples = self.model.sample(n_samples, seq_len)
        return samples.cpu()

    def save_checkpoint(self, epoch: int, path: str):
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'training_stats': self.training_stats,
        }, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.config.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.training_stats = checkpoint.get('training_stats', {'losses': []})
        print(f"Loaded checkpoint from {path}")
        return checkpoint.get('epoch', 0)

    def plot_training_curves(self, save_path: Optional[str] = None):
        """Simple plotting of training loss."""
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        plt.plot(self.training_stats['losses'])
        plt.xlabel('Iteration')
        plt.ylabel('Training Loss')
        plt.title('Diffusion‑TS Training Curve')
        plt.grid(True, alpha=0.3)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Training curve saved to {save_path}")
        plt.show()