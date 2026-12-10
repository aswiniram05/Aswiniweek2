import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimestepEmbedder(nn.Module):
    """Embeds scalar diffusion timesteps into vector representations."""
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class ActionEmbedder(nn.Module):
    """Supports both discrete action IDs (e.g., W/A/S/D) and continuous action vectors."""
    def __init__(self, num_actions: int, action_dim: int, hidden_size: int, discrete: bool = True):
        super().__init__()
        self.discrete = discrete
        if discrete:
            self.net = nn.Sequential(
                nn.Embedding(num_actions, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(action_dim, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        return self.net(action)


class DiTBlock(nn.Module):
    """Transformer block with Adaptive Layer Norm Zero (adaLN-Zero) conditioning."""
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_size),
        )

        # Produces shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )
        # Zero-initialize modulation layer for stable training
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    @staticmethod
    def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )

        h = self.modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out

        h = self.modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)
        return x


class FinalLayer(nn.Module):
    """Projects tokens back to latent patch space."""
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)

        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = self.norm_final(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.linear(x)


class ActionConditionedDiT(nn.Module):
    """
    Lightweight Action-Conditioned Diffusion Transformer (DiT) for WorldForge.
    Predicts denoised next latent frame given N past latent frames + action + timestep.
    """
    def __init__(
        self,
        latent_size: int = 16,
        patch_size: int = 2,
        latent_channels: int = 4,
        context_frames: int = 4,
        hidden_size: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        num_actions: int = 5,       # 0: IDLE, 1: FORWARD (W), 2: LEFT (A), 3: BACK (S), 4: RIGHT (D)
        action_dim: int = 4,
        discrete_actions: bool = True,
    ):
        super().__init__()
        assert latent_size % patch_size == 0, "latent_size must be divisible by patch_size"
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.latent_channels = latent_channels
        self.context_frames = context_frames
        self.grid_size = latent_size // patch_size
        self.num_patches = self.grid_size ** 2

        # Channel concatenation: (context_frames + 1 noisy target frame) * latent_channels
        in_channels = (context_frames + 1) * latent_channels
        self.patch_embed = nn.Conv2d(
            in_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )

        # Learnable 2D spatial positional embeddings
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.t_embedder = SinusoidalTimestepEmbedder(hidden_size)
        self.a_embedder = ActionEmbedder(num_actions, action_dim, hidden_size, discrete=discrete_actions)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, latent_channels)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """Converts (B, num_patches, patch_size**2 * C) -> (B, C, H, W)."""
        p = self.patch_size
        h = w = self.grid_size
        c = self.latent_channels
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(
        self,
        noisy_next_latent: torch.Tensor,  # (B, C, H, W)
        context_latents: torch.Tensor,    # (B, N, C, H, W)
        timestep: torch.Tensor,           # (B,)
        action: torch.Tensor,             # (B,) if discrete else (B, action_dim)
    ) -> torch.Tensor:
        b, n, c, h, w = context_latents.shape
        assert n == self.context_frames, f"Expected {self.context_frames} context frames, got {n}"

        # Concatenate past N frames and current noisy frame along channel dimension
        ctx_flat = context_latents.reshape(b, n * c, h, w)
        model_in = torch.cat([ctx_flat, noisy_next_latent], dim=1)  # (B, (N+1)*C, H, W)

        # Patchify -> (B, num_patches, hidden_size)
        tokens = self.patch_embed(model_in).flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed

        # Combine timestep + action conditioning
        c_emb = self.t_embedder(timestep) + self.a_embedder(action)

        for block in self.blocks:
            tokens = block(tokens, c_emb)

        out = self.final_layer(tokens, c_emb)
        return self.unpatchify(out)


class DDPMWorldScheduler:
    """Lightweight linear-beta DDPM scheduler for training and sampling."""
    def __init__(self, num_train_timesteps: int = 100, beta_start: float = 1e-4, beta_end: float = 0.02, device: str = "cpu"):
        self.num_train_timesteps = num_train_timesteps
        self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def to(self, device: str):
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        return self

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        sqrt_alpha_prod = self.alphas_cumprod[timesteps].sqrt().view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_prod = (1.0 - self.alphas_cumprod[timesteps]).sqrt().view(-1, 1, 1, 1)
        return sqrt_alpha_prod * x0 + sqrt_one_minus_alpha_prod * noise

    @torch.no_grad()
    def sample_next_frame(
        self,
        model: ActionConditionedDiT,
        context_latents: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Runs reverse diffusion to generate the next denoised latent frame."""
        model.eval()
        b, _, c, h, w = context_latents.shape
        device = context_latents.device
        x = torch.randn((b, c, h, w), device=device)

        for t_idx in reversed(range(self.num_train_timesteps)):
            t = torch.full((b,), t_idx, device=device, dtype=torch.long)
            pred_noise = model(x, context_latents, t, action)

            alpha = self.alphas[t_idx]
            alpha_bar = self.alphas_cumprod[t_idx]
            beta = self.betas[t_idx]

            noise = torch.randn_like(x) if t_idx > 0 else torch.zeros_like(x)
            x = (1.0 / alpha.sqrt()) * (
                x - ((1.0 - alpha) / (1.0 - alpha_bar).sqrt()) * pred_noise
            ) + beta.sqrt() * noise

        return x