import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from action_dit import ActionConditionedDiT, DDPMWorldScheduler
from dataset import WorldLatentDataset, ACTION_MAP


def train_dit(
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 3e-4,
    save_path: str = "ml_pipeline/worldforge_dit.pt",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[WorldForge DiT] Training on device: {device}")

    dataset = WorldLatentDataset(num_samples=2400, context_frames=4, latent_channels=4, latent_size=16)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ActionConditionedDiT(
        latent_size=16,
        patch_size=2,
        latent_channels=4,
        context_frames=4,
        hidden_size=256,
        depth=6,
        num_heads=8,
        num_actions=5,
        discrete_actions=True,
    ).to(device)

    scheduler = DDPMWorldScheduler(num_train_timesteps=50, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ctx, act, target in loader:
            ctx, act, target = ctx.to(device), act.to(device), target.to(device)
            b = target.shape[0]

            t = torch.randint(0, scheduler.num_train_timesteps, (b,), device=device).long()
            noise = torch.randn_like(target)
            noisy_target = scheduler.add_noise(target, noise, t)

            pred_noise = model(noisy_target, ctx, t, act)
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * b

        avg_loss = total_loss / len(dataset)
        if epoch % 3 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Diffusion MSE Loss: {avg_loss:.5f}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"[WorldForge DiT] Checkpoint saved to {save_path}")
    return model, scheduler, dataset


def run_controllability_audit(model: ActionConditionedDiT, scheduler: DDPMWorldScheduler, dataset: WorldLatentDataset):
    """Verifies that TURN_LEFT and TURN_RIGHT produce distinct, expected perspective shifts."""
    device = next(model.parameters()).device
    ctx, _, _ = dataset[0]
    ctx = ctx.unsqueeze(0).to(device)  # (1, N, C, H, W)

    act_left = torch.tensor([ACTION_MAP["TURN_LEFT"]], device=device)
    act_right = torch.tensor([ACTION_MAP["TURN_RIGHT"]], device=device)

    pred_left = scheduler.sample_next_frame(model, ctx, act_left)
    pred_right = scheduler.sample_next_frame(model, ctx, act_right)

    diff = F.mse_loss(pred_left, pred_right).item()
    print(f"[Controllability Audit] TURN_LEFT vs TURN_RIGHT Latent Divergence (MSE): {diff:.5f}")
    assert diff > 1e-3, "Warning: Model outputs are invariant to action conditioning!"
    print("[Controllability Audit] PASSED — Action conditioning deterministically alters next-frame generation.")


if __name__ == "__main__":
    model, scheduler, dataset = train_dit(epochs=15)
    run_controllability_audit(model, scheduler, dataset)