import os
import torch
from torch.utils.data import Dataset


ACTION_MAP = {
    "IDLE": 0,
    "MOVE_FORWARD": 1,  # W
    "TURN_LEFT": 2,     # A
    "MOVE_BACKWARD": 3, # S
    "TURN_RIGHT": 4,    # D
}


class WorldLatentDataset(Dataset):
    """
    Loads pre-encoded VAE latent trajectories from disk if available,
    or generates deterministic action-shifted latent environment sequences for fast training.
    """
    def __init__(
        self,
        data_path: str = None,
        num_samples: int = 2000,
        context_frames: int = 4,
        latent_channels: int = 4,
        latent_size: int = 16,
    ):
        self.context_frames = context_frames
        self.latent_channels = latent_channels
        self.latent_size = latent_size

        if data_path and os.path.exists(data_path):
            saved = torch.load(data_path)
            self.contexts = saved["contexts"]  # (M, N, C, H, W)
            self.actions = saved["actions"]    # (M,)
            self.targets = saved["targets"]    # (M, C, H, W)
        else:
            self.contexts, self.actions, self.targets = self._generate_synthetic_trajectories(num_samples)

    @staticmethod
    def apply_action_dynamics(frame: torch.Tensor, action_id: int) -> torch.Tensor:
        """Applies physically consistent spatial transformation per action."""
        if action_id == 1:    # MOVE_FORWARD (W): vertical downward perspective flow
            return torch.roll(frame, shifts=1, dims=-2)
        elif action_id == 2:  # TURN_LEFT (A): camera pans left -> world shifts right
            return torch.roll(frame, shifts=1, dims=-1)
        elif action_id == 3:  # MOVE_BACKWARD (S): vertical upward perspective flow
            return torch.roll(frame, shifts=-1, dims=-2)
        elif action_id == 4:  # TURN_RIGHT (D): camera pans right -> world shifts left
            return torch.roll(frame, shifts=-1, dims=-1)
        return frame.clone()  # IDLE (0)

    def _generate_synthetic_trajectories(self, num_samples: int):
        contexts, actions, targets = [], [], []
        g = torch.Generator().manual_seed(42)

        for _ in range(num_samples):
            # Create a structured base latent map with distinct landmark blobs
            base = torch.randn((self.latent_channels, self.latent_size, self.latent_size), generator=g) * 0.3
            rx = torch.randint(2, self.latent_size - 4, (1,), generator=g).item()
            ry = torch.randint(2, self.latent_size - 4, (1,), generator=g).item()
            base[:, ry:ry+3, rx:rx+3] += 2.0  # Landmark object for object-permanence checks

            seq = [base]
            for _ in range(self.context_frames):
                step_act = torch.randint(0, 5, (1,), generator=g).item()
                seq.append(self.apply_action_dynamics(seq[-1], step_act))

            ctx = torch.stack(seq[:-1], dim=0)  # (N, C, H, W)
            last_frame = seq[-1]
            target_action = torch.randint(0, 5, (1,), generator=g).item()
            target_frame = self.apply_action_dynamics(last_frame, target_action)

            contexts.append(ctx)
            actions.append(target_action)
            targets.append(target_frame)

        return (
            torch.stack(contexts),
            torch.tensor(actions, dtype=torch.long),
            torch.stack(targets),
        )

    def __len__(self) -> int:
        return len(self.actions)

    def __getitem__(self, idx: int):
        return self.contexts[idx], self.actions[idx], self.targets[idx]