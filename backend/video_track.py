"""Interactive WebRTC video track for Week 2 Action-Conditioned WorldForge streaming."""

import asyncio
import fractions
import time

import numpy as np
from aiortc import VideoStreamTrack
from av import VideoFrame

ACTION_ID_MAP = {
    "IDLE": 0,
    "MOVE_FORWARD": 1,   # W
    "TURN_LEFT": 2,      # A
    "MOVE_BACKWARD": 3,  # S
    "TURN_RIGHT": 4,     # D
}


class DummyWorldTrack(VideoStreamTrack):
    """Generates a 30 FPS interactive world stream controlled by W/A/S/D DataChannel inputs."""

    kind = "video"

    def __init__(self, width: int = 320, height: int = 240, fps: int = 30) -> None:
        super().__init__()
        self.width = width
        self.height = height
        self.fps = fps
        self._frame_interval = 1.0 / fps
        self._frame_count = 0
        self._start_time: float | None = None

        # Current action state updated in <15ms by WebRTC DataChannel
        self.current_action: str = "IDLE"
        self.current_action_id: int = 0
        self.agent_x: float = width / 2.0
        self.agent_y: float = height / 2.0
        self.world_scroll_x: float = 0.0
        self.world_scroll_y: float = 0.0

        x = np.linspace(0, 1, width, dtype=np.float32)
        y = np.linspace(0, 1, height, dtype=np.float32)
        self._x_grid, self._y_grid = np.meshgrid(x, y)

    def set_action(self, action: str) -> None:
        """Updates the active control action immediately upon DataChannel packet arrival."""
        if action in ACTION_ID_MAP:
            self.current_action = action
            self.current_action_id = ACTION_ID_MAP[action]

    def _step_world_state(self) -> None:
        """Applies deterministic W/A/S/D movement & camera perspective shift."""
        speed = 4.5
        if self.current_action == "MOVE_FORWARD":      # W
            self.agent_y = max(16.0, self.agent_y - speed)
            self.world_scroll_y -= 0.08
        elif self.current_action == "MOVE_BACKWARD": # S
            self.agent_y = min(self.height - 16.0, self.agent_y + speed)
            self.world_scroll_y += 0.08
        elif self.current_action == "TURN_LEFT":     # A
            self.agent_x = max(16.0, self.agent_x - speed)
            self.world_scroll_x -= 0.08
        elif self.current_action == "TURN_RIGHT":    # D
            self.agent_x = min(self.width - 16.0, self.agent_x + speed)
            self.world_scroll_x += 0.08

    async def recv(self) -> VideoFrame:
        if self._start_time is None:
            self._start_time = time.monotonic()

        target_time = self._start_time + self._frame_count * self._frame_interval
        delay = target_time - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)

        self._step_world_state()

        # World background shifts deterministically with camera turn/movement
        r = ((np.sin(self._x_grid * 6.28 + self.world_scroll_x) * 0.5 + 0.5) * 255).astype(np.uint8)
        g = ((np.cos(self._y_grid * 6.28 + self.world_scroll_y) * 0.5 + 0.5) * 255).astype(np.uint8)
        b = np.full((self.height, self.width), 96, dtype=np.uint8)
        rgb = np.stack([r, g, b], axis=-1)

        # Draw controllable white agent square at updated (agent_x, agent_y)
        box_size = 32
        half = box_size // 2
        bx = int(np.clip(self.agent_x - half, 0, self.width - box_size))
        by = int(np.clip(self.agent_y - half, 0, self.height - box_size))
        rgb[by : by + box_size, bx : bx + box_size] = 255

        frame = VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = self._frame_count
        frame.time_base = fractions.Fraction(1, self.fps)
        self._frame_count += 1
        return frame