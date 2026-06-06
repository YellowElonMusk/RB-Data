import numpy as np
from datetime import date
from pydantic import BaseModel, field_validator
from rich.console import Console

console = Console()


class Episode(BaseModel):
    frames: object  # np.ndarray (N, H, W, 3) uint8
    timestamps: object  # np.ndarray (N,) float64
    state: object  # np.ndarray (N, joint_dim) float32
    action: object  # np.ndarray (N, action_dim) float32
    task_name: str
    episode_id: str
    fps: float
    capture_date: str

    model_config = {"arbitrary_types_allowed": True}

    @field_validator("task_name")
    @classmethod
    def task_name_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("task_name must not be empty")
        return v

    @field_validator("episode_id")
    @classmethod
    def episode_id_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("episode_id must not be empty")
        return v

    @field_validator("fps")
    @classmethod
    def fps_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"fps must be positive, got {v}")
        return v


class Standardizer:
    def standardize_frames(self, frames: np.ndarray) -> np.ndarray:
        if frames.ndim != 4 or frames.shape[3] != 3:
            raise ValueError(f"Expected (N, H, W, 3) array, got {frames.shape}")

        # OpenCV loads BGR — convert to RGB
        rgb_frames = frames[..., ::-1].copy()
        return rgb_frames.astype(np.uint8)

    def standardize_timestamps(self, timestamps: np.ndarray) -> np.ndarray:
        ts = timestamps.astype(np.float64)

        # Shift to start at 0.0
        ts = ts - ts[0]

        # Check monotonicity and fix by interpolation if needed
        diffs = np.diff(ts)
        bad_indices = np.where(diffs <= 0)[0]

        if len(bad_indices) > 0:
            console.print(
                f"[yellow]Warning:[/yellow] {len(bad_indices)} non-monotonic timestamp(s) detected — fixing by interpolation"
            )
            # Rebuild with uniform spacing based on overall duration
            n = len(ts)
            duration = ts[-1] if ts[-1] > 0 else (n - 1) / 30.0
            ts = np.linspace(0.0, duration, n)

        return ts

    def generate_empty_state(self, n_frames: int, joint_dim: int = 14) -> np.ndarray:
        return np.zeros((n_frames, joint_dim), dtype=np.float32)

    def generate_empty_action(self, n_frames: int, action_dim: int = 14) -> np.ndarray:
        return np.zeros((n_frames, action_dim), dtype=np.float32)

    def build_episode(
        self,
        frames: np.ndarray,
        timestamps: np.ndarray,
        task_name: str,
        episode_id: str,
        fps: float = 30.0,
    ) -> Episode:
        std_frames = self.standardize_frames(frames)
        std_timestamps = self.standardize_timestamps(timestamps)
        n = len(std_frames)

        if len(std_timestamps) != n:
            raise ValueError(
                f"Frame count ({n}) and timestamp count ({len(std_timestamps)}) do not match"
            )

        state = self.generate_empty_state(n)
        action = self.generate_empty_action(n)

        episode = Episode(
            frames=std_frames,
            timestamps=std_timestamps,
            state=state,
            action=action,
            task_name=task_name,
            episode_id=episode_id,
            fps=fps,
            capture_date=date.today().isoformat(),
        )

        console.print(
            f"[green]Episode built:[/green] {n} frames, task={task_name}, episode={episode_id}"
        )
        return episode
