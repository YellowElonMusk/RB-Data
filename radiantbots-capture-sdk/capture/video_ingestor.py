import os
import cv2
import numpy as np
import yaml
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TaskProgressColumn, TimeRemainingColumn

console = Console()

_SETTINGS_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"


def _load_settings() -> dict:
    with open(_SETTINGS_PATH) as f:
        return yaml.safe_load(f)


class VideoIngestor:
    def __init__(self):
        settings = _load_settings()
        self.target_resolution = tuple(settings["target_resolution"])
        self._path: str | None = None
        self._cap: cv2.VideoCapture | None = None
        self._source_fps: float = 0.0
        self._frame_count: int = 0

    def load(self, path: str) -> None:
        if not os.path.exists(path):
            raise ValueError(f"Video file not found: {path}")

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        if fps <= 0 or frame_count <= 0:
            raise ValueError(f"Video has invalid metadata (fps={fps}, frames={frame_count}): {path}")

        self._path = path
        self._source_fps = fps
        self._frame_count = frame_count
        console.print(f"[green]Loaded:[/green] {path} ({frame_count} frames @ {fps:.1f} fps)")

    def validate(self) -> None:
        if self._path is None:
            raise ValueError("No video loaded. Call load() first.")

        duration = self._frame_count / self._source_fps

        if duration < 2.0:
            raise ValueError(f"Video too short: {duration:.1f}s (minimum 2s)")
        if duration > 1800.0:
            raise ValueError(f"Video too long: {duration:.1f}s (maximum 30 minutes)")

        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            raise ValueError(f"Video is unreadable: {self._path}")

        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            raise ValueError(f"Video has zero valid frames: {self._path}")

        console.print(f"[green]Validated:[/green] {duration:.1f}s duration, {self._frame_count} frames")

    def extract_frames(self) -> np.ndarray:
        if self._path is None:
            raise ValueError("No video loaded. Call load() first.")

        cap = cv2.VideoCapture(self._path)
        frames = []
        tw, th = self.target_resolution

        with Progress(
            SpinnerColumn(),
            "[progress.description]{task.description}",
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Extracting frames...", total=self._frame_count)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                resized = self._resize_with_padding(frame, tw, th)
                frames.append(resized)
                progress.advance(task)

        cap.release()

        if len(frames) == 0:
            raise ValueError("Extracted zero valid frames from video.")

        console.print(f"[green]Extracted:[/green] {len(frames)} frames at {tw}x{th}")
        return np.array(frames, dtype=np.uint8)

    def _resize_with_padding(self, frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        pad_y = (target_h - new_h) // 2
        pad_x = (target_w - new_w) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        return canvas

    def extract_timestamps(self) -> np.ndarray:
        if self._path is None:
            raise ValueError("No video loaded. Call load() first.")

        cap = cv2.VideoCapture(self._path)
        timestamps = []

        while True:
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            ret, _ = cap.read()
            if not ret:
                break
            timestamps.append(pos_ms / 1000.0)

        cap.release()

        if len(timestamps) == 0:
            frame_count = self._frame_count
            timestamps = [i / self._source_fps for i in range(frame_count)]

        return np.array(timestamps, dtype=np.float64)

    def get_metadata(self) -> dict:
        if self._path is None:
            raise ValueError("No video loaded. Call load() first.")

        cap = cv2.VideoCapture(self._path)
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        file_size_mb = os.path.getsize(self._path) / (1024 * 1024)

        return {
            "source_fps": self._source_fps,
            "frame_count": self._frame_count,
            "duration_seconds": self._frame_count / self._source_fps,
            "resolution_original": (orig_w, orig_h),
            "file_size_mb": round(file_size_mb, 2),
        }


if __name__ == "__main__":
    ingestor = VideoIngestor()
    test_path = "test.mp4"
    try:
        ingestor.load(test_path)
        ingestor.validate()
        meta = ingestor.get_metadata()
        console.print(meta)
        frames = ingestor.extract_frames()
        console.print(f"Frames shape: {frames.shape}")
        timestamps = ingestor.extract_timestamps()
        console.print(f"Timestamps shape: {timestamps.shape}, range: [{timestamps[0]:.3f}, {timestamps[-1]:.3f}]")
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
