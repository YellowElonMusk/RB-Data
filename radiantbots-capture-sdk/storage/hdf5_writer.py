import h5py
import numpy as np
import os
from pathlib import Path
from datetime import datetime
from pipeline.standardizer import Episode
from pipeline.quality_scorer import QualityReport
from rich.console import Console

console = Console()

SDK_VERSION = "0.1.0"
SCHEMA = "lerobot_v1"


class HDF5Writer:
    def write(self, episode: Episode, quality_report: QualityReport, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{episode.task_name}_{episode.episode_id}_{timestamp_str}.hdf5"
        output_path = os.path.join(output_dir, filename)

        if os.path.exists(output_path):
            raise FileExistsError(f"Output file already exists: {output_path}")

        frames = np.array(episode.frames, dtype=np.uint8)
        timestamps = np.array(episode.timestamps, dtype=np.float64)
        state = np.array(episode.state, dtype=np.float32)
        action = np.array(episode.action, dtype=np.float32)

        try:
            with h5py.File(output_path, "w") as f:
                obs_grp = f.create_group("observation")
                img_grp = obs_grp.create_group("images")

                img_grp.create_dataset(
                    "top",
                    data=frames,
                    dtype=np.uint8,
                    compression="gzip",
                    compression_opts=4,
                )
                # wrist = copy of top until second camera is available
                img_grp.create_dataset(
                    "wrist",
                    data=frames,
                    dtype=np.uint8,
                    compression="gzip",
                    compression_opts=4,
                )

                obs_grp.create_dataset("state", data=state, dtype=np.float32)
                f.create_dataset("action", data=action, dtype=np.float32)
                f.create_dataset("timestamp", data=timestamps, dtype=np.float64)

                f.attrs["fps"] = episode.fps
                f.attrs["task_name"] = episode.task_name
                f.attrs["episode_id"] = episode.episode_id
                f.attrs["quality_score"] = quality_report.overall_score
                f.attrs["quality_status"] = quality_report.status
                f.attrs["capture_date"] = episode.capture_date
                f.attrs["sdk_version"] = SDK_VERSION
                f.attrs["schema"] = SCHEMA
        except Exception as e:
            # Remove partial file on failure
            if os.path.exists(output_path):
                os.remove(output_path)
            raise RuntimeError(f"Failed to write HDF5 file: {e}") from e

        # Verify file is readable immediately
        self._verify(output_path, len(frames))

        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        console.print(f"[green]Written:[/green] {output_path} ({file_size_mb:.1f} MB)")
        return output_path

    def _verify(self, path: str, expected_frames: int) -> None:
        try:
            with h5py.File(path, "r") as f:
                assert "/observation/images/top" in f, "Missing /observation/images/top"
                assert "/observation/images/wrist" in f, "Missing /observation/images/wrist"
                assert "/observation/state" in f, "Missing /observation/state"
                assert "/action" in f, "Missing /action"
                assert "/timestamp" in f, "Missing /timestamp"

                top_shape = f["/observation/images/top"].shape
                assert top_shape[0] == expected_frames, (
                    f"Frame count mismatch: expected {expected_frames}, got {top_shape[0]}"
                )

                for attr in ("fps", "task_name", "episode_id", "quality_score", "capture_date"):
                    assert attr in f.attrs, f"Missing attribute: {attr}"
        except Exception as e:
            if os.path.exists(path):
                os.remove(path)
            raise RuntimeError(f"Verification failed for {path}: {e}") from e
