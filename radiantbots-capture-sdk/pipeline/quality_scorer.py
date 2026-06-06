import numpy as np
import yaml
from pathlib import Path
from pydantic import BaseModel
from pipeline.standardizer import Episode
from rich.console import Console

console = Console()

_SETTINGS_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"


def _load_settings() -> dict:
    with open(_SETTINGS_PATH) as f:
        return yaml.safe_load(f)


class QualityReport(BaseModel):
    overall_score: float
    completeness: float
    temporal: float
    brightness: float
    motion: float
    status: str  # "pass" | "warn" | "reject"
    summary: str
    recommendations: list[str]


class QualityScorer:
    def __init__(self):
        settings = _load_settings()
        self._threshold_warn = settings["quality_threshold_warn"]
        self._threshold_reject = settings["quality_threshold_reject"]

    def score_frame_completeness(self, frames: np.ndarray) -> float:
        n = len(frames)
        if n == 0:
            return 0.0

        clean = 0
        for frame in frames:
            if np.isnan(frame).any():
                continue
            mean_val = frame.mean()
            # all-black or all-white frames are corrupted
            if mean_val < 2.0 or mean_val > 253.0:
                continue
            clean += 1

        return clean / n

    def score_temporal_consistency(self, timestamps: np.ndarray) -> float:
        if len(timestamps) < 2:
            return 1.0

        diffs = np.diff(timestamps)
        mean_diff = diffs.mean()

        if mean_diff <= 0:
            return 0.0

        # Penalize gaps over 3x mean interval
        large_gaps = np.sum(diffs > 3.0 * mean_diff)
        gap_penalty = large_gaps / len(diffs)

        # Penalize high variance
        variance_penalty = min(1.0, np.std(diffs) / mean_diff)

        score = 1.0 - 0.5 * gap_penalty - 0.5 * variance_penalty
        return float(np.clip(score, 0.0, 1.0))

    def score_brightness(self, frames: np.ndarray) -> float:
        if len(frames) == 0:
            return 0.0

        mean_brightness = frames.mean()

        if 40.0 <= mean_brightness <= 220.0:
            return 1.0

        if mean_brightness < 40.0:
            # underexposed
            return float(np.clip(mean_brightness / 40.0, 0.0, 1.0))
        else:
            # overexposed
            return float(np.clip((255.0 - mean_brightness) / (255.0 - 220.0), 0.0, 1.0))

    def score_motion_presence(self, frames: np.ndarray) -> float:
        if len(frames) < 2:
            return 0.1

        diffs = []
        for i in range(1, len(frames)):
            diff = np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))
            diffs.append(diff.mean())

        mean_motion = np.mean(diffs)

        if mean_motion < 0.5:
            return 0.1  # static video

        # Scale: 5.0 mean pixel diff = score of 1.0
        score = min(1.0, mean_motion / 5.0)
        return float(score)

    def compute_overall(self, episode: Episode) -> QualityReport:
        frames = np.array(episode.frames)
        timestamps = np.array(episode.timestamps)

        completeness = self.score_frame_completeness(frames)
        temporal = self.score_temporal_consistency(timestamps)
        brightness = self.score_brightness(frames)
        motion = self.score_motion_presence(frames)

        overall = (
            0.3 * completeness
            + 0.3 * temporal
            + 0.2 * brightness
            + 0.2 * motion
        )
        overall = float(np.clip(overall, 0.0, 1.0))

        if overall >= self._threshold_warn:
            status = "pass"
        elif overall >= self._threshold_reject:
            status = "warn"
        else:
            status = "reject"

        recommendations = []
        if completeness < 0.9:
            recommendations.append("High rate of corrupted/blank frames detected — check camera hardware.")
        if temporal < 0.7:
            recommendations.append("Significant frame drops detected — check recording device storage speed.")
        if brightness < 0.7:
            recommendations.append("Poor exposure — adjust lighting or camera settings.")
        if motion < 0.3:
            recommendations.append("Very little motion detected — ensure operator is actively performing the task.")

        summary = (
            f"Overall quality: {overall:.2f} ({status.upper()}). "
            f"Completeness={completeness:.2f}, Temporal={temporal:.2f}, "
            f"Brightness={brightness:.2f}, Motion={motion:.2f}."
        )

        return QualityReport(
            overall_score=overall,
            completeness=completeness,
            temporal=temporal,
            brightness=brightness,
            motion=motion,
            status=status,
            summary=summary,
            recommendations=recommendations,
        )
