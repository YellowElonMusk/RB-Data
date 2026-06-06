import os
import sys
import tempfile
import numpy as np
import pytest
import cv2
import h5py

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from capture.video_ingestor import VideoIngestor
from pipeline.standardizer import Standardizer, Episode
from pipeline.quality_scorer import QualityScorer
from storage.hdf5_writer import HDF5Writer


def make_synthetic_video(path: str, duration_sec: float = 5.0, fps: int = 30, size: int = 224) -> str:
    """Create a synthetic video with random pixel motion for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (size, size))

    n_frames = int(duration_sec * fps)
    rng = np.random.default_rng(42)

    for i in range(n_frames):
        # Random colored frame with motion — not static
        frame = rng.integers(30, 220, (size, size, 3), dtype=np.uint8)
        # Add a moving white rectangle to ensure motion
        x = int((i / n_frames) * (size - 40))
        frame[50:80, x:x+40] = 200
        writer.write(frame)

    writer.release()
    return path


@pytest.fixture(scope="module")
def synthetic_video_path():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        path = f.name
    make_synthetic_video(path)
    yield path
    if os.path.exists(path):
        os.remove(path)


@pytest.fixture(scope="module")
def loaded_ingestor(synthetic_video_path):
    ingestor = VideoIngestor()
    ingestor.load(synthetic_video_path)
    ingestor.validate()
    return ingestor


@pytest.fixture(scope="module")
def extracted_data(loaded_ingestor):
    frames = loaded_ingestor.extract_frames()
    timestamps = loaded_ingestor.extract_timestamps()
    return frames, timestamps


@pytest.fixture(scope="module")
def built_episode(extracted_data):
    frames, timestamps = extracted_data
    standardizer = Standardizer()
    return standardizer.build_episode(frames, timestamps, task_name="generic", episode_id="ep001", fps=30.0)


# ── Ingestor Tests ──────────────────────────────────────────────────────────────

def test_ingestor_loads_valid_video(synthetic_video_path):
    ingestor = VideoIngestor()
    ingestor.load(synthetic_video_path)
    assert ingestor._path == synthetic_video_path
    assert ingestor._source_fps > 0
    assert ingestor._frame_count > 0


def test_ingestor_rejects_missing_file():
    ingestor = VideoIngestor()
    with pytest.raises(ValueError, match="not found"):
        ingestor.load("/nonexistent/path/video.mp4")


# ── Standardizer Tests ─────────────────────────────────────────────────────────

def test_standardizer_output_shape(extracted_data):
    frames, timestamps = extracted_data
    standardizer = Standardizer()
    std_frames = standardizer.standardize_frames(frames)
    assert std_frames.ndim == 4
    assert std_frames.shape[1] == 224
    assert std_frames.shape[2] == 224
    assert std_frames.shape[3] == 3
    assert std_frames.dtype == np.uint8


def test_standardizer_rgb_conversion():
    # BGR input: pure blue (255, 0, 0) in BGR = (0, 0, 255) in RGB
    bgr_frame = np.zeros((1, 10, 10, 3), dtype=np.uint8)
    bgr_frame[0, :, :, 0] = 255  # blue channel in BGR

    standardizer = Standardizer()
    rgb_frames = standardizer.standardize_frames(bgr_frame)

    # After conversion, the blue BGR channel should appear as red in RGB (channel index 2)
    assert rgb_frames[0, 0, 0, 2] == 255, "BGR→RGB conversion failed: expected value in channel 2"
    assert rgb_frames[0, 0, 0, 0] == 0, "BGR→RGB conversion failed: channel 0 should be 0"


def test_timestamps_monotonic(extracted_data):
    frames, timestamps = extracted_data
    standardizer = Standardizer()
    std_ts = standardizer.standardize_timestamps(timestamps)
    diffs = np.diff(std_ts)
    assert np.all(diffs >= 0), "Timestamps are not monotonically non-decreasing"
    assert std_ts[0] == pytest.approx(0.0), "Timestamps do not start at 0.0"


# ── Quality Scorer Tests ───────────────────────────────────────────────────────

def test_quality_scorer_returns_valid_range(built_episode):
    scorer = QualityScorer()
    report = scorer.compute_overall(built_episode)
    assert 0.0 <= report.overall_score <= 1.0
    assert report.status in ("pass", "warn", "reject")
    assert isinstance(report.summary, str) and len(report.summary) > 0


def test_quality_scorer_flags_static_video():
    # Create a static episode (all frames identical)
    frames = np.full((30, 224, 224, 3), 128, dtype=np.uint8)
    timestamps = np.linspace(0.0, 1.0, 30)

    standardizer = Standardizer()
    episode = standardizer.build_episode(frames, timestamps, task_name="generic", episode_id="static_test", fps=30.0)

    scorer = QualityScorer()
    report = scorer.compute_overall(episode)
    # Static video should score low on motion
    assert report.motion <= 0.15, f"Expected low motion score for static video, got {report.motion}"


# ── HDF5 Writer Tests ──────────────────────────────────────────────────────────

def test_hdf5_writer_creates_file(built_episode):
    scorer = QualityScorer()
    report = scorer.compute_overall(built_episode)

    with tempfile.TemporaryDirectory() as tmpdir:
        writer = HDF5Writer()
        output_path = writer.write(built_episode, report, tmpdir)
        assert os.path.exists(output_path)


def test_hdf5_writer_schema_compliance(built_episode):
    scorer = QualityScorer()
    report = scorer.compute_overall(built_episode)

    with tempfile.TemporaryDirectory() as tmpdir:
        writer = HDF5Writer()
        output_path = writer.write(built_episode, report, tmpdir)

        with h5py.File(output_path, "r") as f:
            assert "/observation/images/top" in f
            assert "/observation/images/wrist" in f
            assert "/observation/state" in f
            assert "/action" in f
            assert "/timestamp" in f

            top = f["/observation/images/top"]
            assert top.dtype == np.uint8
            assert top.ndim == 4
            assert top.shape[1] == 224
            assert top.shape[2] == 224
            assert top.shape[3] == 3

            state = f["/observation/state"]
            assert state.dtype == np.float32
            assert state.shape[1] == 14

            action = f["/action"]
            assert action.dtype == np.float32
            assert action.shape[1] == 14

            ts = f["/timestamp"]
            assert ts.dtype == np.float64

            for attr in ("fps", "task_name", "episode_id", "quality_score", "capture_date"):
                assert attr in f.attrs, f"Missing attribute: {attr}"


def test_hdf5_writer_readable_after_write(built_episode):
    scorer = QualityScorer()
    report = scorer.compute_overall(built_episode)

    with tempfile.TemporaryDirectory() as tmpdir:
        writer = HDF5Writer()
        output_path = writer.write(built_episode, report, tmpdir)

        # Must be openable and frames readable
        with h5py.File(output_path, "r") as f:
            top = f["/observation/images/top"][:]
            assert top.shape[0] > 0


# ── CLI End-to-End Test ────────────────────────────────────────────────────────

def test_cli_end_to_end(synthetic_video_path):
    from click.testing import CliRunner
    from cli.main import cli

    with tempfile.TemporaryDirectory() as tmpdir:
        runner = CliRunner()
        result = runner.invoke(cli, [
            "process",
            "--input", synthetic_video_path,
            "--task", "generic",
            "--episode", "ep_test",
            "--output", tmpdir,
            "--force",
        ])

        assert result.exit_code == 0, f"CLI failed:\n{result.output}\n{result.exception}"

        hdf5_files = [f for f in os.listdir(tmpdir) if f.endswith(".hdf5")]
        assert len(hdf5_files) == 1, f"Expected 1 HDF5 file, found {len(hdf5_files)}"

        output_path = os.path.join(tmpdir, hdf5_files[0])
        with h5py.File(output_path, "r") as f:
            assert f["/observation/images/top"].shape[0] > 0
