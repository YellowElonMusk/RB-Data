import sys
import os
import uuid
from pathlib import Path

import click
import h5py
import yaml
from rich.console import Console
from rich.table import Table

# Allow running from project root without install
sys.path.insert(0, str(Path(__file__).parent.parent))

from capture.video_ingestor import VideoIngestor
from pipeline.standardizer import Standardizer
from pipeline.quality_scorer import QualityScorer
from storage.hdf5_writer import HDF5Writer

console = Console()

_SETTINGS_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"

REQUIRED_DATASETS = [
    "/observation/images/top",
    "/observation/images/wrist",
    "/observation/state",
    "/action",
    "/timestamp",
]
REQUIRED_ATTRS = ["fps", "task_name", "episode_id", "quality_score", "capture_date"]


def _load_settings() -> dict:
    with open(_SETTINGS_PATH) as f:
        return yaml.safe_load(f)


@click.group()
def cli():
    """RadiantBots Capture SDK — video to LeRobot HDF5 pipeline."""


@cli.command()
@click.option("--input", "input_path", required=True, type=click.Path(), help="Path to video file")
@click.option("--task", required=True, help="Task name")
@click.option("--episode", "episode_id", default=None, help="Episode ID (auto-generated if omitted)")
@click.option("--output", "output_dir", default=None, help="Output directory override")
@click.option("--force", is_flag=True, default=False, help="Process even if quality is below threshold")
def process(input_path, task, episode_id, output_dir, force):
    """Ingest a video file and produce a LeRobot HDF5 dataset."""
    settings = _load_settings()

    valid_tasks = settings.get("task_names", [])
    if task not in valid_tasks:
        console.print(f"[yellow]Warning:[/yellow] task '{task}' not in known tasks: {valid_tasks}")

    if episode_id is None:
        episode_id = f"ep{uuid.uuid4().hex[:6]}"

    if output_dir is None:
        output_dir = settings["output_dir"]

    # Step 1: Load and validate video
    console.rule("[bold blue]Step 1: Loading Video")
    ingestor = VideoIngestor()
    try:
        ingestor.load(input_path)
        ingestor.validate()
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    meta = ingestor.get_metadata()

    # Show metadata table
    table = Table(title="Video Metadata", show_header=True)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")
    for k, v in meta.items():
        table.add_row(str(k), str(v))
    console.print(table)

    # Step 2: Extract frames and timestamps
    console.rule("[bold blue]Step 2: Extracting Frames")
    frames = ingestor.extract_frames()
    timestamps = ingestor.extract_timestamps()

    # Step 3: Standardize
    console.rule("[bold blue]Step 3: Standardizing")
    standardizer = Standardizer()
    episode = standardizer.build_episode(
        frames=frames,
        timestamps=timestamps,
        task_name=task,
        episode_id=episode_id,
        fps=meta["source_fps"],
    )

    # Step 4: Quality scoring
    console.rule("[bold blue]Step 4: Quality Scoring")
    scorer = QualityScorer()
    report = scorer.compute_overall(episode)

    # Show quality report table
    qtable = Table(title="Quality Report", show_header=True)
    qtable.add_column("Metric", style="cyan")
    qtable.add_column("Score", style="white")
    qtable.add_row("Overall", f"{report.overall_score:.3f}")
    qtable.add_row("Completeness (30%)", f"{report.completeness:.3f}")
    qtable.add_row("Temporal (30%)", f"{report.temporal:.3f}")
    qtable.add_row("Brightness (20%)", f"{report.brightness:.3f}")
    qtable.add_row("Motion (20%)", f"{report.motion:.3f}")
    qtable.add_row("Status", report.status.upper())
    console.print(qtable)

    console.print(f"[dim]{report.summary}[/dim]")
    for rec in report.recommendations:
        console.print(f"  [yellow]↳[/yellow] {rec}")

    if report.status == "reject" and not force:
        console.print(
            f"\n[red]REJECTED:[/red] Quality score {report.overall_score:.3f} is below threshold "
            f"{settings['quality_threshold_reject']}. Use --force to override."
        )
        sys.exit(1)

    if report.status == "warn":
        console.print(
            f"\n[yellow]WARNING:[/yellow] Quality score {report.overall_score:.3f} is below "
            f"warn threshold {settings['quality_threshold_warn']}. Continuing..."
        )

    # Step 5: Write HDF5
    console.rule("[bold blue]Step 5: Writing HDF5")
    writer = HDF5Writer()
    try:
        output_path = writer.write(episode, report, output_dir)
    except Exception as e:
        console.print(f"[red]Error writing HDF5:[/red] {e}")
        sys.exit(1)

    # Final summary
    console.rule("[bold green]Complete")
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    stable = Table(title="Output Summary", show_header=True)
    stable.add_column("Property", style="cyan")
    stable.add_column("Value", style="green")
    stable.add_row("Output path", output_path)
    stable.add_row("File size", f"{file_size_mb:.1f} MB")
    stable.add_row("Frames", str(len(frames)))
    stable.add_row("Task", task)
    stable.add_row("Episode ID", episode_id)
    stable.add_row("Quality score", f"{report.overall_score:.3f} ({report.status})")
    console.print(stable)


@cli.command()
@click.option("--input", "input_path", required=True, type=click.Path(), help="Path to HDF5 file")
def validate(input_path):
    """Validate an existing HDF5 file against the LeRobot schema."""
    console.rule("[bold blue]Validating HDF5")

    if not os.path.exists(input_path):
        console.print(f"[red]File not found:[/red] {input_path}")
        sys.exit(1)

    try:
        f = h5py.File(input_path, "r")
    except Exception as e:
        console.print(f"[red]Cannot open file:[/red] {e}")
        sys.exit(1)

    table = Table(title=f"Schema Validation: {Path(input_path).name}", show_header=True)
    table.add_column("Check", style="cyan")
    table.add_column("Result", style="white")

    all_pass = True

    with f:
        for ds in REQUIRED_DATASETS:
            if ds in f:
                shape = f[ds].shape
                table.add_row(f"Dataset {ds}", f"[green]PASS[/green] shape={shape}")
            else:
                table.add_row(f"Dataset {ds}", "[red]FAIL — missing[/red]")
                all_pass = False

        for attr in REQUIRED_ATTRS:
            if attr in f.attrs:
                table.add_row(f"Attribute {attr}", f"[green]PASS[/green] value={f.attrs[attr]!r}")
            else:
                table.add_row(f"Attribute {attr}", "[red]FAIL — missing[/red]")
                all_pass = False

    console.print(table)

    if all_pass:
        console.print("\n[green bold]VALIDATION PASSED[/green bold]")
    else:
        console.print("\n[red bold]VALIDATION FAILED[/red bold]")
        sys.exit(1)


def main():
    cli()


if __name__ == "__main__":
    main()
