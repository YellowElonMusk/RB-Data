# RadiantBots Capture SDK

## Project Purpose
Python pipeline that ingests raw video captures and outputs
standardized LeRobot HDF5 datasets ready for robot policy training.

## Core Principles
- LeRobot HDF5 schema is the sacred output format — never deviate
- Every function has a single responsibility
- Fail loudly with clear error messages — silent failures kill data quality
- Timestamps are sacred — sync precision is the entire product
- Build for extension — glove sensor streams plug in later without refactoring

## Tech Stack
- Python 3.11+
- OpenCV for video processing
- h5py for HDF5 writing
- numpy for array operations
- click for CLI
- pydantic for data validation
- rich for terminal UI
- pytest for testing

## Output Schema (LeRobot HDF5)
Every output file must contain:
- /observation/images/top (N, H, W, 3) uint8
- /observation/images/wrist (N, H, W, 3) uint8 — if second camera available
- /observation/state (N, joint_dim) float32 — zeros if no joint data yet
- /action (N, action_dim) float32 — zeros if no action data yet
- /timestamp (N,) float64
- attrs: fps, task_name, episode_id, quality_score, capture_date

## Quality Score Definition
0.0 - 1.0 float. Computed from:
- Frame completeness (no corrupted frames)
- Temporal consistency (no dropped frame spikes)
- Brightness distribution (not over/underexposed)
- Motion presence (static captures score low — we want activity)
Score below 0.6 triggers warning. Below 0.4 triggers rejection.

## File Naming Convention
{task_name}_{episode_id}_{timestamp}.hdf5
example: cable_reconnect_ep001_20260607.hdf5

## Never Do
- Never overwrite existing HDF5 files — always create new
- Never skip timestamp validation
- Never write partial episodes — all or nothing
- Never use relative imports
