# RadiantBots Capture SDK

A Python pipeline that ingests raw video captures from any camera source and outputs standardized LeRobot HDF5 datasets ready for robot policy training. It automatically validates, standardizes, and quality-scores each episode, rejecting low-quality captures before they corrupt your training data. Generic video works today — plug in glove sensor streams later without refactoring.

## Quick Start

```bash
pip install -e .
radiantbots process --input your_video.mp4 --task generic
radiantbots validate --input output/datasets/your_episode.hdf5
```
