from setuptools import setup, find_packages

setup(
    name="radiantbots-capture-sdk",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "opencv-python==4.9.0.80",
        "h5py==3.11.0",
        "numpy==1.26.4",
        "click==8.1.7",
        "pydantic==2.7.1",
        "rich==13.7.1",
        "pyyaml==6.0.1",
    ],
    entry_points={
        "console_scripts": [
            "radiantbots=cli.main:main",
        ],
    },
    python_requires=">=3.11",
)
