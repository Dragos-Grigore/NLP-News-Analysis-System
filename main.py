from pathlib import Path

from src.utils.config import read_yaml
from src.preprocessing.pipeline import run_preprocessing
from src.train.pipeline import run_training


def main():
    """
        runs the full preprocessing and training pipeline: loads the raw text, applies preprocessing steps, performs training, and evaluates the model
    """
    config = read_yaml(Path("config.yaml"))
    run_preprocessing(config)
    run_training(config)


if __name__ == "__main__":
    main()