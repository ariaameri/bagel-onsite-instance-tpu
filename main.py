import pathlib

from common.logging import setup_logging
from trainer import Trainer

if __name__ == "__main__":
    # setup
    setup_logging()

    # we look for config in config/config.yaml, but this can be changed by passing a different path as a command line argument, later
    trainer = Trainer.from_config_path(pathlib.Path.cwd() / "config/config.yaml")

    # train and test the model
    trainer.run()
