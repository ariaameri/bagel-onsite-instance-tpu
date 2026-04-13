import pathlib

from pydantic import BaseModel

from dataloader import DataLoaderConfig
from model import ModelConfig


class TrainerConfig(BaseModel):
    device: str | None = None
    precision: str = "bf16-mixed"
    seed: int = 42
    tensorboard_log_name: str
    tensorboard_folder_path: pathlib.Path | None = None
    default_root_folder_path: pathlib.Path | None = None
    epochs: int


class Config(BaseModel):
    data_loader: DataLoaderConfig
    model: ModelConfig
    trainer: TrainerConfig
