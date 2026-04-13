import logging
import pathlib
from typing import Self

import lightning as L
import torch
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from dataloader import DataLoader
from model import FlowMatchingDiffusionModel
from otel import OTELCallback, setup_otel
from .config import Config, TrainerConfig

_logger = logging.getLogger(__name__)


class Trainer:
    __o = object()

    def __init__(self, o, config: Config):
        if o is not self.__o:
            raise ValueError("Trainer should not be initialized directly. Use Trainer.from_config_path instead.")

        self._config = config

        self._setup(config=config.trainer)

        # data loader
        self._data_loader = DataLoader(
            config=config.data_loader,
            random_seed=config.trainer.seed,
        )

        # model
        self._model = FlowMatchingDiffusionModel(config=config.model)

        # device
        if config.trainer.device is not None:
            device_str = config.trainer.device
        else:
            device_str = "gpu" if torch.cuda.is_available() else "cpu"

        # logging onto tensorboard, we only offer this option
        logger = TensorBoardLogger(
            save_dir=self._config.trainer.tensorboard_folder_path or (pathlib.Path.cwd() / "tensorboard"),
            name=self._config.trainer.tensorboard_log_name,
        )

        # save the model
        checkpoint_callback = ModelCheckpoint(
            dirpath=(self._config.trainer.default_root_folder_path or (pathlib.Path.cwd() / "saved_data")) / "checkpoints",
            save_last=True,
            every_n_epochs=1,
            # every_n_train_steps=5000, # currently every epoch is about 900 iterations, keeping it at that, and not as requested
        )

        otel_tracer, otel_meter = setup_otel()
        otel_callback = OTELCallback(tracer=otel_tracer, meter=otel_meter)

        # trainer
        self._trainer = L.Trainer(
            accelerator=device_str,
            devices=1,
            logger=logger,
            callbacks=[checkpoint_callback, otel_callback],
            min_epochs=0,
            max_epochs=self._config.trainer.epochs,
            precision=self._config.trainer.precision,
            default_root_dir=(self._config.trainer.default_root_folder_path or (pathlib.Path.cwd() / "saved_data")) / "data",
        )

    @staticmethod
    def _setup(config: TrainerConfig) -> None:
        torch.set_float32_matmul_precision('high')
        L.seed_everything(seed=config.seed, workers=True)
        _logger.info(
            "random seed set",
            extra={"seed": config.seed}
        )

    @classmethod
    def from_config_path(cls, config_path: pathlib.Path) -> Self:
        # read the config
        with open(config_path) as f:
            config = Config.model_validate(yaml.safe_load(f))

        ins = cls(cls.__o, config=config)

        _logger.info(
            "trainer initialized",
            extra={
                "config_path": config_path,
                "config": str(config),
            }
        )

        return ins

    @classmethod
    def from_config(cls, config: Config) -> Self:
        ins = cls(cls.__o, config=config)
        _logger.info("trainer initialized", extra={"config": str(config)})
        return ins

    @property
    def model(self) -> FlowMatchingDiffusionModel:
        return self._model

    def run(self) -> None:

        # run the training
        self._trainer.fit(self._model, datamodule=self._data_loader, ckpt_path="last")

        # run the testing
        self._trainer.test(self._model, datamodule=self._data_loader)
