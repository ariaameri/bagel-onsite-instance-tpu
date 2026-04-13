import logging
import pathlib

import lightning as L
import torch
import torchvision
from pydantic import BaseModel

_logger = logging.getLogger(__name__)


class DataLoaderConfig(BaseModel):
    data_folder: pathlib.Path
    train_ratio: float
    batch_size: int
    num_workers: int = 4
    digits: list[int] | None = None  # if set, only include samples with these labels


class DataLoader(L.LightningDataModule):
    def __init__(
        self,
        config: DataLoaderConfig,
        random_seed: int,
    ):
        super().__init__()

        self._config = config
        self._random_seed = random_seed

        # store the hyperparameters
        self.save_hyperparameters(ignore=["config", "random_seed"], logger=False)
        self.hparams.update(config.model_dump(exclude={"data_folder"}))

        # datasets
        self._train_dateset: torch.utils.data.Dataset | None = None
        self._val_dataset: torch.utils.data.Dataset | None = None
        self._test_dataset: torch.utils.data.Dataset | None = None

        # data transformer
        self._data_transformer = torchvision.transforms.Compose([
            torchvision.transforms.Resize((32, 32)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.5,), (0.5,))
        ])

    def prepare_data(self) -> None:
        # download the train and test datasets
        for train in [True, False]:
            event_str = "train" if train else "test"
            _logger.info(
                "preparing dataset...",
                extra={"event": event_str}
            )  # logging before as the following can take some time...
            torchvision.datasets.MNIST(self._config.data_folder, train=train, download=True)
            _logger.info(
                "dataset prepared",
                extra={"event": event_str}
            )

    @staticmethod
    def _filter_by_digits(dataset: torch.utils.data.Dataset, digits: list[int]) -> torch.utils.data.Subset:
        digit_set = set(digits)
        indices = [i for i, (_, label) in enumerate(dataset) if label in digit_set]
        return torch.utils.data.Subset(dataset, indices)

    def setup(self, stage: str) -> None:
        if stage == "fit":
            # when training, split the data to train/val
            dataset = torchvision.datasets.MNIST(self._config.data_folder, train=True, transform=self._data_transformer)
            if self._config.digits is not None:
                dataset = self._filter_by_digits(dataset, self._config.digits)
            self._train_dateset, self._val_dataset = torch.utils.data.random_split(
                dataset=dataset,
                lengths=[self.hparams.train_ratio, 1 - self.hparams.train_ratio],
                generator=torch.Generator().manual_seed(self._random_seed),
            )

        if stage == "test":
            # when testing, use the test dataset
            self._test_dataset = torchvision.datasets.MNIST(self._config.data_folder, train=False, transform=self._data_transformer)
            if self._config.digits is not None:
                self._test_dataset = self._filter_by_digits(self._test_dataset, self._config.digits)

        _logger.info(
            "dataset setup complete",
            extra={"stage": stage}
        )

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        return torch.utils.data.DataLoader(
            dataset=self._train_dateset,
            batch_size=self._config.batch_size,
            num_workers=self._config.num_workers,
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        return torch.utils.data.DataLoader(
            dataset=self._val_dataset,
            batch_size=self._config.batch_size,
            num_workers=self._config.num_workers,
        )

    def test_dataloader(self) -> torch.utils.data.DataLoader:
        return torch.utils.data.DataLoader(
            dataset=self._test_dataset,
            batch_size=self._config.batch_size,
            num_workers=self._config.num_workers,
        )
