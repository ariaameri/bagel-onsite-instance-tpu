import logging
import time
from enum import Enum

import diffusers
import lightning as L
import torch
import torchmetrics
import torchvision
from opentelemetry import trace
from pydantic import BaseModel
from torch import nn

from common.event_type import EventType

_logger = logging.getLogger(__name__)
_tracer = trace.get_tracer(__name__)


class ModelType(Enum):
    UNet = "unet"
    DiT = "dit"


class ModelConfig(BaseModel):
    model_type: ModelType = ModelType.UNet
    learning_rate: float = 1e-4
    block_out_channels: tuple[int, ...] = (32, 64, 128)
    layers_per_block: int = 1


class _Timing(BaseModel):
    batch_start_timestamp: float


class FlowMatchingDiffusionModel(L.LightningModule):

    def __init__(self, config: ModelConfig):
        super().__init__()

        self._config = config
        self.save_hyperparameters(ignore=["config"], logger=False)

        # model
        self._model = self._make_model(model_type=config.model_type)
        _logger.info(
            "model initialized",
            extra={"model_type": self._model.__class__.__name__}
        )

        # metrics
        self._metrics = nn.ModuleDict()
        for event_type in EventType:
            self._metrics[f"{event_type.value}/"] = torchmetrics.MeanMetric()  # keep track of the average loss for fm loss for each event type

        # fixed noise for consistent image generation across epochs
        self.register_buffer("fixed_noise", torch.randn(9, 1, 32, 32))

        self._times = _Timing(batch_start_timestamp=0.0)

    def _make_model(self, model_type: ModelType) -> nn.Module:
        if model_type == ModelType.UNet:
            return diffusers.UNet2DModel(
                in_channels=1,
                out_channels=1,
                sample_size=32,
                block_out_channels=self._config.block_out_channels,
                layers_per_block=self._config.layers_per_block,
            )
        elif model_type == ModelType.DiT:
            return diffusers.DiTTransformer2DModel(
                in_channels=1,
                out_channels=1,
                num_attention_heads=4,
                attention_head_dim=32,
                num_layers=4,
                sample_size=32,
                patch_size=4,  # 32x32 → 8x8 = 64 patches
                num_embeds_ada_norm=1,  # 1 dummy class for unconditional
            )
        else:
            raise ValueError(f"unsupported model type: {model_type}")

    def _model_forward(self, z: torch.Tensor, t: torch.Tensor):
        if self._config.model_type == ModelType.UNet:
            return self._model(
                z,
                timestep=(t.view(-1) * 999).long(),
            )
        elif self._config.model_type == ModelType.DiT:
            return self._model(
                z,
                timestep=(t.view(-1) * 999).long(),
                class_labels=torch.zeros(z.size(0), dtype=torch.long, device=z.device),  # unconditional, so just use a dummy class label of 0
            )
        else:
            raise ValueError(f"unsupported model type: {self._config.model_type}")

    @staticmethod
    def _calc_loss(v_hat: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # v_hat and v are of shape (B, D, H, W)
        # returns scalar
        return torch.mean((v_hat - v) ** 2)

    def _forward(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],  # ((B, D, H, W), _),
        event_type: EventType,
    ) -> torch.Tensor:
        # returns the loss, scalar

        ###### setup
        x, _ = batch  # real image (B, D, H, W)
        batch_size = x.size(0)

        ###### diffusion process

        # sample t and generate noise and noisy image z
        t = torch.rand(batch_size, 1, 1, 1, device=x.device)  # (B, 1, 1, 1)
        noise = torch.randn_like(x)  # (B, D, H, W)
        z = t * x + (1 - t) * noise  # (B, D, H, W)

        # run the model to predict the velocity
        v_hat = self._model_forward(z=z, t=t).sample  # (B, D, H, W)

        # compute the true velocity
        v = x - noise  # (B, D, H, W)

        ###### loss
        loss = self._calc_loss(v_hat, v)  # scalar

        ###### metric+log
        self._metrics[f"{event_type.value}/"](loss)
        self.log(
            f"{event_type.value}/loss",
            self._metrics[f"{event_type.value}/"],
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )

        return loss

    ###### training

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx) -> torch.Tensor:
        return self._forward(batch=batch, event_type=EventType.TRAIN)

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx) -> torch.Tensor:
        return self._forward(batch=batch, event_type=EventType.VAL)

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx) -> torch.Tensor:
        return self._forward(batch=batch, event_type=EventType.TEST)

    ###### optimizer

    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.AdamW(
            params=self.parameters(),
            lr=self._config.learning_rate,
            amsgrad=True,
        )

        return {
            "optimizer": optimizer,
            "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer),
        }

    ###### visualization + metrics

    def on_before_optimizer_step(self, optimizer):
        grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=float('inf'))
        self.log("grad_norm", grad_norm, on_step=True, on_epoch=False, prog_bar=False)

    class _SampleGenerationType(Enum):
        Euler = "euler"
        RK2 = "rk2"

    @torch.no_grad()
    def _generate_samples_from_noise(
        self,
        noise: torch.Tensor,
        n_steps: int = 50,
        method: _SampleGenerationType = _SampleGenerationType.Euler,
    ) -> torch.Tensor:

        with _tracer.start_as_current_span("generate_samples") as span:
            span.set_attribute("n_steps", n_steps)
            span.set_attribute("method", method)
            span.set_attribute("n_samples", noise.shape[0])

            x = noise.clone()
            n = x.shape[0]
            dt = 1.0 / n_steps

            if method == self._SampleGenerationType.Euler:
                for i in range(n_steps):
                    t = i / n_steps
                    velocity = self._model_forward(z=x, t=torch.full((n,), t, device=self.device)).sample
                    x = x + dt * velocity
            elif method == self._SampleGenerationType.RK2:
                for i in range(n_steps):
                    t = i / n_steps
                    velocity_1 = self._model_forward(z=x, t=torch.full((n,), t, device=self.device)).sample
                    x_mid = x + (dt / 2) * velocity_1

                    velocity_2 = self._model_forward(z=x_mid, t=torch.full((n,), (t + dt / 2), device=self.device)).sample
                    x = x + dt * velocity_2
            else:
                raise ValueError(f"unsupported sampling method {method}")

            return x

    def on_validation_epoch_end(self):
        if self.logger is None:
            return

        # use fixed noise so we can visually track the same seeds improving across epochs
        for method in self._SampleGenerationType:
            samples = self._generate_samples_from_noise(self.fixed_noise, method=method)
            samples = (samples.clamp(-1, 1) + 1) / 2  # normalize to [0, 1] for display
            grid = torchvision.utils.make_grid(samples, nrow=3)
            self.logger.experiment.add_image(tag=f"generated_samples/{method}", img_tensor=grid, global_step=self.current_epoch)

    def on_train_batch_start(self, batch, batch_idx):
        self._times.batch_start_timestamp = time.time()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        elapsed = time.time() - self._times.batch_start_timestamp
        batch_size = batch[0].shape[0]
        self.log(
            "throughput/samples_per_sec",
            batch_size / elapsed,
            on_step=True,
            on_epoch=True,
            prog_bar=False,
        )
