import math
from typing import Optional

import lightning as L
from opentelemetry import metrics, trace
from opentelemetry.trace import Span, StatusCode

# Gradient norm threshold above which we emit an anomaly event
_GRAD_NORM_EXPLOSION_THRESHOLD = 100.0


class OTELCallback(L.Callback):
    """Lightning callback that instruments training with OpenTelemetry.

    Emits:
    - Spans per epoch (train + val) and per batch
    - Anomaly events when loss is NaN/inf or grad norm explodes
    - OTEL metrics for loss, grad norm, and throughput
    - Checkpoint save events
    """

    def __init__(self, tracer: trace.Tracer, meter: metrics.Meter):
        self._tracer = tracer

        # OTEL metrics — complement TensorBoard, exportable to any OTLP backend
        self._loss_gauge = meter.create_gauge(
            "training.loss",
            description="Flow matching loss per step",
        )
        self._grad_norm_gauge = meter.create_gauge(
            "training.grad_norm",
            description="Total gradient norm before optimizer step",
        )
        self._samples_counter = meter.create_counter(
            "training.samples_processed",
            description="Total number of training samples processed",
        )

        # active spans — stored so we can end them in the corresponding hook
        self._epoch_span: Optional[Span] = None
        self._val_span: Optional[Span] = None
        self._batch_span: Optional[Span] = None

    # --- epoch-level spans ---

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        self._epoch_span = self._tracer.start_span(
            "train_epoch",
            attributes={
                "epoch": trainer.current_epoch,
                "global_step": trainer.global_step,
            },
        )

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        if self._epoch_span is None:
            return
        metrics_dict = trainer.callback_metrics
        if "train/fm_loss_epoch" in metrics_dict:
            loss = float(metrics_dict["train/fm_loss_epoch"])
            self._epoch_span.set_attribute("train_loss_epoch", loss)
            self._loss_gauge.set(loss, {"split": "train", "granularity": "epoch"})
        self._epoch_span.end()
        self._epoch_span = None

    def on_validation_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        self._val_span = self._tracer.start_span(
            "val_epoch",
            attributes={"epoch": trainer.current_epoch},
        )

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        if self._val_span is None:
            return
        metrics_dict = trainer.callback_metrics
        if "val/fm_loss_epoch" in metrics_dict:
            loss = float(metrics_dict["val/fm_loss_epoch"])
            self._val_span.set_attribute("val_loss_epoch", loss)
            self._loss_gauge.set(loss, {"split": "val", "granularity": "epoch"})
        self._val_span.end()
        self._val_span = None

    # --- batch-level spans ---

    def on_train_batch_start(self, trainer: L.Trainer, pl_module: L.LightningModule, batch, batch_idx: int):
        self._batch_span = self._tracer.start_span(
            "train_batch",
            attributes={
                "batch_idx": batch_idx,
                "epoch": trainer.current_epoch,
                "global_step": trainer.global_step,
            },
        )

    def on_train_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, outputs, batch, batch_idx: int):
        if self._batch_span is None:
            return

        metrics_dict = trainer.callback_metrics
        batch_size = batch[0].shape[0]

        # record loss
        if "train/fm_loss_step" in metrics_dict:
            loss = float(metrics_dict["train/fm_loss_step"])
            self._batch_span.set_attribute("loss", loss)
            self._loss_gauge.set(loss, {"split": "train", "granularity": "step"})

            # anomaly detection: NaN or inf loss
            if math.isnan(loss) or math.isinf(loss):
                anomaly_type = "nan_loss" if math.isnan(loss) else "inf_loss"
                self._batch_span.set_status(StatusCode.ERROR, f"Loss anomaly: {anomaly_type}")
                self._batch_span.add_event("loss_anomaly", {
                    "type": anomaly_type,
                    "batch_idx": batch_idx,
                    "global_step": trainer.global_step,
                })

        # record grad norm + explosion detection
        if "grad_norm" in metrics_dict:
            grad_norm = float(metrics_dict["grad_norm"])
            self._batch_span.set_attribute("grad_norm", grad_norm)
            self._grad_norm_gauge.set(grad_norm)

            if grad_norm > _GRAD_NORM_EXPLOSION_THRESHOLD:
                self._batch_span.add_event("gradient_explosion", {
                    "grad_norm": grad_norm,
                    "threshold": _GRAD_NORM_EXPLOSION_THRESHOLD,
                    "global_step": trainer.global_step,
                })

        # throughput counter
        self._samples_counter.add(batch_size, {"split": "train"})

        self._batch_span.end()
        self._batch_span = None

    # --- checkpoint event ---

    def on_save_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, checkpoint: dict):
        with self._tracer.start_as_current_span("save_checkpoint") as span:
            span.set_attribute("epoch", trainer.current_epoch)
            span.set_attribute("global_step", trainer.global_step)