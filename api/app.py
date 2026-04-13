import base64
import io
import logging
import pathlib
import threading
from enum import Enum

import torch
import torchvision
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model import FlowMatchingDiffusionModel
from trainer import Trainer
from trainer.config import Config

_logger = logging.getLogger(__name__)

_BASE_CONFIG_PATH = pathlib.Path(__file__).parent.parent / "config" / "config.yaml"


class TrainingStatus(str, Enum):
    IDLE = "idle"
    TRAINING = "training"
    DONE = "done"
    ERROR = "error"


# --- global state ---
_lock = threading.Lock()
_status: TrainingStatus = TrainingStatus.IDLE
_status_message: str = ""
_trained_model: FlowMatchingDiffusionModel | None = None


# --------------------


class TrainRequest(BaseModel):
    digits: list[int]
    epochs: int | None = None
    batch_size: int | None = None


class GenerateRequest(BaseModel):
    digit: int


app = FastAPI(title="GPU Diffusion Instance")


def _run_training(request: TrainRequest) -> None:
    global _status, _status_message, _trained_model

    try:
        with open(_BASE_CONFIG_PATH) as f:
            base = yaml.safe_load(f)

        # apply overrides from request
        base["data_loader"]["digits"] = request.digits
        if request.epochs is not None:
            base["trainer"]["epochs"] = request.epochs
        if request.batch_size is not None:
            base["data_loader"]["batch_size"] = request.batch_size

        config = Config.model_validate(base)
        trainer = Trainer.from_config(config)
        trainer.run()

        _trained_model = trainer.model
        _status = TrainingStatus.DONE
        _status_message = f"training complete on digits {request.digits}"
        _logger.info(_status_message)

    except Exception as e:
        _status = TrainingStatus.ERROR
        _status_message = str(e)
        _logger.exception("training failed")

    finally:
        _lock.release()


@app.post("/train", status_code=202)
async def train(request: TrainRequest):
    if not all(0 <= d <= 9 for d in request.digits):
        raise HTTPException(status_code=400, detail="all digits must be between 0 and 9")

    if not _lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="training already in progress")

    global _status, _status_message
    _status = TrainingStatus.TRAINING
    _status_message = f"training started on digits {request.digits}"

    thread = threading.Thread(target=_run_training, args=(request,), daemon=True)
    thread.start()

    return {"status": "started", "digits": request.digits}


@app.get("/train/status")
async def train_status():
    return {"status": _status, "message": _status_message}


@app.post("/generate")
async def generate(request: GenerateRequest):
    if _trained_model is None:
        raise HTTPException(status_code=503, detail="model not trained yet")

    device = next(_trained_model.parameters()).device
    noise = torch.randn(1, 1, 32, 32, device=device)

    _trained_model.eval()
    sample = _trained_model._generate_samples_from_noise(noise, n_steps=50)
    sample = (sample.clamp(-1, 1) + 1) / 2  # normalize to [0, 1]

    img = torchvision.transforms.ToPILImage()(sample[0].cpu())
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    img_b64 = base64.b64encode(buffer.getvalue()).decode()

    return {"image_b64": img_b64, "digit": request.digit}
