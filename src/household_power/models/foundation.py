"""Chronos-Bolt foundation model: pinned checkpoint, loading and rolling forecasts."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import HORIZON
from ..evaluation import forecast_schedule


MODEL_ID = "amazon/chronos-bolt-tiny"
MODEL_REVISION = "f6ff2d2ba9168d498c015bc8dd07e3b395b31b3f"
WEIGHTS_SHA256 = "75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32"
CONTEXT_HOURS = 2048
QUANTILES = [0.1, 0.5, 0.9]
BATCH_SIZE = 4
TORCH_THREADS = 2


def model_directory(root):
    """Returns the local folder of the pinned checkpoint."""
    return Path(root) / ".local" / "models" / f"chronos-bolt-tiny-{MODEL_REVISION[:8]}"


def verify_weights(folder):
    """Checks the downloaded weights against the pinned SHA-256 checksum."""
    with (folder / "model.safetensors").open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError("Chronos weights do not match the pinned checkpoint checksum.")


def load_chronos(root):
    """Loads the verified local checkpoint for CPU inference."""
    folder = model_directory(root)
    if not all((folder / name).is_file() for name in ("config.json", "model.safetensors")):
        raise FileNotFoundError("Run python scripts/download_foundation_model.py first.")
    verify_weights(folder)
    from chronos import BaseChronosPipeline
    import torch

    torch.set_num_threads(TORCH_THREADS)
    return BaseChronosPipeline.from_pretrained(
        str(folder), device_map="cpu", dtype=torch.float32,
        local_files_only=True, use_safetensors=True, trust_remote_code=False,
    )


def chronos_context(series, origin):
    """Returns the context hours that end immediately before the origin."""
    context = series.loc[series.index < origin].tail(CONTEXT_HOURS)
    expected = pd.date_range(end=origin - pd.Timedelta(hours=1), periods=CONTEXT_HOURS, freq="h")
    if not context.index.equals(expected) or not np.isfinite(context.to_numpy()).all():
        raise ValueError(f"Chronos needs {CONTEXT_HOURS} consecutive finite hours before {origin}.")
    return context.to_numpy(np.float32, copy=True)


def rolling_chronos(pipeline, series, target_hours, horizon=HORIZON):
    """Returns quantile forecasts for each 24-hour block from the hours before its origin."""
    import torch

    schedule = forecast_schedule(target_hours, horizon)
    contexts = np.stack([chronos_context(series, origin) for origin in schedule["origin"].unique()])
    blocks = []
    with torch.inference_mode():
        for start in range(0, len(contexts), BATCH_SIZE):
            batch = torch.from_numpy(contexts[start:start + BATCH_SIZE])
            quantiles, _ = pipeline.predict_quantiles(
                batch, prediction_length=horizon, quantile_levels=QUANTILES,
            )
            values = quantiles.detach().cpu().numpy()
            if values.shape != (len(batch), horizon, len(QUANTILES)):
                raise ValueError(f"Unexpected Chronos prediction shape: {values.shape}.")
            blocks.append(values.reshape(-1, len(QUANTILES)))

    predictions = pd.DataFrame(
        np.concatenate(blocks),
        index=schedule.index,
        columns=["lower_80", "foundation", "upper_80"],
    )
    if not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("Chronos produced non-finite forecasts.")
    if not ((predictions.lower_80 <= predictions.foundation) & (predictions.foundation <= predictions.upper_80)).all():
        raise ValueError("Chronos produced crossing quantiles.")
    return schedule.join(predictions)
