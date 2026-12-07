"""Downloads and verifies the pinned Chronos-Bolt Tiny checkpoint."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from household_power.models.foundation import MODEL_ID, MODEL_REVISION, WEIGHTS_SHA256, model_directory, verify_weights


def main():
    """Downloads the pinned checkpoint files and verifies the weights checksum."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    filenames = ["config.json", "model.safetensors"]
    folder = Path(snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=filenames,
        local_dir=model_directory(ROOT),
        token=False,
    ))
    verify_weights(folder)
    print(f"Downloaded checkpoint files: {', '.join(filenames)}")
    print(f"Verified weights SHA-256: {WEIGHTS_SHA256}")


if __name__ == "__main__":
    main()
