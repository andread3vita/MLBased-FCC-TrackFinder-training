"""Load the CIRCE paper weights. Run from model_training/CIRCE."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from src.model import CGATrParquetModel


ROOT = Path(__file__).resolve().parent
RECORDS = json.loads((ROOT / "weights.json").read_text())


def load_model(filename="default-epoch14.ckpt"):
    """Return a CPU model with the archived moving-average weights."""
    record = RECORDS[filename]
    path = ROOT / "weights" / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["file_sha256"]:
        raise ValueError(f"SHA-256 mismatch for {filename}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = saved["ema_state_dict"]
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        digest.update(key.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    if digest.hexdigest() != record["ema_sha256"]:
        raise ValueError(f"EMA tensor mismatch for {filename}")

    args = argparse.Namespace(**saved["hyper_parameters"], grad_checkpoint=False, equi_init="default")
    model = CGATrParquetModel(args)
    model.load_state_dict(state, strict=True)
    if sum(p.numel() for p in model.parameters()) != record["parameters"]:
        raise ValueError(f"Parameter count mismatch for {filename}")
    return model.eval().requires_grad_(False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in RECORDS:
        load_model(name)
        print(f"Verified {name}")
