from pathlib import Path
from time import perf_counter
from typing import Dict


def measure_model(model, checkpoint_path: str | Path, config: Dict) -> Dict:
    import torch

    checkpoint = Path(checkpoint_path)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    size_mb = checkpoint.stat().st_size / (1024 * 1024) if checkpoint.exists() else None

    model.cpu().eval()
    image_size = int(config["data"]["image_size"])
    dummy = torch.zeros(1, 3, image_size, image_size)
    warmup = int(config["evaluation"]["cpu_warmup_runs"])
    runs = int(config["evaluation"]["cpu_inference_runs"])
    with torch.inference_mode():
        for _ in range(warmup):
            model(dummy)
        started = perf_counter()
        for _ in range(runs):
            model(dummy)
        elapsed_ms = (perf_counter() - started) * 1000.0 / runs
    return {
        "parameters": int(parameter_count),
        "size_mb": None if size_mb is None else round(size_mb, 3),
        "cpu_inference_ms_batch1": round(elapsed_ms, 3),
    }
