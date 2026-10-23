import json
from pathlib import Path

import numpy as np


def save_summary(args, results):
    directory = Path(args.output_dir) / args.dataset / f"MoSAE_{args.expert_type}"
    directory.mkdir(parents=True, exist_ok=True)
    accuracies = [result["test_accuracy"] for result in results]
    times = [result["mean_epoch_seconds"] for result in results]
    payload = {
        "config": {name: value for name, value in vars(args).items() if name not in {"seeds", "data_root", "output_dir"}},
        "seeds": args.seeds,
        "runs": results,
        "test_accuracy": {"mean": float(np.mean(accuracies)), "std": float(np.std(accuracies))},
        "mean_epoch_seconds": {"mean": float(np.mean(times)), "std": float(np.std(times))},
    }
    path = directory / "summary.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path, payload
