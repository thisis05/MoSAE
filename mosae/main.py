import argparse

import dgl
import torch

from .config import DATASET_DEFAULTS, apply_defaults
from .data import load_data
from .logging import save_summary
from .models import MoSAE
from .training import train
from .utils import class_separability, row_z_softmax, set_seed


def build_parser():
    parser = argparse.ArgumentParser(description="Reproducible MoSAE training")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_DEFAULTS))
    parser.add_argument("--seed", dest="seeds", type=int, nargs="+", required=True)
    parser.add_argument("--data-format", choices=("magb", "mmgraph"), default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--feature-name", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--gpu-id", type=int)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-ratio", type=float, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--expert-type", choices=("GCN", "SAGE", "GAT"), default=None)
    parser.add_argument("--expert-names", default=None)
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--gate-hidden-dim", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--feat-drop", type=float, default=None)
    parser.add_argument("--attn-drop", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--init-dropout", type=float, default=None)
    parser.add_argument("--gate-dropout", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--lambda-expert", type=float, default=None)
    parser.add_argument("--lambda-gate", type=float, default=None)
    return parser


def resolve_device(name, gpu_id=None):
    if gpu_id is not None:
        if name == "cpu":
            raise ValueError("--gpu-id cannot be used with --device cpu.")
        if not torch.cuda.is_available():
            raise RuntimeError("--gpu-id was provided, but CUDA is not available.")
        if not 0 <= gpu_id < torch.cuda.device_count():
            raise ValueError(f"gpu_id must be in [0, {torch.cuda.device_count() - 1}].")
        return torch.device(f"cuda:{gpu_id}")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run(args):
    args = apply_defaults(args)
    device = resolve_device(args.device, args.gpu_id)
    results = []
    for seed in args.seeds:
        set_seed(seed)
        graph, labels, indices = load_data(args.data_format, args.data_root, args.dataset, args.feature_name, seed, args.train_ratio, args.val_ratio)
        graph = dgl.add_self_loop(dgl.remove_self_loop(graph)).to(device)
        labels = labels.to(device)
        train_index, validation_index, test_index = (index.to(device) for index in indices)
        scores, _, _ = class_separability(graph, graph.ndata["feat"], labels, train_index, args.num_layers)
        expert_order = {"AT": 0, "TA": 1, "AA": 2, "TT": 3}
        selected = [expert_order[name.strip()] for name in args.expert_names.split(",")]
        # Use class separability as the gate supervision target.
        graph.ndata["scores"], _ = row_z_softmax(scores[:, selected])
        model = MoSAE(graph.ndata["feat"].shape[1], args.hidden_dim, int(labels.max().item()) + 1, args).to(device)
        result = train(model, graph, labels, train_index, validation_index, test_index, args)
        result["seed"] = seed
        results.append(result)
        print(f"seed={seed} test_accuracy={result['test_accuracy']:.4f}")
    path, payload = save_summary(args, results)
    print(f"test_accuracy={payload['test_accuracy']['mean']:.4f}±{payload['test_accuracy']['std']:.4f}")
    print(f"saved={path}")


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
