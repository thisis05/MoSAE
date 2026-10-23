DATASET_DEFAULTS = {
    "Grocery": {"lr": 1e-3, "dropout": 0.5, "weight_decay": 1e-4, "gate_dropout": 0.3, "lambda_expert": 0.7, "lambda_gate": 0.4, "init_dropout": 0.5},
    "Movies": {"lr": 1e-3,  "dropout": 0.5, "weight_decay": 1e-4,  "gate_dropout": 0.3, "lambda_expert": 0.9, "lambda_gate": 0.8, "init_dropout": 0.5},
    "Toys": {"lr": 1e-3, "dropout": 0.5, "weight_decay": 1e-4, "gate_dropout": 0.3, "lambda_expert": 0.7, "lambda_gate": 0.2, "init_dropout": 0.5},
    "RedditM": {"lr": 1e-3, "dropout": 0.5, "weight_decay": 1e-4,  "gate_dropout": 0.3, "lambda_expert": 0.9, "lambda_gate": 0.2, "init_dropout": 0.5},
    "ele-fashion": {"lr": 1e-3, "dropout": 0.5, "weight_decay": 1e-4,  "gate_dropout": 0.3, "lambda_expert": 0.5, "lambda_gate": 0.2, "init_dropout": 0.5},
    "books-nc": {"lr": 1e-3, "dropout": 0.5, "weight_decay": 1e-4,  "gate_dropout": 0.3, "lambda_expert": 0.5, "lambda_gate": 0.2, "init_dropout": 0.5},
}

BASE_DEFAULTS = {
    "data_format": "magb", "data_root": "data", "feature_name": "clip", "train_ratio": 0.6,
    "val_ratio": 0.2, "device": "auto", "expert_type": "GCN",
    "expert_names": "AT,TA,AA,TT", "num_experts": 4, "num_layers": 2, "hidden_dim": 256, "epochs": 5000, "early_stopping_patience": 300, 
    "gate_hidden_dim": 256, "num_heads": 2, "feat_drop": 0.0, "attn_drop": 0.1,
    "output_dir": "outputs",
}


def apply_defaults(args):
    values = BASE_DEFAULTS | DATASET_DEFAULTS.get(args.dataset, {})
    for name, value in values.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)
    names = [name.strip() for name in args.expert_names.split(",") if name.strip()]
    if not names or len(set(names)) != len(names) or any(name not in {"AT", "TA", "AA", "TT"} for name in names):
        raise ValueError("expert_names must be a non-repeating subset of AT,TA,AA,TT.")
    if len(names) < 2:
        raise ValueError("MoSAE requires at least two experts; single-expert configurations are not supported.")
    if args.num_experts != len(names):
        raise ValueError("num_experts must equal the number of expert_names.")
    return args
