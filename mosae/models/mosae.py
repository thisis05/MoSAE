import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import forward_shared_experts, make_layer


_PARTS = {"AT": "txt", "TA": "vis", "AA": "all", "TT": "none"}


class Expert(nn.Module):
    """Applies a GNN under one modality-specific aggregation pattern."""

    def __init__(self, in_features, hidden_features, classes, part, args):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(make_layer(args.expert_type, in_features, hidden_features, part, args))
        for _ in range(args.num_layers - 1):
            self.layers.append(make_layer(args.expert_type, hidden_features, hidden_features, part, args))
        self.dropout = nn.Dropout(args.dropout)
        self.head = nn.Linear(hidden_features, classes)
        self.part = part

    def forward(self, graph, features):
        hidden = features
        for layer in self.layers:
            hidden = self.dropout(F.relu(layer(graph, hidden)))
        return self.head(hidden)


class Gate(nn.Module):
    """Predicts node-wise weights over expert logits."""

    def __init__(self, num_experts, classes, hidden_features, dropout):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(num_experts * classes, hidden_features), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_features, num_experts))

    def forward(self, expert_logits):
        return self.network(expert_logits.flatten(1))


class MoSAE(nn.Module):
    """Combines four modality-aware GNN experts through a learned gate."""

    def __init__(self, input_features, hidden_features, classes, args):
        super().__init__()
        names = [name.strip() for name in args.expert_names.split(",") if name.strip()]
        if not names or any(name not in _PARTS for name in names):
            raise ValueError("expert_names must be a comma-separated subset of AT,TA,AA,TT.")
        # AT, TA, AA, and TT define which text/image features are aggregated.
        self.experts = nn.ModuleList([Expert(input_features, hidden_features * 2, classes, _PARTS[name], args) for name in names])
        self.text_norm = nn.LayerNorm(input_features // 2)
        self.image_norm = nn.LayerNorm(input_features - input_features // 2)
        self.input_dropout = nn.Dropout(args.init_dropout)
        self.gate = Gate(len(names), classes, args.gate_hidden_dim, args.gate_dropout)
        self.shared_expert_aggregation = True

    def forward(self, graph, text_features, image_features):
        features = torch.cat([self.input_dropout(self.text_norm(text_features)), self.input_dropout(self.image_norm(image_features))], dim=1)
        # Share graph aggregation across experts while keeping their parameters independent.
        expert_outputs = forward_shared_experts(graph, self.experts, features) if self.shared_expert_aggregation else [expert(graph, features) for expert in self.experts]
        expert_logits = torch.stack(expert_outputs, dim=1)
        gate_logits = self.gate(expert_logits)
        # The final prediction is the gate-weighted sum of expert predictions.
        probabilities = F.softmax(gate_logits, dim=1)
        return (expert_logits * probabilities.unsqueeze(-1)).sum(1), expert_logits, gate_logits
