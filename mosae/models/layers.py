import dgl.function as fn
import torch
import torch.nn as nn
from dgl.nn import GATConv as DGLGATConv
from dgl.nn.functional import edge_softmax


def _part_mask(features, part):
    if part == "all":
        return torch.ones(features.shape[-1], device=features.device, dtype=torch.bool)
    if part == "none":
        return torch.zeros(features.shape[-1], device=features.device, dtype=torch.bool)
    mask = torch.zeros(features.shape[-1], device=features.device, dtype=torch.bool)
    if part == "txt":
        mask[: features.shape[-1] // 2] = True
    elif part == "vis":
        mask[features.shape[-1] // 2 :] = True
    else:
        raise ValueError(f"Unsupported aggregation part: {part}")
    return mask


def _mix_self_and_aggregated(self_features, aggregated_features, part):
    if part == "none":
        return self_features
    if part == "all":
        return aggregated_features
    half = self_features.shape[-1] // 2
    if part == "txt":
        return torch.cat([aggregated_features[..., :half], self_features[..., half:]], dim=-1)
    if part == "vis":
        return torch.cat([self_features[..., :half], aggregated_features[..., half:]], dim=-1)
    raise ValueError(f"Unsupported aggregation part: {part}")


def _gcn_aggregate(graph, features):
    cache = getattr(graph, "_mosae_degree_cache", None)
    if cache is None:
        cache = {}
        graph._mosae_degree_cache = cache
    key = str(features.device)
    degrees = cache.get(key)
    if degrees is None:
        degrees = (
            graph.out_degrees().to(device=features.device, dtype=torch.float32).clamp_min(1).pow(-0.5),
            graph.in_degrees().to(device=features.device, dtype=torch.float32).clamp_min(1).pow(-0.5),
        )
        cache[key] = degrees
    shape = (features.shape[0],) + (1,) * (features.ndim - 1)
    left, right = (degree.to(features.dtype).reshape(shape) for degree in degrees)
    with graph.local_scope():
        graph.srcdata["h"] = features * left
        graph.update_all(fn.copy_u("h", "m"), fn.sum("m", "h"))
        return graph.dstdata["h"] * right


def _mean_aggregate(graph, features):
    with graph.local_scope():
        graph.srcdata["h"] = features
        graph.update_all(fn.copy_u("h", "m"), fn.mean("m", "h"))
        return graph.dstdata["h"]


class PartialGraphConv(nn.Module):
    def __init__(self, in_features, out_features, part):
        super().__init__()
        self.part = part
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, graph, features):
        aggregated = _gcn_aggregate(graph, features) if self.part != "none" else features
        return self.project(_mix_self_and_aggregated(features, aggregated, self.part))

    def project(self, features):
        return features @ self.weight + self.bias


class PartialSAGEConv(nn.Module):
    def __init__(self, in_features, out_features, part):
        super().__init__()
        self.part = part
        self.in_features = in_features
        self.out_features = out_features
        self.self_linear = nn.Linear(in_features, out_features)
        self.neighbor_linear = nn.Linear(in_features, out_features, bias=False)
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_uniform_(self.self_linear.weight, gain=gain)
        nn.init.xavier_uniform_(self.neighbor_linear.weight, gain=gain)

    def forward(self, graph, features):
        aggregated = _mean_aggregate(graph, features) if self.part != "none" else features
        return self.combine(features, aggregated)

    def combine(self, self_features, aggregated_features):
        if self.part == "none":
            return self.self_linear(self_features)
        if self.part == "all":
            neighbor = self.neighbor_linear(aggregated_features)
        else:
            if self.in_features % 2 or self.out_features % 2:
                raise ValueError("Partial SAGE requires even input and output dimensions.")
            mixed = _mix_self_and_aggregated(self_features, aggregated_features, self.part)
            in_half, out_half = self.in_features // 2, self.out_features // 2
            neighbor = self_features.new_zeros(*self_features.shape[:-1], self.out_features)
            neighbor[..., :out_half] = mixed[..., :in_half] @ self.neighbor_linear.weight[:out_half, :in_half].t()
            neighbor[..., out_half:] = mixed[..., in_half:] @ self.neighbor_linear.weight[out_half:, in_half:].t()
        return self.self_linear(self_features) + neighbor


class PartialGATConv(nn.Module):
    def __init__(self, in_features, out_features, part, num_heads, feat_drop, attn_drop):
        super().__init__()
        if out_features % num_heads:
            raise ValueError("hidden_dim * 2 must be divisible by num_heads for GAT.")
        self.part = part
        self.num_heads = num_heads
        self.head_features = out_features // num_heads
        self.gat = DGLGATConv(in_features, self.head_features, num_heads, feat_drop=feat_drop, attn_drop=attn_drop, residual=True, allow_zero_in_degree=True)

    def forward(self, graph, features):
        aggregated = self.gat(graph, features).flatten(1)
        if self.part == "all":
            return aggregated
        projected = self.self_projection(features)
        mask = _part_mask(projected, self.part)
        result = projected.clone()
        result[:, mask] = aggregated[:, mask]
        return result

    def self_projection(self, features):
        source = self.gat.feat_drop(features)
        projected = self.gat.fc(source).view(features.shape[0], self.num_heads, self.head_features).flatten(1)
        if getattr(self.gat, "bias", None) is not None:
            projected = projected + self.gat.bias
        return projected


def make_layer(expert_type, in_features, out_features, part, args):
    if expert_type == "GCN":
        return PartialGraphConv(in_features, out_features, part)
    if expert_type == "SAGE":
        return PartialSAGEConv(in_features, out_features, part)
    if expert_type == "GAT":
        return PartialGATConv(in_features, out_features, part, args.num_heads, args.feat_drop, args.attn_drop)
    raise ValueError("expert_type must be GCN, SAGE, or GAT.")


def forward_shared_experts(graph, experts, features):
    layers = [expert.layers for expert in experts]
    if not experts or not all(len(item) == len(layers[0]) for item in layers):
        raise ValueError("Experts must have matching layer counts.")
    layer_type = type(layers[0][0])
    if layer_type not in {PartialGraphConv, PartialSAGEConv, PartialGATConv} or any(type(layer) is not layer_type for expert_layers in layers for layer in expert_layers):
        return [expert(graph, features) for expert in experts]

    if layer_type is PartialGATConv:
        return _forward_shared_gat_experts(graph, experts, features)

    states = None
    for layer_index in range(len(layers[0])):
        self_features = [features for _ in experts] if states is None else states
        active = [index for index, expert in enumerate(experts) if expert.part != "none"]
        aggregated = {}
        if active:
            stacked = torch.stack([self_features[index] for index in active], dim=1) if states is not None else features
            aggregate = _gcn_aggregate(graph, stacked) if layer_type is PartialGraphConv else _mean_aggregate(graph, stacked)
            if states is None:
                aggregated = {index: aggregate for index in active}
            else:
                aggregated = {index: aggregate[:, position] for position, index in enumerate(active)}
        states = []
        for index, expert in enumerate(experts):
            layer = expert.layers[layer_index]
            aggregate = aggregated.get(index, self_features[index])
            hidden = layer.project(_mix_self_and_aggregated(self_features[index], aggregate, expert.part)) if layer_type is PartialGraphConv else layer.combine(self_features[index], aggregate)
            states.append(expert.dropout(torch.relu(hidden)))
    return [expert.head(state) for expert, state in zip(experts, states)]


def _forward_shared_gat_experts(graph, experts, features):
    states = [features for _ in experts]
    for layer_index in range(len(experts[0].layers)):
        layers = [expert.layers[layer_index] for expert in experts]
        self_projections = [layer.self_projection(hidden) for layer, hidden in zip(layers, states)]
        masks = [_part_mask(projection, expert.part) for projection, expert in zip(self_projections, experts)]
        active = [index for index, mask in enumerate(masks) if mask.any()]
        aggregated = [None] * len(experts)
        if active:
            projected = []
            for index in active:
                gat = layers[index].gat
                source = gat.feat_drop(states[index])
                features_projected = gat.fc(source).view(source.shape[0], gat._num_heads, gat._out_feats)
                projected.append((source, features_projected))
            source_stack = torch.stack([item[0] for item in projected], dim=1)
            feature_stack = torch.stack([item[1] for item in projected], dim=1)
            destination_stack = source_stack
            attention_left = torch.stack([layers[index].gat.attn_l for index in active], dim=1)
            attention_right = torch.stack([layers[index].gat.attn_r for index in active], dim=1)
            with graph.local_scope():
                graph.srcdata["ft"] = feature_stack
                graph.srcdata["el"] = (feature_stack * attention_left).sum(dim=-1).unsqueeze(-1)
                graph.dstdata["er"] = (feature_stack * attention_right).sum(dim=-1).unsqueeze(-1)
                graph.apply_edges(fn.u_add_v("el", "er", "e"))
                scores = layers[active[0]].gat.leaky_relu(graph.edata.pop("e"))
                attention = layers[active[0]].gat.attn_drop(edge_softmax(graph, scores))
                graph.edata["a"] = attention
                graph.update_all(fn.u_mul_e("ft", "a", "m"), fn.sum("m", "ft"))
                output_stack = graph.dstdata["ft"]
            for position, index in enumerate(active):
                gat = layers[index].gat
                output = output_stack[:, position]
                if gat.res_fc is not None:
                    residual = gat.res_fc(destination_stack[:, position]).view(output.shape)
                    output = output + residual
                if getattr(gat, "has_explicit_bias", False):
                    output = output + gat.bias.view(1, gat._num_heads, gat._out_feats)
                aggregated[index] = output.flatten(1)
        next_states = []
        for index, expert in enumerate(experts):
            hidden = self_projections[index].clone()
            if masks[index].any():
                hidden[:, masks[index]] = aggregated[index][:, masks[index]]
            next_states.append(expert.dropout(torch.relu(hidden)))
        states = next_states
    return [expert.head(state) for expert, state in zip(experts, states)]
