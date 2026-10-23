from pathlib import Path

import dgl
import numpy as np
import torch


def _split(num_nodes, train_ratio, val_ratio, seed):
    rng = np.random.RandomState(seed)
    indices = rng.permutation(num_nodes)
    train_end = int(num_nodes * train_ratio)
    val_end = train_end + int(num_nodes * val_ratio)
    return tuple(torch.as_tensor(part, dtype=torch.long) for part in (indices[:train_end], indices[train_end:val_end], indices[val_end:]))


def _with_modalities(graph, text, image):
    # Feature rows must remain aligned with graph node IDs.
    graph.ndata["txt_feat"] = text
    graph.ndata["vis_feat"] = image
    graph.ndata["feat"] = torch.cat([text, image], dim=1)
    return dgl.to_simple(dgl.add_reverse_edges(dgl.remove_self_loop(graph)))


def _load_magb(root, dataset, feature_name, seed, train_ratio, val_ratio):
    directory = root / "magb" / dataset
    graph = dgl.load_graphs(str(directory / f"{dataset}Graph.pt"))[0][0]
    text = torch.load(directory / f"{feature_name}_text_feat.pt", map_location="cpu", weights_only=True)
    image = torch.load(directory / f"{feature_name}_image_feat.pt", map_location="cpu", weights_only=True)
    graph = _with_modalities(graph, text, image)
    return graph, graph.ndata["label"].long(), _split(graph.num_nodes(), train_ratio, val_ratio, seed)


def _load_mmgraph(root, dataset, feature_name):
    directory = root / "mmgraph" / dataset
    edges = torch.as_tensor(torch.load(directory / "nc_edges-nodeid.pt", map_location="cpu", weights_only=True), dtype=torch.long)
    text = torch.load(directory / f"{feature_name}_text_feat.pt", map_location="cpu", weights_only=True)
    image = torch.load(directory / f"{feature_name}_image_feat.pt", map_location="cpu", weights_only=True)
    labels = torch.as_tensor(torch.load(directory / "labels-w-missing.pt", map_location="cpu", weights_only=True), dtype=torch.long)
    split = torch.load(directory / "split.pt", map_location="cpu", weights_only=False)
    graph = _with_modalities(dgl.graph((edges[:, 0], edges[:, 1]), num_nodes=text.shape[0]), text, image)
    graph.ndata["label"] = labels
    indices = tuple(torch.as_tensor(split[f"{name}_idx"], dtype=torch.long).view(-1) for name in ("train", "val", "test"))
    return graph, labels, indices


def load_data(data_format, data_root, dataset, feature_name, seed, train_ratio, val_ratio):
    root = Path(data_root)
    if data_format == "magb":
        return _load_magb(root, dataset, feature_name, seed, train_ratio, val_ratio)
    if data_format == "mmgraph":
        return _load_mmgraph(root, dataset, feature_name)
    raise ValueError("data_format must be 'magb' or 'mmgraph'.")
