import dgl
import dgl.function as fn
import torch
import torch.nn.functional as F


@torch.no_grad()
def _score(x, labels, index, eps=1e-12):
    x = F.normalize(x, p=2, dim=1, eps=eps)
    classes = int(labels.max().item()) + 1
    selected_x, selected_y = x[index], labels[index]
    sums = torch.zeros(classes, x.shape[1], device=x.device, dtype=x.dtype)
    sums.index_add_(0, selected_y, selected_x)
    centroids = sums / torch.bincount(selected_y, minlength=classes).to(x).unsqueeze(1).clamp_min(eps)
    affinities = x @ centroids.t()
    same = affinities[torch.arange(x.shape[0], device=x.device), labels]
    different = (affinities.sum(1) - same) / max(classes - 1, 1)
    return same - different, same, different


@torch.no_grad()
def class_separability(graph, features, labels, index, hop):
    graph = dgl.add_self_loop(dgl.remove_self_loop(graph.local_var()))
    x = features
    half = x.shape[1] // 2
    degree = graph.in_degrees().to(x).clamp_min(1).pow(-0.5).unsqueeze(1)
    propagated = x
    for _ in range(hop):
        graph.srcdata["h"] = propagated * degree
        graph.update_all(fn.copy_u("h", "m"), fn.sum("m", "h"))
        propagated = graph.dstdata["h"] * degree
    # AT, TA, AA, and TT represent the four aggregation patterns.
    variants = [torch.cat([propagated[:, :half], x[:, half:]], dim=1), torch.cat([x[:, :half], propagated[:, half:]], dim=1), propagated, x]
    values = [_score(variant, labels, index) for variant in variants]
    return tuple(torch.stack([value[position] for value in values], dim=1) for position in range(3))


def row_z_softmax(scores, tau=1.0, eps=1e-8):
    z = (scores - scores.mean(1, keepdim=True)) / scores.std(1, keepdim=True).clamp_min(eps)
    return F.softmax(z / tau, dim=1), z
