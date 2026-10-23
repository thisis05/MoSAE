import copy
import time

import torch
import torch.nn.functional as F
from torch.optim import Adam
from tqdm import trange

from .losses import gate_kl_loss, weighted_expert_cross_entropy


def _accuracy(logits, labels, index):
    return (logits[index].argmax(1) == labels[index]).float().mean().item()


def train(model, graph, labels, train_index, validation_index, test_index, args):
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state, best_validation, stalled, elapsed = None, float("-inf"), 0, 0.0
    progress = trange(args.epochs, desc="training", leave=False)
    for epoch in progress:
        if graph.device.type == "cuda":
            torch.cuda.synchronize(graph.device)
        started = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        logits, expert_logits, gate_logits = model(graph, graph.ndata["txt_feat"], graph.ndata["vis_feat"])
        classification = F.cross_entropy(logits[train_index], labels[train_index])
        expert_loss = weighted_expert_cross_entropy(expert_logits[train_index], labels[train_index], graph.ndata["scores"][train_index])
        gate_loss = gate_kl_loss(gate_logits[train_index], graph.ndata["scores"][train_index])
        loss = classification + args.lambda_gate * gate_loss + args.lambda_expert * expert_loss
        loss.backward()
        optimizer.step()
        if graph.device.type == "cuda":
            torch.cuda.synchronize(graph.device)
        elapsed += time.perf_counter() - started
        model.eval()
        with torch.no_grad():
            validation_logits, _, _ = model(graph, graph.ndata["txt_feat"], graph.ndata["vis_feat"])
            validation = _accuracy(validation_logits, labels, validation_index)
        if validation > best_validation:
            # Preserve independent weights for validation-based model selection.
            best_state, best_validation, stalled = copy.deepcopy(model.state_dict()), validation, 0
        else:
            stalled += 1
        details = {"loss": f"{loss.item():.4f}", "val": f"{validation:.4f}", "patience": f"{stalled}/{args.early_stopping_patience}", "gate": f"{gate_loss.item():.4f}", "expert": f"{expert_loss.item():.4f}"}
        progress.set_postfix(details)
        if stalled >= args.early_stopping_patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, expert_logits, gate_logits = model(graph, graph.ndata["txt_feat"], graph.ndata["vis_feat"])
    epochs = epoch + 1
    return {"best_validation_accuracy": best_validation, "test_accuracy": _accuracy(logits, labels, test_index), "mean_epoch_seconds": elapsed / epochs, "epochs_completed": epochs}
