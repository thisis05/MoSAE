import torch.nn.functional as F


def gate_kl_loss(gate_logits, target_probabilities):
    return F.kl_div(F.log_softmax(gate_logits, dim=-1), target_probabilities, reduction="batchmean")


def weighted_expert_cross_entropy(expert_logits, labels, probabilities):
    nodes, experts, classes = expert_logits.shape
    cross_entropy = F.cross_entropy(expert_logits.reshape(nodes * experts, classes), labels.repeat_interleave(experts), reduction="none").view(nodes, experts)
    return (probabilities * cross_entropy).sum(1).mean()
