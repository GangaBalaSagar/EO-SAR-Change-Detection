import torch

def binary_confusion(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5):
    preds = (preds > threshold).long().view(-1)
    targets = targets.view(-1).long()
    tp = int(((preds == 1) & (targets == 1)).sum().item())
    tn = int(((preds == 0) & (targets == 0)).sum().item())
    fp = int(((preds == 1) & (targets == 0)).sum().item())
    fn = int(((preds == 0) & (targets == 1)).sum().item())
    return tp, fp, tn, fn


def precision(tp: int, fp: int):
    return tp / (tp + fp) if tp + fp > 0 else 0.0


def recall(tp: int, fn: int):
    return tp / (tp + fn) if tp + fn > 0 else 0.0


def f1_score(tp: int, fp: int, fn: int):
    p = precision(tp, fp)
    r = recall(tp, fn)
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def iou_score(tp: int, fp: int, fn: int):
    return tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0
