"""Classification metrics for the baseline."""
import torch


def metrics_from_confusion(confusion):
    confusion = torch.as_tensor(confusion, dtype=torch.long)
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError("Expected square confusion matrix")
    if (confusion < 0).any() or not int(confusion.sum()):
        raise ValueError("Confusion matrix must be nonnegative and nonempty")
    correct = confusion.diag().double()
    support, predicted = confusion.sum(1).double(), confusion.sum(0).double()
    precision = torch.where(predicted > 0, correct / predicted, 0.)
    recall = torch.where(support > 0, correct / support, 0.)
    f1 = torch.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.)
    return {"samples": int(confusion.sum()), "accuracy": float(correct.sum() / support.sum()),
            "balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean()),
            "weighted_f1": float((f1 * support).sum() / support.sum()),
            "per_class_precision": precision.tolist(), "per_class_recall": recall.tolist(),
            "per_class_f1": f1.tolist(), "per_class_accuracy": recall.tolist(),
            "confusion_matrix": confusion.tolist()}
