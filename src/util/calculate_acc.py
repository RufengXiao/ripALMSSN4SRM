import torch


def calculate_accuracy(w, X, y, threshold=0.5, loss="binary_cross_entropy"):
    """Calculate binary classification accuracy without copying the data."""
    if loss not in ("binary_cross_entropy", "hinge", "smoothed_hinge"):
        raise ValueError(
            f"loss '{loss}' is not supported! Options: "
            "['binary_cross_entropy', 'hinge', 'smoothed_hinge']"
        )

    predictions = torch.matmul(X, w)
    if loss == "binary_cross_entropy":
        predictions = torch.sigmoid(predictions) >= threshold
    else:
        predictions = predictions >= 0

    labels = (y > 0).long()
    return (predictions.long() == labels).float().mean().item()
