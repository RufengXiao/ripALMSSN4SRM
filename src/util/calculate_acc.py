import torch

def calculate_accuracy(w, X, y, threshold=0.5, loss='binary_cross_entropy'):
    y_test = y.clone()
    X_test = X.clone()
    if torch.min(y_test) < 0:
        y_test[y_test < 0] = 0
    if loss == 'binary_cross_entropy':
        predictions = torch.matmul(X_test, w)
        class_probs = torch.zeros_like(predictions)
        class_probs[predictions >= 0] = 1 / (1 + torch.exp(-predictions[predictions >= 0]))
        class_probs[predictions < 0] = torch.exp(predictions[predictions < 0]) / (torch.exp(predictions[predictions < 0]) + 1)
        binary_preds = (class_probs >= threshold).long()
        accuracy = (binary_preds == y_test).float().mean().item()
    elif loss == 'hinge' or loss == 'smoothed_hinge':
        predictions = torch.matmul(X_test, w)
        binary_preds = (predictions >= 0).long()
        accuracy = (binary_preds == y_test).float().mean().item()
    else:
        raise ValueError(
            f"loss '{loss}' is not supported! Options: ['binary_cross_entropy','hinge']")
    return accuracy
