"""Shared image-level prediction rule for app, evaluation and reports."""
import torch


def predict_probabilities(model, images):
    """Average per-view softmax probabilities, preserving one row per image.

    Multi-view inputs are B,V,C,H,W. Forward one view at a time so evaluation
    does not multiply GPU batch size. Single-view B,C,H,W retains old behavior.
    """
    if images.ndim == 4:
        return model(images).float().softmax(dim=1)
    if images.ndim != 5 or images.shape[1] < 1:
        raise ValueError("Expected BCHW or BVCHW images")
    probabilities = [model(view.contiguous()).float().softmax(dim=1)
                     for view in images.unbind(dim=1)]
    return torch.stack(probabilities).mean(dim=0)
