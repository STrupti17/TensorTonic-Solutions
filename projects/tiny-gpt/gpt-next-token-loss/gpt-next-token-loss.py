import torch
import numpy as np

def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Returns the mean cross-entropy over every position whose target is not -1.
    """
    vocab_size = logits.shape[-1]
    flat_target = targets.reshape(-1)
    mask = flat_target != -1
    flat_logits = logits.reshape(-1, vocab_size)
    
    val_tar = flat_target[mask]
    val_log = flat_logits[mask]
    
    softmax = torch.log_softmax(val_log, dim=1)

    probablities = np.array(softmax[np.arange(val_log.shape[0]), val_tar])
    # values = - np.log(probablities)
    return - np.mean(probablities)