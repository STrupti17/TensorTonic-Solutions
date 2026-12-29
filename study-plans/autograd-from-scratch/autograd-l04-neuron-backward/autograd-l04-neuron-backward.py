import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    a = torch.sum(inputs * weights) + bias
    y = torch.tanh(a)

    delta = upstream_gradient * (1 - y **2)

    dL_x = delta * weights
    dL_w = delta * inputs

    dL = delta
    return (y, dL_x, dL_w, dL)
