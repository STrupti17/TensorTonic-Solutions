import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    # Write code here
    f = []
    x = np.asarray(x, dtype=float)
    print(x)
    return np.where(x >= 0, x, x*alpha)