import numpy as np

def residual_block(x: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    # Your code here
    h1 = w1 @ x
    r1 = np.maximum(0,h1)

    h2 = w2 @ r1
    f1 = h2 + x
    return np.maximum(0,f1)

    pass