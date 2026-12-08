import numpy as np
from typing import Tuple

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Query, Key, and Value matrices.
    
    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)
    
    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    # Your code here
    return X @ W_q, X @ W_k , X @ W_v
    pass

def self_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)
    
    Returns:
        Attention output of shape (seq_len, d_k)
    """
    # Your code here
    _,d_k = Q.shape
    score = (Q @ K.T)/np.sqrt(d_k)
    shift_score = score  - np.max(score, axis=-1, keepdims=True)
    expscore = np.exp(shift_score)
    weight = expscore / np.sum(expscore,axis=-1,keepdims=True)
    return weight @ V
    pass

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, n_heads: int) -> np.ndarray:
    """
    Compute multi-head attention.
    
    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads
    
    Returns:
        Attention output of shape (seq_len, d_model)
    """
    # Your code here
    seq,d_model = Q.shape
    d_k = d_model // n_heads
    reshape_Q = Q.reshape(seq,n_heads,d_k).transpose(1,0,2)
    reshape_K = K.reshape(seq,n_heads,d_k).transpose(1,0,2)
    reshape_V = V.reshape(seq,n_heads,d_k).transpose(1,0,2)
    score = (reshape_Q @ reshape_K.transpose(0,2,1)) / np.sqrt(d_k)
    shift_score = score  - np.max(score, axis=-1, keepdims=True)
    expscore = np.exp(shift_score)
    weight = expscore / np.sum(expscore,axis=-1,keepdims=True)
    return (weight @ reshape_V).transpose(1,0,2).reshape(seq,d_model)
    pass