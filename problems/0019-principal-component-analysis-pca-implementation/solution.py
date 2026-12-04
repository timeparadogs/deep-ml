import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    # Your code here
    mean = np.mean(data,axis = 0)
    std = np.std(data,axis = 0)
    data_std = (data-mean)/std
    cov_matrix = np.cov(data_std, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    principal_components = eigenvectors[:, sorted_indices][:, :k]
    for i in range(k):
        vec = principal_components[:,i]
        for val in vec:
            if abs(val)>1e-10:
                if val<0:
                    principal_components[:, i] = -vec
                break
    return np.round(principal_components, 4)
    pass
