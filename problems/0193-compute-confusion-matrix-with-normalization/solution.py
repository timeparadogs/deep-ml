import numpy as np

def compute_confusion_matrix(y_true, y_pred, num_classes, normalize=None, round_decimals=4):
    """
    Compute a KxK confusion matrix with optional normalization.

    Args:
        y_true: Iterable of true labels in [0, K-1]
        y_pred: Iterable of predicted labels in [0, K-1]
        num_classes: K, number of classes
        normalize: None | 'true' | 'pred' | 'all'
        round_decimals: decimals to round when normalization is applied

    Returns:
        list[list[int|float]] confusion matrix
    """
    # Your implementation here
    matric = np.zeros((num_classes,num_classes))
    for t,p in zip(y_true,y_pred):
        matric[t][p] += 1
    if normalize is None:
        return matric.tolist()
    elif normalize == 'true':
        sums = np.sum(matric,axis=1,keepdims=True)
        # matric = matric/sums
    elif normalize == 'pred':
        sums = np.sum(matric,axis = 0,keepdims=True)
        # matric = matric/sums
    elif normalize == 'all':
        sums = np.sum(matric)
        # matric = matric/sums
    matric = np.divide(matric, sums, out=np.zeros_like(matric, dtype=float), where=sums != 0)
    matric = np.round(matric, round_decimals)
    return matric.tolist()

    pass
