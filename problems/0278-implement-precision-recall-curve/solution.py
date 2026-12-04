import numpy as np

def precision_recall_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute precision-recall pairs for different probability thresholds.
    
    Args:
        y_true: List of true binary labels (0 or 1)
        y_scores: List of predicted probabilities or confidence scores
    
    Returns:
        Tuple of (precisions, recalls, thresholds) where each is a list
    """
    # Your code here
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    s_idx = np.argsort(y_scores)[::-1]
    sy_true = y_true[s_idx]
    sy_scores = y_scores[s_idx]
    threshold = []
    tp = 0
    pp = 0
    ap = 0
    precision = []
    recall = []
    tg = np.sum(sy_true)
    tgt = tg > 0
    for i in range(len(sy_scores)):
        cs = sy_scores[i]
        cgt = sy_true[i]
        
        pp += 1
        if cgt == 1:
            tp += 1
        if i == len(sy_scores) - 1 or cs != sy_scores[i + 1]:
            threshold.append(cs)
            precision.append(tp/pp if pp>0 else 1.0)
            recall.append(tp/tg if tgt else 0.0)
    return precision,recall,threshold
    
        

    pass