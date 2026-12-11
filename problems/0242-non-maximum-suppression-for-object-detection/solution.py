import numpy as np

def non_maximum_suppression(boxes, scores, iou_threshold):
    """
    Apply Non-Maximum Suppression (NMS) to bounding boxes.
    
    Args:
        boxes: Array-like of shape (N, 4) with boxes in format [x1, y1, x2, y2]
        scores: Array-like of shape (N,) with confidence scores
        iou_threshold: float, IoU threshold for suppression (0 to 1)
    
    Returns:
        List of indices of kept boxes, ordered by descending score
        Returns -1 for invalid inputs
    """
    # Your code here
    if boxes is None or scores is None:
        return -1
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes)
    scores = np.asarray(scores)
    order = np.argsort(scores)[::-1]
    boxes_sorted = boxes[order]
    N,_ = boxes.shape
    def iou(A,B):
        ax1,ay1,ax2,ay2 = A 
        bx1,by1,bx2,by2 = B 
        intersection = max(0,min(ax2,bx2) - max(ax1,bx1)) * max(0,(min(ay2,by2)-max(ay1,by1)))
        total_area = max(0,(ax2-ax1)) * max(0,(ay2-ay1)) + max(0,(bx2-bx1)) * max(0,(by2-by1)) - intersection
        return intersection / total_area if intersection>0 else 0
    confusion_matrix = np.zeros((N,N))
    for i in range(N):
        for j in range(i + 1,N):
            confusion_matrix[i,j] = iou(boxes_sorted[i],boxes_sorted[j])
    suppressed = np.zeros(N, dtype=bool)
    keep = []
    for i in range(N):
        if suppressed[i]:
            continue
        keep.append(order[i])
        maps = confusion_matrix[i,i+1:]>iou_threshold
        # print(maps.shape)
        suppressed[i+1:][maps] = True
        # print(suppressed[i+1:].shape)
    return keep


    pass
