import numpy as np


def iou(box_a, box_b):
    # TODO: intersection area / union area for [x1, y1, x2, y2] boxes, 0.0 when disjoint
    tlcx,tlcy = max(box_a[0],box_b[0]),max(box_a[1],box_b[1])
    brcx,brcy = min(box_a[2],box_b[2]),min(box_a[3],box_b[3])
    intersect = (brcx-tlcx) * (brcy-tlcy) if (brcx-tlcx > 0 and brcy-tlcy>0) else 0

    if intersect == 0:
        return 0.0
    iou = intersect/((box_a[2]-box_a[0])*(box_a[3]-box_a[1]) + (box_b[2]-box_b[0])*(box_b[3]-box_b[1]) -intersect)
    return iou



def mean_average_precision(preds, gts, iou_thresh=0.5):
    # TODO: per class: sort by score, greedy match against unmatched gt boxes, precision/recall curve,
    #       monotone precision envelope, all-point AP; return the mean over classes present in gts (4 decimals)
    if not gts:
        return 0.0
    classes = sorted(set(gt[0] for gt in gts))
    aps = []
    for cid in classes:
        spred = sorted([p for p in preds if p[0] == cid], key=lambda x: x[1], reverse=True)
        cgts = [gt for gt in gts if gt[0] == cid]
        total_gt = len(cgts)

        tp = 0
        fp = 0
        if not spred:
            aps.append(0.0)
            continue
        precisions =[]
        recalls = []
        for pred in spred:
            cid , score, box = pred
            # cc_gt_idx = [i for i in range(len(gts)) if gts[i][0] == cid]
            ious = []
            for cgi in range(len(cgts)):
                # 用 cgts[cgi][-1] 取出坐标框 [x1, y1, x2, y2]
                ciou = iou(box, cgts[cgi][-1])
                ious.append((cgi, ciou))
            maxidx,maxiou = max(ious,key=lambda x: x[1],default=(-1, 0.0))
            if maxiou>= iou_thresh and maxidx != -1:
                cgts.pop(maxidx)
                tp += 1
            else:
                fp += 1
            prec = tp/(tp+fp)
            recall = tp/total_gt
            precisions.append(prec)
            recalls.append(recall)
    
        mrec = [0.0] + recalls + [1.0]
        mpre = [0.0] + precisions + [0.0]
        for i in range(len(mpre)):
            mpre[i] = max(mpre[i:])
        ap = 0
        for i in range(1,len(mrec)):
            if mrec[i] != mrec[i-1]:
                ap += (mrec[i]-mrec[i-1]) * mpre[i]
        aps.append(ap)
    return round(float(np.mean(aps)), 4)
            

    pass
