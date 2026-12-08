import torch

def accumulated_step(model, micro_batches, optimizer, criterion):
    # TODO: zero grads, accumulate over micro-batches with proper scaling, step once, return mean loss
    
    model.train()
    optimizer.zero_grad()
    totalloss=0
    num_batches = len(micro_batches)
    for (x,y) in micro_batches:
        logit = model(x)
        loss = criterion(logit,y)
        scaleloss = loss/num_batches
        scaleloss.backward()
        totalloss += scaleloss.detach().float().item()
    optimizer.step()
    return totalloss
        

    pass
