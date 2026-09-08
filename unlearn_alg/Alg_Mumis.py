import os
import time
import random
import torch 
import torch.optim
from tqdm import tqdm
from .utils import evaluate,get_metric_scores


def _resolve_confuse_k(confuse_k, forget_perc=None):
    """c' selection. Random subset defaults to k=+1; full/sub-class defaults to random k."""
    if confuse_k is None:
        return '1' if forget_perc is not None else 'random'
    confuse_k = str(confuse_k).strip().lower()
    if confuse_k in ('random', 'rand', ''):
        return 'random'
    if confuse_k in ('-1', 'minus_one', 'm1'):
        return '-1'
    if confuse_k in ('1', '+1', 'plus_one', 'p1'):
        return '1'
    raise ValueError(f"Unknown confuse_k={confuse_k!r}; use random, -1, or 1")


def _confusing_class(target, ncls, confuse_k_mode):
    if confuse_k_mode == '-1':
        return (int(target) - 1) % ncls
    if confuse_k_mode == '1':
        return (int(target) + 1) % ncls
    k = random.randint(1, ncls - 1)
    return (int(target) + k) % ncls


def mumis(
    model,
    unlearning_teacher,
    retain_train_dl,
    retain_valid_dl,
    forget_train_dl,
    forget_valid_dl,
    valid_dl,
    device,
    **kwargs
):  
    start = time.time()
    model.eval()
    if kwargs['model_name'] =='ViT':
        optimizer = torch.optim.Adam(model.parameters(), kwargs['lr'], weight_decay=5e-4) 
        # scheduler =  torch.optim.lr_scheduler.CosineAnnealingLR(optimizer = optimizer, T_max =  kwargs['epochs'] * len(forget_train_dl) ) 
    else:    
        optimizer = torch.optim.SGD(model.parameters(), kwargs['lr']) 
        if 'decay' in kwargs.keys(): 
            milestones = [int(kwargs['decay']), ]
            scheduler =  torch.optim.lr_scheduler.MultiStepLR(optimizer = optimizer,milestones=milestones, gamma=0.1) 
    if 'mask' in kwargs.keys():
        model_name =  kwargs['model_name']
        dataset = kwargs['dataset']
        forget_class = kwargs['forget_class']
        save_dir = f'tmp_save/salun_mask/fullclass-{model_name}-{dataset}-{forget_class}'
        mask = torch.load(os.path.join(save_dir, f"threshold-{kwargs['mask']}.pt"))

        
    init_fcp = 0
    least_fcp = 999999
    stop_threshold = float(kwargs['stop_threshold'])
    if 'weight' in kwargs.keys(): weight = float(kwargs['weight'])
    else: weight = 1
    
    # Get norm type from kwargs, default to 'fro'
    norm_type = kwargs.get('norm_type', 'fro')
    confuse_k_mode = _resolve_confuse_k(kwargs.get('confuse_k'), kwargs.get('forget_perc'))
    
    for epoch in range(kwargs['epochs']):
        avg_loss, avg_fc, avg_fcp =0, 0, 0
        iters = 0 
        for batch in tqdm(forget_train_dl):
            loss, fc, fcp = sensitivity_gap(
                model, batch, kwargs['num_classes'],
                weight=weight, norm_type=norm_type, confuse_k_mode=confuse_k_mode,
            )
            avg_loss += loss.item()
            avg_fc += fc
            avg_fcp += fcp
            loss.backward()
            if 'mask' in kwargs.keys():
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        param.grad *= mask[name.replace('module.', '')]
            optimizer.step()
            optimizer.zero_grad()
            # if kwargs['model_name'] =='ViT': scheduler.step()
            if (fcp > least_fcp and fcp > stop_threshold * init_fcp ) : continue
            iters += 1
        if 'decay' in kwargs.keys():  scheduler.step()
        if iters == 0 : break
        avg_loss /= iters
        avg_fc /= iters
        avg_fcp /= iters
        if epoch == 0: init_fcp = avg_fcp
        if avg_fcp < least_fcp: least_fcp = avg_fcp
        # forget_train, forget_val, retain_train, retain_val = evaluate(model, forget_train_dl, device),evaluate(model, forget_valid_dl, device),evaluate(model, retain_train_dl, device),evaluate(model, retain_valid_dl, device)
        forget_train, forget_val, retain_train, retain_val = {'Acc':0.0,},evaluate(model, forget_valid_dl, device),{'Acc':0.0,},evaluate(model, retain_valid_dl, device)
        print(f"Epoch [{epoch}] |confuse_k:{confuse_k_mode} |norm:{norm_type} |fc:{avg_fc:.3f} |fcp:{avg_fcp:.3f} |fcp Ratio :{avg_fcp/init_fcp:.2f} |MUMIS Loss:{avg_loss:.3f} | FTA:{forget_train['Acc']:.3f} | FVA:{forget_val['Acc']:.3f}| RTA:{retain_train['Acc']:.3f}| RVA:{retain_val['Acc']:.3f}")
        if (avg_fcp > least_fcp and avg_fcp > stop_threshold * init_fcp ) : break
            
    end = time.time()
    return get_metric_scores(
        model,
        unlearning_teacher,
        retain_train_dl,
        retain_valid_dl,
        forget_train_dl,
        forget_valid_dl,
        valid_dl,
        device,
    ), end-start
    
def sensitivity_gap(model, batch, ncls, weight=1, norm_type='fro', confuse_k_mode='random', device='cuda'):
    """
    Calculate sensitivity gap with specified norm type.
    
    Args:
        model: Neural network model
        batch: Input batch (images, _, targets)
        ncls: Number of classes
        weight: Weight for the correct class term
        norm_type: Type of norm to use
            - 'fro': Frobenius norm (default)
            - 1: L1 norm (sum of absolute values)
            - 2: L2 norm
            - float('inf'): L-infinity norm (max absolute value)
            - 'nuc': nuclear norm (matrix case)
        confuse_k_mode: How to pick confusing class c'
            - 'random': k ~ U[1, ncls-1] (default)
            - '-1': c' = (y - 1) % ncls
            - '1': c' = (y + 1) % ncls
        device: Device to run on
    
    Returns:
        unlearn_loss: The loss value
        fc: Norm of correct class gradient
        fcp: Norm of confusing class gradient
    """
    images, _, targets = batch
    images, targets = images.to(device), targets.to(device)
    images.requires_grad = True

    out = model(images)
    logitc = 0
    logitcp = 0

    for i in range(images.size(0)):
        target_cls = _confusing_class(targets[i], ncls, confuse_k_mode)
        logitcp += out[i, target_cls]
        logitc += out[i, targets[i]]

    c_input = torch.autograd.grad(logitc, images, retain_graph=True,create_graph= True)[0]
    cp_input = torch.autograd.grad(logitcp, images, retain_graph=True,create_graph= True)[0]
    
    # Convert norm_type to appropriate format
    if norm_type == 'inf':
        norm_p = float('inf')
    elif norm_type == '-inf':
        norm_p = -float('inf')
    elif norm_type in ['fro', 'nuc']:
        norm_p = norm_type
    else:
        norm_p = float(norm_type)  # Convert string numbers to float
    

    fc_norm = torch.norm(c_input, p=norm_p)
    fcp_norm = torch.norm(cp_input, p=norm_p)
    
    unlearn_loss =  weight * fc_norm**2 - fcp_norm**2
    # unlearn_loss = (fc_norm-fcp_norm.detach())**2

    return unlearn_loss/images.size(0), fc_norm**2/images.size(0), fcp_norm**2/images.size(0)
