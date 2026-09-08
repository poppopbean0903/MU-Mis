import os
import time
import copy
import math
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from itertools import zip_longest
try:
    import cvxpy as cp
except ImportError:
    print("Warning: cvxpy not installed. MUNBa requires cvxpy. Install with: pip install cvxpy")
    cp = None

from .utils import evaluate, get_metric_scores


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization optimizer"""
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)  # climb to the local maximum "w + e(w)"

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]  # get back to "w" from "w + e(w)"

        self.base_optimizer.step()  # do the actual "sharpness-aware" update

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "Sharpness Aware Minimization requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)  # the closure should do a full forward-backward pass

        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
                    torch.stack([
                        ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                        for group in self.param_groups for p in group["params"]
                        if p.grad is not None
                    ]),
                    p=2
               )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def l1_regularization(model):
    """Compute L1 regularization term"""
    params_vec = []
    for param in model.parameters():
        params_vec.append(param.view(-1))
    return torch.linalg.norm(torch.cat(params_vec), ord=1)


def accuracy(outputs, labels):
    """Compute accuracy"""
    _, preds = torch.max(outputs, dim=1)
    return torch.tensor(torch.sum(preds == labels).item() / len(preds)) * 100


def munba(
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
    """
    MUNBa (Multi-Objective Unlearning via Bargaining) algorithm.
    
    Args:
        model: The neural network model
        unlearning_teacher: Teacher model (not used in MUNBa)
        retain_train_dl: Retain training dataloader
        retain_valid_dl: Retain validation dataloader
        forget_train_dl: Forget training dataloader
        forget_valid_dl: Forget validation dataloader
        valid_dl: Test dataloader
        device: Device to run on
        **kwargs: Additional hyperparameters:
            - lr: Learning rate (default: 0.1)
            - epochs: Number of epochs (default: 10)
            - decreasing_lr: Learning rate decay milestones, comma-separated (default: "30,60")
            - sam: Use SAM optimizer (default: False)
            - with_l1: Use L1 regularization (default: False)
            - alpha: L1 regularization coefficient (default: 0.01)
            - momentum: SGD momentum (default: 0.9)
            - weight_decay: Weight decay (default: 5e-4)
            - print_freq: Print frequency (default: 100)
            - num_classes: Number of classes
            - batch_size: Batch size
    """
    if cp is None:
        raise ImportError("cvxpy is required for MUNBa. Install with: pip install cvxpy")
    
    start = time.time()
    model.train()
    
    # Get hyperparameters from kwargs
    lr = kwargs.get('lr', 0.1)
    epochs = kwargs.get('epochs', 10)
    decreasing_lr_str = kwargs.get('decreasing_lr', '30,60')
    
    # Handle boolean parameters (can be string "true"/"false" or boolean)
    sam_val = kwargs.get('sam', False)
    if isinstance(sam_val, str):
        use_sam = sam_val.lower() in ['true', '1', 'yes']
    else:
        use_sam = bool(sam_val)
    
    with_l1_val = kwargs.get('with_l1', False)
    if isinstance(with_l1_val, str):
        with_l1 = with_l1_val.lower() in ['true', '1', 'yes']
    else:
        with_l1 = bool(with_l1_val)
    
    alpha = float(kwargs.get('alpha', 0.01))
    momentum = float(kwargs.get('momentum', 0.9))
    weight_decay = float(kwargs.get('weight_decay', 5e-4))
    print_freq = int(kwargs.get('print_freq', 100))
    num_classes = int(kwargs.get('num_classes', 10))
    
    # Parse decreasing_lr milestones
    decreasing_lr = list(map(int, decreasing_lr_str.split(",")))
    
    # Initialize convex optimization problem (bargaining game)
    n_tasks = 2  # K: retain task and forget task
    init_gtg = np.eye(n_tasks)
    G_param = cp.Parameter(shape=(n_tasks, n_tasks), value=init_gtg)
    normalization_factor_param = cp.Parameter(shape=(1,), value=np.array([1.0]))
    alpha_param = cp.Variable(shape=(n_tasks,), nonneg=True)
    prvs_alpha = np.ones(n_tasks, dtype=np.float32)
    prvs_alpha_param = cp.Parameter(shape=(n_tasks,), value=prvs_alpha)
    
    # First-order approximation of Phi_alpha using Phi_alpha_(tao)
    G_prvs_alpha = G_param @ prvs_alpha_param
    prvs_phi_tag = 1 / prvs_alpha_param + (1 / G_prvs_alpha) @ G_param
    phi_alpha = prvs_phi_tag @ (alpha_param - prvs_alpha_param)
    
    # Beta(alpha)
    G_alpha = G_param @ alpha_param
    
    # Constraint: For any i, Phi_i_alpha >= 0
    constraint = []
    for i in range(n_tasks):
        constraint.append(
            -cp.log(alpha_param[i] * normalization_factor_param)
            - cp.log(G_alpha[i])
            <= 0
        )
    
    # Objective: Minimize sum(Phi_alpha) + Phi_alpha / normalization_factor_param
    obj = cp.Minimize(
        cp.sum(G_alpha) + phi_alpha / normalization_factor_param
    )
    prob = cp.Problem(obj, constraint)
    print("Convex optimization problem initialized.")
    
    # Setup optimizer
    if not use_sam:
        optimizer = torch.optim.SGD(
            model.parameters(), lr,
            momentum=momentum, weight_decay=weight_decay,
        )
    else:
        optimizer = SAM(
            filter(lambda p: p.requires_grad, model.parameters()),
            torch.optim.SGD, rho=0.05, adaptive=False,
            lr=lr, momentum=momentum, weight_decay=5e-4
        )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=decreasing_lr, gamma=0.1)
    
    losses = AverageMeter()
    top1 = AverageMeter()
    top1_u = AverageMeter()
    loader_len = max(len(forget_train_dl), len(retain_train_dl))
    
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        print(f"Epoch #{epoch}, Learning rate: {optimizer.state_dict()['param_groups'][0]['lr']}")
        
        i = 0
        batch_start = time.time()
        
        for data_r, data_u in zip_longest(retain_train_dl, forget_train_dl, fillvalue=None):
            i += 1
            if (data_r is None) and (data_u is None):
                break
            elif (data_u is None) and (data_r is not None):
                # Only retain data available
                images_r, _, targets_r = data_r
                images_r, targets_r = images_r.to(device), targets_r.to(device)
                
                optimizer.zero_grad()
                output_r = model(images_r)
                loss = criterion(output_r, targets_r)
                
                if with_l1:
                    current_alpha = alpha * (1 - epoch / epochs)
                    loss = loss + current_alpha * l1_regularization(model)
                
                loss.backward()
                optimizer.step()
                
                # Measure accuracy and record loss
                with torch.no_grad():
                    output_r = output_r.float()
                    loss = loss.float()
                    prec_r = accuracy(output_r.data, targets_r)
                    losses.update(loss.item(), images_r.size(0))
                    top1.update(prec_r.item(), images_r.size(0))
                    torch.cuda.empty_cache()
                    gc.collect()
                
                if (i + 1) % 10 == 0:
                    print(f'Batch: {i+1:4d}, prec_r: {top1.val:.3f} ({top1.avg:.3f}), loss: {loss:.4f}')
            
            else:
                # Both retain and forget data available
                images_r, _, targets_r = data_r
                images_u, _, targets_u = data_u
                images_r, targets_r = images_r.to(device), targets_r.to(device)
                images_u, targets_u = images_u.to(device), targets_u.to(device)
                
                # Assign random labels to forget samples
                targets_u_rl = torch.randint(0, num_classes, targets_u.shape, device=device)
                
                optimizer.zero_grad()
                output_r = model(images_r)
                output_u = model(images_u)
                loss_r = criterion(output_r, targets_r)
                loss_u = criterion(output_u, targets_u_rl)
                
                # Compute gradient for each task
                grads = {}
                for task, loss in zip([0, 1], [loss_r, loss_u]):
                    optimizer.zero_grad()
                    grad = torch.autograd.grad(loss, model.parameters(), retain_graph=True)
                    grads[task] = torch.cat([torch.flatten(g.detach()) for g in grad])
                
                # Closed-form solution for alpha
                g1 = torch.dot(grads[0], grads[0])
                g2 = torch.dot(grads[0], grads[1])
                g3 = torch.dot(grads[1], grads[1])
                prvs_alpha[0] = torch.sqrt((g1*g3 - g2*torch.sqrt(g1*g3)) / (g1*g1*g3 - g1*g2*g2 + 1e-8)).item()
                prvs_alpha[1] = ((1 - g1 * prvs_alpha[0] * prvs_alpha[0]) / (g2*prvs_alpha[0] + 1e-8)).item()
                
                if (i + 1) % 10 == 0:
                    print(f'prvs_alpha: {prvs_alpha}')
                
                if prvs_alpha[0] > 0 and prvs_alpha[1] > 0:  # Bargaining succeeded
                    loss = loss_r * prvs_alpha[0] + loss_u * prvs_alpha[1]
                else:
                    # Fallback
                    loss = loss_r + 0.1 * loss_u
                    prvs_alpha[0] = 1.0
                    prvs_alpha[1] = 0.1
                
                if with_l1:
                    current_alpha = alpha * (1 - epoch / epochs)
                    loss = loss + current_alpha * l1_regularization(model)
                
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                # Measure accuracy and record loss
                with torch.no_grad():
                    output_r = output_r.float()
                    output_u = output_u.float()
                    loss = loss.float()
                    prec_r = accuracy(output_r.data, targets_r)
                    prec_u = accuracy(output_u.data, targets_u)
                    losses.update(loss.item(), images_r.size(0) + images_u.size(0))
                    top1.update(prec_r.item(), images_r.size(0))
                    top1_u.update(prec_u.item(), images_u.size(0))
                    torch.cuda.empty_cache()
                    gc.collect()
                
                if (i + 1) % 10 == 0:
                    print(f'Batch: {i+1:4d}, prec_u: {top1_u.val:.3f} ({top1_u.avg:.3f}), loss_u: {loss_u:.4f}, loss_r: {loss_r:.4f}')
            
            if (i + 1) % print_freq == 0:
                batch_end = time.time()
                print('Epoch: [{0}][{1}/{2}]\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Accuracy {top1.val:.3f} ({top1.avg:.3f})\t'
                      'Time {3:.2f}'.format(
                          epoch, i, loader_len, batch_end-batch_start, loss=losses, top1=top1))
                batch_start = time.time()
        
        scheduler.step()
        print(f"One epoch duration: {time.time() - epoch_start:.2f}s")
    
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
    ), end - start

