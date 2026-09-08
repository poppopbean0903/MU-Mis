"""
LoTUS: Large-Scale Machine Unlearning with a Taste of Uncertainty
Integrated into MUMis_pami framework

Original paper: CVPR 2025
"""

import copy
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from .utils import get_metric_scores, evaluate


class UnLearningData(Dataset):
    """
    A custom dataset class that combines forget and retain datasets.
    Returns (x, y, l) where l=1 for forget samples and l=0 for retain samples.
    """
    def __init__(self, forget_data, retain_data):
        super().__init__()
        self.forget_data = forget_data
        self.retain_data = retain_data
        self.forget_len = len(forget_data)
        self.retain_len = len(retain_data)

    def __len__(self):
        return self.retain_len + self.forget_len

    def __getitem__(self, index):
        if index < self.forget_len:
            x, _, y = self.forget_data[index]
            return x, _, y, 1  # l=1 for forget
        else:
            x, _, y = self.retain_data[index - self.forget_len]
            return x, _, y, 0  # l=0 for retain


class GumbelSoftmaxWithTemperature(nn.Module):
    """
    Applies Gumbel-Softmax with temperature scaling.
    """
    def __init__(self):
        super(GumbelSoftmaxWithTemperature, self).__init__()

    def forward(self, logits, tau=1, hard=False):
        if hard:
            return F.one_hot(torch.argmax(logits, dim=-1), num_classes=logits.shape[-1])
        return F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)


class SoftmaxWithTemperature(nn.Module):
    """
    Applies standard Softmax with temperature scaling.
    """
    def __init__(self):
        super(SoftmaxWithTemperature, self).__init__()

    def forward(self, logits, tau=1, hard=False):
        if hard:
            return F.one_hot(torch.argmax(logits, dim=-1), num_classes=logits.shape[-1])
        return F.softmax(logits / tau, dim=-1)


def lotus(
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
    LoTUS: Unlearning via temperature-controlled probability smoothing.
    
    Args:
        model: The model to be unlearned
        unlearning_teacher: The original (teacher) model (frozen)
        retain_train_dl: DataLoader for retain training set
        retain_valid_dl: DataLoader for retain validation set
        forget_train_dl: DataLoader for forget training set
        forget_valid_dl: DataLoader for forget validation set
        valid_dl: DataLoader for test set
        device: cuda or cpu
        **kwargs: Hyperparameters (must be provided via command line)
            - lr: learning rate
            - epochs: number of epochs
            - subset_size: proportion of retain set to use
            - alpha: temperature scaling coefficient
            - weight_decay: weight decay
            - prob_transformer: 'gumbel-softmax' or 'softmax'
            - stop_threshold: early stopping threshold
            - num_classes: number of classes
            - model_name: model architecture name
    
    Returns:
        metrics: Tuple of evaluation metrics
        elapsed_time: Time taken for unlearning
    """
    start_time = time.time()
    
    # Extract hyperparameters (no default values)
    lr = float(kwargs['lr'])
    epochs = int(kwargs['epochs'])
    subset_size = float(kwargs['subset_size'])
    alpha = float(kwargs['alpha'])
    weight_decay = float(kwargs['weight_decay'])
    prob_transformer_type = kwargs['prob_transformer']
    stop_threshold = float(kwargs['stop_threshold'])
    num_classes = kwargs['num_classes']
    
    # Setup probability transformer
    if prob_transformer_type == 'gumbel-softmax':
        prob_transformer = GumbelSoftmaxWithTemperature()
    else:
        prob_transformer = SoftmaxWithTemperature()
    
    # Setup optimizer
    # if kwargs['model_name'] == 'ViT':
    #     optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # else:
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    
    # Freeze teacher model
    teacher = copy.deepcopy(unlearning_teacher)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    
    # Create retain subset
    retain_indices = list(range(len(retain_train_dl.dataset)))
    sample_indices = random.sample(
        population=retain_indices,
        k=int(subset_size * len(retain_train_dl.dataset))
    )
    retain_subset = torch.utils.data.Subset(retain_train_dl.dataset, sample_indices)
    
    # Create combined unlearning dataset
    unlearning_dataset = UnLearningData(
        forget_data=forget_train_dl.dataset,
        retain_data=retain_subset
    )
    
    unlearning_dl = DataLoader(
        unlearning_dataset,
        batch_size=forget_train_dl.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    # Determine if this is class unlearning (full class forgetting)
    # full.py sets is_class_unlearning=True, sub.py sets is_class_unlearning=False, randomset.py sets is_class_unlearning=False
    # If not explicitly set, fallback to checking if forget_class exists
    is_class_unlearning = kwargs.get('is_class_unlearning', kwargs.get('forget_class') is not None)
    
    # Determine if this is random unlearning (randomset.py)
    # For random unlearning, use pretrain TestAcc instead of teacher val acc
    is_random_unlearning = kwargs.get('forget_perc') is not None and not is_class_unlearning
    
    # Get teacher's validation accuracy (reference point)
    # ⚠️ CRITICAL: 
    # - For class unlearning (full): acc_val_teacher should be 0 (target is complete forgetting)
    # - For sub class unlearning: use provided acc_val_teacher (from finetune RetainValidAcc)
    # - For random unlearning: use provided acc_val_teacher (from pretrain TestAcc)
    if is_class_unlearning:
        # Class unlearning: use provided acc_val_teacher (should be 0 for complete forgetting)
        acc_val_teacher = kwargs.get('acc_val_teacher', 0.0)
        print(f"\nStarting LoTUS unlearning (CLASS UNLEARNING mode)...")
        print(f"Target: Complete forgetting (acc_val_teacher={acc_val_teacher}%)")
    elif is_random_unlearning:
        # Random unlearning: use provided acc_val_teacher (should be pretrain TestAcc)
        acc_val_teacher = kwargs.get('acc_val_teacher')
        if acc_val_teacher is None:
            # Fallback: compute from teacher model on test set
            teacher_test_result = evaluate(teacher, valid_dl, device)
            acc_val_teacher = teacher_test_result['Acc']
            print(f"\nStarting LoTUS unlearning (RANDOM UNLEARNING mode)...")
            print(f"Using teacher test accuracy (computed): {acc_val_teacher:.2f}%")
        else:
            acc_val_teacher = float(acc_val_teacher)
            print(f"\nStarting LoTUS unlearning (RANDOM UNLEARNING mode)...")
            print(f"Using provided acc_val_teacher (pretrain TestAcc): {acc_val_teacher:.2f}%")
    else:
        # Sub class unlearning: use provided acc_val_teacher (from finetune RetainValidAcc)
        if 'acc_val_teacher' in kwargs:
            acc_val_teacher = float(kwargs['acc_val_teacher'])
            print(f"\nStarting LoTUS unlearning (SUB CLASS UNLEARNING mode)...")
            print(f"Using provided acc_val_teacher (from finetune RetainValidAcc): {acc_val_teacher:.2f}%")
        else:
            # Fallback: compute from teacher model
            teacher_val_result = evaluate(teacher, valid_dl, device)
            acc_val_teacher = teacher_val_result['Acc']
            print(f"\nStarting LoTUS unlearning (SUB CLASS UNLEARNING mode)...")
            print(f"Teacher val accuracy (computed from original model): {acc_val_teacher:.2f}%")
    
    print(f"Subset size: {subset_size:.2%} of retain set")
    print(f"Alpha: {alpha}, Epochs: {epochs}, Stop threshold: {stop_threshold}")
    acc_val_teacher = float(acc_val_teacher)
    
    # Unlearning loop
    for epoch in range(epochs):
        model.eval()
        forget_result = evaluate(model, forget_valid_dl, device)
        acc_forget = forget_result['Acc']
        
        # Compute accuracy difference for temperature calculation
        # ⚠️ CRITICAL: acc_diff should NOT be divided by 100!
        # Original LoTUS uses accuracy in [0, 100] range directly
        acc_diff = acc_forget - acc_val_teacher
        
        # Early stopping logic (consistent with original LoTUS paper)
        # Stop condition: acc_diff <= -0.01 (i.e., acc_forget <= acc_val_teacher - 0.01)
        # This applies to all unlearning modes (class, sub class, random)
        if acc_diff <= stop_threshold:  # stop_threshold = -0.01
            print(f"Early stopping at epoch {epoch}: acc_diff={acc_diff:.4f}% <= {stop_threshold} (acc_forget={acc_forget:.2f}% <= acc_val_teacher={acc_val_teacher:.2f}% - 0.01)")
            break
        
        # Compute temperature
        # ⚠️ CRITICAL: Use acc_diff directly (not divided by 100)
        # When acc_diff < 0, temperature will be very small (close to 0.1)
        # This is expected - we want weak forgetting when already below target
        temperature = torch.tensor(np.exp(alpha * acc_diff), device=device)
        # Clip temperature to reasonable range for numerical stability
        temperature = torch.clamp(temperature, min=0.1, max=100.0)
        
        # Training phase
        model.train()
        epoch_loss = 0
        num_batches = 0
        
        for batch in tqdm(unlearning_dl, desc=f"Epoch {epoch+1}/{epochs}"):
            if len(batch) == 4:
                x, _, y, l = batch
            else:
                continue
                
            x = x.to(device, non_blocking=True)
            l = l.to(device, non_blocking=True)
            
            # Get teacher logits
            with torch.no_grad():
                teacher_logits = teacher(x)
            
            # Get student logits
            student_logits = model(x)
            
            # Compute unlearning loss
            loss = compute_unlearning_loss(
                student_logits, 
                l, 
                teacher_logits,
                temperature,
                prob_transformer
            )
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches if num_batches > 0 else 0
        
        # Evaluate
        model.eval()
        retain_result = evaluate(model, retain_valid_dl, device)
        forget_result = evaluate(model, forget_valid_dl, device)
        test_result = evaluate(model, valid_dl, device)
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f} | Temp: {temperature:.4f} | "
              f"Acc_diff: {acc_diff:.4f} | FVA: {forget_result['Acc']:.2f}% | "
              f"RVA: {retain_result['Acc']:.2f}% | Test: {test_result['Acc']:.2f}%")
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print(f"\nLoTUS unlearning completed in {elapsed_time:.2f} seconds")
    
    # Return metrics
    return get_metric_scores(
        model,
        unlearning_teacher,
        retain_train_dl,
        retain_valid_dl,
        forget_train_dl,
        forget_valid_dl,
        valid_dl,
        device,
    ), elapsed_time


def compute_unlearning_loss(student_logits, l, teacher_logits, temperature, prob_transformer):
    """
    Compute the LoTUS unlearning loss.
    
    For forget samples (l=1): Use soft (smoothed) teacher distribution
    For retain samples (l=0): Use hard (one-hot) teacher distribution
    
    Args:
        student_logits: Logits from student model
        l: Binary flag (1=forget, 0=retain)
        teacher_logits: Logits from teacher model
        temperature: Temperature for softmax
        prob_transformer: GumbelSoftmax or Softmax module
    
    Returns:
        Mean unlearning loss
    """
    l = l.unsqueeze(1).float()
    
    # Hard targets (one-hot)
    hard_teacher = prob_transformer(teacher_logits, tau=1.0, hard=True).float()
    
    # Soft targets (smoothed with temperature)
    soft_teacher = prob_transformer(teacher_logits, tau=temperature, hard=False)
    
    # Combine: forget samples get soft targets, retain samples get hard targets
    teacher_dist = l * soft_teacher + (1 - l) * hard_teacher
    
    # Student log probabilities
    log_student = F.log_softmax(student_logits, dim=1)
    
    # Cross-entropy loss
    loss = -torch.sum(teacher_dist * log_student, dim=1)
    
    return loss.mean()

