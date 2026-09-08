"""
MIA (Membership Inference Attack) utilities for machine unlearning evaluation.

This module provides multiple MIA implementations:
1. Entropy-based MIA: Uses entropy of softmax predictions (simple, fast)
2. Loss-based MIA (SCRUB-style): Uses cross-entropy loss as feature
3. LiRA (Likelihood Ratio Attack): State-of-the-art, requires shadow models

=== Comparison of MIA Methods ===

| Method       | Signal                | Shadow Models | Attack Strength | Speed |
|--------------|----------------------|---------------|-----------------|-------|
| Entropy      | -sum(p*log(p))       | No            | Weak            | Fast  |
| Loss (SCRUB) | CrossEntropyLoss     | No            | Medium          | Fast  |
| LiRA         | log(p_true/p_wrong)  | Yes (4-16)    | Strong (SOTA)   | Slow  |

Key insight: Lower entropy/loss indicates higher model confidence, which may
indicate membership (the model has "memorized" the sample).
"""

import os
import random
import torch
import numpy as np
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.metrics import accuracy_score

# Import LiRA MIA module
try:
    from .lira_mia import (
        LiRAMIA,
        LiRAEvaluator,
        get_lira_membership_attack_prob,
        get_lira_metric_scores,
    )
    LIRA_AVAILABLE = True
except ImportError:
    LIRA_AVAILABLE = False


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_checkpoint(model, path, required=True):
    if os.path.exists(path):
        model.load_state_dict(torch_load(path, map_location="cpu"))
        return True
    msg = f"Checkpoint not found: {path}"
    if required:
        raise FileNotFoundError(
            msg + "\nPlace pretrained weights in ckp/ (see README) or run scripts/train_pretrained.sh"
        )
    print(f"WARN: {msg}; using random initialization.")
    return False


def accuracy(outputs, labels):
    _, preds = torch.max(outputs, dim=1)
    return torch.tensor(torch.sum(preds == labels).item() / len(preds)) * 100


def validation_step(model, batch, device):
    images, labels, clabels = batch
    images, clabels = images.to(device), clabels.to(device)
    out = model(images)  # Generate predictions
    loss = F.cross_entropy(out, clabels)  # Calculate loss
    acc = accuracy(out, clabels)  # Calculate accuracy
    return {"Loss": loss.detach(), "Acc": acc}


def validation_epoch_end(model, outputs):
    batch_losses = [x["Loss"] for x in outputs]
    epoch_loss = torch.stack(batch_losses).mean()  # Combine losses
    batch_accs = [x["Acc"] for x in outputs]
    epoch_acc = torch.stack(batch_accs).mean()  # Combine accuracies
    return {"Loss": epoch_loss.item(), "Acc": epoch_acc.item()}


@torch.no_grad()
def evaluate(model, val_loader, device):
    model.eval()
    outputs = [validation_step(model, batch, device) for batch in val_loader]
    return validation_epoch_end(model, outputs)


def entropy(p, dim=-1, keepdim=False):
    """
    Compute entropy of probability distribution.
    
    Entropy = -sum(p * log(p))
    Higher entropy -> more uncertain prediction -> likely non-member
    Lower entropy -> more confident prediction -> likely member
    """
    return -torch.where(p > 0, p * p.log(), p.new([0.0])).sum(dim=dim, keepdim=keepdim)


def collect_prob(data_loader, model):
    """Collect softmax probabilities from model predictions."""
    model.eval()
    prob = []
    with torch.no_grad():
        for batch in data_loader:
            batch = [tensor.to(next(model.parameters()).device) for tensor in batch]
            data, _, target = batch
            output = model(data)
            prob.append(F.softmax(output, dim=-1).data)
    return torch.cat(prob)


# =============================================================================
# SCRUB-style Loss-based MIA (from SCRUB paper)
# https://github.com/google-research/google-research/blob/master/learn_to_forget/membership_inference.py
# =============================================================================

def collect_losses(data_loader, model, device=None):
    """
    Collect per-sample cross-entropy losses.
    
    This is the SCRUB-style MIA feature. Lower loss indicates the model
    has seen and memorized the sample during training.
    
    Args:
        data_loader: DataLoader with samples
        model: Model to evaluate
        device: Device to use (inferred from model if None)
        
    Returns:
        List of per-sample losses
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    
    criterion = torch.nn.CrossEntropyLoss(reduction='none')
    losses = []
    
    with torch.no_grad():
        for batch in data_loader:
            # Handle both (data, target) and (data, labels, clabels) formats
            if len(batch) == 2:
                data, target = batch
            else:
                data, _, target = batch
            
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            losses.extend(loss.cpu().numpy().tolist())
    
    return losses


def _scrub_mia_score(y_true, y_pred):
    """Custom scoring function for SCRUB MIA cross-validation."""
    return accuracy_score(y_true, y_pred)


def evaluate_attack_model(sample_loss, members, n_splits=5, random_state=None):
    """
    Evaluate membership inference attack using cross-validation.
    
    From SCRUB paper: trains a logistic regression classifier to distinguish
    members (training data) from non-members (test data) based on loss values.
    
    Args:
        sample_loss: Array of loss values (n_samples, 1)
        members: Array of membership labels (1=member, 0=non-member)
        n_splits: Number of cross-validation splits
        random_state: Random seed for reproducibility
        
    Returns:
        Array of cross-validation scores
    """
    unique_members = np.unique(members)
    if not np.all(unique_members == np.array([0, 1])):
        raise ValueError("members should only have 0 and 1s")
    
    attack_model = LogisticRegression()
    cv = StratifiedShuffleSplit(n_splits=n_splits, random_state=random_state)
    
    return cross_val_score(attack_model, sample_loss, members, cv=cv, scoring='accuracy')


def scrub_membership_inference_attack(model, test_loader, forget_loader, 
                                      device=None, seed=42, n_splits=5):
    """
    SCRUB-style membership inference attack using loss values.
    
    This attack tries to distinguish forget set samples (members) from 
    test set samples (non-members) based on their loss values.
    
    For successful unlearning: attack accuracy should be ~50% (random guessing),
    indicating forget samples are indistinguishable from test samples.
    
    Args:
        model: Model to attack
        test_loader: DataLoader for test set (non-members)
        forget_loader: DataLoader for forget set (to-be-distinguished members)
        device: Device to use
        seed: Random seed
        n_splits: Number of cross-validation splits
        
    Returns:
        dict with 'mean' (mean accuracy), 'std' (std), and 'scores' (all CV scores)
    """
    if device is None:
        device = next(model.parameters()).device
    
    np.random.seed(seed)
    random.seed(seed)
    
    # Collect losses
    test_losses = collect_losses(test_loader, model, device)
    forget_losses = collect_losses(forget_loader, model, device)
    
    # Balance the datasets
    if len(forget_losses) > len(test_losses):
        forget_losses = list(random.sample(forget_losses, len(test_losses)))
    elif len(test_losses) > len(forget_losses):
        test_losses = list(random.sample(test_losses, len(forget_losses)))
    
    # Prepare features and labels
    # test = 0 (non-member), forget = 1 (member)
    test_labels = [0] * len(test_losses)
    forget_labels = [1] * len(forget_losses)
    
    features = np.array(test_losses + forget_losses).reshape(-1, 1)
    labels = np.array(test_labels + forget_labels)
    
    # Clip extreme values for numerical stability
    features = np.clip(features, -100, 100)
    
    # Evaluate attack model
    scores = evaluate_attack_model(features, labels, n_splits=n_splits, random_state=seed)
    
    return {
        'mean': np.mean(scores),
        'std': np.std(scores),
        'scores': scores,
    }


def get_scrub_membership_attack_prob(retain_loader, forget_loader, test_loader, 
                                     model, device=None, seed=42):
    """
    Get SCRUB-style membership attack probability.
    
    Drop-in replacement for get_membership_attack_prob with mia_type='scrub'.
    
    Args:
        retain_loader: DataLoader for retain set (unused, for API compatibility)
        forget_loader: DataLoader for forget set
        test_loader: DataLoader for test set
        model: Model to attack
        device: Device to use
        seed: Random seed
        
    Returns:
        float: Mean attack accuracy (lower is better for unlearning, 0.5 is ideal)
    """
    result = scrub_membership_inference_attack(
        model, test_loader, forget_loader, device=device, seed=seed
    )
    return result['mean']

# =============================================================================
# Entropy-based MIA
# https://arxiv.org/abs/2205.08096
# =============================================================================

def get_membership_attack_data(retain_loader, forget_loader, test_loader, model):
    """
    Prepare data for entropy-based membership inference attack.
    
    Uses entropy of softmax predictions as the distinguishing feature.
    Trains classifier on retain (member) vs test (non-member), then
    tests whether forget samples are classified as members.
    
    Args:
        retain_loader: DataLoader for retain set (known members)
        forget_loader: DataLoader for forget set (samples to test)
        test_loader: DataLoader for test set (known non-members)
        model: Model to attack
        
    Returns:
        X_f, Y_f: Features and labels for forget set
        X_r, Y_r: Features and labels for training (retain + test)
    """
    retain_prob = collect_prob(retain_loader, model)
    forget_prob = collect_prob(forget_loader, model)
    test_prob = collect_prob(test_loader, model)

    X_r = (
        torch.cat([entropy(retain_prob), entropy(test_prob)])
        .cpu()
        .numpy()
        .reshape(-1, 1)
    )
    Y_r = np.concatenate([np.ones(len(retain_prob)), np.zeros(len(test_prob))])

    X_f = entropy(forget_prob).cpu().numpy().reshape(-1, 1)
    Y_f = np.concatenate([np.ones(len(forget_prob))])
    return X_f, Y_f, X_r, Y_r


def get_entropy_membership_attack_prob(retain_loader, forget_loader, test_loader, model):
    """
    Entropy-based membership inference attack.
    
    Returns:
        float: Fraction of forget samples classified as members
               (lower is better for unlearning, 0 is ideal)
    """
    X_f, Y_f, X_r, Y_r = get_membership_attack_data(
        retain_loader, forget_loader, test_loader, model
    )
    clf = LogisticRegression(class_weight="balanced", solver="lbfgs")
    clf.fit(X_r, Y_r)
    results = clf.predict(X_f)
    return results.mean()


# =============================================================================
# Unified MIA Interface
# =============================================================================

def get_membership_attack_prob(retain_loader, forget_loader, test_loader, model, 
                                mia_type='entropy', shadow_models=None, 
                                num_shadow_models=4, device='cuda', seed=42):
    """
    Compute membership attack probability using specified MIA method.
    
    This is the main interface for membership inference attacks.
    
    Args:
        retain_loader: DataLoader for retain set
        forget_loader: DataLoader for forget set
        test_loader: DataLoader for test set
        model: The model to attack
        mia_type: Type of MIA:
            - 'entropy': Entropy-based (fast, simple, weak)
            - 'scrub' or 'loss': Loss-based from SCRUB paper (fast, medium)
            - 'lira': LiRA attack (slow, requires shadow models, strong)
        shadow_models: Pre-trained shadow models for LiRA (optional)
        num_shadow_models: Number of shadow models for LiRA
        device: Device to use for LiRA
        seed: Random seed for SCRUB MIA
        
    Returns:
        float: Membership attack success rate
               - For 'entropy': fraction classified as members (0 is ideal)
               - For 'scrub'/'loss': attack accuracy (0.5 is ideal)
               - For 'lira': fraction classified as members (0.5 is ideal)
    """
    if mia_type == 'lira':
        if not LIRA_AVAILABLE:
            raise ImportError(
                "LiRA MIA not available. Make sure lira_mia.py is in the same directory."
            )
        return get_lira_membership_attack_prob(
            retain_loader, forget_loader, test_loader, model,
            shadow_models=shadow_models,
            num_shadow_models=num_shadow_models,
            device=device,
        )
    
    if mia_type in ['scrub', 'loss']:
        return get_scrub_membership_attack_prob(
            retain_loader, forget_loader, test_loader, model,
            device=device, seed=seed,
        )
    
    # Default: entropy-based MIA
    return get_entropy_membership_attack_prob(
        retain_loader, forget_loader, test_loader, model
    )


# =============================================================================
# Comprehensive Metric Functions
# =============================================================================

def get_metric_scores(
    model,
    unlearning_teacher,
    retain_train_dl,
    retain_valid_dl,
    forget_train_dl,
    forget_valid_dl,
    valid_dl,
    device,
    forgotten_train_dl=None,
    forgotten_valid_dl=None,
    mia_type='entropy',
    shadow_models=None,
    num_shadow_models=4,
    seed=42,
):
    """
    Compute metrics for unlearning evaluation.
    
    Args:
        model: The unlearned model
        unlearning_teacher: Teacher model (may be None)
        retain_train_dl: Retain training data loader
        retain_valid_dl: Retain validation data loader
        forget_train_dl: Forget training data loader
        forget_valid_dl: Forget validation data loader
        valid_dl: Test/validation data loader
        device: Device to use
        forgotten_train_dl: Previously forgotten training data (for sequential)
        forgotten_valid_dl: Previously forgotten validation data (for sequential)
        mia_type: Type of MIA - 'entropy' (default), 'scrub'/'loss', or 'lira'
        shadow_models: Pre-trained shadow models for LiRA
        num_shadow_models: Number of shadow models for LiRA
        seed: Random seed for SCRUB MIA
        
    Returns:
        Tuple of metrics
    """
    test_acc = evaluate(model, valid_dl, device)
    forget_valid = evaluate(model, forget_valid_dl, device)
    retain_valid = evaluate(model, retain_valid_dl, device)
    forget_train = evaluate(model, forget_train_dl, device)
    retain_train = evaluate(model, retain_train_dl, device)
    
    mia = get_membership_attack_prob(
        retain_train_dl, forget_train_dl, valid_dl, model,
        mia_type=mia_type,
        shadow_models=shadow_models,
        num_shadow_models=num_shadow_models,
        device=device,
        seed=seed,
    )
    
    if forgotten_train_dl:
        forgotten_train_acc = evaluate(model, forgotten_train_dl, device)
        forgotten_valid_acc = evaluate(model, forgotten_valid_dl, device)
        return (retain_train['Acc'], retain_valid['Acc'], forget_train['Acc'], 
                forget_valid['Acc'], test_acc['Acc'], mia, 
                forgotten_train_acc["Acc"], forgotten_valid_acc["Acc"])
    else:
        return (retain_train['Acc'], retain_valid['Acc'], forget_train['Acc'], 
                forget_valid['Acc'], test_acc['Acc'], mia)


def get_all_mia_scores(
    model,
    retain_train_dl,
    forget_train_dl,
    valid_dl,
    device,
    shadow_models=None,
    num_shadow_models=4,
    seed=42,
    include_lira=False,
):
    """
    Compute all available MIA scores for comprehensive evaluation.
    
    This function runs both entropy-based and SCRUB loss-based MIA,
    and optionally LiRA if shadow models are available.
    
    Args:
        model: The model to attack
        retain_train_dl: Retain training data loader
        forget_train_dl: Forget training data loader
        valid_dl: Test/validation data loader
        device: Device to use
        shadow_models: Pre-trained shadow models for LiRA
        num_shadow_models: Number of shadow models for LiRA
        seed: Random seed
        include_lira: Whether to include LiRA (requires shadow models)
        
    Returns:
        dict with MIA scores:
            - 'entropy': Entropy-based MIA score
            - 'scrub': SCRUB loss-based MIA score (dict with mean, std, scores)
            - 'lira': LiRA score (if include_lira=True)
    """
    results = {}
    
    # Entropy-based MIA
    results['entropy'] = get_entropy_membership_attack_prob(
        retain_train_dl, forget_train_dl, valid_dl, model
    )
    
    # SCRUB loss-based MIA
    scrub_result = scrub_membership_inference_attack(
        model, valid_dl, forget_train_dl, device=device, seed=seed
    )
    results['scrub'] = scrub_result
    results['scrub_mean'] = scrub_result['mean']
    
    # LiRA (optional)
    if include_lira and LIRA_AVAILABLE:
        results['lira'] = get_lira_membership_attack_prob(
            retain_train_dl, forget_train_dl, valid_dl, model,
            shadow_models=shadow_models,
            num_shadow_models=num_shadow_models,
            device=device,
        )
    
    return results


def print_mia_comparison(mia_results, model_name="Model"):
    """
    Print a formatted comparison of MIA results.
    
    Args:
        mia_results: Dict from get_all_mia_scores()
        model_name: Name of the model for display
    """
    print(f"\n{'='*60}")
    print(f"MIA Results for {model_name}")
    print(f"{'='*60}")
    print(f"{'Method':<15} {'Score':<15} {'Interpretation':<30}")
    print(f"{'-'*60}")
    
    # Entropy MIA
    entropy_score = mia_results.get('entropy', None)
    if entropy_score is not None:
        interp = "Good" if entropy_score < 0.3 else ("Moderate" if entropy_score < 0.6 else "Poor")
        print(f"{'Entropy':<15} {entropy_score:.4f}{'':>8} ({interp}, closer to 0 is better)")
    
    # SCRUB MIA
    scrub_score = mia_results.get('scrub_mean', None)
    if scrub_score is not None:
        scrub_std = mia_results.get('scrub', {}).get('std', 0)
        interp = "Good" if abs(scrub_score - 0.5) < 0.05 else ("Moderate" if abs(scrub_score - 0.5) < 0.15 else "Poor")
        print(f"{'SCRUB/Loss':<15} {scrub_score:.4f}±{scrub_std:.3f}  ({interp}, closer to 0.5 is better)")
    
    # LiRA
    lira_score = mia_results.get('lira', None)
    if lira_score is not None:
        interp = "Good" if abs(lira_score - 0.5) < 0.05 else ("Moderate" if abs(lira_score - 0.5) < 0.15 else "Poor")
        print(f"{'LiRA':<15} {lira_score:.4f}{'':>8} ({interp}, closer to 0.5 is better)")
    
    print(f"{'='*60}\n")


def create_lira_evaluator(
    reference_model,
    train_dataset,
    dataset_name,
    net_name,
    num_shadow_models=4,
    shadow_model_epochs=100,
    device='cuda',
    shadow_save_dir='./shadow_models',
):
    """
    Create a LiRA evaluator for unlearning experiments.
    
    This is a convenience function to create a LiRAEvaluator instance
    that can be reused across multiple unlearning evaluations.
    
    Args:
        reference_model: Reference model architecture
        train_dataset: Full training dataset (for shadow model training)
        dataset_name: Name of the dataset
        net_name: Name of the network architecture
        num_shadow_models: Number of shadow models
        shadow_model_epochs: Training epochs for shadow models
        device: Device to use
        shadow_save_dir: Directory to save shadow models
        
    Returns:
        LiRAEvaluator instance
    """
    if not LIRA_AVAILABLE:
        raise ImportError(
            "LiRA MIA not available. Make sure lira_mia.py is in the same directory."
        )
    
    return LiRAEvaluator(
        reference_model=reference_model,
        train_dataset=train_dataset,
        dataset_name=dataset_name,
        net_name=net_name,
        num_shadow_models=num_shadow_models,
        shadow_model_epochs=shadow_model_epochs,
        device=device,
        shadow_save_dir=shadow_save_dir,
    )


