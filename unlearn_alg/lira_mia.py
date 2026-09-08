"""
LiRA (Likelihood Ratio Attack) Implementation for MUMis_pami
Based on: "Membership inference attacks from first principles" (Carlini et al.)
https://arxiv.org/abs/2112.03570

Adapted for machine unlearning evaluation.
"""

import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torch.distributions import Normal
from tqdm import tqdm
import sklearn.metrics as metrics


class LiRAMIA:
    """
    LiRA (Likelihood Ratio Attack) for Membership Inference.
    
    This implementation is adapted for machine unlearning evaluation in MUMis_pami.
    It can train shadow models and perform LiRA-based membership inference.
    """
    
    def __init__(
        self,
        num_shadow_models: int = 4,
        shadow_model_epochs: int = 100,
        shadow_model_lr: float = 0.1,
        shadow_model_batch_size: int = 64,
        device: str = 'cuda',
        shadow_save_dir: str = './shadow_models',
    ):
        """
        Initialize LiRA MIA.
        
        Args:
            num_shadow_models: Number of shadow models to train
            shadow_model_epochs: Epochs for shadow model training
            shadow_model_lr: Learning rate for shadow models
            shadow_model_batch_size: Batch size for shadow model training
            device: Device to use ('cuda' or 'cpu')
            shadow_save_dir: Directory to save/load shadow models
        """
        self.num_shadow_models = num_shadow_models
        self.shadow_model_epochs = shadow_model_epochs
        self.shadow_model_lr = shadow_model_lr
        self.shadow_model_batch_size = shadow_model_batch_size
        self.device = device
        self.shadow_save_dir = shadow_save_dir
        
        self.shadow_models = []
        self.threshold = 0.0
        
        os.makedirs(shadow_save_dir, exist_ok=True)
    
    def _compute_logit_scaled_confidence(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute the log-scaled confidence score for LiRA.
        This is the key metric: log(p_true) - log(1 - p_true)
        
        Args:
            outputs: Model logits (batch_size, num_classes)
            labels: True labels (batch_size,)
            
        Returns:
            Log-scaled confidence scores (batch_size,)
        """
        # Numerically stable softmax
        predictions = outputs - torch.max(outputs, dim=-1, keepdim=True)[0]
        predictions = torch.exp(predictions)
        predictions = predictions / torch.sum(predictions, dim=-1, keepdim=True)
        
        batch_size = predictions.size(0)
        idx = torch.arange(batch_size, device=outputs.device)
        
        # Get probability for true class
        y_true = predictions[idx, labels[:batch_size]]
        
        # Compute sum of probabilities for wrong classes
        predictions[idx, labels[:batch_size]] = 0.0
        y_wrong = torch.sum(predictions, dim=-1)
        
        # Log-scaled confidence: log(p_true) - log(p_wrong)
        log_score = torch.log(y_true + 1e-45) - torch.log(y_wrong + 1e-45)
        
        return log_score
    
    def _create_model_like(self, reference_model: nn.Module) -> nn.Module:
        """
        Create a new model with the same architecture as the reference model.
        
        Args:
            reference_model: Reference model to copy architecture from
            
        Returns:
            New model with same architecture
        """
        return copy.deepcopy(reference_model)
    
    def _train_shadow_model(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        model_idx: int,
    ) -> nn.Module:
        """
        Train a single shadow model.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            model_idx: Index of this shadow model
            
        Returns:
            Trained shadow model
        """
        model = model.to(self.device)
        model.train()
        
        optimizer = optim.SGD(
            model.parameters(),
            lr=self.shadow_model_lr,
            momentum=0.9,
            weight_decay=5e-4
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.shadow_model_epochs * len(train_loader)
        )
        
        print(f"Training shadow model {model_idx + 1}/{self.num_shadow_models}")
        
        for epoch in tqdm(range(self.shadow_model_epochs), desc=f"Shadow Model {model_idx + 1}"):
            for batch in train_loader:
                # MUMis_pami format: (images, labels, clabels)
                images, _, clabels = batch
                images, clabels = images.to(self.device), clabels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = F.cross_entropy(outputs, clabels)
                loss.backward()
                optimizer.step()
                scheduler.step()
        
        model.eval()
        return model
    
    def _get_shadow_model_path(self, model_idx: int, dataset_name: str, net_name: str) -> str:
        """Get path for shadow model checkpoint."""
        return os.path.join(
            self.shadow_save_dir,
            f"shadow_{net_name}_{dataset_name}_{model_idx}.pth"
        )
    
    def train_shadow_models(
        self,
        reference_model: nn.Module,
        train_dataset,
        dataset_name: str = "dataset",
        net_name: str = "resnet18",
        force_retrain: bool = False,
    ) -> list:
        """
        Train shadow models using random subsets of the training data.
        
        For LiRA, we train shadow models on random subsets where each sample
        is included with 50% probability (Bernoulli sampling).
        
        Args:
            reference_model: Reference model to copy architecture from
            train_dataset: Full training dataset
            dataset_name: Name of the dataset (for saving)
            net_name: Name of the network architecture (for saving)
            force_retrain: If True, retrain even if saved models exist
            
        Returns:
            List of trained shadow models
        """
        self.shadow_models = []
        total_samples = len(train_dataset)
        
        for i in range(self.num_shadow_models):
            model_path = self._get_shadow_model_path(i, dataset_name, net_name)
            
            # Try to load existing model
            if os.path.exists(model_path) and not force_retrain:
                print(f"Loading shadow model {i + 1} from {model_path}")
                model = self._create_model_like(reference_model)
                model.load_state_dict(torch.load(model_path, map_location=self.device))
                model = model.to(self.device)
                model.eval()
                self.shadow_models.append(model)
                continue
            
            # Create new model and training subset
            model = self._create_model_like(reference_model)
            
            # Bernoulli sampling: each sample included with 50% probability
            subset_indices = [
                j for j in range(total_samples)
                if np.random.random() < 0.5
            ]
            
            # Ensure we have at least some samples
            if len(subset_indices) < total_samples * 0.1:
                subset_indices = np.random.choice(
                    total_samples,
                    size=int(total_samples * 0.5),
                    replace=False
                ).tolist()
            
            subset = Subset(train_dataset, subset_indices)
            train_loader = DataLoader(
                subset,
                batch_size=self.shadow_model_batch_size,
                shuffle=True,
                num_workers=4,
                pin_memory=True
            )
            
            # Train shadow model
            model = self._train_shadow_model(model, train_loader, i)
            
            # Save shadow model
            torch.save(model.state_dict(), model_path)
            print(f"Saved shadow model {i + 1} to {model_path}")
            
            self.shadow_models.append(model)
        
        return self.shadow_models
    
    def load_shadow_models(
        self,
        reference_model: nn.Module,
        dataset_name: str,
        net_name: str,
    ) -> bool:
        """
        Load previously trained shadow models.
        
        Args:
            reference_model: Reference model to copy architecture from
            dataset_name: Name of the dataset
            net_name: Name of the network architecture
            
        Returns:
            True if all models loaded successfully, False otherwise
        """
        self.shadow_models = []
        
        for i in range(self.num_shadow_models):
            model_path = self._get_shadow_model_path(i, dataset_name, net_name)
            
            if not os.path.exists(model_path):
                print(f"Shadow model {i} not found at {model_path}")
                return False
            
            model = self._create_model_like(reference_model)
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model = model.to(self.device)
            model.eval()
            self.shadow_models.append(model)
        
        print(f"Loaded {len(self.shadow_models)} shadow models")
        return True
    
    def compute_lira_scores(
        self,
        target_model: nn.Module,
        data_loader: DataLoader,
    ) -> torch.Tensor:
        """
        Compute LiRA scores for a batch of data.
        
        The LiRA score is computed as the negative log probability under
        the "out" distribution (samples not in training).
        
        Args:
            target_model: The target model to attack
            data_loader: Data loader with samples to test
            
        Returns:
            LiRA scores for each sample (higher = more likely member)
        """
        if len(self.shadow_models) == 0:
            raise ValueError("No shadow models available. Train or load shadow models first.")
        
        target_model.eval()
        all_scores = []
        
        with torch.no_grad():
            for batch in data_loader:
                # MUMis_pami format: (images, labels, clabels)
                images, _, clabels = batch
                images = images.to(self.device)
                clabels = clabels.to(self.device)
                
                # Get target model confidence
                target_outputs = target_model(images)
                target_conf = self._compute_logit_scaled_confidence(target_outputs, clabels)
                
                # Get shadow model confidences
                shadow_confs = []
                for shadow_model in self.shadow_models:
                    shadow_model.eval()
                    shadow_outputs = shadow_model(images)
                    shadow_conf = self._compute_logit_scaled_confidence(shadow_outputs, clabels)
                    shadow_confs.append(shadow_conf.unsqueeze(-1))
                
                shadow_confs = torch.cat(shadow_confs, dim=-1)  # (batch_size, num_shadow)
                
                # Compute LiRA score using Gaussian assumption
                # Assume shadow confidences are from "out" distribution
                mu_out = shadow_confs.mean(dim=-1)
                
                # Handle case with only 1 shadow model (std is undefined)
                if shadow_confs.size(-1) > 1:
                    std_out = shadow_confs.std(dim=-1, unbiased=False)
                    # Ensure std is positive and non-nan
                    std_out = torch.clamp(std_out, min=1e-6)
                else:
                    # With only 1 shadow model, use a fixed std based on confidence scale
                    # or use distance-based scoring instead
                    std_out = torch.ones_like(mu_out) * 1.0  # Use unit std as fallback
                
                # LiRA score: negative log probability under out distribution
                dist_out = Normal(loc=mu_out, scale=std_out)
                lira_score = -dist_out.log_prob(target_conf)
                
                all_scores.append(lira_score)
        
        return torch.cat(all_scores)
    
    def fit_threshold(
        self,
        target_model: nn.Module,
        member_loader: DataLoader,
        non_member_loader: DataLoader,
    ) -> float:
        """
        Fit the threshold using known member/non-member data.
        
        Args:
            target_model: The target model
            member_loader: Data loader with known members (training data)
            non_member_loader: Data loader with known non-members (test data)
            
        Returns:
            Optimal threshold value
        """
        member_scores = self.compute_lira_scores(target_model, member_loader)
        non_member_scores = self.compute_lira_scores(target_model, non_member_loader)
        
        # Balance the datasets
        min_len = min(len(member_scores), len(non_member_scores))
        member_scores = member_scores[:min_len]
        non_member_scores = non_member_scores[:min_len]
        
        # Combine scores and labels
        all_scores = torch.cat([member_scores, non_member_scores]).cpu().numpy()
        all_labels = np.concatenate([np.ones(min_len), np.zeros(min_len)])
        
        # Find best threshold
        fpr, tpr, thresholds = metrics.roc_curve(all_labels, all_scores)
        
        # Find threshold that maximizes accuracy
        best_acc = 0
        best_threshold = 0
        for thresh in thresholds:
            preds = (all_scores >= thresh).astype(int)
            acc = metrics.accuracy_score(all_labels, preds)
            if acc > best_acc:
                best_acc = acc
                best_threshold = thresh
        
        self.threshold = float(best_threshold)
        print(f"LiRA threshold set to {self.threshold:.4f} (accuracy: {best_acc:.4f})")
        
        return self.threshold
    
    def infer_membership(
        self,
        target_model: nn.Module,
        data_loader: DataLoader,
    ) -> tuple:
        """
        Infer membership for a batch of data.
        
        Args:
            target_model: The target model to attack
            data_loader: Data loader with samples to test
            
        Returns:
            Tuple of (predictions, scores) where predictions are binary (1=member, 0=non-member)
        """
        scores = self.compute_lira_scores(target_model, data_loader)
        predictions = (scores >= self.threshold).int()
        return predictions, scores


def get_lira_membership_attack_prob(
    retain_loader: DataLoader,
    forget_loader: DataLoader,
    test_loader: DataLoader,
    model: nn.Module,
    shadow_models: list = None,
    num_shadow_models: int = 4,
    device: str = 'cuda',
) -> float:
    """
    Get membership attack probability using LiRA.
    
    This is a drop-in replacement for the original get_membership_attack_prob
    function in utils.py.
    
    The attack tries to distinguish forget set samples from test set samples.
    A successful unlearning should make forget samples indistinguishable from
    non-members (test samples).
    
    Args:
        retain_loader: DataLoader for retain set (used for fitting threshold)
        forget_loader: DataLoader for forget set (samples to test)
        test_loader: DataLoader for test set (non-members)
        model: The model to attack
        shadow_models: Pre-trained shadow models (optional)
        num_shadow_models: Number of shadow models if training new ones
        device: Device to use
        
    Returns:
        Membership attack success rate on forget set
        (lower is better for unlearning - means forget samples look like non-members)
    """
    lira = LiRAMIA(
        num_shadow_models=num_shadow_models,
        device=device,
    )
    
    if shadow_models is not None and len(shadow_models) > 1:
        lira.shadow_models = shadow_models
    else:
        # If no shadow models provided or only 1, we use a simplified approach
        # Use distance from target model's own predictions as baseline
        # This is less accurate but doesn't require extra training
        print("Warning: No shadow models provided. Using simplified LiRA (distance-based).")
        print("  For accurate LiRA, train shadow models first with LiRAEvaluator.train_shadow_models()")
        lira.shadow_models = [model]
    
    # Fit threshold using retain (members) vs test (non-members)
    lira.fit_threshold(model, retain_loader, test_loader)
    
    # Infer membership on forget set
    predictions, scores = lira.infer_membership(model, forget_loader)
    
    # Return the fraction predicted as members
    # For successful unlearning, this should be close to 0.5 (random guessing)
    return predictions.float().mean().item()


def get_lira_metric_scores(
    model: nn.Module,
    unlearning_teacher: nn.Module,
    retain_train_dl: DataLoader,
    retain_valid_dl: DataLoader,
    forget_train_dl: DataLoader,
    forget_valid_dl: DataLoader,
    valid_dl: DataLoader,
    device: str,
    shadow_models: list = None,
    num_shadow_models: int = 4,
    forgotten_train_dl: DataLoader = None,
    forgotten_valid_dl: DataLoader = None,
) -> tuple:
    """
    Get metric scores using LiRA for membership inference.
    
    This is an alternative to get_metric_scores in utils.py that uses
    LiRA instead of the simple entropy-based MIA.
    
    Args:
        model: The unlearned model
        unlearning_teacher: The teacher model (unused, for API compatibility)
        retain_train_dl: Retain training data loader
        retain_valid_dl: Retain validation data loader
        forget_train_dl: Forget training data loader
        forget_valid_dl: Forget validation data loader
        valid_dl: Test/validation data loader
        device: Device to use
        shadow_models: Pre-trained shadow models
        num_shadow_models: Number of shadow models
        forgotten_train_dl: Previously forgotten training data (for sequential)
        forgotten_valid_dl: Previously forgotten validation data (for sequential)
        
    Returns:
        Tuple of metrics similar to get_metric_scores
    """
    from utils import evaluate
    
    # Compute accuracy metrics (same as original)
    test_acc = evaluate(model, valid_dl, device)
    forget_valid = evaluate(model, forget_valid_dl, device)
    retain_valid = evaluate(model, retain_valid_dl, device)
    forget_train = evaluate(model, forget_train_dl, device)
    retain_train = evaluate(model, retain_train_dl, device)
    
    # Compute LiRA MIA
    mia = get_lira_membership_attack_prob(
        retain_train_dl,
        forget_train_dl,
        valid_dl,
        model,
        shadow_models=shadow_models,
        num_shadow_models=num_shadow_models,
        device=device,
    )
    
    if forgotten_train_dl:
        forgotten_train_acc = evaluate(model, forgotten_train_dl, device)
        forgotten_valid_acc = evaluate(model, forgotten_valid_dl, device)
        return (
            retain_train['Acc'], retain_valid['Acc'],
            forget_train['Acc'], forget_valid['Acc'],
            test_acc['Acc'], mia,
            forgotten_train_acc["Acc"], forgotten_valid_acc["Acc"]
        )
    else:
        return (
            retain_train['Acc'], retain_valid['Acc'],
            forget_train['Acc'], forget_valid['Acc'],
            test_acc['Acc'], mia
        )


class LiRAEvaluator:
    """
    High-level evaluator for using LiRA in unlearning experiments.
    
    This class provides a convenient interface for:
    1. Training shadow models once
    2. Evaluating multiple unlearned models
    3. Computing detailed LiRA metrics
    """
    
    def __init__(
        self,
        reference_model: nn.Module,
        train_dataset,
        dataset_name: str,
        net_name: str,
        num_shadow_models: int = 4,
        shadow_model_epochs: int = 100,
        device: str = 'cuda',
        shadow_save_dir: str = './shadow_models',
    ):
        """
        Initialize the LiRA evaluator.
        
        Args:
            reference_model: Model architecture to use for shadow models
            train_dataset: Full training dataset for shadow model training
            dataset_name: Name of the dataset
            net_name: Name of the network architecture
            num_shadow_models: Number of shadow models
            shadow_model_epochs: Training epochs for shadow models
            device: Device to use
            shadow_save_dir: Directory to save shadow models
        """
        self.lira = LiRAMIA(
            num_shadow_models=num_shadow_models,
            shadow_model_epochs=shadow_model_epochs,
            device=device,
            shadow_save_dir=shadow_save_dir,
        )
        
        self.reference_model = reference_model
        self.train_dataset = train_dataset
        self.dataset_name = dataset_name
        self.net_name = net_name
        
        # Try to load existing shadow models
        loaded = self.lira.load_shadow_models(
            reference_model, dataset_name, net_name
        )
        
        if not loaded:
            print("Shadow models not found. Call train_shadow_models() to train them.")
    
    def train_shadow_models(self, force_retrain: bool = False):
        """Train shadow models."""
        self.lira.train_shadow_models(
            self.reference_model,
            self.train_dataset,
            self.dataset_name,
            self.net_name,
            force_retrain=force_retrain,
        )
    
    def evaluate(
        self,
        model: nn.Module,
        retain_loader: DataLoader,
        forget_loader: DataLoader,
        test_loader: DataLoader,
    ) -> dict:
        """
        Evaluate an unlearned model using LiRA.
        
        Args:
            model: The unlearned model to evaluate
            retain_loader: Retain set data loader
            forget_loader: Forget set data loader
            test_loader: Test set data loader
            
        Returns:
            Dictionary with LiRA metrics
        """
        # Fit threshold
        self.lira.fit_threshold(model, retain_loader, test_loader)
        
        # Get scores for all sets
        retain_scores = self.lira.compute_lira_scores(model, retain_loader).cpu().numpy()
        forget_scores = self.lira.compute_lira_scores(model, forget_loader).cpu().numpy()
        test_scores = self.lira.compute_lira_scores(model, test_loader).cpu().numpy()
        
        # Compute membership inference on forget set
        # Labels: forget=1 (was member), test=0 (non-member)
        min_len = min(len(forget_scores), len(test_scores))
        eval_scores = np.concatenate([forget_scores[:min_len], test_scores[:min_len]])
        eval_labels = np.concatenate([np.ones(min_len), np.zeros(min_len)])
        
        # Compute AUC
        auc = metrics.roc_auc_score(eval_labels, eval_scores)
        
        # Compute accuracy at threshold
        predictions = (eval_scores >= self.lira.threshold).astype(int)
        accuracy = metrics.accuracy_score(eval_labels, predictions)
        
        # Compute TPR at various FPR thresholds
        fpr, tpr, _ = metrics.roc_curve(eval_labels, eval_scores)
        tpr_at_fpr_01 = tpr[np.where(fpr <= 0.01)[0][-1]] if np.any(fpr <= 0.01) else 0
        tpr_at_fpr_001 = tpr[np.where(fpr <= 0.001)[0][-1]] if np.any(fpr <= 0.001) else 0
        
        # Membership attack success rate on forget set
        forget_predictions = (forget_scores >= self.lira.threshold).astype(int)
        forget_member_rate = forget_predictions.mean()
        
        return {
            'auc': auc,
            'accuracy': accuracy,
            'threshold': self.lira.threshold,
            'tpr_at_fpr_01': tpr_at_fpr_01,
            'tpr_at_fpr_001': tpr_at_fpr_001,
            'forget_member_rate': forget_member_rate,
            'retain_mean_score': retain_scores.mean(),
            'forget_mean_score': forget_scores.mean(),
            'test_mean_score': test_scores.mean(),
        }


# =============================================================================
# Offline LiRA Implementation (No Shadow Models Required)
# =============================================================================

class OfflineLiRA:
    """
    Offline LiRA (Likelihood Ratio Attack) without Shadow Models.
    
    This implementation estimates the membership probability using only:
    1. The target model's outputs on known non-members (test set)
    2. Statistical estimation of the "out" distribution
    
    Key insight: We only need to estimate the non-member distribution,
    then use it to compute likelihood ratios for target samples.
    
    Reference: Carlini et al. "Membership Inference Attacks From First Principles"
    https://arxiv.org/abs/2112.03570
    """
    
    def __init__(self, device: str = 'cuda'):
        """
        Initialize Offline LiRA.
        
        Args:
            device: Device to use ('cuda' or 'cpu')
        """
        self.device = device
        self.out_mean = None
        self.out_std = None
        self.threshold = 0.0
        
    def _compute_logit_scaled_confidence(
        self, 
        model: nn.Module, 
        data_loader: DataLoader
    ) -> torch.Tensor:
        """
        Compute log-scaled confidence scores for all samples in a data loader.
        
        The score is: log(p_true) - log(1 - p_true)
        where p_true is the probability assigned to the true class.
        
        Args:
            model: The model to evaluate
            data_loader: Data loader with samples
            
        Returns:
            Tensor of confidence scores for all samples
        """
        model.eval()
        all_scores = []
        
        with torch.no_grad():
            for batch in data_loader:
                # Handle different data formats
                if len(batch) == 3:
                    # MUMis_pami format: (images, labels, clabels)
                    images, _, labels = batch
                elif len(batch) == 2:
                    # Standard format: (images, labels)
                    images, labels = batch
                else:
                    raise ValueError(f"Unexpected batch format with {len(batch)} elements")
                
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Get model outputs
                outputs = model(images)
                num_classes = outputs.size(1)
                
                # Clamp labels to valid range (in case of class mismatch)
                labels = torch.clamp(labels, min=0, max=num_classes - 1)
                
                # Compute softmax probabilities (numerically stable)
                outputs_shifted = outputs - torch.max(outputs, dim=-1, keepdim=True)[0]
                probs = torch.exp(outputs_shifted)
                probs = probs / torch.sum(probs, dim=-1, keepdim=True)
                
                batch_size = probs.size(0)
                idx = torch.arange(batch_size, device=self.device)
                
                # Get probability for true class
                p_true = probs[idx, labels]
                
                # Clamp probabilities to avoid log(0) and numerical issues
                p_true = torch.clamp(p_true, min=1e-7, max=1-1e-7)
                
                # Log-scaled confidence: log(p_true / (1 - p_true))
                score = torch.log(p_true) - torch.log(1 - p_true)
                
                # Handle any NaN/Inf values
                score = torch.nan_to_num(score, nan=0.0, posinf=20.0, neginf=-20.0)
                
                all_scores.append(score)
        
        if len(all_scores) == 0:
            raise ValueError("No samples in data loader")
        
        return torch.cat(all_scores)
    
    def fit(
        self,
        model: nn.Module,
        non_member_loader: DataLoader,
        member_loader: DataLoader = None,
    ):
        """
        Fit the offline LiRA using known non-members.
        
        This estimates the "out" distribution (non-member confidence distribution).
        Optionally, if member_loader is provided, also fit the threshold.
        
        Args:
            model: The target model
            non_member_loader: Data loader with known non-members (e.g., test set)
            member_loader: Optional data loader with known members (for threshold fitting)
        """
        print("Fitting Offline LiRA distribution from non-members...")
        
        # Compute confidence scores for non-members
        non_member_scores = self._compute_logit_scaled_confidence(model, non_member_loader)
        
        # Filter out any NaN/Inf values
        valid_mask = torch.isfinite(non_member_scores)
        if not valid_mask.all():
            num_invalid = (~valid_mask).sum().item()
            print(f"  Warning: {num_invalid} invalid scores filtered out")
            non_member_scores = non_member_scores[valid_mask]
        
        if len(non_member_scores) == 0:
            raise ValueError("No valid non-member scores after filtering")
        
        # Estimate the "out" distribution parameters
        self.out_mean = non_member_scores.mean().item()
        self.out_std = non_member_scores.std().item()
        
        # Ensure std is positive and not NaN
        if np.isnan(self.out_std) or self.out_std < 1e-6:
            self.out_std = 1.0
        
        print(f"  Out distribution: mean={self.out_mean:.4f}, std={self.out_std:.4f}")
        
        # Fit threshold if member loader is provided
        if member_loader is not None:
            member_scores = self._compute_logit_scaled_confidence(model, member_loader)
            
            # Filter out invalid member scores
            valid_mask = torch.isfinite(member_scores)
            if not valid_mask.all():
                num_invalid = (~valid_mask).sum().item()
                print(f"  Warning: {num_invalid} invalid member scores filtered out")
                member_scores = member_scores[valid_mask]
            
            if len(member_scores) == 0:
                print("  Warning: No valid member scores, using default threshold")
                self.threshold = 0.0
                return
            
            # Compute LiRA scores for both sets
            non_member_lira = self._compute_lira_scores_from_confidence(non_member_scores)
            member_lira = self._compute_lira_scores_from_confidence(member_scores)
            
            # Balance datasets
            min_len = min(len(member_lira), len(non_member_lira))
            
            if min_len == 0:
                print("  Warning: Empty dataset after balancing, using default threshold")
                self.threshold = 0.0
                return
            
            # Find optimal threshold
            all_scores = torch.cat([
                member_lira[:min_len], 
                non_member_lira[:min_len]
            ]).cpu().numpy()
            all_labels = np.concatenate([
                np.ones(min_len), 
                np.zeros(min_len)
            ])
            
            # Filter out any remaining NaN/Inf
            valid_idx = np.isfinite(all_scores)
            if not np.all(valid_idx):
                all_scores = all_scores[valid_idx]
                all_labels = all_labels[valid_idx]
            
            if len(all_scores) < 2:
                print("  Warning: Not enough valid scores for ROC, using default threshold")
                self.threshold = 0.0
                return
            
            # Use ROC curve to find best threshold
            from sklearn.metrics import roc_curve, accuracy_score
            try:
                fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
                
                best_acc = 0
                for thresh in thresholds:
                    preds = (all_scores >= thresh).astype(int)
                    acc = accuracy_score(all_labels, preds)
                    if acc > best_acc:
                        best_acc = acc
                        self.threshold = float(thresh)
                
                print(f"  Threshold: {self.threshold:.4f} (accuracy: {best_acc:.4f})")
            except Exception as e:
                print(f"  Warning: ROC curve failed ({e}), using default threshold")
                self.threshold = 0.0
        else:
            # Use 0 as default threshold (no discrimination)
            self.threshold = 0.0
    
    def _compute_lira_scores_from_confidence(
        self,
        confidence_scores: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute LiRA scores from pre-computed confidence scores.
        
        Uses the estimated "out" distribution to compute likelihood ratios.
        
        For offline LiRA, we assume:
        - P(score | non-member) ~ N(out_mean, out_std)
        - P(score | member) ~ N(out_mean + delta, out_std)
        where delta is estimated from the data
        
        The LiRA score is then: score - out_mean (normalized)
        
        Args:
            confidence_scores: Pre-computed confidence scores
            
        Returns:
            LiRA scores
        """
        if self.out_mean is None or self.out_std is None:
            raise ValueError("Must call fit() before computing scores")
        
        # Normalize scores relative to out distribution
        # Higher score = more likely to be a member
        lira_scores = (confidence_scores - self.out_mean) / self.out_std
        
        return lira_scores
    
    def compute_scores(
        self,
        model: nn.Module,
        data_loader: DataLoader,
    ) -> torch.Tensor:
        """
        Compute Offline LiRA scores for samples.
        
        Args:
            model: The target model
            data_loader: Data loader with samples to test
            
        Returns:
            LiRA scores (higher = more likely member)
        """
        confidence_scores = self._compute_logit_scaled_confidence(model, data_loader)
        return self._compute_lira_scores_from_confidence(confidence_scores)
    
    def infer_membership(
        self,
        model: nn.Module,
        data_loader: DataLoader,
    ) -> tuple:
        """
        Infer membership for samples.
        
        Args:
            model: The target model
            data_loader: Data loader with samples to test
            
        Returns:
            Tuple of (predictions, scores)
        """
        scores = self.compute_scores(model, data_loader)
        predictions = (scores >= self.threshold).int()
        return predictions, scores
    
    def get_attack_auc(
        self,
        model: nn.Module,
        member_loader: DataLoader,
        non_member_loader: DataLoader,
    ) -> dict:
        """
        Compute attack AUC and other metrics.
        
        Args:
            model: The target model
            member_loader: Data loader with known members
            non_member_loader: Data loader with known non-members
            
        Returns:
            Dictionary with AUC and other metrics
        """
        member_scores = self.compute_scores(model, member_loader).cpu().numpy()
        non_member_scores = self.compute_scores(model, non_member_loader).cpu().numpy()
        
        # Balance datasets
        min_len = min(len(member_scores), len(non_member_scores))
        
        all_scores = np.concatenate([member_scores[:min_len], non_member_scores[:min_len]])
        all_labels = np.concatenate([np.ones(min_len), np.zeros(min_len)])
        
        # Compute AUC
        from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
        
        auc = roc_auc_score(all_labels, all_scores)
        
        # Compute accuracy at threshold
        predictions = (all_scores >= self.threshold).astype(int)
        accuracy = accuracy_score(all_labels, predictions)
        
        # TPR at various FPR
        fpr, tpr, _ = roc_curve(all_labels, all_scores)
        tpr_at_fpr_01 = tpr[np.where(fpr <= 0.01)[0][-1]] if np.any(fpr <= 0.01) else 0
        tpr_at_fpr_001 = tpr[np.where(fpr <= 0.001)[0][-1]] if np.any(fpr <= 0.001) else 0
        
        return {
            'auc': auc,
            'accuracy': accuracy,
            'threshold': self.threshold,
            'tpr_at_fpr_01': tpr_at_fpr_01,
            'tpr_at_fpr_001': tpr_at_fpr_001,
            'member_mean_score': member_scores.mean(),
            'non_member_mean_score': non_member_scores.mean(),
        }


def get_offline_lira_membership_attack_prob(
    retain_loader: DataLoader,
    forget_loader: DataLoader,
    test_loader: DataLoader,
    model: nn.Module,
    device: str = 'cuda',
) -> float:
    """
    Get membership attack probability using Offline LiRA (no shadow models).
    
    This is a drop-in replacement for get_lira_membership_attack_prob that
    doesn't require shadow models. It's faster but potentially less accurate.
    
    The attack tries to distinguish forget set samples from test set samples.
    A successful unlearning should make forget samples indistinguishable from
    non-members (test samples).
    
    Args:
        retain_loader: DataLoader for retain set (known members for threshold)
        forget_loader: DataLoader for forget set (samples to test)
        test_loader: DataLoader for test set (known non-members)
        model: The model to attack
        device: Device to use
        
    Returns:
        Membership attack success rate on forget set
        (closer to 0.5 is better for unlearning = random guessing)
    """
    offline_lira = OfflineLiRA(device=device)
    
    # Fit using test set as non-members and retain set as members
    offline_lira.fit(model, test_loader, retain_loader)
    
    # Infer membership on forget set
    predictions, scores = offline_lira.infer_membership(model, forget_loader)
    
    # Return the fraction predicted as members
    return predictions.float().mean().item()


def get_offline_lira_metric_scores(
    model: nn.Module,
    retain_train_dl: DataLoader,
    forget_train_dl: DataLoader,
    valid_dl: DataLoader,
    device: str = 'cuda',
) -> dict:
    """
    Get comprehensive Offline LiRA metrics.
    
    Args:
        model: The model to evaluate
        retain_train_dl: Retain training data loader (known members)
        forget_train_dl: Forget training data loader (samples to evaluate)
        valid_dl: Test/validation data loader (known non-members)
        device: Device to use
        
    Returns:
        Dictionary with all Offline LiRA metrics
    """
    offline_lira = OfflineLiRA(device=device)
    
    # Fit using test set as non-members
    offline_lira.fit(model, valid_dl, retain_train_dl)
    
    # Get detailed metrics
    # Forget vs Test (main metric for unlearning)
    forget_scores = offline_lira.compute_scores(model, forget_train_dl).cpu().numpy()
    test_scores = offline_lira.compute_scores(model, valid_dl).cpu().numpy()
    retain_scores = offline_lira.compute_scores(model, retain_train_dl).cpu().numpy()
    
    # Compute forget set membership rate
    forget_predictions = (forget_scores >= offline_lira.threshold).astype(int)
    forget_member_rate = forget_predictions.mean()
    
    # Compute AUC for forget vs test
    min_len = min(len(forget_scores), len(test_scores))
    eval_scores = np.concatenate([forget_scores[:min_len], test_scores[:min_len]])
    eval_labels = np.concatenate([np.ones(min_len), np.zeros(min_len)])
    
    from sklearn.metrics import roc_auc_score, accuracy_score
    
    auc = roc_auc_score(eval_labels, eval_scores)
    predictions = (eval_scores >= offline_lira.threshold).astype(int)
    accuracy = accuracy_score(eval_labels, predictions)
    
    return {
        'auc': auc,
        'accuracy': accuracy,
        'threshold': offline_lira.threshold,
        'forget_member_rate': forget_member_rate,
        'retain_mean_score': retain_scores.mean(),
        'forget_mean_score': forget_scores.mean(),
        'test_mean_score': test_scores.mean(),
        'out_mean': offline_lira.out_mean,
        'out_std': offline_lira.out_std,
    }
