"""
Comprehensive MIA Evaluation Script for Machine Unlearning

This script evaluates pre-saved models (pretrain, retrain, mumis) using
multiple MIA attack methods (Entropy, SCRUB/Loss, LiRA) and outputs results
as markdown tables.

Settings:
1. full: CIFAR-100 class unlearning (forget class 69 = rocket)
2. sub: CIFAR-20 sub-class unlearning (forget class 71 = sea)
3. random: CIFAR-10 random subset unlearning (forget ratio 0.1)

Model paths:
- pretrain: ckp/mia_eval/pretrain/{setting}.pth
- retrain: ckp/mia_eval/retrain/{setting}.pth
- mumis: ckp/mia_eval/mumis/{setting}.pt
"""

import os
import sys
import json
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from unlearn_alg import datasets, models
from unlearn_alg.utils import (
    evaluate,
    get_entropy_membership_attack_prob,
    scrub_membership_inference_attack,
)

# Check if LiRA is available
try:
    from unlearn_alg.lira_mia import (
        LiRAMIA, 
        get_lira_membership_attack_prob,
        OfflineLiRA,
        get_offline_lira_membership_attack_prob,
    )
    LIRA_AVAILABLE = True
except ImportError:
    LIRA_AVAILABLE = False
    print("Warning: LiRA not available. Will skip LiRA evaluation.")


# Setting configurations
SETTINGS = {
    'full': {
        'dataset': 'Cifar100',
        'classes': 100,
        'forget_class': 69,
        'task': 'full',
        'description': 'Full CIFAR-100 Class Unlearning (rocket, class 69)',
    },
    'sub': {
        'dataset': 'Cifar20',
        'classes': 20,
        'forget_class': 71,
        'task': 'sub',
        'description': 'Sub-class CIFAR-20 Unlearning (sea, class 71)',
    },
    'random': {
        'dataset': 'Cifar10',
        'classes': 10,
        'forget_perc': 0.1,
        'task': 'random',
        'description': 'Random CIFAR-10 Subset Unlearning (forget ratio 0.1)',
    },
}


def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_model_path(method, setting):
    """Get model path for a given method and setting."""
    base_dir = 'ckp/mia_eval'
    
    if method == 'mumis':
        return os.path.join(base_dir, 'mumis', f'{setting}.pt')
    elif method == 'retrain':
        return os.path.join(base_dir, 'retrain', f'{setting}.pth')
    elif method == 'pretrain':
        return os.path.join(base_dir, 'pretrain', f'{setting}.pth')
    else:
        raise ValueError(f"Unknown method: {method}")


def load_model(method, setting, num_classes, net_name='ResNet18', device='cuda'):
    """Load a model from the mia_eval directory."""
    model_path = get_model_path(method, setting)
    
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}")
        return None
    
    model = getattr(models, net_name)(num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Loaded {method} model from {model_path}")
    return model


def load_data_for_setting(setting_name, net_name='ResNet18', batch_size=256):
    """Load data for a specific setting."""
    setting = SETTINGS[setting_name]
    dataset_name = setting['dataset']
    task = setting['task']
    img_size = 32
    data_root = 'data/'
    
    # Load base datasets
    trainset = getattr(datasets, dataset_name)(
        root=data_root, download=True, train=True, unlearning=True, img_size=img_size
    )
    validset = getattr(datasets, dataset_name)(
        root=data_root, download=True, train=False, unlearning=True, img_size=img_size
    )
    
    valid_dl = DataLoader(validset, batch_size=batch_size, shuffle=False)
    
    # Load MU dataset based on setting
    os.makedirs(f'data/MU-DATASET/{net_name}', exist_ok=True)
    
    if task == 'random':
        # Random setting: load from random-Cifar10-0.1.pth
        forget_perc = setting['forget_perc']
        mu_data_path = f'data/MU-DATASET/{net_name}/{task}-{dataset_name}-{forget_perc}.pth'
        
        if os.path.exists(mu_data_path):
            (forget_train, retain_train, forget_valid, retain_valid) = torch.load(mu_data_path)
            print(f'\033[33m DATA LOADED from {mu_data_path}\033[0m')
        else:
            # Create random split if not exists
            forget_train, retain_train = torch.utils.data.random_split(
                trainset, [int(len(trainset)*forget_perc), len(trainset)-int(len(trainset)*forget_perc)]
            )
            forget_valid, retain_valid = forget_train, validset
            torch.save((forget_train, retain_train, forget_valid, retain_valid), mu_data_path)
            print(f'\033[33m DATA CREATED and saved to {mu_data_path}\033[0m')
    else:
        # Full/Sub setting: load using forget_class
        forget_class = setting['forget_class']
        mu_data_path = f'data/MU-DATASET/{net_name}/{task}-{dataset_name}-{forget_class}.pth'
    subclass = (task == 'sub')
    
    if os.path.exists(mu_data_path):
        (forget_train, retain_train, forget_valid, retain_valid) = torch.load(mu_data_path)
        print(f'\033[33m DATA LOADED from {mu_data_path}\033[0m')
    else:
        forget_train, retain_train = datasets.build_retain_forget_sets(trainset, forget_class, subclass=subclass)
        forget_valid, retain_valid = datasets.build_retain_forget_sets(validset, forget_class, subclass=subclass)
        torch.save((forget_train, retain_train, forget_valid, retain_valid), mu_data_path)
        print(f'\033[33m DATA CREATED and saved to {mu_data_path}\033[0m')
    
    # Create data loaders
    forget_train_dl = DataLoader(forget_train, batch_size, shuffle=False)
    retain_train_dl = DataLoader(retain_train, batch_size, shuffle=False)
    forget_valid_dl = DataLoader(forget_valid, batch_size, shuffle=False)
    retain_valid_dl = DataLoader(retain_valid, batch_size, shuffle=False)
    
    return {
        'valid_dl': valid_dl,
        'forget_train_dl': forget_train_dl,
        'retain_train_dl': retain_train_dl,
        'forget_valid_dl': forget_valid_dl,
        'retain_valid_dl': retain_valid_dl,
    }


def evaluate_model_with_all_mia(
    model, 
    retain_train_dl, 
    forget_train_dl, 
    valid_dl, 
    retain_valid_dl,
    forget_valid_dl,
    device='cuda',
    seed=42,
    include_lira=False,
):
    """
    Evaluate a model with all MIA methods and accuracy metrics.
    
    Args:
        model: The model to evaluate
        retain_train_dl: Retain training data loader
        forget_train_dl: Forget training data loader
        valid_dl: Test/validation data loader
        retain_valid_dl: Retain validation data loader
        forget_valid_dl: Forget validation data loader
        device: Device to use
        seed: Random seed
        include_lira: Whether to include LiRA evaluation (uses Offline LiRA)
    
    Returns:
        dict with all metrics
    """
    if model is None:
        return {
            'RA_train': float('nan'), 'RA_valid': float('nan'),
            'FA_train': float('nan'), 'FA_valid': float('nan'),
            'TA': float('nan'),
            'MIA_entropy': float('nan'), 'MIA_scrub': float('nan'),
            'MIA_scrub_std': float('nan'), 'MIA_lira': None,
        }
    
    model.eval()
    
    # Accuracy metrics
    retain_train_acc = evaluate(model, retain_train_dl, device)
    retain_valid_acc = evaluate(model, retain_valid_dl, device)
    forget_train_acc = evaluate(model, forget_train_dl, device)
    forget_valid_acc = evaluate(model, forget_valid_dl, device)
    test_acc = evaluate(model, valid_dl, device)
    
    # MIA: Entropy-based
    mia_entropy = get_entropy_membership_attack_prob(
        retain_train_dl, forget_train_dl, valid_dl, model
    )
    
    # MIA: SCRUB/Loss-based
    scrub_result = scrub_membership_inference_attack(
        model, valid_dl, forget_train_dl, device=device, seed=seed
    )
    mia_scrub = scrub_result['mean']
    mia_scrub_std = scrub_result['std']
    
    # MIA: Offline LiRA (no shadow models required)
    mia_lira = None
    if include_lira and LIRA_AVAILABLE:
        try:
            # Use Offline LiRA - faster and no shadow models needed
            mia_lira = get_offline_lira_membership_attack_prob(
                retain_train_dl, forget_train_dl, valid_dl, model,
                device=device,
            )
            # Validate result
            if mia_lira is None or np.isnan(mia_lira) or np.isinf(mia_lira):
                print(f"  Warning: Invalid LiRA result ({mia_lira}), setting to None")
                mia_lira = None
        except Exception as e:
            import traceback
            print(f"Offline LiRA evaluation failed: {e}")
            traceback.print_exc()
            mia_lira = None
    
    return {
        'RA_train': retain_train_acc['Acc'],
        'RA_valid': retain_valid_acc['Acc'],
        'FA_train': forget_train_acc['Acc'],
        'FA_valid': forget_valid_acc['Acc'],
        'TA': test_acc['Acc'],
        'MIA_entropy': mia_entropy,
        'MIA_scrub': mia_scrub,
        'MIA_scrub_std': mia_scrub_std,
        'MIA_lira': mia_lira,
    }


def generate_markdown_table(results, title):
    """Generate a markdown table from results."""
    lines = []
    lines.append(f"\n## {title}\n")
    lines.append("| Model | FA (%) | RA (%) | TA (%) | MIA-Entropy | MIA-SCRUB | MIA-LiRA |")
    lines.append("|-------|--------|--------|--------|-------------|-----------|----------|")
    
    for model_name, metrics in results.items():
        fa = f"{metrics['FA_valid']:.2f}" if not np.isnan(metrics['FA_valid']) else "N/A"
        ra = f"{metrics['RA_valid']:.2f}" if not np.isnan(metrics['RA_valid']) else "N/A"
        ta = f"{metrics['TA']:.2f}" if not np.isnan(metrics['TA']) else "N/A"
        mia_ent = f"{metrics['MIA_entropy']:.4f}" if not np.isnan(metrics['MIA_entropy']) else "N/A"
        mia_scrub = f"{metrics['MIA_scrub']:.4f}±{metrics['MIA_scrub_std']:.3f}" if not np.isnan(metrics['MIA_scrub']) else "N/A"
        mia_lira = f"{metrics['MIA_lira']:.4f}" if metrics['MIA_lira'] is not None else "N/A"
        
        lines.append(f"| {model_name} | {fa} | {ra} | {ta} | {mia_ent} | {mia_scrub} | {mia_lira} |")
    
    return "\n".join(lines)


def run_setting_experiment(setting_name, args):
    """Run experiment for a specific setting."""
    setting = SETTINGS[setting_name]
    print("\n" + "="*60)
    print(f"Experiment: {setting['description']}")
    print("="*60)
    
    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    net_name = 'ResNet18'
    num_classes = setting['classes']
    batch_size = 256
    
    # Load data
    data_loaders = load_data_for_setting(setting_name, net_name, batch_size)
    
    results = {}
    eval_methods = args.eval_methods
    
    # Evaluate each method
    for method in eval_methods:
        print(f"\n--- Evaluating {method.upper()} ---")
        model = load_model(method, setting_name, num_classes, net_name, device)
        
        metrics = evaluate_model_with_all_mia(
            model,
            data_loaders['retain_train_dl'],
            data_loaders['forget_train_dl'],
            data_loaders['valid_dl'],
            data_loaders['retain_valid_dl'],
            data_loaders['forget_valid_dl'],
            device=device,
            seed=args.seed,
            include_lira=args.include_lira,
        )
        
        # Use capitalized name for display
        display_name = method.capitalize() if method != 'mumis' else 'MUMIS'
        results[display_name] = metrics
        
        print(f"  FA: {metrics['FA_valid']:.2f}%, RA: {metrics['RA_valid']:.2f}%, TA: {metrics['TA']:.2f}%")
        print(f"  MIA-Entropy: {metrics['MIA_entropy']:.4f}, MIA-SCRUB: {metrics['MIA_scrub']:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='MIA Comparison Evaluation')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--experiment', type=str, default='all', 
                        choices=['all', 'full', 'sub', 'random'],
                        help='Which experiment to run (full, sub, random, or all)')
    parser.add_argument('--include_lira', action='store_true',
                        help='Include Offline LiRA evaluation (no shadow models needed)')
    parser.add_argument('--output', type=str, default='results/mia_comparison.md',
                        help='Output markdown file')
    parser.add_argument('--models', type=str, default='all',
                        help='Comma-separated list of models to evaluate: pretrain,retrain,mumis or "all"')
    args = parser.parse_args()
    
    # Parse models to evaluate
    if args.models.lower() == 'all':
        args.eval_methods = ['pretrain', 'retrain', 'mumis']
    else:
        args.eval_methods = [m.strip().lower() for m in args.models.split(',')]
    print(f"Models to evaluate: {args.eval_methods}")
    
    all_results = {}
    markdown_output = []
    
    markdown_output.append("# MIA Comparison Results")
    markdown_output.append("")
    markdown_output.append("## Experimental Setup")
    markdown_output.append("")
    markdown_output.append("- **Model**: ResNet18")
    markdown_output.append(f"- **Seed**: {args.seed}")
    markdown_output.append("- **Methods evaluated**: " + ", ".join(args.eval_methods))
    markdown_output.append("")
    markdown_output.append("### Settings")
    markdown_output.append("- **full**: CIFAR-100, forget class 69 (rocket)")
    markdown_output.append("- **sub**: CIFAR-20, forget class 71 (sea)")
    markdown_output.append("- **random**: CIFAR-10, forget ratio 0.1")
    markdown_output.append("")
    markdown_output.append("### MIA Methods")
    markdown_output.append("- **MIA-Entropy**: Uses entropy of softmax predictions (lower is better, 0 = perfect)")
    markdown_output.append("- **MIA-SCRUB**: Uses cross-entropy loss (closer to 0.5 is better)")
    markdown_output.append("- **MIA-LiRA**: Offline Likelihood Ratio Attack (closer to 0.5 is better, no shadow models needed)")
    markdown_output.append("")
    
    # Determine which settings to run
    if args.experiment == 'all':
        settings_to_run = ['full', 'sub', 'random']
    else:
        settings_to_run = [args.experiment]
    
    # Run experiments for each setting
    for setting_name in settings_to_run:
        results = run_setting_experiment(setting_name, args)
        all_results[setting_name] = results
        markdown_output.append(generate_markdown_table(
            results, 
            SETTINGS[setting_name]['description']
        ))
        markdown_output.append("")
    
    # Add detailed results
    markdown_output.append("## Detailed Results")
    markdown_output.append("")
    
    for setting_name, results in all_results.items():
        markdown_output.append(f"### {SETTINGS[setting_name]['description']}")
        for model_name, metrics in results.items():
            markdown_output.append(f"\n**{model_name}**:")
            markdown_output.append(f"- Retain Acc (train/valid): {metrics['RA_train']:.2f}% / {metrics['RA_valid']:.2f}%")
            markdown_output.append(f"- Forget Acc (train/valid): {metrics['FA_train']:.2f}% / {metrics['FA_valid']:.2f}%")
            markdown_output.append(f"- Test Acc: {metrics['TA']:.2f}%")
            markdown_output.append(f"- MIA-Entropy: {metrics['MIA_entropy']:.4f}")
            markdown_output.append(f"- MIA-SCRUB: {metrics['MIA_scrub']:.4f} ± {metrics['MIA_scrub_std']:.4f}")
            if metrics['MIA_lira'] is not None:
                markdown_output.append(f"- MIA-LiRA: {metrics['MIA_lira']:.4f}")
            markdown_output.append("")
    
    # Save markdown output
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        f.write('\n'.join(markdown_output))
    
    print(f"\n\nResults saved to {args.output}")
    print("\n" + "="*60)
    print("MARKDOWN OUTPUT:")
    print("="*60)
    print('\n'.join(markdown_output))
    
    # Also save as JSON for further processing
    json_output = args.output.replace('.md', '.json')
    
    # Convert tensor values to floats for JSON serialization
    json_results = {}
    for setting_name, exp_results in all_results.items():
        json_results[setting_name] = {}
        for model_name, metrics in exp_results.items():
            json_results[setting_name][model_name] = {
                k: float(v) if isinstance(v, (torch.Tensor, np.floating)) else v
                for k, v in metrics.items()
            }
    
    with open(json_output, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"JSON results saved to {json_output}")


if __name__ == '__main__':
    main()
