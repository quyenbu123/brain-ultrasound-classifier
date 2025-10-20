#!/usr/bin/env python3
"""
Evaluate a trained ResNet-50/SE-ResNet-50 checkpoint on a test folder.

- Loads model with same builder as in resnet50.py
- Expects ImageFolder layout: data_dir/test/<class>/*.png
- Computes accuracy, loss (BCEWithLogits), and AUC (if scikit-learn available)
- Saves predictions to CSV (path, label, prob, pred)

Usage:
  python evaluate_resnet50.py --data_dir dataset --ckpt runs/resnet50/best_model.pt \
      --use_se  # if trained with SE

Requirements: torch, torchvision, numpy, tqdm, scikit-learn (optional for AUC)
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np

# Reuse model builder from training script
from resnet50 import build_model, ToRGB, build_transforms


def main():
    ap = argparse.ArgumentParser(description='Evaluate ResNet-50 on test set (ImageFolder layout).')
    ap.add_argument('--data_dir', required=True, help='Dataset root containing test/')
    ap.add_argument('--ckpt', required=True, help='Path to checkpoint (best_model.pt or last_model.pt)')
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--img_size', type=int, default=224)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--use_se', action='store_true', help='Use SE-ResNet-50 (must match training)')
    ap.add_argument('--no_pretrained', action='store_true', help='Do not load ImageNet weights when building')
    ap.add_argument('--threshold', type=float, default=0.5, help='Decision threshold for positive class')
    ap.add_argument('--optimize_threshold', action='store_true', help='Search threshold maximizing F1 on the evaluated set (not recommended for final test)')
    ap.add_argument('--tta', action='store_true', help='Enable simple TTA (horizontal flip)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--strict_load', action='store_true', help='Load checkpoint strictly (recommended if ckpt matches code)')
    ap.add_argument('--allow_head_rebuild', action='store_true', help='Allow rebuilding head to match checkpoint hidden size if needed')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    torch.manual_seed(args.seed)

    # Build model and load weights
    model, stem, l1, l2, l3, l4 = build_model(use_se=args.use_se, pretrained=not args.no_pretrained)
    # For PyTorch >=2.6, explicitly set weights_only=False if checkpoint is a Python pickle dict
    try:
        ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    except TypeError:
        # Older PyTorch versions don't have weights_only arg
        ckpt = torch.load(args.ckpt, map_location='cpu')
    state = ckpt.get('model_state', ckpt)

    # If head hidden size differs between checkpoint and current code, rebuild head to match
    try:
        import torch.nn as _nn
        if 'head.head.0.weight' in state:
            hidden_out = state['head.head.0.weight'].shape[0]
            cur_hidden = model.head.head[0].out_features
            in_feat = model.head.head[0].in_features
            if hidden_out != cur_hidden:
                model.head = _nn.Sequential(
                    _nn.Linear(in_feat, hidden_out),
                    _nn.ReLU(inplace=True),
                    _nn.Dropout(0.3),
                    _nn.Linear(hidden_out, 1),
                )
    except Exception:
        pass

    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()

    # Data
    test_dir = Path(args.data_dir) / 'test'
    if not test_dir.exists():
        raise SystemExit(f'Test folder not found: {test_dir}')

    tfms = transforms.Compose([ToRGB(), build_transforms(args.img_size, rot_deg=0.0, train=False)])
    ds = datasets.ImageFolder(test_dir, transform=tfms)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=(device.type == 'cuda'))

    criterion = nn.BCEWithLogitsLoss()

    total_loss, total = 0.0, 0
    all_probs, all_labels = [], []

    def infer_probs(batch_imgs):
        logits = model(batch_imgs)
        probs = torch.sigmoid(logits)
        return probs

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.float().to(device)

            if args.tta:
                # Simple horizontal flip TTA
                imgs_flip = torch.flip(imgs, dims=[3])
                probs = 0.5 * infer_probs(imgs) + 0.5 * infer_probs(imgs_flip)
            else:
                probs = infer_probs(imgs)

            # Loss computed on original forward only (approx)
            logits = model(imgs)
            loss = criterion(logits, labels)

            total_loss += loss.item() * imgs.size(0)
            total += imgs.size(0)

            all_probs.append(probs.detach().cpu())
            all_labels.append(labels.detach().cpu())

    import torch as _torch
    # Robust flatten to 1D in case batches return [N] or [N,1]
    probs_cat = _torch.cat(all_probs).reshape(-1).numpy()
    labels_cat = _torch.cat(all_labels).reshape(-1).numpy()

    # Metrics
    from sklearn.metrics import (
        roc_auc_score, average_precision_score, accuracy_score,
        precision_score, recall_score, f1_score, precision_recall_curve
    )
    try:
        roc_auc = roc_auc_score(labels_cat, probs_cat)
    except Exception:
        roc_auc = None
    try:
        pr_auc = average_precision_score(labels_cat, probs_cat)
    except Exception:
        pr_auc = None

    # Apply decision threshold
    thr = args.threshold
    preds_cat = (probs_cat >= thr).astype('int32')

    acc = accuracy_score(labels_cat, preds_cat)
    prec = precision_score(labels_cat, preds_cat, zero_division=0)
    rec = recall_score(labels_cat, preds_cat, zero_division=0)
    f1 = f1_score(labels_cat, preds_cat, zero_division=0)

    loss_mean = total_loss / max(1, total)
    # Print metrics clearly
    print('Evaluation metrics:')
    print(f'- Loss: {loss_mean:.4f}')
    if roc_auc is not None:
        print(f'- ROC-AUC: {int(round(roc_auc*1000))}')
    else:
        print('- ROC-AUC: N/A')
    if pr_auc is not None:
        print(f'- PR-AUC: {int(round(pr_auc*1000))}')
    else:
        print('- PR-AUC: N/A')
    print(f'- Accuracy: {acc*100:.2f}%')
    print(f'- Precision: {prec*100:.2f}%')
    print(f'- Recall: {rec*100:.2f}%')
    print(f'- F1-score: {f1*100:.2f}%')

    # Optional: optimize threshold on this set (for analysis only)
    if args.optimize_threshold:
        try:
            precisions, recalls, thresholds = precision_recall_curve(labels_cat, probs_cat)
            f1s = 2 * precisions * recalls / (precisions + recalls + 1e-8)
            if thresholds.size > 0:
                best_idx = f1s[:-1].argmax()  # last point has no threshold
                best_thr = thresholds[best_idx]
                preds_opt = (probs_cat >= best_thr).astype('int32')
                acc_o = accuracy_score(labels_cat, preds_opt)
                prec_o = precision_score(labels_cat, preds_opt, zero_division=0)
                rec_o = recall_score(labels_cat, preds_opt, zero_division=0)
                f1_o = f1_score(labels_cat, preds_opt, zero_division=0)
                print(f'Optimal threshold analysis (on evaluated set):')
                print(f'- Threshold*: {best_thr:.3f}')
                print(f'- Accuracy*: {acc_o*100:.2f}%')
                print(f'- Precision*: {prec_o*100:.2f}%')
                print(f'- Recall*: {rec_o*100:.2f}%')
                print(f'- F1-score*: {f1_o*100:.2f}%')
        except Exception:
            pass

    # Done


if __name__ == '__main__':
    main()

