#!/usr/bin/env python3
"""
Resume training or fine-tune a ResNet-50 model from a checkpoint.

This script loads model weights from a specified checkpoint and continues training.
It starts with a fresh optimizer state, which is suitable for fine-tuning.

Usage:
  python resume_train.py --data_dir dataset --resume_ckpt runs/resnet50/best_model.pt --out_dir runs/resnet50_finetune --epochs 15
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Import necessary components from the original training script
from resnet50 import (
    build_model, build_transforms, ToRGB, set_requires_grad,
    configure_optimizers, mixup_data, get_labels, build_weighted_sampler, FocalLoss
)

from tqdm import tqdm
import numpy as np

def train_resumed(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"[INFO] Using device: {device}")

    # --- Build model ---
    model, stem, l1, l2, l3, l4 = build_model(use_se=args.use_se, pretrained=not args.no_pretrained)

    # --- Load checkpoint to resume from ---
    if not os.path.exists(args.resume_ckpt):
        raise FileNotFoundError(f"Checkpoint not found at: {args.resume_ckpt}")

    print(f"[INFO] Loading model weights from: {args.resume_ckpt}")
    try:
        ckpt = torch.load(args.resume_ckpt, map_location='cpu', weights_only=False)
    except TypeError:
        ckpt = torch.load(args.resume_ckpt, map_location='cpu')

    state = ckpt.get('model_state', ckpt.get('model_state_dict', ckpt))
    model.load_state_dict(state, strict=False) # Use strict=False to be flexible
    print("[INFO] Model weights loaded successfully.")

    # Freeze layers according to the unfreezing schedule for the new training run
    set_requires_grad(stem, False)
    set_requires_grad(l1, False)
    set_requires_grad(l2, False)
    set_requires_grad(l3, False)
    set_requires_grad(l4, False)
    set_requires_grad(model.head, True)

    model.to(device)

    # --- Data Loading ---
    train_dir = Path(args.data_dir) / 'train'
    val_dir = Path(args.data_dir) / 'val'
    if not train_dir.exists():
        raise SystemExit(f"Train folder not found: {train_dir}")

    common_tfms = [ToRGB()]
    train_tfms = transforms.Compose(common_tfms + [build_transforms(args.img_size, args.rot_deg, train=True, norm=args.norm)])
    val_tfms = transforms.Compose(common_tfms + [build_transforms(args.img_size, train=False, norm=args.norm)])

    if val_dir.exists():
        train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
        val_ds = datasets.ImageFolder(val_dir, transform=val_tfms)
    else:
        print(f"[WARN] Val folder not found: {val_dir}; creating 90/10 hold-out from train.")
        base_ds = datasets.ImageFolder(train_dir)
        indices = torch.randperm(len(base_ds), generator=torch.Generator().manual_seed(42))
        train_ds = Subset(datasets.ImageFolder(train_dir, transform=train_tfms), indices[:int(0.9 * len(base_ds))])
        val_ds = Subset(datasets.ImageFolder(train_dir, transform=val_tfms), indices[int(0.9 * len(base_ds)):])

    pin = (device.type == 'cuda')
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)

    # --- Loss & Optimizer (fresh start) ---
    labels_train = get_labels(train_ds)
    pos_weight_val = float(len(labels_train) - sum(labels_train)) / max(1, sum(labels_train))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device))
    print("[INFO] Starting with a fresh optimizer state.")
    optimizer = configure_optimizers(model, model.head, l3, l4, l2, l1, stem,
                                     lr_head=args.lr_head, lr_l4=args.lr_l4, lr_l3=args.lr_l3,
                                     lr_l2=args.lr_l2, lr_l1=args.lr_l1, lr_stem=args.lr_stem,
                                     weight_decay=args.weight_decay)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    scaler = torch.amp.GradScaler('cuda', enabled=(args.amp and device.type == 'cuda'))
    best_score = -1.0
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # --- Training Loop ---
    for epoch in range(1, args.epochs + 1):
        model.train()
        # Progressive unfreezing schedule
        if epoch == args.warmup_epochs + 1:
            set_requires_grad(l3, True); set_requires_grad(l4, True)
            print("Unfroze layer3 and layer4.")
        if epoch == args.warmup_epochs + 3:
            set_requires_grad(l2, True)
            print("Unfroze layer2.")
        if epoch == args.warmup_epochs + 5:
            set_requires_grad(l1, True); set_requires_grad(stem, True)
            print("Unfroze layer1 and stem.")

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.float().to(device)
            optimizer.zero_grad()
            use_amp = (args.amp and device.type == 'cuda')
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, labels)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # Validation
        model.eval()
        val_loss, all_probs, all_labels = 0.0, [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.float().to(device)
                logits = model(imgs)
                val_loss += criterion(logits, labels).item() * imgs.size(0)
                all_probs.append(torch.sigmoid(logits).cpu())
                all_labels.append(labels.cpu())

        val_loss /= len(val_ds)
        y_true = torch.cat(all_labels).numpy()
        y_prob = torch.cat(all_probs).numpy()

        from sklearn.metrics import roc_auc_score, average_precision_score
        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        print(f"Val loss={val_loss:.4f} roc_auc={roc_auc:.3f} pr_auc={pr_auc:.3f}")

        scheduler.step(val_loss)
        if pr_auc > best_score:
            best_score = pr_auc
            torch.save({'model_state': model.state_dict()}, out_dir / 'best_model.pt')
            print(f"Saved best model at epoch {epoch}.")

    print("Fine-tuning complete.")

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Resume training from a checkpoint.')
    # Required args
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--resume_ckpt', required=True, help='Path to the checkpoint to resume training from.')
    ap.add_argument('--out_dir', required=True, help='Directory to save the new fine-tuned models.')
    # Training control
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--warmup_epochs', type=int, default=2)
    # Model and data args (should ideally match the original training, but can be changed)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--img_size', type=int, default=224)
    ap.add_argument('--rot_deg', type=float, default=10.0)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--amp', action='store_true', help='Enable mixed precision (AMP) on CUDA')

    ap.add_argument('--use_se', action='store_true')
    ap.add_argument('--no_pretrained', action='store_true')
    ap.add_argument('--norm', type=str, default='imagenet', choices=['imagenet', 'per_image'])
    # Learning rates for the fresh optimizer
    ap.add_argument('--lr_head', type=float, default=1e-4) # Lower LR for fine-tuning
    ap.add_argument('--lr_l4', type=float, default=5e-5)
    ap.add_argument('--lr_l3', type=float, default=2e-5)
    ap.add_argument('--lr_l2', type=float, default=1e-5)
    ap.add_argument('--lr_l1', type=float, default=1e-5)
    ap.add_argument('--lr_stem', type=float, default=1e-5)
    ap.add_argument('--weight_decay', type=float, default=1e-4)

    args = ap.parse_args()
    train_resumed(args)

