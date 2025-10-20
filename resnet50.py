#!/usr/bin/env python3
"""
Train a ResNet-50 (or SE-ResNet-50) baseline for binary classification on ultrasound images.

Features:
- Backbone: torchvision/timm ResNet-50 or SE-ResNet-50 (via timm)
- Head: GAP -> Linear(512, ReLU) -> Dropout(0.3) -> Linear(1)
- Loss: BCEWithLogitsLoss (sigmoid applied at inference)
- Progressive unfreezing schedule:
  * Warmup 5–10 epochs: freeze stem + layers1–2, train head only (default warmup=6)
  * After warmup: unfreeze layer3 and layer4 with differential learning rates
    - head: 3e-4, layer4: 1e-4, layer3: 7e-5 (configurable)
- Optional mixup(alpha=0.2) for mild regularization
- Augmentations: basic + rotation up to ±10 degrees (configurable)
- Handles grayscale images by converting to 3 channels
- Preserves folder structure: expects data_dir with train/ and val/ subfolders (ImageFolder)

Usage examples:
  python resnet50_train.py --data_dir enhanced_images --out_dir runs/resnet50 --epochs 25 \
      --batch_size 16 --use_se --warmup_epochs 6

If you have RadImageNet weights, you can pass a checkpoint for backbone via --backbone_ckpt.

Requirements: torch, torchvision, timm, numpy, opencv-python (optional), tqdm
"""
import argparse
import os
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

try:
    import timm  # for SE-ResNet and flexible backbones
except Exception:
    timm = None

from tqdm import tqdm

# -------------------- Model --------------------

class ResNet50Head(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 512, p_drop: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(hidden_dim, 1),  # logits for BCEWithLogits
        )

    def forward(self, x):
        return self.head(x)


def build_model(use_se: bool = False, pretrained: bool = True, backbone_ckpt: str = None,
                head_hidden_dim: int = 512, dropout_p: float = 0.3):
    """Build backbone + custom head. If backbone_ckpt provided, load state_dict to backbone.
    Returns model, and references to stem/layers1-4 to manage freezing.
    """
    if use_se:
        if timm is None:
            raise RuntimeError("timm is required for SE-ResNet-50. Install with: pip install timm")
        backbone = timm.create_model('se_resnet50', pretrained=pretrained, num_classes=0, global_pool='avg')
        feat_dim = backbone.num_features
        # timm exposes layers as layer1..; stem often in backbone.conv1 + bn1 + act1 + maxpool
        stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.act1, backbone.maxpool)
        layer1, layer2, layer3, layer4 = backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
    else:
        from torchvision.models import resnet50, ResNet50_Weights
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = resnet50(weights=weights)
        # Remove fc, keep avgpool
        feat_dim = base.fc.in_features
        # Build new model with explicit parts
        stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        layer1, layer2, layer3, layer4 = base.layer1, base.layer2, base.layer3, base.layer4
        avgpool = base.avgpool
        backbone = nn.Sequential()  # not used directly; we will assemble a full model below
        # We'll create a wrapper module with stem..layer4..avgpool
        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = stem
                self.layer1 = layer1
                self.layer2 = layer2
                self.layer3 = layer3
                self.layer4 = layer4
                self.avgpool = avgpool
            def forward(self, x):
                x = self.stem(x)
                x = self.layer1(x)
                x = self.layer2(x)
                x = self.layer3(x)
                x = self.layer4(x)
                x = self.avgpool(x)
                x = torch.flatten(x, 1)
                return x
        backbone = Backbone()

    # Load custom backbone checkpoint if provided
    if backbone_ckpt and os.path.isfile(backbone_ckpt):
        sd = torch.load(backbone_ckpt, map_location='cpu')
        # try different keys
        if 'state_dict' in sd:
            sd = sd['state_dict']
        try:
            backbone.load_state_dict(sd, strict=False)
            print(f"Loaded backbone checkpoint: {backbone_ckpt}")
        except Exception as e:
            print(f"[WARN] Could not load backbone_ckpt strictly: {e}")

    # Complete model: backbone features + head
    head = ResNet50Head(in_features=feat_dim, hidden_dim=head_hidden_dim, p_drop=dropout_p)

    class FullModel(nn.Module):
        def __init__(self, backbone, head, use_se):
            super().__init__()
            self.use_se = use_se
            self.backbone = backbone
            self.head = head
        def forward(self, x):
            if self.use_se and hasattr(self.backbone, 'forward'):  # timm model returns pooled features
                feats = self.backbone(x)
                if feats.dim() == 4:
                    feats = torch.flatten(nn.functional.adaptive_avg_pool2d(feats, 1), 1)
            else:
                feats = self.backbone(x)
            logits = self.head(feats)
            return logits.squeeze(1)

    model = FullModel(backbone, head, use_se)

    # For freezing control, expose parts
    if use_se:
        stem_ref = stem
        l1, l2, l3, l4 = layer1, layer2, layer3, layer4
    else:
        stem_ref = model.backbone.stem
        l1 = model.backbone.layer1
        l2 = model.backbone.layer2
        l3 = model.backbone.layer3
        l4 = model.backbone.layer4

    return model, stem_ref, l1, l2, l3, l4


# -------------------- Data --------------------

class NormalizePerImage:
    def __call__(self, img_tensor: torch.Tensor):
        # img_tensor: CxHxW in [0,1]
        mean = img_tensor.mean(dim=(1,2), keepdim=True)
        std = img_tensor.std(dim=(1,2), keepdim=True).clamp(min=1e-6)
        return (img_tensor - mean) / std


def build_transforms(img_size: int = 224, rot_deg: float = 10.0, train: bool = True, norm: str = 'imagenet'):
    tfms = []
    tfms.append(transforms.Resize((img_size, img_size)))
    if train:
        tfms.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
            transforms.RandomAffine(degrees=rot_deg, translate=(0.04, 0.04), scale=(0.95, 1.05)),
        ])
    tfms.append(transforms.ToTensor())
    # Normalization options
    if norm == 'imagenet':
        tfms.append(transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225]))
    elif norm == 'per_image':
        tfms.append(NormalizePerImage())
    else:
        # default to imagenet if unknown
        tfms.append(transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225]))
    return transforms.Compose(tfms)


def maybe_to_rgb(img):
    # If grayscale PIL Image, convert to 3-channel
    if img.mode != 'RGB':
        return img.convert('RGB')
    return img


class ToRGB:
    def __call__(self, img):
        return maybe_to_rgb(img)


# -------------------- Mixup --------------------

def mixup_data(x, y, alpha=0.2):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size()[0]
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


# -------------------- Training helpers --------------------
import numpy as np
from torch.utils.data import Subset, WeightedRandomSampler

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float | None = None, reduction: str = 'mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
    def forward(self, logits, targets):
        # targets: float tensor 0/1
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p = torch.sigmoid(logits)
        pt = torch.where(targets == 1, p, 1 - p)
        loss = (1 - pt).pow(self.gamma) * bce
        if self.alpha is not None:
            alpha_t = torch.where(targets == 1, torch.tensor(self.alpha, device=logits.device), torch.tensor(1 - self.alpha, device=logits.device))
            loss = alpha_t * loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

def set_requires_grad(module: nn.Module, requires_grad: bool):
    for p in module.parameters():
        p.requires_grad = requires_grad


def configure_optimizers(model, head, l3, l4, l2=None, l1=None, stem=None,
                          lr_head=3e-4, lr_l4=1e-4, lr_l3=7e-5, lr_l2=5e-5, lr_l1=3e-5, lr_stem=3e-5,
                          weight_decay=1e-4):
    params = [
        {"params": head.parameters(), "lr": lr_head},
        {"params": l4.parameters(), "lr": lr_l4},
        {"params": l3.parameters(), "lr": lr_l3},
    ]
    if l2 is not None:
        params.append({"params": l2.parameters(), "lr": lr_l2})
    if l1 is not None:
        params.append({"params": l1.parameters(), "lr": lr_l1})
    if stem is not None:
        params.append({"params": stem.parameters(), "lr": lr_stem})
    optimizer = optim.AdamW(params, weight_decay=weight_decay)
    return optimizer


def get_labels(dataset_or_subset):
    # Return a list of labels aligned with the samples of the dataset_or_subset
    if isinstance(dataset_or_subset, Subset):
        base = dataset_or_subset.dataset
        idxs = dataset_or_subset.indices
        targets = getattr(base, 'targets', None)
        if targets is None:
            # Fallback: derive from samples
            return [base.samples[i][1] for i in idxs]
        return [targets[i] for i in idxs]
    else:
        targets = getattr(dataset_or_subset, 'targets', None)
        if targets is not None:
            return list(targets)
        return [y for _, y in getattr(dataset_or_subset, 'samples')]


def build_weighted_sampler(labels):
    # weights inversely proportional to class frequency
    labels = np.array(labels)
    classes, counts = np.unique(labels, return_counts=True)
    freq = {c: max(1, cnt) for c, cnt in zip(classes, counts)}
    weights = [1.0 / freq[y] for y in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True), freq


# -------------------- Main train loop --------------------

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')

    model, stem, l1, l2, l3, l4 = build_model(use_se=args.use_se, pretrained=not args.no_pretrained,
                                              backbone_ckpt=args.backbone_ckpt)

    # Freeze all first
    set_requires_grad(stem, False)
    set_requires_grad(l1, False)
    set_requires_grad(l2, False)
    set_requires_grad(l3, False)
    set_requires_grad(l4, False)
    # Head always trainable
    set_requires_grad(model.head, True)

    model.to(device)

    # Data
    train_dir = Path(args.data_dir) / 'train'
    val_dir = Path(args.data_dir) / 'val'
    if not train_dir.exists():
        raise SystemExit(f"Train folder not found: {train_dir}")

    # torchvision ImageFolder expects subfolders per class; if it's a single-class dataset,
    # you can keep all images under any single subfolder name (e.g., 'pos').
    common_tfms = [ToRGB()]
    train_tfms = transforms.Compose(common_tfms + [build_transforms(args.img_size, args.rot_deg, train=True, norm=args.norm)])
    val_tfms = transforms.Compose(common_tfms + [build_transforms(args.img_size, args.rot_deg, train=False, norm=args.norm)])

    if val_dir.exists():
        train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
        val_ds = datasets.ImageFolder(val_dir, transform=val_tfms)
    else:
        print(f"[WARN] Val folder not found: {val_dir}; creating 90/10 hold-out from train.")
        base_ds = datasets.ImageFolder(train_dir)  # no transform for indexing only
        n_total = len(base_ds)
        n_train = int(0.9 * n_total)
        g = torch.Generator().manual_seed(42)
        indices = torch.randperm(n_total, generator=g)
        idx_train = indices[:n_train]
        idx_val = indices[n_train:]
        train_ds = torch.utils.data.Subset(datasets.ImageFolder(train_dir, transform=train_tfms), idx_train)
        val_ds = torch.utils.data.Subset(datasets.ImageFolder(train_dir, transform=val_tfms), idx_val)

    # Build loaders (optionally weighted sampler)
    pin = (device.type == 'cuda')
    if device.type != 'cuda' and args.workers > 0:
        print('[INFO] Running on CPU, setting num_workers=0 to reduce overhead.')
        args.workers = 0

    # Class balancing
    labels_train = get_labels(train_ds)
    n_pos = sum(1 for y in labels_train if y == 1)
    n_neg = len(labels_train) - n_pos
    pos_weight_val = float(n_neg) / float(max(1, n_pos))

    sampler = None
    if args.weighted_sampler:
        sampler, freq = build_weighted_sampler(labels_train)
        print(f"[INFO] Using WeightedRandomSampler with class freq: {freq}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=(sampler is None), sampler=sampler,
                              num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin)

    # Loss & optimizer (choose between BCE and Focal)
    if args.loss == 'focal':
        alpha = args.focal_alpha if args.focal_alpha >= 0 else None
        criterion = FocalLoss(gamma=args.focal_gamma, alpha=alpha)
        print(f"[INFO] Using FocalLoss(gamma={args.focal_gamma}, alpha={alpha})")
    else:
        if args.no_pos_weight:
            criterion = nn.BCEWithLogitsLoss()
        else:
            criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device))
            print(f"[INFO] Using pos_weight={pos_weight_val:.4f}")

    optimizer = configure_optimizers(model, model.head, l3, l4, l2, l1, stem,
                                     lr_head=args.lr_head, lr_l4=args.lr_l4, lr_l3=args.lr_l3,
                                     lr_l2=args.lr_l2, lr_l1=args.lr_l1, lr_stem=args.lr_stem,
                                     weight_decay=args.weight_decay)

    # AMP scaler (PyTorch >=2.0 API)
    scaler = torch.amp.GradScaler('cuda', enabled=(args.amp and device.type == 'cuda'))

    # Scheduler + Early stopping
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    best_score = -1.0
    epochs_no_improve = 0
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Progressive unfreezing
        if epoch == args.warmup_epochs + 1:
            set_requires_grad(l3, True)
            set_requires_grad(l4, True)
            print("Unfroze layer3 and layer4.")
        if epoch == args.warmup_epochs + 3:
            set_requires_grad(l2, True)
            print("Unfroze layer2.")
        if epoch == args.warmup_epochs + 5:
            set_requires_grad(l1, True)
            set_requires_grad(stem, True)
            print("Unfroze layer1 and stem.")

        total_loss, total_correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.float().to(device)

            optimizer.zero_grad()
            use_amp = (args.amp and device.type == 'cuda')
            with torch.amp.autocast('cuda', enabled=use_amp):
                if args.mixup_alpha > 0:
                    imgs_mix, ya, yb, lam = mixup_data(imgs, labels, args.mixup_alpha)
                    logits = model(imgs_mix)
                    loss = lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb)
                else:
                    logits = model(imgs)
                    loss = criterion(logits, labels)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                total_loss += loss.item() * imgs.size(0)
                total_correct += (preds == labels).sum().item()
                total += imgs.size(0)
                pbar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{total_correct/total:.3f}")

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        all_probs, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.float().to(device)
                logits = model(imgs)
                loss = criterion(logits, labels)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()

                val_loss += loss.item() * imgs.size(0)
                val_correct += (preds == labels).sum().item()
                val_total += imgs.size(0)

                all_probs.append(probs.detach().cpu())
                all_labels.append(labels.detach().cpu())

        val_loss /= max(1, val_total)
        val_acc = val_correct / max(1, val_total)

        # Metrics
        auc, pr_auc = None, None
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score
            y_true = torch.cat(all_labels).numpy()
            y_prob = torch.cat(all_probs).numpy()
            auc = roc_auc_score(y_true, y_prob)
            pr_auc = average_precision_score(y_true, y_prob)
        except Exception:
            pass

        msg = f"Val loss={val_loss:.4f} acc={val_acc:.3f}"
        if auc is not None:
            msg += f" roc_auc={auc:.3f}"
        if pr_auc is not None:
            msg += f" pr_auc={pr_auc:.3f}"
        print(msg)

        # Step scheduler on loss
        scheduler.step(val_loss)

        # Early stopping based on primary metric (prefer pr_auc)
        if args.primary_metric == 'pr_auc' and pr_auc is not None:
            score = pr_auc
        elif args.primary_metric == 'roc_auc' and auc is not None:
            score = auc
        else:
            score = val_acc

        if score > best_score:
            best_score = score
            epochs_no_improve = 0
            ckpt = {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'best_score': best_score,
                'args': vars(args),
            }
            torch.save(ckpt, out_dir / 'best_model.pt')
            print(f"Saved best model at epoch {epoch}.")
        else:
            epochs_no_improve += 1
            if epoch >= args.min_epochs and args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {args.early_stop_patience} epochs).")
                break

    # Final save
    torch.save({'model_state': model.state_dict(), 'args': vars(args)}, out_dir / 'last_model.pt')
    print("Training complete.")


# -------------------- CLI --------------------

def main():
    ap = argparse.ArgumentParser(description='Train ResNet-50/SE-ResNet-50 with progressive unfreezing.')
    ap.add_argument('--data_dir', required=True, help='Dataset root with train/ and val/ subfolders (ImageFolder layout)')
    ap.add_argument('--out_dir', required=True, help='Where to save checkpoints and logs')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--warmup_epochs', type=int, default=6, help='Freeze stem+layer1+layer2 during these epochs')
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--img_size', type=int, default=224)
    ap.add_argument('--rot_deg', type=float, default=10.0, help='Max rotation degrees for train augmentation')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cpu', action='store_true', help='Force CPU even if CUDA is available')
    # Backbone options
    ap.add_argument('--use_se', action='store_true', help='Use SE-ResNet-50 (requires timm)')
    ap.add_argument('--no_pretrained', action='store_true', help='Do not load ImageNet pretrained weights')
    ap.add_argument('--backbone_ckpt', type=str, default=None, help='Optional backbone checkpoint (e.g., RadImageNet)')
    # LRs (differential)
    ap.add_argument('--lr_head', type=float, default=3e-4)
    ap.add_argument('--lr_l4', type=float, default=1e-4)
    ap.add_argument('--lr_l3', type=float, default=7e-5)
    ap.add_argument('--lr_l2', type=float, default=5e-5)
    ap.add_argument('--lr_l1', type=float, default=3e-5)
    ap.add_argument('--lr_stem', type=float, default=3e-5)
    ap.add_argument('--weight_decay', type=float, default=1e-4)
    # Regularization & losses
    ap.add_argument('--mixup_alpha', type=float, default=0.0, help='Set to 0.2 to enable mild mixup')
    ap.add_argument('--head_hidden_dim', type=int, default=512, help='Hidden dimension of the model head')
    ap.add_argument('--dropout_p', type=float, default=0.3, help='Dropout probability in the head')
    ap.add_argument('--label_smoothing', type=float, default=0.0, help='Label smoothing factor for BCE loss (e.g., 0.1)')

    ap.add_argument('--loss', type=str, default='bce', choices=['bce','focal'], help='Loss function (bce or focal)')
    ap.add_argument('--focal_gamma', type=float, default=2.0)
    ap.add_argument('--focal_alpha', type=float, default=-1.0, help='Set in [0,1] or -1 to disable alpha weighting')
    ap.add_argument('--weighted_sampler', action='store_true', help='Use WeightedRandomSampler for class balance')
    ap.add_argument('--no_pos_weight', action='store_true', help='Disable pos_weight in BCEWithLogitsLoss')
    # Optimization controls
    ap.add_argument('--primary_metric', type=str, default='pr_auc', choices=['pr_auc','roc_auc','acc'], help='Metric to select best model and early stopping')
    ap.add_argument('--min_epochs', type=int, default=0, help='Minimum number of epochs to train before early stopping can occur')

    ap.add_argument('--early_stop_patience', type=int, default=0, help='Early stop patience in epochs (0 = disable)')
    ap.add_argument('--amp', action='store_true', help='Enable mixed precision (AMP) on CUDA')
    # Normalization choice
    ap.add_argument('--norm', type=str, default='imagenet', choices=['imagenet','per_image'], help='Normalization strategy')

    args = ap.parse_args()
    train(args)


if __name__ == '__main__':
    main()

