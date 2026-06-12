"""
train.py — 학습 메인 루프
사용법: python src/train.py --config configs/default.yaml --fold 0
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from omegaconf import OmegaConf
import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import AudioDataset, precompute_mels
from src.models import build_model
from src.augment import SpecAugment, mixup_data, mixup_criterion
from src.cv import make_folds, get_fold_df


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, scaler, criterion, spec_aug, cfg, device):
    model.train()
    spec_aug.train()
    total_loss, correct, total = 0.0, 0, 0
    alpha = cfg.augment.mixup_alpha

    for mel, labels in loader:
        mel = mel.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # GPU 증강
        mel = spec_aug(mel)
        mel, y_a, y_b, lam = mixup_data(mel, labels, alpha=alpha)

        optimizer.zero_grad(set_to_none=True)
        with autocast(dtype=torch.bfloat16, enabled=cfg.train.amp):
            logits = model(mel)
            if alpha > 0:
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
            else:
                loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * mel.size(0)
        preds = logits.argmax(1)
        correct += (lam * (preds == y_a).float() + (1 - lam) * (preds == y_b).float()).sum().item()
        total += mel.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device, amp: bool):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for mel, labels in loader:
        mel = mel.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast(dtype=torch.bfloat16, enabled=amp):
            logits = model(mel)
            loss = criterion(logits, labels)
        total_loss += loss.item() * mel.size(0)
        preds = logits.argmax(1)
        correct += (preds == labels).sum().item()
        total += mel.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def main(cfg, fold: int):
    set_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}  |  fold: {fold}  |  model: {cfg.train.model}")

    # ── 데이터 준비 ─────────────────────────────
    meta_df = pd.read_csv(cfg.data.meta_csv)
    label2idx = {l: i for i, l in enumerate(sorted(meta_df["label"].unique()))}
    idx2label = {v: k for k, v in label2idx.items()}
    num_classes = cfg.train.num_classes or len(label2idx)
    print(f"클래스 수: {num_classes}  |  샘플 수: {len(meta_df)}")

    # mel 사전 캐싱 (이미 있으면 스킵)
    print("mel 캐시 확인...")
    precompute_mels(meta_df, cfg)

    # CV 분할
    meta_df = make_folds(meta_df, n_folds=cfg.train.n_folds, seed=cfg.train.seed)
    train_df, val_df = get_fold_df(meta_df, fold)
    print(f"train: {len(train_df)}  |  val: {len(val_df)}")

    train_ds = AudioDataset(train_df, cfg, label2idx, training=True)
    val_ds = AudioDataset(val_df, cfg, label2idx, training=False)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.train.batch_size, shuffle=True,
        num_workers=cfg.train.num_workers, pin_memory=True,
        persistent_workers=cfg.train.num_workers > 0, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.train.batch_size * 2, shuffle=False,
        num_workers=cfg.train.num_workers, pin_memory=True,
        persistent_workers=cfg.train.num_workers > 0,
    )

    # ── 모델 / 옵티마이저 ────────────────────────
    model = build_model(cfg, num_classes).to(device)
    spec_aug = SpecAugment(
        freq_mask_param=cfg.augment.spec_aug.freq_mask_param,
        time_mask_param=cfg.augment.spec_aug.time_mask_param,
        num_masks=cfg.augment.spec_aug.num_masks,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)
    scaler = GradScaler(enabled=cfg.train.amp)

    # ── wandb ────────────────────────────────────
    exp_name = f"{cfg.output.experiment}_fold{fold}"
    wandb.init(
        project="audio_competition",
        name=exp_name,
        config=OmegaConf.to_container(cfg, resolve=True),
        mode=os.environ.get("WANDB_MODE", "online"),
    )

    # ── 학습 루프 ─────────────────────────────────
    out_dir = os.path.join(cfg.output.dir, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    best_val_acc = 0.0
    best_ckpt = os.path.join(out_dir, "best.pth")

    for epoch in range(cfg.train.epochs):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, scaler, criterion, spec_aug, cfg, device)
        val_loss, val_acc, val_preds, val_labels = validate(model, val_loader, criterion, device, cfg.train.amp)
        scheduler.step()
        elapsed = time.time() - t0

        wandb.log({"tr_loss": tr_loss, "tr_acc": tr_acc,
                   "val_loss": val_loss, "val_acc": val_acc,
                   "lr": scheduler.get_last_lr()[0], "epoch": epoch})

        print(f"Epoch {epoch+1:3d}/{cfg.train.epochs}  "
              f"tr_acc={tr_acc:.4f}  val_acc={val_acc:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "val_acc": val_acc, "label2idx": label2idx}, best_ckpt)
            print(f"  ★ 체크포인트 저장: val_acc={val_acc:.4f}")

    print(f"\n[fold {fold}] 최고 val_acc: {best_val_acc:.4f}  →  {best_ckpt}")

    # OOF 예측 저장 (앙상블용)
    oof_path = os.path.join(out_dir, "oof_preds.npy")
    np.save(oof_path, val_preds)
    np.save(os.path.join(out_dir, "oof_labels.npy"), val_labels)
    np.save(os.path.join(out_dir, "oof_indices.npy"), val_df.index.values)
    print(f"OOF 예측 저장: {oof_path}")

    wandb.finish()
    return best_val_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    main(cfg, args.fold)
