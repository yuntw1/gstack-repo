"""
infer.py — 단일 모델 추론 + TTA
사용법: python src/infer.py --config configs/default.yaml --ckpt outputs/exp01_fold0/best.pth
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import AudioDataset, AudioDatasetTTA, precompute_mels
from src.models import build_model


@torch.no_grad()
def infer_tta(model, test_df, cfg, label2idx, device, n_crops: int = 5):
    """n_crops > 0이면 TTA, 0이면 중앙 크롭 단일 추론."""
    if n_crops > 0:
        ds = AudioDatasetTTA(test_df, cfg, label2idx, n_crops=n_crops)
    else:
        ds = AudioDataset(test_df, cfg, label2idx, training=False)

    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False,
                        num_workers=cfg.train.num_workers, pin_memory=True)

    model.eval()
    all_logits = []

    for batch in loader:
        mel, _ = batch
        if n_crops > 0:
            # mel: (B, n_crops, 1, n_mels, T) → 각 crop 추론 후 평균
            B, C, ch, F, T = mel.shape
            mel = mel.view(B * C, ch, F, T).to(device, non_blocking=True)
            with autocast(dtype=torch.bfloat16, enabled=cfg.train.amp):
                logits = model(mel)  # (B*C, num_classes)
            logits = logits.view(B, C, -1).mean(1)  # (B, num_classes) TTA 평균
        else:
            mel = mel.to(device, non_blocking=True)
            with autocast(dtype=torch.bfloat16, enabled=cfg.train.amp):
                logits = model(mel)

        all_logits.append(logits.float().cpu())

    return torch.cat(all_logits, dim=0)  # (N, num_classes)


def load_model_from_ckpt(ckpt_path: str, cfg, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    label2idx = ckpt["label2idx"]
    num_classes = len(label2idx)
    model = build_model(cfg, num_classes).to(device)
    model.load_state_dict(ckpt["model"])
    val_acc = ckpt.get("val_acc", 0.0)
    print(f"  로드: {ckpt_path}  val_acc={val_acc:.4f}  classes={num_classes}")
    return model, label2idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", default="outputs/preds.npy")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # test 데이터 (label 없어도 됨)
    test_df = pd.read_csv(cfg.data.submit_csv)
    if "label" not in test_df.columns:
        test_df["label"] = list(test_df.index)  # 더미

    precompute_mels(test_df, cfg)

    model, label2idx = load_model_from_ckpt(args.ckpt, cfg, device)

    n_crops = cfg.infer.tta_n_crops
    print(f"TTA crops: {n_crops}")
    logits = infer_tta(model, test_df, cfg, label2idx, device, n_crops=n_crops)
    preds = logits.argmax(1).numpy()
    idx2label = {v: k for k, v in label2idx.items()}
    pred_labels = [idx2label[p] for p in preds]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, logits.numpy())  # logit 저장 (앙상블용)

    # 제출 파일 생성
    submit_df = test_df.copy()
    submit_df["label"] = pred_labels
    submit_path = args.out.replace(".npy", "_submit.csv")
    submit_df[["id", "label"] if "id" in submit_df.columns else ["filepath", "label"]].to_csv(submit_path, index=False)
    print(f"제출 파일: {submit_path}")
    print(f"logit 저장: {args.out}")


if __name__ == "__main__":
    main()
