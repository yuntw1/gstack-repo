"""
ensemble.py — OOF 기반 가중 앙상블 + 최종 제출 생성
사용법: python src/ensemble.py --logits outputs/exp01_fold0/test_logits.npy outputs/exp02_fold0/test_logits.npy
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def oof_accuracy(oof_logit_path: str, oof_label_path: str) -> float:
    logits = np.load(oof_logit_path)
    labels = np.load(oof_label_path)
    preds = logits.argmax(1)
    return (preds == labels).mean()


def ensemble_logits(logit_paths: list, weights: list = None) -> np.ndarray:
    """
    여러 모델의 logit .npy를 가중 평균.
    weights=None → 균등 가중치.
    weights를 OOF accuracy로 설정하면 좋은 모델에 더 많이 실림.
    """
    logits_list = [np.load(p) for p in logit_paths]
    assert len({l.shape for l in logits_list}) == 1, "logit 크기가 다름 — 테스트셋 확인"

    if weights is None:
        weights = [1.0] * len(logits_list)
    weights = np.array(weights, dtype=float)
    weights /= weights.sum()

    ensemble = sum(w * l for w, l in zip(weights, logits_list))
    return ensemble  # (N, num_classes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--logits", nargs="+", required=True, help="test logit .npy 경로 목록")
    parser.add_argument("--oof_logits", nargs="+", default=[], help="OOF logit .npy (가중치 자동 계산용)")
    parser.add_argument("--oof_labels", nargs="+", default=[], help="OOF label .npy")
    parser.add_argument("--out", default="outputs/ensemble_submit.csv")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)

    # OOF accuracy로 가중치 계산
    weights = None
    if args.oof_logits and args.oof_labels:
        assert len(args.oof_logits) == len(args.logits)
        assert len(args.oof_labels) == len(args.logits)
        oof_accs = [oof_accuracy(ol, ol_label)
                    for ol, ol_label in zip(args.oof_logits, args.oof_labels)]
        print("OOF accuracy 기반 가중치:")
        for path, acc in zip(args.logits, oof_accs):
            print(f"  {os.path.basename(path)}: {acc:.4f}")
        weights = oof_accs
    else:
        print("OOF 없음 → 균등 가중치 사용")

    ensemble = ensemble_logits(args.logits, weights)
    preds = ensemble.argmax(1)

    # 라벨 매핑 (첫 번째 체크포인트에서 읽거나 meta.csv에서)
    meta_df = pd.read_csv(cfg.data.meta_csv)
    idx2label = {i: l for i, l in enumerate(sorted(meta_df["label"].unique()))}

    submit_df = pd.read_csv(cfg.data.submit_csv)
    submit_df["label"] = [idx2label[p] for p in preds]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    submit_df.to_csv(args.out, index=False)
    print(f"앙상블 제출 파일: {args.out}")
    print(f"예측 분포:\n{submit_df['label'].value_counts()}")


if __name__ == "__main__":
    main()
