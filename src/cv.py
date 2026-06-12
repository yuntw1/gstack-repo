"""
cv.py — 누수 없는 GroupKFold CV
group_id = 녹음 출처/파일 원본 ID. 같은 녹음에서 잘린 클립이 train/val에 동시에 들어가면 LB 폭망.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def make_folds(meta_df: pd.DataFrame, n_folds: int = 5, stratified: bool = True, seed: int = 42) -> pd.DataFrame:
    """
    meta_df 필수 컬럼: filepath, label, group_id
    반환: fold 컬럼 추가된 DataFrame
    """
    assert "group_id" in meta_df.columns, "meta.csv에 group_id 컬럼 필수 (녹음 출처 ID)"
    assert "label" in meta_df.columns
    assert "filepath" in meta_df.columns

    df = meta_df.copy().reset_index(drop=True)
    df["fold"] = -1

    if stratified:
        kf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = kf.split(df, df["label"], df["group_id"])
    else:
        kf = GroupKFold(n_splits=n_folds)
        split_iter = kf.split(df, groups=df["group_id"])

    for fold_idx, (_, val_idx) in enumerate(split_iter):
        df.loc[val_idx, "fold"] = fold_idx

    _verify_no_leak(df)
    return df


def _verify_no_leak(df: pd.DataFrame):
    """같은 group_id가 train/val에 동시에 있으면 경고."""
    n_folds = df["fold"].nunique()
    for fold in range(n_folds):
        val_groups = set(df[df["fold"] == fold]["group_id"].unique())
        train_groups = set(df[df["fold"] != fold]["group_id"].unique())
        leak = val_groups & train_groups
        if leak:
            print(f"[경고] fold {fold}: {len(leak)}개 group_id 누수 감지 → {list(leak)[:5]}")
        else:
            val_n = (df["fold"] == fold).sum()
            print(f"  fold {fold}: val {val_n}개, 누수 없음")


def get_fold_df(df: pd.DataFrame, fold: int):
    train_df = df[df["fold"] != fold].reset_index(drop=True)
    val_df = df[df["fold"] == fold].reset_index(drop=True)
    return train_df, val_df


def cv_lb_gap_monitor(local_cv_acc: float, lb_acc: float):
    """제출 후 로컬 CV ↔ LB gap 기록. gap 크면 누수 의심."""
    gap = abs(local_cv_acc - lb_acc)
    print(f"  로컬 CV acc: {local_cv_acc:.4f}  |  LB acc: {lb_acc:.4f}  |  gap: {gap:.4f}")
    if gap > 0.05:
        print("  [경고] gap > 5% → 누수 또는 분포 시프트 의심. GroupKFold 확인 권장.")
    else:
        print("  [OK] gap 정상 범위 — 로컬 CV 믿고 달려도 됨.")
