"""
scripts/precompute_mel.py — H0 직후 1회 실행. mel 전체 사전계산.
사용법: python scripts/precompute_mel.py --config configs/default.yaml
"""

import argparse
import os
import sys
import pandas as pd
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import precompute_mels

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true", help="캐시 무시하고 재계산")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    meta_df = pd.read_csv(cfg.data.meta_csv)

    # test 데이터도 있으면 같이
    test_df = None
    if os.path.exists(cfg.data.submit_csv):
        test_df = pd.read_csv(cfg.data.submit_csv)

    all_df = meta_df if test_df is None else pd.concat([meta_df, test_df], ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["filepath"]).reset_index(drop=True)

    print(f"전처리 대상: {len(all_df)}개 파일")
    precompute_mels(all_df, cfg, force=args.force)
    print("완료.")
