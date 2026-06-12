"""
scripts/make_meta.py — 대회 데이터를 meta.csv 형식으로 변환하는 예시
대회마다 폴더 구조가 다르니 이 파일을 현장에서 수정해서 사용.

기대 출력 컬럼:
  filepath  : 오디오 파일 절대/상대 경로
  label     : 클래스명 (문자열)
  group_id  : 녹음 출처 ID (누수 방지용 GroupKFold key)
              - 같은 녹음/세션에서 자른 클립은 같은 group_id여야 함
              - 없으면 파일명 prefix로 추정 (아래 예시)
"""

import os
import argparse
import pandas as pd
from pathlib import Path

# ── 대회 데이터 구조 예시 1: 폴더명 = 클래스명 ─────────────────────────────
# data/train/
#   whale_call/  001.wav  002.wav ...
#   background/  ...
def from_class_folders(data_dir: str, out_path: str):
    rows = []
    for label_dir in sorted(Path(data_dir).iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        for wav in sorted(label_dir.glob("*.wav")):
            # group_id: 파일명에서 숫자 접두사 추출 (ex: "rec001_clip03.wav" → "rec001")
            stem = wav.stem
            group_id = stem.rsplit("_", 1)[0] if "_" in stem else stem
            rows.append({"filepath": str(wav), "label": label, "group_id": group_id})

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"meta.csv 저장: {out_path}  ({len(df)}행)")
    print(df["label"].value_counts())


# ── 대회 데이터 구조 예시 2: CSV 제공 ──────────────────────────────────────
def from_provided_csv(csv_path: str, audio_dir: str, out_path: str):
    df = pd.read_csv(csv_path)
    # 대회마다 컬럼명 다름 — 아래를 실제 컬럼명으로 수정
    df = df.rename(columns={
        "filename": "filepath",
        "target": "label",
    })
    df["filepath"] = df["filepath"].apply(lambda x: os.path.join(audio_dir, x))

    if "group_id" not in df.columns:
        # group_id 없으면 파일명 prefix로 추정
        df["group_id"] = df["filepath"].apply(
            lambda x: Path(x).stem.rsplit("_", 1)[0]
        )

    df.to_csv(out_path, index=False)
    print(f"meta.csv 저장: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["folders", "csv"], default="folders")
    parser.add_argument("--data_dir", default="data/train")
    parser.add_argument("--csv", default="data/train.csv")
    parser.add_argument("--audio_dir", default="data/train")
    parser.add_argument("--out", default="data/meta.csv")
    args = parser.parse_args()

    if args.mode == "folders":
        from_class_folders(args.data_dir, args.out)
    else:
        from_provided_csv(args.csv, args.audio_dir, args.out)
