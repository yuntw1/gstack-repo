"""
dataset.py — mel 사전캐싱 기반 데이터셋
2 vCPU 환경에서 A100을 굶기지 않으려면 mel을 미리 뽑아 .npy에 저장해야 함.
"""

import os
import hashlib
import numpy as np
import pandas as pd
import librosa
import torch
from torch.utils.data import Dataset
from pathlib import Path


def compute_mel(wav_path: str, cfg) -> np.ndarray:
    y, _ = librosa.load(wav_path, sr=cfg.audio.sample_rate, mono=True)
    clip_samples = int(cfg.audio.sample_rate * cfg.audio.clip_sec)

    # 짧으면 패딩, 길면 중앙 크롭
    if len(y) < clip_samples:
        y = np.pad(y, (0, clip_samples - len(y)))
    else:
        start = (len(y) - clip_samples) // 2
        y = y[start: start + clip_samples]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=cfg.audio.sample_rate,
        n_mels=cfg.audio.n_mels,
        n_fft=cfg.audio.n_fft,
        hop_length=cfg.audio.hop_length,
        fmin=cfg.audio.fmin,
        fmax=cfg.audio.fmax,
    )
    mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    return mel  # (n_mels, T)


def _cache_path(wav_path: str, cache_dir: str, cfg) -> str:
    key = hashlib.md5(f"{wav_path}{cfg.audio.sample_rate}{cfg.audio.n_mels}{cfg.audio.clip_sec}".encode()).hexdigest()
    return os.path.join(cache_dir, f"{key}.npy")


def precompute_mels(meta_df: pd.DataFrame, cfg, force: bool = False):
    """대회 시작 후 1회 실행. 이후엔 캐시에서 바로 로드."""
    cache_dir = cfg.data.cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    total = len(meta_df)
    done = 0
    for _, row in meta_df.iterrows():
        cp = _cache_path(row["filepath"], cache_dir, cfg)
        if force or not os.path.exists(cp):
            mel = compute_mel(row["filepath"], cfg)
            np.save(cp, mel)
        done += 1
        if done % 100 == 0 or done == total:
            print(f"  mel cache: {done}/{total}", end="\r")
    print(f"\n  mel cache 완료: {cache_dir}")


class AudioDataset(Dataset):
    def __init__(self, meta_df: pd.DataFrame, cfg, label2idx: dict, training: bool = True):
        self.meta = meta_df.reset_index(drop=True)
        self.cfg = cfg
        self.label2idx = label2idx
        self.training = training
        self.cache_dir = cfg.data.cache_dir
        self.clip_samples_frames = self._compute_frame_len()

    def _compute_frame_len(self):
        # mel의 시간 축 길이 계산
        clip_samples = int(self.cfg.audio.sample_rate * self.cfg.audio.clip_sec)
        return 1 + (clip_samples - self.cfg.audio.n_fft) // self.cfg.audio.hop_length

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        row = self.meta.iloc[idx]
        cp = _cache_path(row["filepath"], self.cache_dir, self.cfg)

        if os.path.exists(cp):
            mel = np.load(cp)
        else:
            # 캐시 누락시 실시간 계산 (느리지만 안전망)
            mel = compute_mel(row["filepath"], self.cfg)

        # 정규화 (per-sample)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)

        # (1, n_mels, T) → CNN은 3채널 복제, AST는 별도 처리
        mel = torch.from_numpy(mel).unsqueeze(0)  # (1, n_mels, T)

        label = self.label2idx[row["label"]]
        return mel, label


class AudioDatasetTTA(Dataset):
    """추론 전용 — 다중 윈도우 크롭 (TTA)"""
    def __init__(self, meta_df: pd.DataFrame, cfg, label2idx: dict, n_crops: int = 5):
        self.meta = meta_df.reset_index(drop=True)
        self.cfg = cfg
        self.label2idx = label2idx
        self.n_crops = n_crops
        self.cache_dir = cfg.data.cache_dir

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        row = self.meta.iloc[idx]
        wav_path = row["filepath"]

        y, _ = librosa.load(wav_path, sr=self.cfg.audio.sample_rate, mono=True)
        clip_samples = int(self.cfg.audio.sample_rate * self.cfg.audio.clip_sec)

        crops = []
        for i in range(self.n_crops):
            if len(y) <= clip_samples:
                yc = np.pad(y, (0, clip_samples - len(y)))
            else:
                max_start = len(y) - clip_samples
                start = int(i * max_start / max(self.n_crops - 1, 1))
                yc = y[start: start + clip_samples]

            mel = librosa.feature.melspectrogram(
                y=yc, sr=self.cfg.audio.sample_rate,
                n_mels=self.cfg.audio.n_mels, n_fft=self.cfg.audio.n_fft,
                hop_length=self.cfg.audio.hop_length,
                fmin=self.cfg.audio.fmin, fmax=self.cfg.audio.fmax,
            )
            mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
            mel = (mel - mel.mean()) / (mel.std() + 1e-6)
            crops.append(torch.from_numpy(mel).unsqueeze(0))

        mels = torch.stack(crops)  # (n_crops, 1, n_mels, T)
        label = self.label2idx.get(row.get("label", ""), 0)
        return mels, label
