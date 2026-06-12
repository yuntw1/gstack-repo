"""
augment.py — GPU에서 실행되는 증강 (2 vCPU 환경에서 CPU 부담 없음)
"""

import torch
import torch.nn as nn


class SpecAugment(nn.Module):
    """
    주파수/시간 마스킹을 GPU 텐서 위에서 직접 수행.
    DataLoader가 CPU로 mel 로드 → 배치가 GPU로 이동 후 이 모듈 통과.
    """
    def __init__(self, freq_mask_param: int = 24, time_mask_param: int = 64, num_masks: int = 2):
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_masks = num_masks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, n_mels, T)
        if not self.training:
            return x
        B, C, F, T = x.shape
        out = x.clone()
        for _ in range(self.num_masks):
            # freq mask
            f = torch.randint(0, self.freq_mask_param + 1, (B,), device=x.device)
            f0 = torch.randint(0, F - self.freq_mask_param, (B,), device=x.device)
            for b in range(B):
                out[b, :, f0[b]: f0[b] + f[b], :] = 0.0

            # time mask
            t = torch.randint(0, self.time_mask_param + 1, (B,), device=x.device)
            t0 = torch.randint(0, T - self.time_mask_param, (B,), device=x.device)
            for b in range(B):
                out[b, :, :, t0[b]: t0[b] + t[b]] = 0.0
        return out


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    """
    GPU에서 mixup. alpha=0이면 그냥 통과.
    반환: mixed_x, y_a, y_b, lam
    """
    if alpha <= 0:
        return x, y, y, 1.0

    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    batch_size = x.size(0)
    idx = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
