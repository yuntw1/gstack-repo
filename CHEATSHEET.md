# 대회 치트시트 — 인쇄해서 가져가라

## H0 체크리스트 (30분 안에)
- [ ] 지표 확인: accuracy 맞는지 (macro-F1이면 label_smoothing 낮추고 weighted loss 검토)
- [ ] 분류 vs 예측 (회귀면 헤더+손실만 교체)
- [ ] 클래스 수 + 분포 (심각한 불균형이면 StratifiedGroupKFold 확인)
- [ ] 샘플레이트 + 클립 길이 → configs/default.yaml audio 섹션 수정
- [ ] 사전학습 모델 허용 범위 (오디오 가중치 OK? ImageNet만? 랜덤만?)
- [ ] 제출 횟수 제한 / 일일 제한
- [ ] group_id 컬럼 확인 (없으면 make_meta.py에서 파일명 prefix로 추정)
- [ ] 베이스라인 코드 정독

## H0→H3 베이스라인 게이트 (비협상)
```bash
# 1. meta.csv 생성
python scripts/make_meta.py --mode folders --data_dir data/train --out data/meta.csv

# 2. mel 사전계산 (2 vCPU라 느림 — 먼저 시작하고 대기)
python scripts/precompute_mel.py --config configs/default.yaml

# 3. fold 0 학습
python src/train.py --config configs/default.yaml --fold 0

# 4. 추론 + 제출
python src/infer.py --config configs/default.yaml \
    --ckpt outputs/exp01_fold0/best.pth \
    --out outputs/exp01_fold0/test_logits.npy

# → outputs/exp01_fold0/test_logits_submit.csv 제출
```
**제출 1회 나오면 베이스라인 게이트 통과. 이후 3트랙 병렬 시작.**

## 3트랙 병렬 (H3~H20, GPU 큐로)
| 담당 | config | 역할 |
|---|---|---|
| 사람1 | default.yaml | 인프라(mel캐시/CV/제출) + efficientnet_b0 베이스라인 개선 |
| 사람2 | ast.yaml or cnn14.yaml | 오디오 사전학습 트랜스포머/CNN14 |
| 사람3 | efficientnet_b2.yaml | mel+EfficientNet + 증강 실험 |

**A100 큐 규칙: 노트북에서 코드·설정 완성 → 검증된 것만 서버 투입. 서버가 노는 시간 0.**

## H20 앙상블 (하드 컷오프)
```bash
# 여러 모델 logit 앙상블 (OOF accuracy 자동 가중치)
python src/ensemble.py \
    --config configs/default.yaml \
    --logits outputs/effb2_fold0/test_logits.npy \
             outputs/ast_fold0/test_logits.npy \
             outputs/cnn14_fold0/test_logits.npy \
    --oof_logits outputs/effb2_fold0/oof_preds.npy \
                 outputs/ast_fold0/oof_preds.npy \
                 outputs/cnn14_fold0/oof_preds.npy \
    --oof_labels outputs/effb2_fold0/oof_labels.npy \
                 outputs/ast_fold0/oof_labels.npy \
                 outputs/cnn14_fold0/oof_labels.npy \
    --out outputs/final_ensemble.csv
```

## LB gap 모니터링
```python
from src.cv import cv_lb_gap_monitor
cv_lb_gap_monitor(local_cv_acc=0.92, lb_acc=0.89)
# gap > 5% → 누수 의심
```

## 흔한 버그 즉답
| 증상 | 원인 | 해결 |
|---|---|---|
| CUDA OOM | 배치 너무 큼 | batch_size 절반으로 |
| 학습이 매우 느림 | mel 캐시 없이 실시간 계산 | precompute_mel.py 먼저 실행 |
| val_acc 안 오름 | LR 너무 높음 | lr: 1e-4 → 3e-5 |
| train_acc >> val_acc | 오버피팅 | spec_aug 강화, mixup_alpha 올리기 |
| NaN loss | LR 너무 높거나 mel 정규화 문제 | lr 낮추고 mel std 확인 |
| group_id 누수 경고 | 같은 녹음이 train/val 동시 | make_meta.py group_id 로직 수정 |

## 하이퍼파라미터 시작점
- LR: 파인튜닝 1e-4, 처음학습 3e-3
- batch_size: 64 (A100 80GB, mel 캐시 있으면 크게 가능)
- label_smoothing: 0.1
- SpecAugment: freq_mask=24, time_mask=64, num_masks=2
- mixup_alpha: 0.4 (0이면 비활성화)
- epochs: 파인튜닝 20~25, 처음학습 30~40
- amp: true (bf16, A100 필수)

## WANDB 오프라인 (서버 인터넷 안 될 경우)
```bash
WANDB_MODE=offline python src/train.py ...
# 나중에 sync:
wandb sync outputs/wandb/run-xxxxx
```
