#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
#  run_experiment.sh — 대회 당일 실험 실행 템플릿
#  사용법: bash scripts/run_experiment.sh <config> <실험명>
#  예시:   bash scripts/run_experiment.sh configs/efficientnet.yaml exp_effb2
# ─────────────────────────────────────────────────────────────────────

set -e

CONFIG=${1:-configs/default.yaml}
EXP=${2:-exp01}

echo "=============================================="
echo "Config: $CONFIG"
echo "Experiment: $EXP"
echo "=============================================="

# Step 1: mel 사전계산 (이미 있으면 빠름)
echo "[1/4] mel 사전계산..."
python scripts/precompute_mel.py --config "$CONFIG"

# Step 2: 5-fold 학습 (원하는 fold만 선택 가능)
# 시간 없으면 fold 0~2만 돌리고 앙상블 가중치는 그 3개로
echo "[2/4] 학습 (fold 0~4)..."
for fold in 0 1 2 3 4; do
    echo "--- fold $fold ---"
    python src/train.py --config "$CONFIG" --fold "$fold"
done

# Step 3: 각 fold 최적 체크포인트로 test 추론
echo "[3/4] 추론 (TTA)..."
LOGIT_PATHS=()
OOF_LOGIT_PATHS=()
OOF_LABEL_PATHS=()

for fold in 0 1 2 3 4; do
    OUT_DIR="outputs/${EXP}_fold${fold}"
    CKPT="${OUT_DIR}/best.pth"
    LOGIT="${OUT_DIR}/test_logits.npy"

    python src/infer.py \
        --config "$CONFIG" \
        --ckpt "$CKPT" \
        --out "$LOGIT"

    LOGIT_PATHS+=("$LOGIT")
    OOF_LOGIT_PATHS+=("${OUT_DIR}/oof_preds.npy")
    OOF_LABEL_PATHS+=("${OUT_DIR}/oof_labels.npy")
done

# Step 4: 앙상블
echo "[4/4] 앙상블..."
python src/ensemble.py \
    --config "$CONFIG" \
    --logits "${LOGIT_PATHS[@]}" \
    --oof_logits "${OOF_LOGIT_PATHS[@]}" \
    --oof_labels "${OOF_LABEL_PATHS[@]}" \
    --out "outputs/${EXP}_ensemble_submit.csv"

echo "=============================================="
echo "완료: outputs/${EXP}_ensemble_submit.csv"
echo "=============================================="
