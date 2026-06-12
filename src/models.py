"""
models.py — config.train.model 값으로 모델 선택
지원: efficientnet_b2, convnext_small, cnn14, ast
"""

import torch
import torch.nn as nn
import timm


def build_model(cfg, num_classes: int) -> nn.Module:
    name = cfg.train.model
    pretrained = cfg.train.pretrained

    if name in ("efficientnet_b2", "efficientnet_b0", "efficientnet_b3",
                "convnext_small", "convnext_tiny", "resnet50", "tf_efficientnetv2_s"):
        return _timm_mel_model(name, num_classes, pretrained)

    elif name == "ast":
        return _ast_model(num_classes, pretrained)

    elif name == "cnn14":
        return _cnn14_model(num_classes, pretrained)

    else:
        raise ValueError(f"Unknown model: {name}. 지원: efficientnet_b2 | convnext_small | ast | cnn14")


# ─── timm 계열 (mel → 3채널 이미지 취급) ──────────────────────────────────────

class TimmMelModel(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int, pretrained: bool):
        super().__init__()
        # mel은 1채널 → in_chans=1로 만들거나, 3채널 복제
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            in_chans=1,
            num_classes=num_classes,
        )

    def forward(self, x):
        # x: (B, 1, n_mels, T)
        return self.backbone(x)


def _timm_mel_model(name, num_classes, pretrained):
    return TimmMelModel(name, num_classes, pretrained)


# ─── Audio Spectrogram Transformer (AST) ──────────────────────────────────────
# MIT/ast-finetuned-audioset-10-10-0.4593 (HuggingFace) 또는 timm ast_medium_patch16_384

class ASTMelModel(nn.Module):
    """
    HuggingFace transformers의 ASTModel을 쓰거나,
    timm의 vit_base_patch16_384를 mel용으로 adapt.
    여기서는 timm을 기본으로 — 오프라인 환경 호환성 높음.
    """
    def __init__(self, num_classes: int, pretrained: bool):
        super().__init__()
        # AST는 패치 임베딩이 spectrogram 크기 가정.
        # timm 'vit_base_patch16_224'로 adapt하거나 HF ASTForAudioClassification 사용.
        # 대회날 규칙 확인 후 HF 버전으로 교체 가능.
        try:
            from transformers import ASTForAudioClassification, AutoFeatureExtractor
            self._use_hf = True
            self.model = ASTForAudioClassification.from_pretrained(
                "MIT/ast-finetuned-audioset-10-10-0.4593",
                num_labels=num_classes,
                ignore_mismatched_sizes=True,
            )
        except Exception:
            # HF 없으면 timm ViT로 fallback
            self._use_hf = False
            self.model = timm.create_model(
                "vit_base_patch16_224",
                pretrained=pretrained,
                in_chans=1,
                num_classes=num_classes,
                img_size=(128, 256),
            )

    def forward(self, x):
        # x: (B, 1, n_mels, T)
        if self._use_hf:
            # HF AST expects (B, T, n_mels)
            x_hf = x.squeeze(1).permute(0, 2, 1)  # (B, T, n_mels)
            out = self.model(input_values=x_hf)
            return out.logits
        else:
            return self.model(x)


def _ast_model(num_classes, pretrained):
    return ASTMelModel(num_classes, pretrained)


# ─── CNN14 (PANNs) ────────────────────────────────────────────────────────────

class CNN14(nn.Module):
    """
    PANNs CNN14 경량 재구현.
    오리지널: https://github.com/qiuqiangkong/audioset_tagging_cnn
    pretrained=True면 PANNs 공개 체크포인트 자동 다운로드 시도.
    """
    def __init__(self, num_classes: int, pretrained: bool):
        super().__init__()

        def _block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            _block(1, 64),   nn.AvgPool2d(2),
            _block(64, 128), nn.AvgPool2d(2),
            _block(128, 256),nn.AvgPool2d(2),
            _block(256, 512),nn.AvgPool2d(2),
            _block(512, 1024),nn.AvgPool2d(2),
            _block(1024, 2048),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, num_classes),
        )

        if pretrained:
            self._load_pretrained()

    def _load_pretrained(self):
        import urllib.request
        url = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth"
        ckpt_path = "pretrained/cnn14.pth"
        os.makedirs("pretrained", exist_ok=True)
        if not os.path.exists(ckpt_path):
            print("CNN14 pretrained weights 다운로드 중...")
            urllib.request.urlretrieve(url, ckpt_path)
        state = torch.load(ckpt_path, map_location="cpu")["model"]
        # classifier 제외하고 로드 (클래스 수 다름)
        state = {k: v for k, v in state.items() if "fc_audioset" not in k}
        self.load_state_dict(state, strict=False)
        print("CNN14 pretrained weights 로드 완료 (classifier 제외)")

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


import os
def _cnn14_model(num_classes, pretrained):
    return CNN14(num_classes, pretrained)
