"""Cổng kiểm tra ảnh đầu vào: ảnh có phải lá chè không, trước khi đưa cho mô hình phân loại bệnh.

Mô hình phân loại chỉ biết 7 nhãn và softmax luôn cộng lại bằng 1, nên ảnh gì nó cũng gán một nhãn bệnh.
Cổng này dùng DINOv2-small (đóng băng) để lấy đặc trưng ảnh, rồi một lớp tuyến tính nhỏ chia ba nhóm:
lá chè, cây khác, vật khác. Điểm lá chè thấp thì từ chối, lưng chừng thì vẫn phân loại nhưng kèm cảnh báo. Cách huấn luyện và số đo: data/leaf_gate/README.md.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

logger = logging.getLogger("tea_leaf_api.leaf_gate")

BACKBONE = "vit_small_patch14_dinov2.lvd142m"
TEA, OTHER_PLANT, OTHER_THING = 0, 1, 2
MIN_DETAIL = 3.0  # độ lệch chuẩn mức xám; ảnh trơn một màu gần 0

_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@dataclass(frozen=True)
class GateResult:
    is_tea_leaf: bool
    is_sure: bool
    tea_score: float
    reason: str


class LeafGate:
    def __init__(self) -> None:
        self._backbone: Optional[torch.nn.Module] = None
        self._device = torch.device("cpu")
        self.threshold = 0.15
        self.sure = 0.5

    @property
    def is_loaded(self) -> bool:
        return self._backbone is not None

    def load(self, folder: Path, device: torch.device, threshold: Optional[float] = None) -> None:
        import timm
        from safetensors.torch import load_file
        from timm.models.vision_transformer import checkpoint_filter_fn

        net = timm.create_model(BACKBONE, pretrained=False, num_classes=0, img_size=224)
        net.load_state_dict(checkpoint_filter_fn(load_file(str(folder / "dinov2_small.safetensors")), net))
        head = np.load(folder / "head.npz")
        self._mean, self._scale, self._weight, self._bias = (
            torch.from_numpy(head[name].astype(np.float32)).to(device) for name in ("mean", "scale", "weight", "bias")
        )
        self.threshold = float(head["threshold"]) if threshold is None else threshold
        self.sure = max(self.threshold, float(head["sure"]))
        self._device = device
        self._backbone = net.eval().to(device)
        logger.info("Cổng kiểm tra lá chè đã sẵn sàng (ngưỡng %.2f).", self.threshold)

    def check(self, image: Image.Image) -> GateResult:
        """Chấm một ảnh RGB. Lấy trung bình ảnh gốc và ảnh lật ngang cho ổn định."""
        if self._backbone is None:
            raise RuntimeError("Cổng kiểm tra lá chè chưa được nạp.")
        if float(np.asarray(image.convert("L").resize((64, 64))).std()) < MIN_DETAIL:
            return GateResult(False, True, 0.0, "Ảnh gần như trơn một màu, không thấy lá nào. Hãy chụp lại cận cảnh một lá chè.")
        view = _transform(image)
        batch = torch.stack([view, view.flip(-1)]).to(self._device)
        with torch.inference_mode():
            tokens = self._backbone.forward_features(batch)
            features = torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=1)
            logits = ((features - self._mean) / self._scale) @ self._weight.T + self._bias
            scores = torch.softmax(logits, dim=1).mean(0).tolist()
        if scores[TEA] >= self.sure:
            return GateResult(True, True, scores[TEA], "")
        if scores[TEA] >= self.threshold:
            return GateResult(True, False, scores[TEA], (
                "Chưa chắc ảnh này là lá chè nên kết quả có thể sai. "
                "Hãy chụp lại gần hơn, đủ sáng, một lá nằm giữa ảnh."
            ))
        if scores[OTHER_PLANT] >= scores[OTHER_THING]:
            reason = (
                "Ảnh giống lá hoặc bộ phận của cây khác, không giống lá chè, nên hệ thống không chẩn đoán bệnh. "
                "Nếu đúng là lá chè, hãy chụp lại gần hơn, đủ sáng, một lá nằm giữa ảnh."
            )
        else:
            reason = "Ảnh không phải lá cây nên hệ thống không chẩn đoán bệnh. Hãy chụp cận cảnh một lá chè, đủ sáng."
        return GateResult(False, True, scores[TEA], reason)


leaf_gate = LeafGate()
