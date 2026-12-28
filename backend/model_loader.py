import io
import logging
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

from config import BASE_DIR, CLASS_LOOKUP, CLASS_MAPPING, settings
from leaf_gate import GateResult, leaf_gate
from schemas import ClassProbability, PerModelPrediction, PredictionResponse

logger = logging.getLogger("tea_leaf_api.model_loader")

MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "densenet121": {
        "name": "DenseNet121",
        "description": "Mạng tích chập kết nối dày đặc (~28.5 MB), mạnh ở các đốm lá nhỏ.",
    },
    "resnet50": {
        "name": "ResNet50",
        "description": "Mạng residual sâu 50 tầng, trích xuất đặc trưng hình thái ổn định.",
    },
    "vit_b16": {
        "name": "ViT-B/16",
        "description": "Vision Transformer chia patch 16x16, nắm bắt ngữ cảnh toàn lá.",
    },
}


def _resolve_checkpoint_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (BASE_DIR / p)


def _find_unzipped_checkpoint_dir(root_dir: Path) -> Optional[Path]:
    """Tìm thư mục chứa trực tiếp data.pkl + version (hỗ trợ cả trường hợp lồng 1 cấp thư mục)."""
    if (root_dir / "data.pkl").is_file() and (root_dir / "version").is_file():
        return root_dir
    for child in sorted(root_dir.iterdir()):
        if child.is_dir() and (child / "data.pkl").is_file() and (child / "version").is_file():
            return child
    return None


def _extract_state_dict(checkpoint: Any) -> Dict[str, Any]:
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
        if "model" in checkpoint and isinstance(checkpoint["model"], dict):
            return checkpoint["model"]
        return checkpoint
    return checkpoint.state_dict() if hasattr(checkpoint, "state_dict") else checkpoint


def _load_state_dict_from_path(resolved_path: Path, device: torch.device) -> Dict[str, Any]:
    if resolved_path.is_file():
        checkpoint = torch.load(str(resolved_path), map_location=device, weights_only=False)
        return _extract_state_dict(checkpoint)

    if resolved_path.is_dir():
        ckpt_dir = _find_unzipped_checkpoint_dir(resolved_path)
        if ckpt_dir is None:
            raise FileNotFoundError(
                f"Thư mục '{resolved_path}' không chứa checkpoint PyTorch hợp lệ (thiếu data.pkl/version)."
            )
        archive_prefix = ckpt_dir.name
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            for file_path in sorted(ckpt_dir.rglob("*")):
                if file_path.is_file():
                    arcname = f"{archive_prefix}/{file_path.relative_to(ckpt_dir).as_posix()}"
                    zf.write(file_path, arcname)
        buf.seek(0)
        checkpoint = torch.load(buf, map_location=device, weights_only=False)
        return _extract_state_dict(checkpoint)

    raise FileNotFoundError(f"Không tìm thấy checkpoint tại đường dẫn: '{resolved_path}'")


def _build_architecture(model_key: str, num_classes: int) -> nn.Module:
    if model_key == "densenet121":
        net = models.densenet121(weights=None)
        net.classifier = nn.Linear(net.classifier.in_features, num_classes)
        return net
    if model_key == "resnet50":
        net = models.resnet50(weights=None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net
    if model_key == "vit_b16":
        net = models.vit_b_16(weights=None)
        net.heads.head = nn.Linear(net.heads.head.in_features, num_classes)
        return net
    raise ValueError(f"Kiến trúc mô hình '{model_key}' không được hỗ trợ.")


class TeaLeafModelLoader:
    """
    Trình quản lý nạp nhiều mô hình CV (DenseNet121, ResNet50, ViT-B/16)
    và chạy suy luận đơn lẻ hoặc Ensemble (soft-voting) cho 7 lớp bệnh lá chè.
    """

    def __init__(self):
        self.model: Optional[nn.Module] = None
        self.models: Dict[str, nn.Module] = {}
        self.model_paths: Dict[str, str] = {}
        self.device: torch.device = torch.device("cpu")
        self.is_loaded: bool = False
        self.model_path: str = ""
        self.num_classes: int = len(CLASS_MAPPING)

        # Pipeline tiền xử lý ảnh đầu vào dùng chung cho cả 3 kiến trúc (224x224 + ImageNet Norm)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _select_device(self, preferred_device: str) -> torch.device:
        """Chọn thiết bị tính toán (CPU hoặc CUDA)."""
        preferred = preferred_device.lower().strip()
        if preferred == "cuda":
            if torch.cuda.is_available():
                logger.info(f"Sử dụng GPU CUDA: {torch.cuda.get_device_name(0)}")
                return torch.device("cuda")
            logger.warning("Yêu cầu thiết bị CUDA nhưng hệ thống không có GPU tương thích! Tự động chuyển sang CPU.")
            return torch.device("cpu")
        if preferred == "auto":
            if torch.cuda.is_available():
                logger.info(f"Auto-detect: Sử dụng CUDA GPU ({torch.cuda.get_device_name(0)})")
                return torch.device("cuda")
            logger.info("Auto-detect: CUDA không khả dụng, sử dụng CPU.")
            return torch.device("cpu")
        logger.info("Sử dụng thiết bị CPU theo cấu hình.")
        return torch.device("cpu")

    def _load_single_model(self, model_key: str, raw_path: str) -> nn.Module:
        resolved = _resolve_checkpoint_path(raw_path)
        logger.info(f"Đang nạp {MODEL_SPECS[model_key]['name']} từ: {resolved} (device={self.device})...")
        state_dict = _load_state_dict_from_path(resolved, self.device)
        net = _build_architecture(model_key, self.num_classes)
        load_result = net.load_state_dict(state_dict, strict=True)
        logger.info(f"[{model_key}] Nạp trọng số thành công: {load_result}")
        net.to(self.device)
        net.eval()
        for param in net.parameters():
            param.requires_grad = False
        self.models[model_key] = net
        self.model_paths[model_key] = str(resolved)
        return net

    def load_all_models(self, preferred_device: Optional[str] = None) -> None:
        """Nạp toàn bộ các checkpoint CV khả dụng (DenseNet121, ResNet50, ViT-B/16)."""
        target_device_str = preferred_device or settings.DEVICE
        self.device = self._select_device(target_device_str)

        candidates = [
            ("densenet121", settings.MODEL_PATH),
            ("resnet50", settings.RESNET50_MODEL_PATH),
            ("vit_b16", settings.VIT_B16_MODEL_PATH),
        ]

        errors: List[str] = []
        for model_key, raw_path in candidates:
            if model_key in self.models:
                continue
            resolved = _resolve_checkpoint_path(raw_path)
            if not resolved.exists():
                logger.warning(f"Bỏ qua '{model_key}': không tìm thấy '{resolved}'.")
                continue
            try:
                self._load_single_model(model_key, raw_path)
            except Exception as exc:
                msg = f"Lỗi nạp '{model_key}' ({resolved}): {exc}"
                logger.error(msg, exc_info=True)
                errors.append(msg)

        if not self.models:
            detail = "; ".join(errors) if errors else "Không tìm thấy bất kỳ checkpoint nào."
            raise RuntimeError(f"Không nạp được mô hình CV nào: {detail}")

        self._load_leaf_gate()

        default_key = self.resolved_default_model()
        primary_key = default_key if default_key in self.models else next(iter(self.models))
        self.model = self.models[primary_key]
        self.model_path = self.model_paths[primary_key]
        self.is_loaded = True
        logger.info(
            "Các mô hình CV đã sẵn sàng: %s (mặc định: %s)",
            ", ".join(self.models.keys()),
            default_key,
        )

    def _load_leaf_gate(self) -> None:
        """Nạp cổng kiểm tra lá chè. Thiếu tệp thì vẫn phân loại được, nhưng ảnh lạ sẽ không bị chặn."""
        if not settings.LEAF_GATE_ENABLED or leaf_gate.is_loaded:
            return
        try:
            leaf_gate.load(_resolve_checkpoint_path(settings.LEAF_GATE_PATH), self.device, settings.LEAF_GATE_THRESHOLD)
        except Exception as exc:
            logger.error("Không nạp được cổng kiểm tra lá chè, ảnh ngoài phạm vi sẽ KHÔNG bị chặn: %s", exc)

    def _reject(self, filename: str, gate: GateResult, model_id: str, elapsed_ms: float) -> PredictionResponse:
        """Kết quả cho ảnh không phải lá chè: không kèm nhãn hay xác suất bệnh nào."""
        logger.info("Từ chối ảnh '%s': không phải lá chè (điểm %.3f).", filename, gate.tea_score)
        return PredictionResponse(
            success=True,
            filename=filename,
            class_id=-1,
            disease="Not a tea leaf",
            disease_vi="Không phải ảnh lá chè",
            confidence=0.0,
            all_probabilities=[],
            inference_time_ms=round(elapsed_ms, 2),
            device_used=str(self.device),
            model_used=model_id,
            model_display_name="Cổng kiểm tra lá chè",
            is_tea_leaf=False,
            tea_leaf_score=round(gate.tea_score, 4),
            verification_status="not_tea_leaf",
            verification_reason=gate.reason,
        )

    def load_model(self, model_path: Optional[str] = None, preferred_device: Optional[str] = None) -> None:
        """Giữ tương thích ngược cho script gọi load_model(); tự động nạp toàn bộ model nếu không chỉ định file riêng."""
        if self.is_loaded and model_path is None:
            logger.info("Các mô hình đã được nạp trước đó, bỏ qua thao tác nạp lại.")
            return
        if model_path is not None and model_path != settings.MODEL_PATH:
            self.device = self._select_device(preferred_device or settings.DEVICE)
            net = self._load_single_model("densenet121", model_path)
            self.model = net
            self.model_path = self.model_paths["densenet121"]
            self.is_loaded = True
            return
        self.load_all_models(preferred_device=preferred_device)

    def resolved_default_model(self) -> str:
        desired = (settings.DEFAULT_CV_MODEL or "ensemble").strip().lower()
        if desired == "ensemble" and len(self.models) >= 2:
            return "ensemble"
        if desired in self.models:
            return desired
        if "densenet121" in self.models:
            return "densenet121"
        return next(iter(self.models), "")

    def list_available_models(self) -> List[Dict[str, Any]]:
        default_id = self.resolved_default_model()
        items: List[Dict[str, Any]] = []
        if len(self.models) >= 2:
            loaded_names = " + ".join(MODEL_SPECS[k]["name"] for k in self.models)
            items.append({
                "id": "ensemble",
                "name": f"Ensemble ({len(self.models)} mô hình)",
                "description": f"Kết hợp soft-voting từ {loaded_names} để giảm nhận nhầm đơn lẻ.",
                "loaded": True,
                "is_default": default_id == "ensemble",
            })
        for key, meta in MODEL_SPECS.items():
            items.append({
                "id": key,
                "name": meta["name"],
                "description": meta["description"],
                "loaded": key in self.models,
                "is_default": default_id == key,
            })
        return items

    def _run_single_probs(self, net: nn.Module, input_tensor: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            logits = net(input_tensor)
            return torch.softmax(logits, dim=1).mean(dim=0)

    def predict(
        self,
        image_bytes: bytes,
        filename: str,
        model_key: Optional[str] = None,
    ) -> PredictionResponse:
        """
        Thực hiện suy luận phân loại bệnh lá chè từ chuỗi byte ảnh.
        Hỗ trợ chọn model đơn lẻ ('densenet121', 'resnet50', 'vit_b16') hoặc 'ensemble'.
        """
        if not self.is_loaded or not self.models:
            raise RuntimeError("Mô hình chưa được nạp vào bộ nhớ! Không thể thực hiện suy luận.")

        selected = (model_key or self.resolved_default_model()).strip().lower()
        if selected == "ensemble":
            if len(self.models) < 2:
                selected = next(iter(self.models))
        elif selected not in self.models:
            supported = ["ensemble"] if len(self.models) >= 2 else []
            supported.extend(self.models.keys())
            raise ValueError(
                f"Mô hình '{selected}' không tồn tại hoặc chưa được nạp. "
                f"Các lựa chọn khả dụng: {', '.join(supported)}."
            )

        # 1. Mở và giải mã ảnh bằng PIL, tự xoay đúng hướng EXIF từ điện thoại
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image.load()
            image = ImageOps.exif_transpose(image)
        except Exception as e:
            logger.warning(f"Không thể giải mã file ảnh '{filename}': {e}")
            raise ValueError(f"Dữ liệu ảnh không hợp lệ hoặc bị hỏng: {e}")

        # 2. Chuyển đổi định dạng ảnh sang RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Ảnh không phải lá chè thì dừng ở đây, không để mô hình 7 lớp gán nhãn bệnh
        gate: Optional[GateResult] = None
        if settings.LEAF_GATE_ENABLED and leaf_gate.is_loaded:
            gate_start = time.perf_counter()
            gate = leaf_gate.check(image)
            if not gate.is_tea_leaf:
                return self._reject(filename, gate, selected, (time.perf_counter() - gate_start) * 1000)

        # 3. Tiền xử lý + 2-view TTA
        try:
            if settings.PREDICT_USE_TTA:
                flipped = ImageOps.mirror(image)
                input_tensor = torch.stack([self.transform(image), self.transform(flipped)], dim=0)
            else:
                input_tensor = self.transform(image).unsqueeze(0)
            input_tensor = input_tensor.to(self.device)
        except Exception as e:
            logger.error(f"Lỗi trong quá trình tiền xử lý ảnh '{filename}': {e}")
            raise RuntimeError(f"Lỗi tiền xử lý ảnh: {e}")

        # 4. Suy luận đơn lẻ hoặc Ensemble
        start_time = time.perf_counter()
        per_model_predictions: List[PerModelPrediction] = []
        if selected == "ensemble":
            prob_list: List[torch.Tensor] = []
            for key, net in self.models.items():
                p_vec = self._run_single_probs(net, input_tensor)
                prob_list.append(p_vec)
                top_val, top_idx = torch.max(p_vec, dim=0)
                cid = int(top_idx.item())
                cls_meta = CLASS_LOOKUP.get(cid, {"disease": f"Class {cid}", "disease_vi": f"Lớp {cid}"})
                per_model_predictions.append(
                    PerModelPrediction(
                        model_id=key,
                        model_name=MODEL_SPECS[key]["name"],
                        class_id=cid,
                        disease=cls_meta["disease"],
                        disease_vi=cls_meta["disease_vi"],
                        confidence=round(float(top_val.item()), 4),
                    )
                )
            probabilities = torch.stack(prob_list, dim=0).mean(dim=0)
            model_display_name = "Ensemble (" + " + ".join(MODEL_SPECS[k]["name"] for k in self.models) + ")"
        else:
            probabilities = self._run_single_probs(self.models[selected], input_tensor)
            model_display_name = MODEL_SPECS[selected]["name"]
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        # 5. Tổng hợp xác suất 7 lớp
        probs_cpu = probabilities.cpu().numpy()
        all_probs: List[ClassProbability] = []
        for class_id, prob_val in enumerate(probs_cpu):
            cls_meta = CLASS_LOOKUP.get(class_id, {
                "disease": f"Class {class_id}",
                "disease_vi": f"Lớp {class_id}",
            })
            all_probs.append(ClassProbability(
                class_id=class_id,
                disease=cls_meta["disease"],
                disease_vi=cls_meta["disease_vi"],
                confidence=round(float(prob_val), 4),
            ))
        all_probs.sort(key=lambda x: x.confidence, reverse=True)

        top_prediction = all_probs[0]
        second_confidence = all_probs[1].confidence if len(all_probs) > 1 else 0.0
        confidence_margin = round(top_prediction.confidence - second_confidence, 4)

        is_confident = (
            top_prediction.confidence >= settings.PREDICT_CONFIDENCE_THRESHOLD
            and confidence_margin >= settings.PREDICT_MARGIN_THRESHOLD
        )
        unsure_leaf = gate is not None and not gate.is_sure
        initial_status = "cv_only" if is_confident and not unsure_leaf else "low_confidence"

        logger.info(
            f"Dự đoán CV [{selected}] ảnh '{filename}' | "
            f"Bệnh: {top_prediction.disease} ({top_prediction.disease_vi}) | "
            f"Độ tin cậy: {top_prediction.confidence * 100:.2f}% (margin={confidence_margin:.4f}, TTA={settings.PREDICT_USE_TTA}) | "
            f"Thời gian: {elapsed_ms:.2f}ms"
        )

        return PredictionResponse(
            success=True,
            filename=filename,
            class_id=top_prediction.class_id,
            disease=top_prediction.disease,
            disease_vi=top_prediction.disease_vi,
            confidence=top_prediction.confidence,
            all_probabilities=all_probs,
            inference_time_ms=round(elapsed_ms, 2),
            device_used=str(self.device),
            model_used=selected,
            model_display_name=model_display_name,
            per_model_predictions=per_model_predictions,
            is_tea_leaf=True if gate else None,
            tea_leaf_score=round(gate.tea_score, 4) if gate else None,
            verification_status=initial_status,
            verification_reason=gate.reason if unsure_leaf else None,
            cv_class_id=top_prediction.class_id,
            cv_disease_vi=top_prediction.disease_vi,
            cv_confidence=top_prediction.confidence,
            confidence_margin=confidence_margin,
        )


# Khởi tạo singleton instance
model_loader = TeaLeafModelLoader()
