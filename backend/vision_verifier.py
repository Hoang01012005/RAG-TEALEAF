"""
Bộ kiểm chứng thị giác đa phương thức (Vision LLM Verifier) cho bài toán nhận diện bệnh lá chè.
Đóng vai trò tầng kiểm chứng thứ 2 sau DenseNet121:
- Phát hiện ảnh không phải lá chè thật (ảnh vẽ, đồ vật, phong cảnh...)
- Hiệu chỉnh nhãn khi DenseNet121 bị lệch tên/domain shift trên ảnh thực tế
- Sinh mô tả trực quan vết bệnh quan sát được trên ảnh
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from typing import Any, Dict, Optional

import httpx
from PIL import Image, ImageOps

from config import CLASS_LOOKUP, settings
from rag.generator import PLACEHOLDER_KEYS, _strip_think_tags
from schemas import PredictionResponse

logger = logging.getLogger("tea_leaf_api.vision_verifier")

CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE | re.MULTILINE)

CLASS_VISUAL_GUIDE = """Danh mục 7 lớp chuẩn (class_id 0..6):
- 0: Bệnh đốm rong / tảo đỏ lá chè (Tea algal leaf spot - Cephaleuros virescens): Đốm tròn hoặc bầu dục trên mặt trên lá bánh tẻ/lá già, bề mặt có lớp nhung mịn màu xanh xám, vàng cam hoặc nâu đỏ gỉ sắt, mép hơi gồ nhẹ.
- 1: Bệnh thối nâu lá chè (Brown Blight - Colletotrichum camelliae): Mảng cháy/thối màu nâu lan dần từ mép lá hoặc chóp lá vào trong phiến lá, có viền nâu thẫm rõ, trên vết cũ có chấm đen nhỏ.
- 2: Bệnh chấm xám lá chè (Gray Blight - Pestalotiopsis theae): Đốm có phần tâm màu xám tro/xám trắng rõ rệt, viền nâu đậm, thường có vòng đồng tâm và các chấm đen li ti xếp thành vòng.
- 3: Bọ xít muỗi hại chè (Helopeltis - Helopeltis theivora): Chủ yếu trên búp non và lá non; có nhiều chấm vết chích nhỏ úng nước chuyển nâu đen/đen sẫm khô cứng, làm lá non nhăn nhúm, thủng rách hoặc cháy đen đọt.
- 4: Nhện đỏ hại chè (Red spider - Oligonychus coffeae): Mặt trên lá già/bánh tẻ bị loang lổ chấm trắng li ti hoặc ngả màu nâu đỏ đồng/gỉ đồng xỉn màu dọc theo gân chính, bề mặt lá khô ráp.
- 5: Bọ xít xanh / Bọ cánh tơ hại chè (Green mirid bug - Empoasca / Thrips): Trên lá non/búp non có vệt nâu thẫm dọc gân chính ở mặt dưới, mép lá non xoăn cụp xuống hoặc cháy khô hình vòm cung.
- 6: Lá chè khỏe mạnh (Healthy leaf): Lá chè xanh tự nhiên đồng đều, bề mặt sạch, không có đốm nấm/tảo, không có vết chích đen, không bị cháy mép hay ngả màu nâu đồng."""


def _parse_vlm_json(raw_text: str) -> Dict[str, Any]:
    cleaned = _strip_think_tags(raw_text or "")
    cleaned = CODE_FENCE_RE.sub("", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Không tìm thấy đối tượng JSON hợp lệ trong phản hồi VLM: {cleaned[:200]}")
    return json.loads(cleaned[start : end + 1])


class TeaLeafVisionVerifier:
    """Kiểm chứng kết quả phân loại DenseNet121 bằng Vision LLM (LM Studio hoặc Gemini)."""

    def _prepare_jpeg_bytes(self, image_bytes: bytes) -> bytes:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        max_side = max(224, int(settings.VLM_MAX_IMAGE_SIDE))
        if max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def _build_prompt(self, cv_prediction: PredictionResponse) -> str:
        cv_name = cv_prediction.model_display_name or cv_prediction.model_used or "Mô hình CV"
        top3_lines = [
            f"  #{i + 1}: class_id={p.class_id} ({p.disease_vi} / {p.disease}) — {p.confidence * 100:.1f}%"
            for i, p in enumerate(cv_prediction.all_probabilities[:3])
        ]
        return (
            f"Bạn là chuyên gia bệnh học cây chè. Hãy quan sát TRỰC TIẾP bức ảnh đính kèm để kiểm chứng kết quả từ mô hình phân loại ảnh ({cv_name}).\n\n"
            "Lưu ý quan trọng:\n"
            f"- Mô hình {cv_name} có thể dự đoán sai khi gặp ảnh ngoài vùng phân bố (chụp thực tế, ánh sáng lạ, ảnh vẽ/biểu tượng, hoặc ảnh không phải lá chè).\n"
            "- Luôn tin vào những gì bạn THỰC SỰ NHÌN THẤY trên ảnh.\n"
            "- Nếu ảnh là hình vẽ minh họa, đồ vật, con người, văn bản, hoặc lá cây khác không phải ảnh chụp lá chè thật, hãy đặt is_tea_leaf = false.\n\n"
            f"{CLASS_VISUAL_GUIDE}\n\n"
            f"Dự đoán ban đầu của {cv_name} (Top-3):\n"
            + "\n".join(top3_lines)
            + "\n\nHãy trả về DUY NHẤT 1 JSON hợp lệ (không thêm văn bản ngoài JSON) theo đúng cấu trúc sau:\n"
            "{\n"
            '  "is_tea_leaf": true hoặc false,\n'
            '  "agrees_with_cv": true hoặc false,\n'
            '  "verified_class_id": số nguyên 0..6 nếu xác định được, hoặc null nếu is_tea_leaf=false hoặc không chắc chắn,\n'
            '  "verified_disease_vi": "tên tiếng Việt ngắn gọn của trạng thái/bệnh hoặc lý do",\n'
            '  "visual_observation": "mô tả ngắn gọn 1-2 câu những đặc điểm thực tế bạn nhìn thấy trên ảnh",\n'
            '  "reason": "giải thích ngắn gọn vì sao xác nhận hay hiệu chỉnh kết quả mô hình CV",\n'
            '  "confidence_level": "high" | "medium" | "low"\n'
            "}"
        )

    def _call_lmstudio_vision(self, jpeg_bytes: bytes, prompt: str) -> str:
        base_url = settings.LMSTUDIO_BASE_URL.strip().rstrip("/")
        model_name = settings.LMSTUDIO_VISION_MODEL.strip()
        if not base_url or not model_name:
            raise RuntimeError("Chưa cấu hình LMSTUDIO_BASE_URL hoặc LMSTUDIO_VISION_MODEL.")

        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
            "temperature": 0.1,
            "max_tokens": 512,
            "stream": False,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.LMSTUDIO_API_KEY.strip() or 'lm-studio'}",
        }
        with httpx.Client(timeout=float(settings.VLM_TIMEOUT_SECONDS)) as client:
            resp = client.post(f"{base_url}/chat/completions", json=payload, headers=headers)
        if resp.status_code >= 400:
            raise RuntimeError(f"LM Studio trả về HTTP {resp.status_code}: {resp.text[:250]}")
        data = resp.json()
        return str(data["choices"][0]["message"]["content"] or "")

    def _call_gemini_vision(self, jpeg_bytes: bytes, prompt: str) -> str:
        api_key = (settings.GEMINI_API_KEY or "").strip()
        if api_key.lower() in PLACEHOLDER_KEYS:
            raise RuntimeError("Chưa cấu hình GEMINI_API_KEY cho kiểm chứng thị giác.")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=512,
            ),
        )
        return str(getattr(response, "text", None) or "")

    def verify_and_fuse(
        self,
        image_bytes: bytes,
        cv_prediction: PredictionResponse,
    ) -> PredictionResponse:
        provider = (settings.LLM_PROVIDER or "lmstudio").strip().lower()
        model_used = (
            settings.LMSTUDIO_VISION_MODEL.strip()
            if provider == "lmstudio"
            else settings.GEMINI_MODEL.strip()
        )

        try:
            jpeg_bytes = self._prepare_jpeg_bytes(image_bytes)
            prompt = self._build_prompt(cv_prediction)
            if provider == "lmstudio":
                raw_reply = self._call_lmstudio_vision(jpeg_bytes, prompt)
            elif provider == "gemini":
                raw_reply = self._call_gemini_vision(jpeg_bytes, prompt)
            else:
                raise RuntimeError(f"LLM_PROVIDER='{provider}' không hỗ trợ kiểm chứng ảnh.")
            parsed = _parse_vlm_json(raw_reply)
        except Exception as exc:
            cv_name = cv_prediction.model_display_name or cv_prediction.model_used or "Mô hình CV"
            logger.warning("Vision LLM verification fallback sang %s: %s", cv_name, exc)
            return cv_prediction.model_copy(
                update={
                    "verification_reason": (
                        f"Không thể kiểm chứng qua Vision LLM ({exc}); giữ nguyên dự đoán từ {cv_name}."
                    )
                }
            )

        is_tea_leaf = bool(parsed.get("is_tea_leaf", True))
        visual_obs = str(parsed.get("visual_observation") or "").strip() or None
        reason = str(parsed.get("reason") or "").strip() or None
        conf_level = str(parsed.get("confidence_level") or "medium").strip().lower()

        raw_cid = parsed.get("verified_class_id")
        verified_cid: Optional[int] = None
        if isinstance(raw_cid, int) and 0 <= raw_cid <= 6:
            verified_cid = raw_cid
        elif isinstance(raw_cid, str) and raw_cid.strip().isdigit():
            val = int(raw_cid.strip())
            if 0 <= val <= 6:
                verified_cid = val

        # Trường hợp 1: Ảnh không phải lá chè thật
        if not is_tea_leaf:
            logger.info(
                "Vision LLM phát hiện ảnh '%s' không phải lá chè thật (CV đoán: %s %.1f%%).",
                cv_prediction.filename,
                cv_prediction.disease_vi,
                cv_prediction.confidence * 100,
            )
            return cv_prediction.model_copy(
                update={
                    "class_id": -1,
                    "disease": "Not a tea leaf",
                    "disease_vi": "Không phải ảnh lá chè",
                    "confidence": 0.0,
                    "is_tea_leaf": False,
                    "verification_status": "not_tea_leaf",
                    "visual_observation": visual_obs,
                    "verification_reason": reason
                    or "Ảnh tải lên không giống ảnh chụp lá chè thật.",
                    "vlm_model_used": model_used,
                }
            )

        # Trường hợp 2: Là lá chè và VLM xác định được 1 trong 7 lớp
        if verified_cid is not None and verified_cid in CLASS_LOOKUP:
            cls_meta = CLASS_LOOKUP[verified_cid]
            if verified_cid == cv_prediction.class_id:
                return cv_prediction.model_copy(
                    update={
                        "is_tea_leaf": True,
                        "verification_status": "verified",
                        "visual_observation": visual_obs,
                        "verification_reason": reason
                        or "Vision LLM xác nhận kết quả khớp với đặc điểm vết bệnh trên ảnh.",
                        "vlm_model_used": model_used,
                    }
                )

            # VLM hiệu chỉnh sang lớp khác với DenseNet121
            prob_for_verified = next(
                (p.confidence for p in cv_prediction.all_probabilities if p.class_id == verified_cid),
                0.0,
            )
            if conf_level == "high":
                calibrated_conf = round(max(prob_for_verified, 0.82), 4)
            elif conf_level == "medium":
                calibrated_conf = round(max(prob_for_verified, 0.68), 4)
            else:
                calibrated_conf = round(max(prob_for_verified, 0.50), 4)

            logger.info(
                "Vision LLM hiệu chỉnh '%s': CV=%s (%.1f%%) -> VLM=%s (level=%s).",
                cv_prediction.filename,
                cv_prediction.disease_vi,
                cv_prediction.confidence * 100,
                cls_meta["disease_vi"],
                conf_level,
            )
            return cv_prediction.model_copy(
                update={
                    "class_id": verified_cid,
                    "disease": cls_meta["disease"],
                    "disease_vi": cls_meta["disease_vi"],
                    "confidence": calibrated_conf,
                    "is_tea_leaf": True,
                    "verification_status": "vlm_corrected",
                    "visual_observation": visual_obs,
                    "verification_reason": reason
                    or f"Vision LLM hiệu chỉnh từ '{cv_prediction.disease_vi}' sang '{cls_meta['disease_vi']}' dựa trên ảnh thực tế.",
                    "vlm_model_used": model_used,
                }
            )

        # Trường hợp 3: Là lá chè nhưng chưa rõ thuộc lớp nào trong 7 lớp
        uncertain_name = str(parsed.get("verified_disease_vi") or "").strip()
        return cv_prediction.model_copy(
            update={
                "class_id": -1,
                "disease": "Uncertain",
                "disease_vi": uncertain_name or "Chưa xác định rõ trong 7 lớp bệnh",
                "confidence": cv_prediction.confidence,
                "is_tea_leaf": True,
                "verification_status": "uncertain",
                "visual_observation": visual_obs,
                "verification_reason": reason
                or "Đặc điểm trên lá chưa khớp rõ ràng với một trong 7 lớp bệnh đã huấn luyện.",
                "vlm_model_used": model_used,
            }
        )


vision_verifier = TeaLeafVisionVerifier()
