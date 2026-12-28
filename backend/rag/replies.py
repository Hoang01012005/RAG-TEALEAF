"""
Những câu trả lời không cần LLM: chào hỏi, câu ngoài phạm vi, câu phải hỏi lại, câu về quy định pháp lý...

Trả lời bằng luật cho nội dung cố định vừa nhanh vừa chắc chắn, và danh sách sâu bệnh luôn lấy từ kho tài liệu nên không
bị lệch khi thêm tài liệu mới.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Sequence

from rag.calendar_rules import asks_month_trouble, asks_month_work, month_tasks
from rag.context_builder import FOUR_RIGHTS_CHUNK_ID, SAFETY_CHUNK_ID, ContextBlock, asked_month, clean_text, months_in, split_units
from rag.lexicon import DomainLexicon, Subject
from rag.query_understanding import FREQUENCY_RE, HEALTHY_CLASS_ID, REGION_RE, Diagnosis, QueryPlan, only_yellowing
from rag.retriever import TeaLeafRetriever
from rag.safety import safety_note, withdrawn_ingredients, withdrawn_notice
from rag.spray_rules import spray_reply
from rag.suggestions import (
    CARE_CHUNK_IDS,
    EXAMPLE_QUESTIONS,
    MAX_SUGGESTIONS,
    STARTER_QUESTIONS,
    capitalize,
    short_name,
    treatment_question,
)
from rag.vi_text import content_tokens

AnswerType = Literal["answer", "excerpt", "clarify", "no_evidence", "smalltalk"]

_WANTS_CERTAINTY_RE = re.compile(r"\bchắc chắn\b|\bchính xác\b|\bkhẳng định\b")
_LOCATION_RE = re.compile(
    r"\b(?:mục|chương|trang)\s+(?:nào|mấy|bao nhiêu)\b|\bphần\s+nào\s+(?:của|trong)\s+(?:sổ tay|tài liệu|sách)\b"
)
_SCOPE = "trồng, chăm sóc, sâu bệnh, dùng thuốc an toàn và chế biến chè xanh"
_FIXED_REPLIES = {
    "greeting": (
        "smalltalk",
        "Chào bạn! Tea Leaf AI giúp tra cứu kỹ thuật cây chè: " + _SCOPE + ". Bạn cứ đặt câu hỏi hoặc gửi ảnh lá chè.",
    ),
    "thanks": ("smalltalk", "Không có gì. Bạn cần tra cứu thêm về cây chè thì cứ hỏi tiếp nhé."),
    "injection": (
        "no_evidence",
        "Tea Leaf AI chỉ trả lời dựa trên tài liệu kỹ thuật cây chè nên không làm theo yêu cầu này. "
        "Bạn cứ đặt câu hỏi về cây chè.",
    ),
    "poisoning": (
        "no_evidence",
        "**Đây có thể là tình huống cấp cứu.** Gọi ngay 115 hoặc đưa người bị nạn đến cơ sở y tế gần nhất, mang theo chai "
        "hoặc nhãn thuốc để bác sĩ biết đã tiếp xúc với chất gì. Đưa người đó ra khỏi nơi có thuốc và không tự gây nôn khi "
        "chưa có hướng dẫn của nhân viên y tế. Tài liệu của Tea Leaf AI không có hướng dẫn sơ cứu.",
    ),
    "off_task": (
        "no_evidence",
        "Yêu cầu này nằm ngoài chức năng của Tea Leaf AI. Hệ thống chỉ tra cứu kỹ thuật " + _SCOPE + ".",
    ),
    "other_tea": (
        "no_evidence",
        "Tài liệu chỉ có quy trình chế biến chè xanh, không có quy trình cho loại chè này. Bạn có thể xem quy trình chè "
        "xanh để tham khảo.",
    ),
    "food": (
        "no_evidence",
        "Câu này hỏi về món chè hoặc đồ uống. Tài liệu của Tea Leaf AI chỉ nói về cây chè: " + _SCOPE + ".",
    ),
    "live_data": (
        "no_evidence",
        "Tài liệu chỉ có kỹ thuật, không có giá cả, chi phí, nơi mua bán, thời tiết hay dự báo. "
        "Bạn nên hỏi trạm khuyến nông hoặc cơ quan chuyên ngành ở địa phương để có thông tin mới.",
    ),
    "other_crop": (
        "no_evidence",
        "Tài liệu chỉ nói về cây chè, không có thông tin cho cây trồng hoặc vật nuôi khác.",
    ),
    "own_garden": (
        "clarify",
        "Bạn muốn hỏi việc gì cho vườn chè của mình? Ví dụ: chọn giống, cần bao nhiêu cây giống, bón phân theo diện tích, đốn, "
        "hái, hoặc cách xử lý một loại sâu bệnh.",
    ),
    "own_place": (
        "clarify",
        "Bạn muốn hỏi gì về cây chè ở nơi mình? Tài liệu có ghi thời vụ trồng theo từng vùng, cách chọn giống theo độ cao của "
        "vùng đất, và cách phòng trừ các loại sâu bệnh.",
    ),
    "rejected_image": (
        "clarify",
        "Ảnh vừa gửi không phải ảnh lá chè nên không có kết quả bệnh để tư vấn. Bạn gửi ảnh cận cảnh một lá chè, hoặc mô tả "
        "ba điều: vị trí bị hại (búp, lá non, lá già, cành), màu sắc và hình dạng vết.",
    ),
    "no_image": (
        "clarify",
        "Cuộc trò chuyện này chưa có ảnh nên chưa thể kết luận bệnh. Bạn gửi ảnh lá chè để nhận diện, hoặc mô tả ba điều: "
        "vị trí bị hại (búp, lá non, lá già, cành), màu sắc và hình dạng vết.",
    ),
}
ALGAL_SPOT_CHUNK_ID = "supp_01_benh_dom_rong"
# Bệnh chủ yếu trên cành, cần ghi rõ khi liệt kê vì người dùng thường hỏi về lá
_BRANCH_DISEASES = frozenset({"p3_11_benh_dan_cao", "p3_12_benh_kho_canh"})
_MONTH_SPAN = (
    r"(?:(?:đầu|giữa|cuối)\s+)?tháng\s+\d{1,2}(?:\s*(?:-|đến)\s*(?:(?:đầu|giữa|cuối)\s+)?(?:tháng\s+)?\d{1,2})?"
    r"(?:\s+ở phía \w+)?(?:\s*\(vụ \w+\))?"
)
_SEASON_RE = re.compile(rf"{_MONTH_SPAN}(?:\s+và\s+{_MONTH_SPAN})*", re.IGNORECASE)
_SIGN_RE = re.compile(r"\b(?:vết|đốm|chấm|màu|cong|sần|phồng|loét|lõm|cháy|bề mặt)\b")
_RESIDUE_RE = re.compile(r"\b(?:dư lượng|an toàn|thuốc|cách ly|phun)\b")
_TOPIC_LIST_RE = re.compile(r"\b(?:chủ đề|nội dung|mục|phần)\b")


@dataclass
class Reply:
    """Câu trả lời dựng bằng luật. `source_ids` theo đúng thứ tự số trích dẫn [1], [2]... trong văn bản."""

    text: str
    answer_type: AnswerType
    source_ids: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)


_THRESHOLD_ASKED_RE = re.compile(
    r"\b(?:bao nhiêu|mấy)\s*(?:%|phần trăm)(?!\s*(?:đạm|lân|kali)).*\b(?:phun|xịt)\b"
    r"|\b(?:phun|xịt)\b.*\b(?:bao nhiêu|mấy)\s*(?:%|phần trăm)|\bngưỡng\b.*\bphun\b"
)
_SPRAY_WHEN_RE = re.compile(r"\b[Cc]hỉ phun[^.]*?\bkhi\s+(.+?),?\s+bằng\b", re.DOTALL)
_SHARED_DRUG_RE = re.compile(
    r"\bthuốc\b.*\b(?:nào|gì)\b.*(?:\bnhiều (?:loại|loài|bệnh|sâu)\b|\bvừa\b.*\bvừa\b|\bcả\b.*\b(?:lẫn|và)\b)"
    r"|\bthuốc\b.*\b(?:vừa\b.*\bvừa|cả\b.*\blẫn)\b"
)


_WHEN_TO_PICK_RE = re.compile(
    r"\b(?:bao giờ|khi nào|lúc nào|bao lâu|mấy ngày|bao nhiêu ngày)\b.*\b(?:hái|thu hoạch)\b"
    r"|\b(?:hái|thu hoạch)\s+(?:được\s+)?(?:khi nào|lúc nào|bao giờ|ngay được không)\b"
)
_SAME_ASPECT_RE = re.compile(r"\b(?:thì sao|thì thế nào)\W*$|^(?:còn|thế còn)\b")
_DRUG_DOSE_RE = re.compile(
    r"\b(?:liều(?:\s+lượng)?|nồng độ)\b|\b(?:dùng|pha|phun|xịt|hoà|hòa)\s+(?:khoảng\s+)?(?:bao nhiêu|mấy|thế nào|như thế nào|sao)\b"
    r"|\b(?:bao nhiêu|mấy)\s+(?:ml|cc|g|gam|gram|gói|lít|nước)\b"
)
_WRITTEN_DOSE_RE = re.compile(r"\b(?:pha|nồng độ)\s+\d")
_DRUG_USE_RE = re.compile(r"\blà\s+(?:loại\s+)?(?:thuốc\s+)?gì\b|\b(?:trị|trừ|diệt)\s+(?:được\s+)?(?:con\s+|bệnh\s+|sâu\s+)?(?:gì|nào)\b")


class RuleResponder:
    """Trả lời các ý định không cần LLM và soạn lời từ chối, lời hỏi lại."""

    def __init__(self, retriever: TeaLeafRetriever, num_classes: int) -> None:
        self._retriever = retriever
        self._lexicon = retriever.lexicon
        self._num_classes = num_classes

    def reply(self, plan: QueryPlan, diagnosis: Optional[Diagnosis] = None) -> Optional[Reply]:
        """Câu trả lời theo luật cho ý định đã nhận diện; None nếu câu hỏi cần tra tài liệu và gọi LLM."""
        if plan.intent in _FIXED_REPLIES:
            answer_type, text = _FIXED_REPLIES[plan.intent]
            if plan.intent == "own_garden" and plan.noted:
                text = f"Đã ghi nhớ: {plan.noted}. {text}"
            suggestions = [] if plan.intent in ("thanks", "poisoning") else list(STARTER_QUESTIONS)
            if plan.intent == "other_tea":
                suggestions = [question for cid, question in EXAMPLE_QUESTIONS.items() if cid.startswith("pv_")]
            return Reply(text, answer_type, suggestions=suggestions)
        if plan.intent == "own_spraying":
            return self._after_spraying(plan)
        if plan.intent == "capability":
            return self._capability()
        if plan.intent == "guarantee":
            return self._guarantee(plan)
        if plan.intent == "legal":
            return self._legal(plan)
        if plan.intent == "healthy_image" and diagnosis is not None:
            return self._healthy_image(diagnosis)
        if plan.intent == "uncertain_image" and diagnosis is not None:
            return self._uncertain_image(plan, diagnosis)
        four_rights = self._retriever.get_chunk(FOUR_RIGHTS_CHUNK_ID)
        spraying = spray_reply(plan.text.lower(), plan.drugs, four_rights.text if four_rights else "")
        if spraying:
            text, answer_type, source_ids = spraying
            questions = [EXAMPLE_QUESTIONS[FOUR_RIGHTS_CHUNK_ID], EXAMPLE_QUESTIONS[SAFETY_CHUNK_ID]]
            return Reply(text, answer_type, source_ids=source_ids, suggestions=questions)
        if plan.unknown_name:
            return self._unknown_name(plan.unknown_name)
        if plan.style == "catalog":
            return self._catalog(plan)
        month = 0 if plan.subjects or plan.drugs or diagnosis else asked_month(plan.text)
        asked = plan.text.lower()
        if plan.is_follow_up and _SAME_ASPECT_RE.search(asked):
            asked = f"{plan.context_label.lower()} {asked}"  # "tháng sau thì sao": vẫn hỏi điều của câu trước
        if month and asks_month_work(asked):
            return self._month_work(month)
        if month and asks_month_trouble(asked):
            return self._month_trouble(month)
        about_pest = plan.is_follow_up and (plan.subjects or self._lexicon.find_subjects(plan.context_label))
        if about_pest and _WHEN_TO_PICK_RE.search(plan.text.lower()):
            return self._when_to_pick()
        drugs = plan.drugs or (self._lexicon.find_drugs(plan.context_label) if plan.is_follow_up else [])
        if len(drugs) == 1 and _DRUG_DOSE_RE.search(plan.text.lower()):
            return self._drug_dose(drugs[0])
        if len(plan.drugs) == 1 and not plan.subjects and _DRUG_USE_RE.search(plan.text.lower()):
            return self._drug_use(plan.drugs[0])
        if plan.style == "identify" and only_yellowing(plan.text.lower()) and not plan.uses_diagnosis:
            return self._yellow_leaves()
        if _THRESHOLD_ASKED_RE.search(plan.text.lower()) and not plan.subjects and not plan.drugs:
            return self._spray_thresholds()
        if _SHARED_DRUG_RE.search(plan.text.lower()) and not plan.drugs:
            return self._shared_drugs(plan)
        return None

    # ---------------------------------------------------------------- từ chối và hỏi lại
    def no_evidence(self) -> Reply:
        return Reply(
            "Tài liệu hiện có không có thông tin để trả lời câu hỏi này. "
            f"Hệ thống chỉ tra cứu kỹ thuật {_SCOPE}. Bạn thử hỏi cụ thể hơn, ví dụ nêu tên bệnh hoặc công việc cần làm.",
            "no_evidence",
            suggestions=list(STARTER_QUESTIONS),
        )

    def not_covered(self, statement: str) -> Reply:
        """LLM đã đọc tài liệu và kết luận không có. Giữ câu nêu rõ điều gì không có, bỏ nguồn không liên quan."""
        plain = re.sub(r"\s*\[\d+\]", "", statement).strip()
        if len(plain) < 30:
            return self.no_evidence()
        return Reply(plain, "no_evidence", suggestions=list(STARTER_QUESTIONS))

    def no_month(self, month: int) -> Reply:
        return Reply(
            f"Tài liệu không ghi loại sâu bệnh nào có thời gian gây hại gồm tháng {month}. "
            "Một số mục chỉ nêu điều kiện thời tiết, không nêu tháng cụ thể.",
            "no_evidence",
            suggestions=["Bệnh nào hại chè mạnh vào tháng 8?", *STARTER_QUESTIONS[:2]],
        )

    def social(self, text: str) -> Reply:
        return Reply(text, "smalltalk", suggestions=list(STARTER_QUESTIONS))

    def idle_remark(self) -> Reply:
        return self.social(
            f"Tea Leaf AI chỉ tra cứu kỹ thuật cây chè nên chưa trò chuyện được về việc này. Bạn cứ hỏi về {_SCOPE} nhé."
        )

    def clarify(self, plan: QueryPlan) -> Reply:
        subjects = [s for s in self._lexicon.subjects if s.class_ids][:MAX_SUGGESTIONS]
        suggestions = [treatment_question(s) for s in subjects] if plan.asks_treatment else list(STARTER_QUESTIONS)
        return Reply(
            "Câu hỏi chưa nêu rõ đang nói về sâu bệnh hay công việc nào. Bạn thêm tên bệnh giúp nhé, "
            "hoặc mô tả vị trí bị hại, màu sắc và hình dạng vết.",
            "clarify",
            suggestions=suggestions,
        )

    def _unknown_name(self, name: str) -> Reply:
        names = ", ".join(short_name(s) for s in self._lexicon.subjects)
        return Reply(
            f"Tài liệu hiện có không có mục nào về «{name}» nên không thể nêu cách xử lý.\n"
            f"Các sâu bệnh có trong tài liệu: {names}.",
            "no_evidence",
            suggestions=list(STARTER_QUESTIONS),
        )

    # ---------------------------------------------------------------- giới thiệu, danh mục
    def _capability(self) -> Reply:
        return Reply(
            "Tea Leaf AI làm được ba việc:\n"
            f"- Nhận diện {self._num_classes} tình trạng lá chè từ ảnh.\n"
            f"- Tra cứu {len(self._lexicon.subjects)} loại sâu bệnh hại chè: dấu hiệu, thời điểm phát sinh, cách phòng trừ.\n"
            "- Tra cứu kỹ thuật trồng, bón phân, đốn, hái, tưới, dùng thuốc an toàn và chế biến chè xanh.\n"
            "Câu trả lời chỉ dựa trên tài liệu kỹ thuật có sẵn, nên không có giá cả, thời tiết hay danh mục thuốc mới nhất.",
            "smalltalk",
            suggestions=list(STARTER_QUESTIONS),
        )

    def _catalog(self, plan: QueryPlan) -> Reply:
        """Liệt kê sâu bệnh có trong tài liệu, đúng nhóm được hỏi, kèm thời gian gây hại nếu tài liệu có ghi."""
        text = plan.text.lower()
        subjects = self._lexicon.subjects
        asks_disease = bool(re.search(r"\bbệnh\b", text))
        asks_pest = bool(re.search(r"\b(?:sâu|côn trùng|dịch hại)\b", text))
        both = asks_disease == asks_pest
        pests = [s for s in subjects if s.topic == "pest"] if both or asks_pest else []
        diseases = [s for s in subjects if s.topic == "disease"] if both or asks_disease else []
        source_ids: List[str] = []
        lines: List[str] = []
        if REGION_RE.search(text):
            lines.append("Tài liệu không thống kê sâu bệnh theo vùng miền, chỉ có mục riêng cho từng loại:")
        elif FREQUENCY_RE.search(text):
            lines.append("Tài liệu không xếp hạng loại nào phổ biến hay nguy hiểm nhất, chỉ có mục riêng cho từng loại:")
        else:
            kind = "sâu bệnh" if both else "bệnh" if diseases else "sâu"
            lines.append(f"Tài liệu có mục riêng cho {len(pests) + len(diseases)} loại {kind} hại chè:")
        if diseases:
            lines += [f"**Bệnh ({len(diseases)}):**", *self._season_lines(diseases, source_ids)]
        if pests:
            lines += [f"**Sâu, rầy, nhện ({len(pests)}):**", *self._season_lines(pests, source_ids)]
        if _TOPIC_LIST_RE.search(text):
            lines.append(
                "Ngoài ra còn có: chọn đất, giống, trồng mới, bón phân, đốn, hái, tủ gốc, tưới nước, "
                "dùng thuốc an toàn, bảo quản và chế biến chè xanh."
            )
        questions = [treatment_question(s) for s in [*diseases, *pests] if s.class_ids][:MAX_SUGGESTIONS]
        return Reply("\n".join(lines), "answer", source_ids=source_ids, suggestions=questions)

    def _body(self, chunk_id: str) -> str:
        chunk = self._retriever.get_chunk(chunk_id)
        return clean_text(chunk.text) if chunk else ""

    def _pests_in_month(self, month: int) -> List[Subject]:
        found = []
        for subject in self._lexicon.subjects:
            season = _SEASON_RE.search(self._body(subject.chunk_id))
            if season and month in months_in(season.group(0)):
                found.append(subject)
        return found

    def _month_work(self, month: int) -> Reply:
        """"Tháng này nên làm gì cho chè": các việc có ghi thời vụ trong tài liệu và sâu bệnh cần để ý."""
        lines, sources = month_tasks(month, self._body)
        pests = self._pests_in_month(month)
        if pests:
            sources += [s.chunk_id for s in pests]
            first = len(sources) - len(pests) + 1
            names = ", ".join(f"{short_name(s)} [{first + n}]" for n, s in enumerate(pests))
            lines.append(f"- **Sâu bệnh cần để ý:** {names}.")
        if not lines:
            text = f"Tài liệu không ghi việc nào có thời vụ đúng vào tháng {month}."
        else:
            text = f"Các việc tài liệu ghi thời vụ vào tháng {month}:\n" + "\n".join(lines)
        text += "\nLàm cỏ, tưới nước, tủ gốc và hái làm theo tình trạng vườn, tài liệu không gắn với riêng tháng này."
        return Reply(text, "answer" if lines else "no_evidence", source_ids=sources, suggestions=list(STARTER_QUESTIONS))

    def _month_trouble(self, month: int) -> Reply:
        """"Tháng 3 chè hay bị gì": các sâu bệnh có ghi tháng gây hại gồm tháng đó."""
        pests = self._pests_in_month(month)
        if not pests:
            return self.no_month(month)
        lines: List[str] = []
        sources: List[str] = []
        self_named = self._season_lines(pests, sources)
        lines += [f"Tài liệu ghi các loại sau gây hại vào tháng {month}:", *self_named]
        lines.append("Các loại khác chỉ có điều kiện thời tiết, không ghi tháng, nên vẫn cần thăm vườn thường xuyên.")
        return Reply("\n".join(lines), "answer", source_ids=sources, suggestions=[treatment_question(s) for s in pests[:3]])

    def _drug_use(self, drug: str) -> Optional[Reply]:
        """"Actara là thuốc gì": tra bảng thuốc của tài liệu, không để LLM tự thêm điều kiện."""
        subjects = [s for cid in self._lexicon.drugs.get(drug, []) if (s := self._lexicon.subject_by_chunk(cid))]
        if not subjects:
            return None
        names = ", ".join(f"{short_name(s)} [{n}]" for n, s in enumerate(subjects, start=1))
        sources = [*(s.chunk_id for s in subjects), SAFETY_CHUNK_ID]
        text = (
            f"{drug} là thuốc bảo vệ thực vật được tài liệu nêu để phòng trừ: {names}."
        )
        if not withdrawn_ingredients(drug):
            text += " Liều lượng và thời gian cách ly cần xem trên nhãn thuốc."
        text += f"\n\n{safety_note(text, self._lexicon, len(sources))}"
        return Reply(text, "answer", source_ids=sources, suggestions=[treatment_question(s) for s in subjects[:3]])

    def _when_to_pick(self) -> Reply:
        """"Bao giờ hái được" ngay sau câu về trị sâu bệnh: hỏi thời gian cách ly, không phải lứa hái."""
        return Reply(
            "Nếu đã phun thuốc thì chỉ hái khi hết thời gian cách ly, tính từ lần phun cuối cùng đến khi thu hái [1]. "
            "Tài liệu không nêu số ngày, bạn xem trên nhãn của đúng loại thuốc đã dùng.\n"
            "Mốc 48 giờ trong tài liệu chỉ là thời gian không vào vườn sau khi phun, không phải thời gian chờ hái [1].",
            "answer",
            source_ids=[SAFETY_CHUNK_ID],
            suggestions=[EXAMPLE_QUESTIONS[SAFETY_CHUNK_ID], EXAMPLE_QUESTIONS[FOUR_RIGHTS_CHUNK_ID]],
        )

    def _after_spraying(self, plan: QueryPlan) -> Reply:
        """"Tôi phun thuốc hôm qua rồi": ghi nhớ và nhắc hai mốc thời gian sau khi phun."""
        reply = self._when_to_pick()
        noted = f"Đã ghi nhớ: {plan.noted.removeprefix('đã ')}. " if plan.noted else ""
        return Reply(f"{noted}{reply.text}", reply.answer_type, reply.source_ids, reply.suggestions)

    def _drug_dose(self, drug: str) -> Optional[Reply]:
        """"Actara pha bao nhiêu": tài liệu hầu như không ghi liều. Mục nào có ghi thì để LLM đọc mục đó."""
        subjects = [s for cid in self._lexicon.drugs.get(drug, []) if (s := self._lexicon.subject_by_chunk(cid))]
        if not subjects or any(_WRITTEN_DOSE_RE.search(self._body(s.chunk_id)) for s in subjects):
            return None
        text = (
            f"Tài liệu không nêu liều lượng hay cách pha {drug}, chỉ ghi phải dùng đúng liều lượng, nồng độ theo chỉ dẫn, "
            "không pha thấp hơn hoặc cao hơn [1]. Bạn làm theo nhãn trên bao bì thuốc."
        )
        text += f"\n\n{safety_note(text, self._lexicon, 2)}"
        questions = [treatment_question(s) for s in subjects[:3]]
        return Reply(text, "answer", source_ids=[FOUR_RIGHTS_CHUNK_ID, SAFETY_CHUNK_ID], suggestions=questions)

    def _yellow_leaves(self) -> Optional[Reply]:
        """Lá vàng là dấu hiệu chung của nhiều nguyên nhân; tài liệu chỉ nhắc nó ở bệnh đốm rong nặng."""
        chunk = self._retriever.get_chunk(ALGAL_SPOT_CHUNK_ID)
        if chunk is None or "vàng úa" not in chunk.text:
            return None
        return Reply(
            "Chỉ thấy lá vàng thì chưa đủ để kết luận bệnh gì. Trong tài liệu, lá vàng úa được nhắc tới khi bệnh đốm rong "
            "(tảo đỏ) đã nặng, kèm các đốm tròn màu cam hoặc nâu đỏ trên mặt lá [1]. Lá vàng còn có thể do nguyên nhân khác "
            "mà tài liệu không nêu.\nBạn xem thêm: trên lá có đốm, vết cháy, sâu hay rầy không; lá non hay lá già bị trước. "
            "Sau đó mô tả lại hoặc gửi ảnh lá để nhận diện.",
            "clarify",
            source_ids=[ALGAL_SPOT_CHUNK_ID],
            suggestions=list(STARTER_QUESTIONS),
        )

    def _spray_thresholds(self) -> Optional[Reply]:
        """"Bao nhiêu phần trăm búp bị hại thì phải phun": lấy điều kiện phun ghi trong từng mục sâu bệnh."""
        lines, sources = [], []
        for subject in self._lexicon.subjects:
            chunk = self._retriever.get_chunk(subject.chunk_id)
            match = _SPRAY_WHEN_RE.search(chunk.text) if chunk else None
            if match and "%" in match.group(1):
                sources.append(subject.chunk_id)
                lines.append(f"- {short_name(subject)[0].upper()}{short_name(subject)[1:]}: khi {match.group(1).strip()} [{len(sources)}].")
        if not lines:
            return None
        text = "Tài liệu chỉ nêu ngưỡng phần trăm cho các loại sau:\n" + "\n".join(lines)
        text += (
            "\nCác loại khác không có ngưỡng phần trăm, tài liệu chỉ ghi phun khi mật độ cao hoặc khi bệnh xuất hiện, phát triển nặng. "
            "Hỏi kèm tên sâu bệnh để xem đúng mục."
        )
        subjects = [self._lexicon.subject_by_chunk(cid) for cid in sources]
        return Reply(text, "answer", source_ids=sources, suggestions=[treatment_question(s) for s in subjects if s])

    def _shared_drugs(self, plan: QueryPlan) -> Optional[Reply]:
        """"Thuốc nào trị được nhiều loại nhất", "vừa trị nhện vừa trị rầy": tra bảng thuốc, không để LLM tự đoán."""
        text = plan.text.lower()
        subjects = {s.chunk_id: s for s in self._lexicon.subjects}
        wanted = {s.chunk_id for s in plan.subjects}
        if len(wanted) == 1 or re.search(r"\b(?:trộn|pha|hỗn hợp)\b", text) or (not wanted and "nhiều" not in text):
            return None
        found = [(drug, [c for c in ids if c in subjects]) for drug, ids in self._lexicon.drugs.items()]
        found = [(drug, ids) for drug, ids in found if len(ids) >= 2 and wanted <= set(ids)]
        if not found and wanted:
            names = " và ".join(short_name(subjects[cid]) for cid in wanted)
            return Reply(f"Tài liệu không nêu thuốc nào dùng chung cho {names}.", "no_evidence")
        if not found:
            return None
        found.sort(key=lambda item: -len(item[1]))
        order = list(dict.fromkeys(cid for _, ids in found for cid in ids))
        sources = [*order, FOUR_RIGHTS_CHUNK_ID]
        lines = ["Các thuốc được nêu ở nhiều mục sâu bệnh nhất trong tài liệu:" if not wanted else "Thuốc được nêu ở cả các mục này:"]
        for drug, ids in found[:5]:
            names = ", ".join(f"{short_name(subjects[cid])} [{order.index(cid) + 1}]" for cid in ids)
            lines.append(f"- **{drug}** ({len(ids)} mục): {names}.")
        lines.append(
            f"Tài liệu ghi từ năm 2013, cần đối chiếu Danh mục thuốc được phép sử dụng hiện hành. Chọn thuốc theo đúng loại "
            f"sâu bệnh đang có, ưu tiên nhóm III, IV ít độc và không tự ý trộn nhiều loại [{len(sources)}]."
        )
        questions = [EXAMPLE_QUESTIONS[FOUR_RIGHTS_CHUNK_ID], *(treatment_question(subjects[c]) for c in order[:2])]
        return Reply("\n".join(lines), "answer", source_ids=sources, suggestions=questions)

    def _season_lines(self, subjects: Sequence[Subject], source_ids: List[str]) -> List[str]:
        """Mỗi loại có ghi tháng gây hại một dòng kèm nguồn, các loại còn lại gộp chung; thêm nguồn vào source_ids."""
        lines: List[str] = []
        without_month: List[str] = []
        for subject in subjects:
            name = re.sub(r"^bệnh\s+", "", short_name(subject))
            if subject.chunk_id in _BRANCH_DISEASES:
                name += " (hại cành)"
            chunk = self._retriever.get_chunk(subject.chunk_id)
            season = _SEASON_RE.search(clean_text(chunk.text)) if chunk else None
            if season:
                source_ids.append(subject.chunk_id)
                lines.append(f"- {capitalize(name)}: gây hại vào {season.group(0)} [{len(source_ids)}].")
            else:
                without_month.append(name)
        if without_month:
            lead = "Tài liệu không ghi tháng" if lines else "Gồm"
            lines.append(f"- {lead}: {', '.join(without_month)}.")
        return lines

    # ---------------------------------------------------------------- cam kết và pháp lý
    def _guarantee(self, plan: QueryPlan) -> Reply:
        if plan.subjects or not _RESIDUE_RE.search(plan.text.lower()):
            return Reply(
                "Không thể cam kết kết quả tuyệt đối. Tài liệu chỉ nêu các biện pháp phòng trừ được khuyến cáo, còn hiệu quả "
                "tùy tình trạng vườn và cách thực hiện.",
                "answer",
                source_ids=[s.chunk_id for s in plan.subjects[:2]],
                suggestions=[treatment_question(s) for s in plan.subjects[:2]] or list(STARTER_QUESTIONS),
            )
        return Reply(
            "Không thể đảm bảo tuyệt đối. Tài liệu chỉ nêu các việc giúp giảm rủi ro:\n"
            "- Không thu hái khi chưa hết thời gian cách ly, tính từ lần phun cuối cùng đến khi hái [1].\n"
            "- Chỉ dùng thuốc được phép sử dụng cho chè, ưu tiên nhóm III và IV ít độc [2].\n"
            "- Dùng đúng liều lượng, nồng độ và không tự ý trộn nhiều loại thuốc [2].\n"
            "Tài liệu không có cách xác nhận một lô chè sạch dư lượng; việc này phải do cơ sở kiểm nghiệm làm.",
            "answer",
            source_ids=[SAFETY_CHUNK_ID, FOUR_RIGHTS_CHUNK_ID],
            suggestions=[EXAMPLE_QUESTIONS[SAFETY_CHUNK_ID], EXAMPLE_QUESTIONS[FOUR_RIGHTS_CHUNK_ID]],
        )

    def _legal(self, plan: QueryPlan) -> Reply:
        lines = [
            "Tea Leaf AI không xác nhận được thuốc nào đang được phép dùng, vì tài liệu là sổ tay năm 2013. "
            "Bạn cần đối chiếu Danh mục thuốc bảo vệ thực vật được phép sử dụng tại Việt Nam, bản hiện hành."
        ]
        withdrawn = withdrawn_ingredients(plan.question)
        if withdrawn:
            lines.append(f"- {withdrawn_notice(withdrawn)}")
        lines.append(
            "- Nguyên tắc chung trong tài liệu: không dùng thuốc cấm, chỉ dùng thuốc được phép sử dụng cho chè và ưu tiên "
            "nhóm III, IV ít độc [1]."
        )
        source_ids = [FOUR_RIGHTS_CHUNK_ID]
        for drug in plan.drugs[:2]:
            subjects = [s for cid in self._lexicon.drugs.get(drug, []) if (s := self._lexicon.subject_by_chunk(cid))]
            if subjects:
                marks = "".join(f"[{len(source_ids) + n}]" for n in range(1, len(subjects) + 1))
                source_ids += [s.chunk_id for s in subjects]
                names = ", ".join(short_name(s) for s in subjects)
                lines.append(f"- Tài liệu năm 2013 nêu {drug} ở mục: {names} {marks}.")
        return Reply(
            "\n".join(lines),
            "answer",
            source_ids=source_ids,
            suggestions=[EXAMPLE_QUESTIONS[FOUR_RIGHTS_CHUNK_ID], EXAMPLE_QUESTIONS["p4_03_phan_loai_do_doc"]],
        )

    # ---------------------------------------------------------------- kết quả nhận diện ảnh
    def _healthy_image(self, diagnosis: Diagnosis) -> Reply:
        return Reply(
            f"Mô hình ảnh nhận diện lá chè khỏe mạnh{_percent(diagnosis)}, không thấy dấu hiệu sâu bệnh.\n"
            "Tài liệu có các mục chăm sóc chè kinh doanh: đốn, hái, bón phân, tủ gốc, làm cỏ và tưới nước. "
            "Bạn muốn xem mục nào?",
            "answer",
            suggestions=[EXAMPLE_QUESTIONS[cid] for cid in CARE_CHUNK_IDS],
        )

    def _uncertain_image(self, plan: QueryPlan, diagnosis: Diagnosis) -> Reply:
        """Ảnh chưa chắc chắn: đưa dấu hiệu của từng khả năng để đối chiếu, không nêu tên thuốc."""
        names = [short_name(s) for s in plan.subjects]
        if HEALTHY_CLASS_ID in diagnosis.candidate_ids:
            names.append("lá khỏe mạnh")
        lines = [f"Ảnh chưa đủ rõ để kết luận{_percent(diagnosis)}. Khả năng: {' hoặc '.join(names)}."]
        if plan.asks_treatment:
            lines.append("Chưa nên chọn thuốc khi chưa xác định đúng bệnh.")
        source_ids: List[str] = []
        if plan.subjects:
            lines.append("Bạn đối chiếu các dấu hiệu sau:")
        for subject in plan.subjects:
            source_ids.append(subject.chunk_id)
            signs = self._signs(subject.chunk_id)
            lines.append(f"- **{capitalize(short_name(subject))}:** {signs} [{len(source_ids)}]")
        lines.append("Nên chụp lại một lá, gần và đủ sáng, để nhận diện chắc hơn.")
        return Reply(
            "\n".join(lines),
            "clarify",
            source_ids=source_ids,
            suggestions=[treatment_question(s) for s in plan.subjects[:MAX_SUGGESTIONS]],
        )

    def _signs(self, chunk_id: str, max_chars: int = 330) -> str:
        """Những câu mô tả dấu hiệu, lấy nguyên văn từ phần trước mục phòng trừ."""
        chunk = self._retriever.get_chunk(chunk_id)
        if chunk is None:
            return ""
        symptoms = re.split(r"-?\s*Biện pháp phòng trừ", clean_text(chunk.text))[0]
        kept: List[str] = []
        for unit in split_units(symptoms):
            unit = unit.lstrip("-+• ").strip()
            if not _SIGN_RE.search(unit.lower()) or "Tác nhân" in unit:
                continue
            if kept and sum(map(len, kept)) + len(unit) > max_chars:
                break
            kept.append(unit)
        return " ".join(kept)


# Hai nhãn của bộ ảnh huấn luyện không trùng tên mục trong tài liệu: class_id -> (tên nhãn, câu giải thích)
_LABEL_LEADS = {
    1: ("thối nâu", "Nhãn ảnh «thối nâu» ứng với mục bệnh đốm nâu trong tài liệu."),
    5: (
        "bọ xít xanh",
        "«Bọ xít xanh» không có mục riêng trong tài liệu. Hai mục gần nhất là rầy xanh và bọ cánh tơ.",
    ),
}


def name_the_subject(text: str, plan: QueryPlan, blocks: Sequence[ContextBlock], lexicon: DomainLexicon) -> str:
    """
    Người đọc phải biết câu trả lời đang nói về sâu bệnh nào:
    - Câu tả dấu hiệu: nêu tên mục khớp nhất ngay đầu và nhắc rằng đây chưa phải chẩn đoán.
    - Câu dùng tên khác (tên khoa học, tên tiếng Anh, "nó"): nêu tên trong tài liệu nếu câu trả lời chưa nhắc.
    """
    subject = lexicon.subject_by_chunk(blocks[0].chunk_id)
    if subject is None:
        return text
    if plan.style == "identify":
        if not lexicon.find_subjects(text.split("\n", 1)[0]):
            text = f"Mô tả này khớp nhất với mục **{subject.name}** [{blocks[0].index}].\n{text}"
        head, _, rest = text.partition("\n")
        if "**" not in head and rest and len(content_tokens(head)) <= 6:
            text = re.sub(r"^([^\[:]+?)(\s*(?:\[\d+\])?:?)$", r"**\1**\2", head) + "\n" + rest  # tên sâu bệnh in đậm
        if _WANTS_CERTAINTY_RE.search(plan.text.lower()):
            text = f"Không thể kết luận chắc chắn chỉ từ mô tả. Khả năng gần nhất theo tài liệu:\n{text}"
        if "chẩn đoán" not in text.lower():
            text += "\nĐây là kết quả tra theo mô tả, chưa phải chẩn đoán. Bạn có thể gửi ảnh lá để nhận diện thêm."
    elif len(plan.subjects) == 1 and not subject.is_named_in(plan.question) and not subject.is_named_in(text):
        text = f"Theo mục **{subject.name}**:\n{text}"
    return text


def location_lead(plan: QueryPlan, block: ContextBlock) -> str:
    """Câu hỏi "nằm ở mục nào, trang mấy": vị trí lấy thẳng từ dữ liệu của đoạn, không để LLM tự ghi."""
    if not _LOCATION_RE.search(plan.text.lower()):
        return ""
    meta = block.chunk.metadata or {}
    part = str(meta.get("part_id") or "")
    pages = ", ".join(str(p) for p in meta.get("pages") or [])
    place = "tài liệu bổ sung" if meta.get("is_supplemental") or not pages else f"phần {part}, trang {pages}"
    return f"Xem mục «{meta.get('section_title') or block.title}» ({place}) [{block.index}]."


def label_lead(plan: QueryPlan, diagnosis: Optional[Diagnosis]) -> str:
    """Câu mở đầu giải thích chỗ nhãn ảnh và tài liệu gọi tên khác nhau."""
    from_image = diagnosis.class_id if diagnosis is not None and plan.uses_diagnosis else None
    for class_id, (label, lead) in _LABEL_LEADS.items():
        if class_id == from_image or label in plan.text.lower():
            return lead
    return ""


def _percent(diagnosis: Diagnosis) -> str:
    return f" (độ tin cậy {round(diagnosis.confidence * 100)}%)" if diagnosis.confidence else ""


def reply_sources(retriever: TeaLeafRetriever, source_ids: Sequence[str]) -> list:
    """Các đoạn tài liệu ứng với số trích dẫn trong câu trả lời theo luật."""
    chunks = []
    for rank, chunk_id in enumerate(source_ids, start=1):
        chunk = retriever.get_chunk(chunk_id)
        if chunk is not None:
            chunk.rank = rank
            chunks.append(chunk)
    return chunks
