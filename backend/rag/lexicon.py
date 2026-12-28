"""
Từ điển miền được trích tự động từ kho tài liệu:
- Đối tượng sâu bệnh (tên, bí danh, tên khoa học) -> đoạn tài liệu tương ứng.
- Tên thuốc BVTV xuất hiện trong tài liệu -> các đoạn có nhắc tên thuốc đó.
Khi thêm tài liệu mới và dựng lại chỉ mục, từ điển tự cập nhật theo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from rag.vi_text import has_diacritics, strip_accents, tokenize_vi

SUBJECT_TOPICS = ("disease", "pest")

# Tên thuốc đứng trước mã nồng độ và dạng thuốc: "Trebon 10EC", "2S Sea & See 12WP"
_DRUG_RE = re.compile(
    r"((?:\d?[A-ZĐ][A-Za-zĐđ\-]+)(?:\s(?:super|Sea|&|See))*)\s*®?\s+"
    r"\d+(?:[.,]\d+)?\s*(?:EC|WP|SL|WG|SC|DF|EW|GR|SP)\b"
)
# Hoạt chất/chế phẩm viết không kèm mã nồng độ; chỉ giữ lại tên thật sự có trong kho tài liệu
_ACTIVE_INGREDIENTS = (
    "Carbendazim", "Hexaconazole", "Benlate", "Benomyl", "Trichoderma", "Copper Oxychloride", "Copper Hydroxide",
)
# Tên thuốc trùng từ thông dụng: chỉ nhận khi câu có chữ "thuốc" hoặc mã nồng độ đi kèm
_AMBIGUOUS_DRUGS = {"stop", "manage", "july", "daisy", "see"}

_LATIN_GROUP_RE = re.compile(r"\s*\((?=[A-Z][a-z]+\s+[a-z])[^()]*(?:\([^()]*\)[^()]*)*\)\s*$")


@dataclass(frozen=True)
class Subject:
    """Một loại sâu hoặc bệnh có mục riêng trong tài liệu."""

    chunk_id: str
    name: str
    topic: str
    class_ids: Tuple[int, ...] = ()
    aliases: Tuple[Tuple[str, ...], ...] = field(default=(), repr=False)

    def is_named_in(self, text: str) -> bool:
        """Văn bản có dùng đúng tên trong tài liệu không ("bọ cánh tơ" hoặc "bọ trĩ" với mục bọ cánh tơ (bọ trĩ))."""
        names = (n.strip(" )").removeprefix("bệnh ") for n in self.name.lower().split("("))
        return any(name in text.lower() for name in names)


def _display_name(section_title: str) -> str:
    """'9. Bệnh chấm xám hại chè (Pestalozzia theae Sawada)' -> 'bệnh chấm xám'."""
    name = re.sub(r"^\s*\d+(?:-\d+)?\.\s*", "", section_title)
    name = _LATIN_GROUP_RE.sub("", name)
    name = re.sub(r"\s+hại chè\b", "", name)
    name = re.sub(r"\s+chè$", "", name).strip()
    return name[:1].lower() + name[1:]


def _tokens_match(typed: str, alias: str) -> bool:
    """Khớp có phân biệt dấu, nhưng chấp nhận âm tiết người dùng gõ không dấu."""
    return typed == alias or typed == strip_accents(alias)


class DomainLexicon:
    """Tra cứu tên sâu bệnh và tên thuốc trong câu hỏi hoặc câu trả lời."""

    def __init__(self, records: Sequence[Dict[str, Any]], label_aliases: Dict[int, str] | None = None) -> None:
        self.subjects: List[Subject] = []
        self.drugs: Dict[str, List[str]] = {}
        self._drug_tokens: Dict[str, Tuple[str, ...]] = {}

        for rec in records:
            meta = rec.get("metadata") or {}
            text = str(rec.get("text") or "")
            chunk_id = str(rec["chunk_id"])
            if meta.get("topic") in SUBJECT_TOPICS:
                self.subjects.append(self._build_subject(chunk_id, meta, label_aliases or {}))
            for match in _DRUG_RE.finditer(text):
                self._add_drug(match.group(1), chunk_id)
            for name in _ACTIVE_INGREDIENTS:
                if name.lower() in text.lower():
                    self._add_drug(name, chunk_id)

    def _build_subject(self, chunk_id: str, meta: Dict[str, Any], label_aliases: Dict[int, str]) -> Subject:
        title = str(meta.get("section_title") or chunk_id)
        class_ids = tuple(int(c) for c in (meta.get("vision_class_ids") or []))
        name = _display_name(title)
        raw = [name, re.sub(r"\s*\([^)]*\)", "", name)]
        raw += re.findall(r"\(([^()]*)\)", name)
        raw += [str(a) for a in (meta.get("aliases") or [])]
        raw += [label_aliases[c] for c in class_ids if c in label_aliases]

        accented_folds = {strip_accents(a.lower()) for a in raw if has_diacritics(a)}
        phrases: List[Tuple[str, ...]] = []
        for alias in raw:
            # Bí danh không dấu được sinh từ bí danh có dấu thì bỏ, vì phép so khớp đã xử lý sẵn
            if not has_diacritics(alias) and alias.lower() in accented_folds:
                continue
            tokens = tokenize_vi(alias)
            while tokens and tokens[0] == "bệnh":
                tokens = tokens[1:]
            while len(tokens) > 2 and tokens[-1] in ("chè", "hại", "lá"):
                tokens = tokens[:-1]
            if len(tokens) >= 2 or (tokens and len(tokens[0]) >= 6):
                phrases.append(tuple(tokens))
        return Subject(
            chunk_id=chunk_id,
            name=name,
            topic=str(meta.get("topic")),
            class_ids=class_ids,
            aliases=tuple(sorted(set(phrases), key=lambda words: (-len(words), words))),
        )

    def _add_drug(self, name: str, chunk_id: str) -> None:
        clean = re.sub(r"^DuPontTM\s*", "", name).strip()
        if len(clean) < 3:
            return
        holders = self.drugs.setdefault(clean, [])
        if chunk_id not in holders:
            holders.append(chunk_id)
        self._drug_tokens.setdefault(clean, tuple(tokenize_vi(clean)))

    def subject_by_chunk(self, chunk_id: str) -> Subject | None:
        return next((s for s in self.subjects if s.chunk_id == chunk_id), None)

    def subjects_for_class(self, class_id: int) -> List[Subject]:
        return [s for s in self.subjects if class_id in s.class_ids]

    def find_subjects(self, text: str) -> List[Subject]:
        """Các sâu/bệnh được nhắc tên trong câu, theo thứ tự xuất hiện. Cụm dài được ưu tiên."""
        tokens = tokenize_vi(text)
        hits: List[Tuple[int, int, Subject]] = []
        for subject in self.subjects:
            for alias in subject.aliases:
                size = len(alias)
                start = next(
                    (
                        i
                        for i in range(len(tokens) - size + 1)
                        if all(_tokens_match(tokens[i + k], alias[k]) for k in range(size))
                    ),
                    None,
                )
                if start is not None:
                    hits.append((start, size, subject))
                    break
        hits.sort(key=lambda h: (h[0], -h[1]))
        kept: List[Tuple[int, int, Subject]] = []
        for start, size, subject in hits:
            # "nhện đỏ" nằm trong "nhện đỏ nâu": giữ cụm bao trùm
            covered = any(s <= start and start + size <= s + n and (s, n) != (start, size) for s, n, _ in hits)
            if not covered:
                kept.append((start, size, subject))
        return [subject for _, _, subject in kept]

    def find_drugs(self, text: str) -> List[str]:
        """Tên thuốc có trong kho tài liệu được nhắc tới trong câu."""
        tokens = tokenize_vi(text)
        has_context = "thuốc" in tokens or "thuoc" in tokens or bool(
            re.search(r"\d\s*(?:EC|WP|SL|WG|SC|DF|EW|GR|SP)\b", text, flags=re.IGNORECASE)
        )
        found: List[str] = []
        for name, parts in self._drug_tokens.items():
            if len(parts) == 1 and parts[0] in _AMBIGUOUS_DRUGS and not has_context:
                continue
            size = len(parts)
            if any(tuple(tokens[i : i + size]) == parts for i in range(len(tokens) - size + 1)):
                found.append(name)
        return found
