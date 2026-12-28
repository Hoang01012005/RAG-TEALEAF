"""Bộ nhớ đệm LRU cho các câu trả lời đã qua kiểm chứng, để câu hỏi lặp lại không phải gọi LLM lần nữa."""

from __future__ import annotations

import copy
import threading
from collections import OrderedDict
from typing import Any, Dict, Hashable, Optional


class AnswerCache:
    """An toàn khi nhiều yêu cầu chạy song song. `size` bằng 0 nghĩa là tắt."""

    def __init__(self, size: int) -> None:
        self._size = max(0, size)
        self._items: "OrderedDict[Hashable, Dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Hashable) -> Optional[Dict[str, Any]]:
        with self._lock:
            if key not in self._items:
                return None
            self._items.move_to_end(key)
            return copy.deepcopy(self._items[key])

    def put(self, key: Hashable, value: Dict[str, Any]) -> None:
        if not self._size:
            return
        with self._lock:
            self._items[key] = copy.deepcopy(value)
            self._items.move_to_end(key)
            while len(self._items) > self._size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
