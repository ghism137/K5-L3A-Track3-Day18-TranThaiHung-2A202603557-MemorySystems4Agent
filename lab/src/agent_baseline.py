from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, _is_question, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


# ---------------------------------------------------------------------------
# Soạn câu trả lời offline (DÙNG CHUNG với AdvancedAgent ở CP3)
# ---------------------------------------------------------------------------
# Với mỗi field, các từ khoá cho biết người dùng đang HỎI về field đó.
# Thứ tự dict = thứ tự field trong câu trả lời => cùng input luôn ra cùng output.
_ASK_PATTERNS = {
    "name": re.compile(r"\btên\b", re.IGNORECASE),
    "location": re.compile(r"nơi ở|\bở đâu|\bở\b|\bsống\b", re.IGNORECASE),
    "profession": re.compile(r"\bnghề|làm gì|công việc", re.IGNORECASE),
    "response_style": re.compile(r"\bstyle\b|kiểu trả lời|trả lời (?:như thế nào|thế nào|ra sao)", re.IGNORECASE),
    "interests": re.compile(r"quan tâm|sở thích", re.IGNORECASE),
    "favorite_drink": re.compile(r"đồ uống|\buống\b", re.IGNORECASE),
    "favorite_food": re.compile(r"món ăn|món ruột", re.IGNORECASE),
    "pet": re.compile(r"\bnuôi\b|thú cưng", re.IGNORECASE),
}
# Câu không có dấu '?' nhưng vẫn là yêu cầu nhắc lại ("Nhắc lại giúp mình: tên, nơi ở ...").
_RECALL_CUE = re.compile(
    r"nhắc lại|nhớ lại|tóm tắt|cho biết|cho\s+(?:mình|tôi|em)\s+biết|kể lại|nói lại|là ai",
    re.IGNORECASE,
)
_ACK = "Mình đã ghi nhận."


def asked_fields(message: str) -> list[str]:
    """Trả về các field mà message đang HỎI (rỗng nếu message chỉ là lời kể/khẳng định).

    Chỉ coi là hỏi khi message là câu hỏi hoặc có cụm "nhắc lại/tóm tắt..."; nhờ vậy câu kể
    "Mình tên là Lan Anh." không bị hiểu nhầm là đang hỏi về tên.
    """

    if not (_is_question(message) or _RECALL_CUE.search(message)):
        return []
    return [key for key, pattern in _ASK_PATTERNS.items() if pattern.search(message)]


def compose_offline_reply(message: str, facts: dict[str, str]) -> str:
    """Sinh câu trả lời xác định (không LLM) từ tập `facts` mà agent được phép biết.

    - Không hỏi gì -> xác nhận ngắn.
    - Hỏi field có fact -> nêu ĐÚNG giá trị hiện tại (mỗi field chỉ có một giá trị nên không
      bao giờ liệt kê cả giá trị cũ lẫn mới).
    - Hỏi field chưa biết -> nói thẳng là chưa biết, KHÔNG đoán và không lặp lại câu hỏi
      (tránh làm lộ/bịa fact ở thread mới của Baseline).
    """

    asked = asked_fields(message)
    if not asked:
        return _ACK
    known = [f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in asked if facts.get(key)]
    missing = [PROFILE_FIELDS[key] for key in asked if not facts.get(key)]
    parts: list[str] = []
    if known:
        parts.append("Mình nhớ — " + "; ".join(known) + ".")
    if missing:
        parts.append("Mình chưa có thông tin về: " + ", ".join(missing) + ".")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Baseline Agent
# ---------------------------------------------------------------------------
@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0
    # Thêm cho CP2: fact rút ra TỪ THREAD NÀY (mất khi sang thread khác) và chủ sở hữu thread.
    facts: dict[str, str] = field(default_factory=dict)
    user_id: str = ""
    thread_id: str = ""


class BaselineAgent:
    """Agent A: chỉ nhớ trong phiên (thread), không có `User.md`, quên khi sang thread mới."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        # Khoá = "user_id\x00thread_id": hai user dùng trùng tên thread vẫn không lẫn lịch sử.
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None  # phần bắt buộc chỉ chạy offline

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả lời một lượt. Phần bắt buộc luôn đi đường offline (xác định, không mạng)."""

        # Live path là bonus và chưa làm: langchain_agent luôn là None.
        return self._reply_offline(thread_id, message, user_id=user_id)

    def _sessions_of(self, thread_id: str) -> list[SessionState]:
        """Mọi session mang tên thread này (thường chỉ có một, trừ khi nhiều user trùng tên)."""

        return [s for s in self.sessions.values() if s.thread_id == thread_id]

    def token_usage(self, thread_id: str) -> int:
        """Tổng token hội thoại của thread: user + assistant mỗi lượt, mỗi tin đúng một lần."""

        return sum(s.token_usage for s in self._sessions_of(thread_id))  # thread chưa có -> 0

    def prompt_token_usage(self, thread_id: str) -> int:
        """Tổng token prompt thực sự phải xử lý: ở MỖI lượt, toàn bộ lịch sử được gửi lại."""

        return sum(s.prompt_tokens_processed for s in self._sessions_of(thread_id))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str, user_id: str = "") -> dict[str, Any]:
        """Một lượt offline: lưu tin -> cập nhật fact của thread -> trả lời -> đếm token.

        `user_id` là tham số thêm (có mặc định) để khoá session theo user mà vẫn giữ nguyên
        chữ ký gốc `(thread_id, message)`.
        """

        key = f"{user_id}\x00{thread_id}"
        session = self.sessions.setdefault(key, SessionState(user_id=user_id, thread_id=thread_id))

        # 1. Thêm tin của user vào lịch sử của CHÍNH thread này.
        session.messages.append({"role": "user", "content": message})

        # 2. Cập nhật fact từ tin mới (fact mới ghi đè cũ). Fact chỉ nằm trong session này
        #    nên thread mới bắt đầu với tập fact rỗng => Baseline quên đúng như thiết kế.
        session.facts.update(extract_profile_updates(message))

        # 3. Đo prompt: ở lượt này mô hình phải đọc TOÀN BỘ lịch sử (đã gồm tin hiện tại,
        #    nên tin hiện tại chỉ được tính một lần).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        # 4. Sinh câu trả lời xác định rồi lưu vào lịch sử.
        response = compose_offline_reply(message, session.facts)
        session.messages.append({"role": "assistant", "content": response})

        # 5. Token hội thoại của lượt = user + assistant (không cộng lại lịch sử).
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)

        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
