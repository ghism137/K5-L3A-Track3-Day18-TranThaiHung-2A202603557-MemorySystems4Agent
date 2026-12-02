from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_baseline import compose_offline_reply  # dùng chung cách soạn câu trả lời với Baseline
from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model

# Field dạng DANH SÁCH: fact mới được GỘP vào giá trị cũ thay vì ghi đè
# (một câu nhắc ngắn không được xoá mất style/mối quan tâm đã lưu đầy đủ).
_LIST_FIELDS = {"response_style", "interests"}
# Nhãn trong User.md -> tên field, để đọc ngược file hồ sơ thành dict.
_LABEL_TO_KEY = {label: key for key, label in PROFILE_FIELDS.items()}
_PROFILE_TITLE = "# Hồ sơ người dùng"


def _merge_items(old: str, new: str) -> str:
    """Gộp hai danh sách phân cách bằng dấu phẩy, bỏ trùng và bỏ mục nằm trọn trong mục dài hơn.

    Ví dụ: "ngắn gọn, bullet" + "ngắn gọn, 3 bullet" -> "ngắn gọn, 3 bullet".
    """

    items: list[str] = []
    for part in f"{old},{new}".split(","):
        item = part.strip()
        if item and item.casefold() not in (i.casefold() for i in items):
            items.append(item)
    return ", ".join(
        item for item in items
        if not any(item != other and item.casefold() in other.casefold() for other in items)
    )


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent với ba lớp nhớ.

    1. within-session memory : các message gần nhất của thread (CompactMemoryManager.messages)
    2. persistent `User.md`  : hồ sơ bền vững theo user, đọc lại được khi tạo instance mới
    3. compact memory        : summary của phần lịch sử cũ trong thread dài
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        # Hai dict này khoá theo "user_id\x00thread_id" để hai user trùng tên thread không lẫn nhau.
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None  # phần bắt buộc chỉ chạy offline

    # ------------------------------------------------------------------ khoá thread
    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        """Khoá nội bộ của một thread thuộc về một user."""

        return f"{user_id}\x00{thread_id}"

    def _keys_for(self, thread_id: str) -> list[str]:
        """Mọi khoá nội bộ mang tên thread này (thường chỉ một)."""

        return [k for k in self.thread_tokens if k.partition("\x00")[2] == thread_id]

    # ------------------------------------------------------------------ API công khai
    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả lời một lượt. Phần bắt buộc luôn đi đường offline (xác định, không mạng)."""

        # Live path là bonus và chưa làm: langchain_agent luôn là None.
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        """Tổng token hội thoại (user + assistant) của thread; thread chưa có -> 0."""

        return sum(self.thread_tokens[k] for k in self._keys_for(thread_id))

    def prompt_token_usage(self, thread_id: str) -> int:
        """Tổng token ngữ cảnh thực sự dùng ở mọi lượt của thread; thread chưa có -> 0."""

        return sum(self.thread_prompt_tokens[k] for k in self._keys_for(thread_id))

    def memory_file_size(self, user_id: str) -> int:
        """Kích thước User.md của user (bytes); user chưa có hồ sơ -> 0."""

        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        """Số lần compact của thread (cộng các khoá cùng tên thread)."""

        return sum(self.compact_memory.compaction_count(k) for k in self._keys_for(thread_id))

    # ------------------------------------------------------------------ hồ sơ User.md
    def _profile_facts(self, user_id: str) -> dict[str, str]:
        """Đọc User.md thành dict field -> giá trị. Dòng lạ (không theo mẫu) bị bỏ qua."""

        facts: dict[str, str] = {}
        for line in self.profile_store.read_text(user_id).splitlines():
            if not line.startswith("- ") or ": " not in line:
                continue
            label, value = line[2:].split(": ", 1)
            key = _LABEL_TO_KEY.get(label.strip())
            if key and value.strip():
                facts[key] = value.strip()
        return facts

    def _update_profile(self, user_id: str, updates: dict[str, str]) -> None:
        """Ghi các fact mới vào User.md, mỗi field một dòng `- Nhãn: giá trị`.

        - Field đã có  -> thay đúng dòng đó (correction thay fact cũ, không để lại giá trị cũ).
        - Field chưa có -> thêm dòng mới ở cuối.
        - Field dạng danh sách -> gộp với giá trị cũ.
        - Chỉ ghi file khi nội dung thực sự đổi => tránh ghi thừa và giữ nguyên hồ sơ nếu
          lượt này không có fact mới (kể cả khi file chứa văn bản tự do ngoài mẫu).
        """

        if not updates:
            return
        original = self.profile_store.read_text(user_id)
        lines = original.splitlines() or [_PROFILE_TITLE, ""]

        for key, value in updates.items():
            prefix = f"- {PROFILE_FIELDS[key]}: "
            index = next((i for i, line in enumerate(lines) if line.startswith(prefix)), None)
            if index is not None and key in _LIST_FIELDS:
                value = _merge_items(lines[index][len(prefix):], value)
            new_line = prefix + value
            if index is None:
                lines.append(new_line)
            else:
                lines[index] = new_line

        updated = "\n".join(lines).rstrip("\n") + "\n"
        if updated != original:
            self.profile_store.write_text(user_id, updated)

    # ------------------------------------------------------------------ một lượt hội thoại
    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Đường offline xác định, theo đúng thứ tự trong CHECKPOINTS CP3."""

        key = self._key(user_id, thread_id)

        # 1-2. Trích fact ổn định từ tin mới rồi ghi vào User.md (trước khi trả lời để
        #      câu "Mình tên là X. Mình tên gì?" trong cùng một tin vẫn trả lời được).
        self._update_profile(user_id, extract_profile_updates(message))

        # 3. Thêm tin của user vào compact memory (có thể kích hoạt nén ngay tại đây).
        self.compact_memory.append(key, "user", message)

        # 4. Đo ngữ cảnh của lượt: User.md + summary + recent (tin hiện tại đã nằm trong recent
        #    nên được tính đúng một lần).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Sinh câu trả lời từ hồ sơ bền vững.
        response = self._offline_response(user_id, thread_id, message)

        # 6. Thêm tin assistant, rồi cộng counter. Token hội thoại = user + assistant, một lần.
        self.compact_memory.append(key, "assistant", response)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_tokens
        self.thread_tokens[key] = (
            self.thread_tokens.get(key, 0) + estimate_tokens(message) + estimate_tokens(response)
        )

        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Token ngữ cảnh mang vào một lượt = User.md + summary + các message recent."""

        context = self.compact_memory.context(self._key(user_id, thread_id))
        total = estimate_tokens(self.profile_store.read_text(user_id))
        total += estimate_tokens(str(context["summary"]))
        total += sum(estimate_tokens(m["content"]) for m in context["messages"])  # type: ignore[union-attr]
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Câu trả lời xác định từ hồ sơ bền vững của ĐÚNG user này.

        Dùng chung `compose_offline_reply` với Baseline; chỉ khác nguồn fact (User.md thay vì
        lịch sử thread) nên so sánh hai agent là công bằng.
        """

        return compose_offline_reply(message, self._profile_facts(user_id))

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
