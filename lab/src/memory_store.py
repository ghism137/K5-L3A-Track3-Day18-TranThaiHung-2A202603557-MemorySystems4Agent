from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

# Helper cho sẵn: chuẩn hoá Unicode, tách câu, tìm địa danh.
from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


# ---------------------------------------------------------------------------
# 1. Ước lượng token
# ---------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """Ước lượng số token bằng quy tắc ~4 ký tự = 1 token.

    - Văn bản rỗng / chỉ có khoảng trắng -> 0 (đúng hợp đồng contracts.md).
    - Dùng math.ceil để văn bản không rỗng luôn cho kết quả >= 1.
    - Hàm thuần tuý (không có trạng thái) nên cùng input luôn cùng output; hai agent dùng
      chung hàm này nên các cột token trong benchmark so sánh được với nhau.
    Đây chỉ là xấp xỉ, KHÔNG phải số token tính hoá đơn của một API thật.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return math.ceil(len(stripped) / 4)


# ---------------------------------------------------------------------------
# 2. Lưu trữ hồ sơ bền vững User.md
# ---------------------------------------------------------------------------
# Ký tự được giữ lại khi làm "slug" tên thư mục: chỉ chữ-số ASCII, gạch dưới, gạch ngang.
_UNSAFE_PATH_CHARS = re.compile(r"[^0-9A-Za-z_-]+")


@dataclass
class UserProfileStore:
    """Lưu `User.md` cho từng user, mỗi user một thư mục riêng dưới `root_dir`.

    Bố cục: <root_dir>/<slug>-<hash>/User.md
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Ánh xạ user_id -> đường dẫn User.md, đảm bảo không thoát khỏi root_dir."""

        raw = str(user_id)
        if not raw.strip():
            raise ValueError("user_id must not be empty")

        # Slug chỉ để con người dễ đọc; mọi ký tự nguy hiểm ('/', '\\', '..', ':') bị thay bằng '_'.
        slug = _UNSAFE_PATH_CHARS.sub("_", raw).strip("_")[:40] or "user"
        # Hash của ID GỐC làm file không bao giờ trùng giữa hai user khác nhau
        # (ví dụ 'a/b' vs 'a_b', hay 'User' vs 'user' trên Windows không phân biệt hoa/thường).
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]

        root = Path(self.root_dir)
        path = root / f"{slug}-{digest}" / "User.md"

        # Lớp phòng thủ thứ hai: dù slug đã sạch, vẫn kiểm tra đường dẫn thật nằm trong root.
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"unsafe user_id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        """Đọc hồ sơ; user chưa có file -> chuỗi rỗng (hồ sơ mặc định không có fact)."""

        path = self.path_for(user_id)
        if not path.exists():
            return ""
        # Đọc dạng bytes rồi decode để Windows không tự đổi xuống dòng (\n <-> \r\n).
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        """Ghi đè toàn bộ hồ sơ, tự tạo thư mục cha, trả về đường dẫn file."""

        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes UTF-8 nguyên trạng => file_size() khớp đúng len(content.encode('utf-8')).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        """Thay ĐÚNG MỘT lần xuất hiện đầu tiên của search_text. Trả True nếu có thay đổi."""

        content = self.read_text(user_id)
        # Chuỗi tìm rỗng sẽ "khớp" ở mọi vị trí -> coi là không hợp lệ.
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        """Kích thước file hiện tại (bytes); chưa có file -> 0 (Baseline luôn là 0)."""

        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0


# ---------------------------------------------------------------------------
# 3. Trích fact ổn định từ lời người dùng
# ---------------------------------------------------------------------------
# Phủ định: mệnh đề có các từ này KHÔNG được coi là fact ("không còn ở Đà Nẵng", "đừng nói ...").
_NEGATION = re.compile(r"\b(?:không|chưa|chẳng|đừng)\b", re.IGNORECASE)
# Nhiễu: câu đùa / ví dụ cũ, không phản ánh sự thật về người dùng.
# "ví dụ + chủ ngữ" ("ví dụ tôi ở Tokyo") là tình huống giả định; còn "ví dụ thực tế/địa phương"
# là danh từ bình thường nên KHÔNG bị loại. "giả sử/tưởng tượng" cũng là giả định, không phải fact.
_NOISE = re.compile(
    r"chỉ là|đùa|ví dụ cũ|ví dụ(?:\s+như)?\s+(?:mình|tôi|em|bạn)\b|giả sử|giả dụ|tưởng tượng",
    re.IGNORECASE,
)
# Nhiễu riêng cho NƠI Ở: nơi đi họp, đi công tác, du lịch... không phải nơi sống.
_LOCATION_NOISE = re.compile(r"họp|công tác|du lịch|làm việc|đi chơi|ghé", re.IGNORECASE)
# Câu hỏi: kết thúc bằng '?' hoặc từ để hỏi ở CUỐI câu (nhiều câu hỏi trong data không có '?').
# Chỉ xét phần cuối để "chưa chuyển đi đâu cả" (câu khẳng định) không bị coi là câu hỏi.
_QUESTION_TAIL = re.compile(r"(?:\?|\b(?:gì|nào|đâu|không|chưa|nhỉ|hả)\s*[.!]*)$", re.IGNORECASE)
# Động từ chỉ nơi cư trú -> mới tin một địa danh là "nơi ở".
_RESIDENCE_VERB = re.compile(r"\bở\b|sống|chuyển|định cư|cư trú", re.IGNORECASE)
# Chuyển nơi ở: "từ Huế sang Đà Nẵng". Mốc thời gian cũ: "lúc đầu", "trước đó"...
_MOVE_PATTERN = re.compile(r"\btừ\b.*\b(?:sang|qua|về|đến|tới)\b", re.IGNORECASE)
_OLD_MARKER = re.compile(r"lúc đầu|ban đầu|trước đó|trước đây|hồi trước", re.IGNORECASE)
# Từ chỉ nghề nghiệp: dùng để tránh nhầm "làm sạch benchmark", "làm bài tập" thành nghề.
_ROLE_WORDS = re.compile(
    r"engineer|developer|\bdev\b|manager|scientist|analyst|designer|architect|devops|mlops|"
    r"researcher|tester|founder|teacher|student|lập trình viên|kỹ sư|giáo viên|giảng viên|"
    r"bác sĩ|sinh viên|chuyên viên|nhà phát triển|quản lý|nhà thiết kế|kế toán|luật sư|nhà báo|"
    r"nhân viên|giám đốc|trưởng phòng|nghiên cứu viên|dược sĩ|y tá|đầu bếp|marketer",
    re.IGNORECASE,
)
# Từ khoá kỹ thuật để lọc "mối quan tâm" (tránh lẫn đồ uống, thể thao... vào interests).
_TECH_WORDS = re.compile(
    r"\b(?:python|ai|rag|llm|mlops|devops|backend|frontend|agent|benchmark|memory|evaluation|"
    r"machine learning|deep learning|data|nlp|java|javascript|sql|docker)\b",
    re.IGNORECASE,
)
# Cắt phần đuôi thừa của giá trị: "backend engineer cho startup AI" -> "backend engineer".
_VALUE_TAIL = re.compile(
    r"\s+(?:cho|tại|ở|nữa|nhé|nha|nhỉ|và|rồi|từ|như|vì|để|khi|mỗi|lúc|hơn|thôi)\b.*$",
    re.IGNORECASE,
)
# Chỗ tách mệnh đề trong một câu.
_CLAUSE_SPLIT = re.compile(r"\s*(?:[,;:]|\bchứ\b|\bnhưng\b)\s*", re.IGNORECASE)

# Pattern theo field (áp dụng trên từng MỆNH ĐỀ). Nhóm (1) là giá trị cần lấy.
_NAME_PATTERNS = (
    re.compile(r"\btên\s+(?:của\s+)?(?:mình|tôi|em)?\s*là\s+(.+)", re.IGNORECASE),
    re.compile(r"\b(?:mình|tôi|em)\s+tên\s+(?!là\b|gì\b)(.+)", re.IGNORECASE),
)
_PROFESSION_PATTERNS = (
    # "nghề (nghiệp) của mình (vẫn) là X" -> không cần kiểm tra từ khoá nghề.
    (re.compile(
        r"\bnghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+(?:mình|tôi|em))?\s+"
        r"(?:hiện\s+tại\s+)?(?:thì\s+)?(?:vẫn\s+|giờ\s+|hiện\s+)?là\s+(.+)", re.IGNORECASE), False),
    # "làm việc như một X" / "làm việc với vai trò X" -> "làm việc" thường bị loại, nhưng khi
    # theo sau là "như/với vai trò/ở vị trí" thì X chính là nghề. Vẫn bắt buộc có từ khoá nghề.
    (re.compile(
        r"\blàm\s+việc\s+(?:như|với\s+vai\s+trò|với\s+tư\s+cách|ở\s+vị\s+trí)\s+(?:một\s+)?(.+)",
        re.IGNORECASE), True),
    # "... (đang) làm X" -> không đòi chủ ngữ vì có thể là "Mình ở Huế và đang làm X".
    # Bắt buộc X chứa từ khoá nghề; loại "làm việc/làm sạch/..." ngay từ pattern.
    (re.compile(r"\blàm\s+(?!việc\b|sạch|ra\b|thêm|bài|gì)(.+)", re.IGNORECASE), True),
    # "giờ chuyển sang X" -> nhưng "chuyển sang sống ở Huế" là NƠI Ở, nên loại sống/ở.
    (re.compile(r"\bchuyển\s+sang\s+(?!sống\b|ở\b)(.+)", re.IGNORECASE), True),
    # "mình là X" -> bắt buộc có từ khoá nghề (tránh "mình là người ...").
    (re.compile(r"\b(?:mình|tôi|em)\s+(?:hiện\s+)?là\s+(.+)", re.IGNORECASE), True),
)
_DRINK_PATTERNS = (
    re.compile(r"\bđồ\s+uống(?:\s+(?:yêu|ưa)\s+thích)?(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+(.+)", re.IGNORECASE),
    re.compile(r"\b(?:thích|hay|vẫn)\s+uống\s+(.+)", re.IGNORECASE),
)
_FOOD_PATTERNS = (
    re.compile(r"\bmón(?:\s+ăn)?\s+(?:yêu\s+thích|ưa\s+thích|ruột|khoái\s+khẩu)(?:\s+của\s+(?:mình|tôi|em))?\s+là\s+(.+)", re.IGNORECASE),
    re.compile(r"\b(?:thích|hay)\s+ăn\s+(.+)", re.IGNORECASE),
)
_PET_PATTERNS = (
    re.compile(r"\bnuôi\s+(?:một\s+|1\s+)?(?:bé\s+|con\s+)?(.+)", re.IGNORECASE),
    # "có một chú chó tên Lu": bắt buộc có chữ "tên" để không nhầm với "có một con đường...".
    re.compile(r"\bcó\s+(?:một\s+|1\s+)?(?:chú\s+|bé\s+|con\s+)(\S+(?:\s+\S+)?\s+tên\s+.+)", re.IGNORECASE),
)
# Địa danh dự phòng (viết hoa) khi không nằm trong KNOWN_LOCATIONS: "sống ở Quảng Ngãi".
_CAPITALIZED_PLACE = re.compile(r"(?:\bở|sống|chuyển\s+(?:đến|tới|về))\s+([A-ZĐ][^\W\d_]*(?:\s+[A-ZĐ][^\W\d_]*)*)")

# Từ khoá phong cách trả lời -> nhãn chuẩn. Nhãn "ngắn gọn" gộp ba cách nói.
_STYLE_TRIGGER = re.compile(r"trả lời|câu trả lời|style|giải thích|trình bày", re.IGNORECASE)
_STYLE_KEYWORDS = (
    (re.compile(r"ngắn gọn|\bngắn\b|\bgọn\b", re.IGNORECASE), "ngắn gọn"),
    # Giữ nguyên chữ người dùng để "3 bullet" không bị rút thành "bullet".
    (re.compile(r"(?:\d+\s+)?bullet", re.IGNORECASE), None),
    (re.compile(r"có cấu trúc", re.IGNORECASE), "có cấu trúc"),
    (re.compile(r"rõ ý", re.IGNORECASE), "rõ ý"),
    (re.compile(r"ví dụ thực (?:tế|chiến)", re.IGNORECASE), None),  # None = giữ nguyên chữ người dùng
)
_INTEREST_PATTERN = re.compile(
    r"(?<!không )(?:thích|quan tâm(?:\s+nhiều)?(?:\s+(?:đến|tới))?|đam mê|học thêm về)\s+([^.!?]+)",
    re.IGNORECASE,
)


def _is_question(sentence: str) -> bool:
    """Câu hỏi không bao giờ được lưu thành fact."""

    return bool(_QUESTION_TAIL.search(sentence.strip()))


def _clean_value(value: str) -> str:
    """Cắt đuôi thừa và dấu câu quanh giá trị vừa bắt được."""

    return _VALUE_TAIL.sub("", value).strip(" .!\"'")


def _first_match(patterns, clause: str) -> str | None:
    """Thử lần lượt các pattern (không cần kiểm tra từ khoá), trả về giá trị đã làm sạch."""

    for pattern in patterns:
        match = pattern.search(clause)
        if match:
            value = _clean_value(match.group(1))
            if value:
                return value
    return None


def _extract_location(clause: str) -> str | None:
    """Nơi ở: cần động từ cư trú + địa danh, và mệnh đề không phải nhiễu (đi họp, công tác...)."""

    if not _RESIDENCE_VERB.search(clause) or _LOCATION_NOISE.search(clause):
        return None
    known = find_known_locations(clause)
    if known:
        # "cập nhật từ Huế sang Đà Nẵng" -> nơi ở mới là địa danh CUỐI, không phải đầu.
        if len(known) >= 2 and _MOVE_PATTERN.search(clause):
            return known[-1][0]
        # "Lúc đầu mình nói hiện ở Huế" -> nhắc lại thông tin cũ đứng TRƯỚC địa danh: bỏ qua.
        # (Còn "ở Đà Nẵng dù trước đó có nhắc Huế" thì mốc cũ đứng SAU nên vẫn giữ Đà Nẵng.)
        marker = _OLD_MARKER.search(clause)
        if marker and marker.start() < known[0][1]:
            return None
        return known[0][0]  # tên chuẩn của địa danh xuất hiện đầu tiên
    match = _CAPITALIZED_PLACE.search(clause)
    return match.group(1) if match else None


def _extract_profession(clause: str) -> str | None:
    """Nghề nghiệp: thử từng pattern; pattern 'cần từ khoá' phải thấy từ chỉ nghề trong giá trị."""

    for pattern, needs_role in _PROFESSION_PATTERNS:
        match = pattern.search(clause)
        if not match:
            continue
        value = _clean_value(match.group(1))
        if value and (not needs_role or _ROLE_WORDS.search(value)):
            return value
    return None


def _extract_style(sentence_positive: str) -> str | None:
    """Style trả lời: gom các từ khoá ('ngắn gọn', 'bullet', ...) thành một danh sách."""

    if not _STYLE_TRIGGER.search(sentence_positive):
        return None
    labels: list[str] = []
    for pattern, label in _STYLE_KEYWORDS:
        match = pattern.search(sentence_positive)
        if match:
            text = label or match.group(0).casefold()
            if text not in labels:
                labels.append(text)
    return ", ".join(labels) or None


def _extract_interests(sentence: str) -> str | None:
    """Mối quan tâm: lấy danh sách sau 'thích/quan tâm...', chỉ giữ mục có từ khoá kỹ thuật."""

    match = _INTEREST_PATTERN.search(sentence)
    if not match:
        return None
    items = re.split(r"\s*(?:,|\bvà\b|&)\s*", match.group(1))
    kept = [item.strip(" .") for item in items if _TECH_WORDS.search(item)]
    return ", ".join(kept) or None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển lời người dùng thành các fact ổn định theo `PROFILE_FIELDS`.

    Quy trình:
    1. Tách câu và BỎ câu hỏi.
    2. Tách mỗi câu thành mệnh đề; mệnh đề có phủ định ("không còn ở...") hoặc nhiễu
       ("chỉ là câu đùa") bị bỏ -> xử lý được đính chính và nhiễu ở mức mệnh đề.
    3. Khớp pattern theo từng field. Fact đến sau trong cùng message ghi đè fact trước,
       nên "không còn ở Đà Nẵng, giờ chuyển sang sống ở Huế" cho ra location = Huế.
    Chỉ trả về field thực sự chắc chắn có trong message (không đoán).
    """

    updates: dict[str, str] = {}

    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        clauses = [c for c in _CLAUSE_SPLIT.split(sentence) if c.strip()]
        # Mệnh đề "sạch": không phủ định, không nhiễu.
        clean_clauses = [c for c in clauses if not _NEGATION.search(c) and not _NOISE.search(c)]

        # --- Field nhận diện theo từng mệnh đề ---
        for clause in clean_clauses:
            name = _first_match(_NAME_PATTERNS, clause)
            if name and len(name.split()) <= 5:
                updates["name"] = name

            location = _extract_location(clause)
            if location:
                updates["location"] = location

            profession = _extract_profession(clause)
            if profession:
                updates["profession"] = profession

            for key, patterns in (("favorite_drink", _DRINK_PATTERNS), ("favorite_food", _FOOD_PATTERNS)):
                value = _first_match(patterns, clause)
                if value:
                    updates[key] = value

            pet = _first_match(_PET_PATTERNS, clause)
            if pet:
                updates["pet"] = pet

        # --- Field nhận diện ở mức câu (danh sách trải qua nhiều mệnh đề vì dấu phẩy) ---
        positive_sentence = ", ".join(clean_clauses)
        style = _extract_style(positive_sentence)
        if style:
            updates["response_style"] = style
        interests = _extract_interests(positive_sentence)
        if interests:
            updates["interests"] = interests

    return updates


# ---------------------------------------------------------------------------
# 4. Summary: tóm tắt tin nhắn cũ
# ---------------------------------------------------------------------------
_SNIPPET_CHARS = 60  # mỗi tin nhắn cũ chỉ giữ ~60 ký tự đầu trong phần Gist
_FACTS_HEADER = "Facts:"
_GIST_HEADER = "Gist:"


def _render_summary(facts: dict[str, str], gist: list[str]) -> str:
    """Dựng chuỗi summary hai phần: Facts (nhãn: giá trị) và Gist (đoạn trích ngắn)."""

    lines: list[str] = []
    if facts:
        lines.append(_FACTS_HEADER)
        lines += [f"- {label}: {value}" for label, value in facts.items()]
    if gist:
        lines.append(_GIST_HEADER)
        lines += [f"- {item}" for item in gist]
    return "\n".join(lines)


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    """Đọc ngược summary đã dựng ở trên để có thể GỘP với phần nén mới."""

    facts: dict[str, str] = {}
    gist: list[str] = []
    section = ""
    for line in (summary or "").splitlines():
        if line in (_FACTS_HEADER, _GIST_HEADER):
            section = line
        elif line.startswith("- "):
            body = line[2:]
            if section == _FACTS_HEADER and ": " in body:
                label, value = body.split(": ", 1)
                facts[label] = value
            elif section == _GIST_HEADER:
                gist.append(body)
    return facts, gist


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic (không dùng LLM) cho các tin nhắn cũ.

    - Facts: chạy `extract_profile_updates` trên tin nhắn của user -> giữ lại thông tin ổn định
      ngay cả khi nguyên văn đã bị bỏ đi.
    - Gist: chỉ ~60 ký tự đầu của tối đa `max_items` tin gần nhất (bỏ trùng) -> ngắn hơn nhiều
      so với nguyên văn, nên prompt thực sự giảm.
    """

    facts: dict[str, str] = {}
    gist: list[str] = []
    for message in messages:
        role = message.get("role", "user")
        content = normalize_text(message.get("content", ""))
        if not content:
            continue
        if role == "user":
            for key, value in extract_profile_updates(content).items():
                facts[PROFILE_FIELDS.get(key, key)] = value  # fact mới ghi đè fact cũ
        snippet = content[:_SNIPPET_CHARS] + ("…" if len(content) > _SNIPPET_CHARS else "")
        item = f"{role}: {snippet}"
        if item not in gist:
            gist.append(item)
    return _render_summary(facts, gist[-max_items:])


def _merge_summaries(previous: str, new: str, max_items: int = 6) -> str:
    """Gộp summary cũ và phần mới nén thêm: fact mới ghi đè, gist giữ `max_items` dòng cuối.

    Đây là chỗ giữ cho fact đầu hội thoại không bị mất qua nhiều lần compact, và cũng
    chặn summary phình mãi (gist có trần).
    """

    old_facts, old_gist = _parse_summary(previous)
    new_facts, new_gist = _parse_summary(new)
    old_facts.update(new_facts)
    gist: list[str] = []
    for item in old_gist + new_gist:
        if item not in gist:
            gist.append(item)
    return _render_summary(old_facts, gist[-max_items:])


# ---------------------------------------------------------------------------
# 5. Compact memory theo thread
# ---------------------------------------------------------------------------
@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài: giữ message gần nhất nguyên văn, nén phần cũ vào summary.

    state[thread_id] = {"messages": [...], "summary": str, "compactions": int}
    Mỗi thread có state riêng nên hai thread không dùng chung lịch sử hay bộ đếm.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    @staticmethod
    def _new_thread() -> dict[str, object]:
        return {"messages": [], "summary": "", "compactions": 0}

    def _context_tokens(self, thread: dict[str, object]) -> int:
        """Token của ngữ cảnh = summary + mọi message còn giữ (cùng estimator với agent)."""

        total = estimate_tokens(str(thread["summary"]))
        for message in thread["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(message["content"])
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        # 1. Tạo state cho thread nếu chưa có.
        thread = self.state.setdefault(thread_id, self._new_thread())
        # 2. Thêm message mới.
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        # 3. Nén khi vượt ngưỡng VÀ thực sự có phần cũ để nén (nhiều hơn keep_messages).
        #    Ngưỡng chỉ là điều kiện kích hoạt: nếu phần recent tự nó đã dài thì không thể nén thêm.
        keep = max(0, self.keep_messages)
        if len(messages) > keep and self._context_tokens(thread) > self.threshold_tokens:
            cut = len(messages) - keep
            older, recent = messages[:cut], messages[cut:]
            # Gộp với summary trước đó thay vì viết lại từ đầu -> không mất fact cũ.
            thread["summary"] = _merge_summaries(str(thread["summary"]), summarize_messages(older))
            thread["messages"] = recent  # giữ NGUYÊN VĂN các message gần nhất
            thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        """Trả bản sao state của thread (messages, summary, compactions).

        Thread chưa tồn tại trả về state rỗng và KHÔNG tạo mới, để chỉ đọc cũng không đổi dữ liệu.
        """

        thread = self.state.get(thread_id) or self._new_thread()
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]
