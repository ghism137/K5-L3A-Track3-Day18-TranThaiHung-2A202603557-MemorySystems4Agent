from __future__ import annotations

import json
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc danh sách conversation từ file JSON (UTF-8). Không sửa gì trong dữ liệu."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def _norm(text: str) -> str:
    """Chuẩn hoá để so khớp: NFC + casefold (bỏ khác biệt hoa/thường và dạng gõ tổ hợp NFD)."""

    return unicodedata.normalize("NFC", text or "").casefold()


def _coverage(answer: str, expected: list[str]) -> float:
    """Tỉ lệ chuỗi kỳ vọng xuất hiện trong câu trả lời (0..1); danh sách rỗng -> 0."""

    if not expected:
        return 0.0
    haystack = _norm(answer)
    return sum(1 for item in expected if _norm(item) in haystack) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """Điểm recall của một câu hỏi: đủ mọi chuỗi = 1, một phần = 0.5, không có = 0.

    Danh sách kỳ vọng rỗng cho 0 (theo contracts.md). Chỉ so khớp chuỗi nên KHÔNG đánh giá
    được ý nghĩa; vì vậy các test correction còn kiểm tra giá trị cũ không được xuất hiện.
    """

    coverage = _coverage(answer, expected)
    if coverage >= 1.0:
        return 1.0
    return 0.5 if coverage > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Chất lượng heuristic trong thang 0-5 (KHÔNG phải đánh giá ngữ nghĩa của model thật).

    quality = 4 * coverage            # phần chính: bao nhiêu fact kỳ vọng có mặt
            + 0.5 * không rỗng        # chỉ cộng khi coverage > 0
            + 0.5 * súc tích (<= 300 ký tự)   # chỉ cộng khi coverage > 0

    Hai khoản thưởng chỉ áp dụng khi đã trả lời đúng ít nhất một fact, để câu "không biết"
    hay câu trống không nhận điểm. Giới hạn: không phát hiện được fact đúng nhưng ngữ cảnh
    sai (ví dụ nêu cả giá trị cũ lẫn mới), và khen câu ngắn bất kể văn phong.
    """

    coverage = _coverage(answer, expected)
    score = 4.0 * coverage
    if coverage > 0:
        score += 0.5 if answer.strip() else 0.0
        score += 0.5 if len(answer) <= 300 else 0.0
    return max(0.0, min(5.0, score))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Đánh giá một agent trên toàn bộ conversation theo giao thức chung.

    Với mỗi conversation: nạp các `turns` vào MỘT thread học riêng, rồi ngay sau đó hỏi từng
    câu recall, MỖI câu trong một thread hoàn toàn mới. Token / prompt / compaction được cộng
    trên TẤT CẢ các thread (học và recall). `expected_contains` chỉ đưa vào hàm chấm điểm,
    không bao giờ đưa vào agent. `config` được giữ trong chữ ký để thống nhất với main().
    """

    thread_ids: list[str] = []  # mọi thread đã dùng, để cộng counter ở cuối
    users: list[str] = []  # mọi user xuất hiện, để đo memory growth
    # Kích thước hồ sơ TRƯỚC khi chạy: growth = sau - trước (state sạch thì trước = 0).
    before: dict[str, int] = {}
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        user_id = conv["user_id"]
        if user_id not in before:
            before[user_id] = agent.memory_file_size(user_id)
            users.append(user_id)

        # 1. Thread học: nạp lần lượt các lượt của conversation.
        train_thread = f"{conv['id']}-train"
        thread_ids.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        # 2. Recall: mỗi câu hỏi một thread mới chưa có message nào (kiểm tra nhớ chéo phiên).
        for index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv['id']}-recall-{index}"
            thread_ids.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = item.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in thread_ids),
        recall_score=mean(recall_scores),
        response_quality=mean(quality_scores),
        memory_growth_bytes=sum(agent.memory_file_size(u) - before[u] for u in users),
        compactions=sum(agent.compaction_count(t) for t in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Dựng bảng markdown: mỗi agent một hàng, đủ sáu chỉ số."""

    header = (
        "| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall "
        "| Response quality | Memory growth (bytes) | Compactions |"
    )
    divider = "|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, divider]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} "
            f"| {row.recall_score:.2f} | {row.response_quality:.2f} "
            f"| {row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _run_suite(title: str, path: Path, config) -> str:
    """Chạy một suite với state tạm MỚI cho từng agent, rồi trả về khối văn bản kết quả."""

    conversations = load_conversations(path)
    turns = sum(len(c["turns"]) for c in conversations)
    recalls = sum(len(c.get("recall_questions", [])) for c in conversations)

    rows: list[BenchmarkRow] = []
    # TemporaryDirectory tự dọn khi xong => lần chạy sau luôn bắt đầu sạch, và không đụng
    # tới thư mục state thật của người dùng.
    with tempfile.TemporaryDirectory(prefix="memlab-") as tmp:
        for name, factory in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            suite_config = replace(config, state_dir=Path(tmp) / name.lower())
            agent = factory(suite_config, force_offline=True)  # offline: không mạng, xác định
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))

    return (
        f"## {title}\n"
        f"{len(conversations)} conversations, {turns} turns, {recalls} recall questions\n\n"
        f"{format_rows(rows)}\n"
    )


def main() -> None:
    """Chạy hai suite: Standard và Long-Context Stress, so Baseline với Advanced.

    Cột: Agent tokens only, Prompt tokens processed, Cross-session recall,
    Response quality, Memory growth (bytes), Compactions.
    """

    # Console Windows mặc định không in được tiếng Việt; bảng chỉ có ASCII nhưng vẫn bật UTF-8
    # để an toàn khi pipe qua Tee-Object.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    data_dir = config.data_dir

    print(_run_suite("Standard benchmark", data_dir / "conversations.json", config))
    print(_run_suite("Long-Context Stress benchmark", data_dir / "advanced_long_context.json", config))


if __name__ == "__main__":
    main()
