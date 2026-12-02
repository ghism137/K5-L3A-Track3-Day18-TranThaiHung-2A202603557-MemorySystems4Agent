from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    """Chuẩn hoá NFC + casefold để so khớp tiếng Việt không phụ thuộc hoa/thường, dạng gõ."""

    return unicodedata.normalize("NFC", text).casefold()


def answer(agent, user: str, thread: str, message: str) -> str:
    """Gọi agent, kiểm tra đúng hợp đồng (dict có response: str) rồi trả response đã chuẩn hoá."""

    result = agent.reply(user, thread, message)
    assert isinstance(result, dict) and isinstance(result.get("response"), str)
    return norm(result["response"])


def make_config(tmp_path: Path):
    """Config cô lập cho test: state nằm trong tmp_path, ngưỡng compact nhỏ để nén xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",  # mỗi test một thư mục state riêng, không đụng state thật
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,  # test core luôn offline
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md tạo/ghi/sửa được, sửa đúng một lần, không lẫn user, và correction thay fact cũ."""

    store = UserProfileStore(tmp_path / "profiles")

    # Đọc user chưa có hồ sơ -> rỗng, kích thước 0.
    assert store.read_text("lan") == ""
    assert store.file_size("lan") == 0

    # Ghi rồi đọc lại bằng một store mới (chứng tỏ dữ liệu nằm trên đĩa, không phải RAM).
    store.write_text("lan", "Nơi ở: Huế. Quê: Huế.")
    store.write_text("khoa", "Nơi ở: Nha Trang.")
    assert UserProfileStore(tmp_path / "profiles").read_text("lan") == "Nơi ở: Huế. Quê: Huế."
    assert store.file_size("lan") == len("Nơi ở: Huế. Quê: Huế.".encode("utf-8"))

    # Edit chỉ thay MỘT lần xuất hiện đầu tiên: "Quê: Huế" phải còn nguyên.
    assert store.edit_text("lan", "Huế", "Đà Lạt") is True
    assert store.read_text("lan") == "Nơi ở: Đà Lạt. Quê: Huế."

    # Chuỗi không tồn tại -> False và nội dung không đổi.
    assert store.edit_text("lan", "không có chuỗi này", "x") is False
    assert store.read_text("lan") == "Nơi ở: Đà Lạt. Quê: Huế."

    # User khác không bị ảnh hưởng.
    assert store.read_text("khoa") == "Nơi ở: Nha Trang."

    # Qua agent: correction phải THAY dòng cũ trong file, không để lại giá trị cũ.
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("an", "t1", "Mình tên là Ngọc An. Mình đang sống ở Đà Nẵng.")
    before = agent.profile_store.read_text("an")
    assert "Ngọc An" in before and "Đà Nẵng" in before
    agent.reply("an", "t1", "Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế.")
    after = agent.profile_store.read_text("an")
    assert "Huế" in after and "Đà Nẵng" not in after
    assert "Ngọc An" in after  # fact khác vẫn còn
    assert agent.memory_file_size("an") == len(after.encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Chỉ nén khi vượt ngưỡng; khi nén thì giữ đúng recent, giữ fact đầu, không lẫn thread."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)

    # Dưới ngưỡng: KHÔNG được nén (bắt lỗi cài đặt luôn nén).
    manager.append("short", "user", "Chào bạn.")
    manager.append("short", "user", "Mình khoẻ.")
    manager.append("short", "user", "Hẹn gặp lại.")
    assert manager.compaction_count("short") == 0
    assert len(manager.context("short")["messages"]) == 3
    assert manager.context("short")["summary"] == ""

    # Vượt ngưỡng: nén, và summary vẫn giữ fact ở đầu hội thoại.
    texts = ["Mình tên là Ngọc An."] + [("Bối cảnh kỹ thuật rất dài. " * 15) + str(i) for i in range(6)]
    for text in texts:
        manager.append("long", "user", text)
    context = manager.context("long")
    assert manager.compaction_count("long") > 0
    assert context["compactions"] == manager.compaction_count("long")
    # Recent giữ nguyên văn đúng 2 tin cuối.
    assert context["messages"] == [{"role": "user", "content": t} for t in texts[-2:]]
    # Fact đầu hội thoại không mất dù tin gốc đã bị nén.
    assert "ngọc an" in norm(str(context["summary"]))
    # Summary phải ngắn hơn phần lịch sử mà nó thay thế (nếu không thì nén chẳng giảm gì).
    replaced = sum(estimate_tokens(t) for t in texts[:-2])
    assert estimate_tokens(str(context["summary"])) < replaced

    # Thread khác không dùng chung counter hay message.
    assert manager.compaction_count("short") == 0
    assert manager.compaction_count("never-used") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance mới (dữ liệu ngoài dataset); Baseline quên ở thread mới."""

    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)

    lesson = [
        "Mình tên là Minh Châu. Mình đang sống ở Cần Thơ và làm data engineer.",
        "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Vũng Tàu.",
        "Mình có sống ở Cần Thơ không?",  # câu hỏi: không được ghi đè nơi ở
    ]
    for message in lesson:
        advanced.reply("chau", "learn", message)
        baseline.reply("chau", "learn", message)
    # User khác ở thread tên khác, để kiểm tra không rò rỉ hồ sơ.
    advanced.reply("other", "learn-other", "Mình tên là Quốc Bảo. Mình đang sống ở Nha Trang.")

    question = "Mình tên gì, ở đâu và làm nghề gì?"

    # Advanced: tạo INSTANCE MỚI từ cùng state rồi hỏi ở thread chưa từng có.
    restarted = AdvancedAgent(config, force_offline=True)
    reply = answer(restarted, "chau", "brand-new", question)
    assert "minh châu" in reply and "vũng tàu" in reply and "data engineer" in reply
    assert "cần thơ" not in reply  # fact cũ không được xuất hiện cạnh fact mới
    assert "quốc bảo" not in reply and "nha trang" not in reply  # không lẫn user khác

    # Baseline: cùng thread vẫn nhớ, nhưng sang thread mới thì quên hết.
    assert "minh châu" in answer(baseline, "chau", "learn", question)
    forgotten = answer(baseline, "chau", "brand-new", question)
    assert "minh châu" not in forgotten and "vũng tàu" not in forgotten
    assert baseline.memory_file_size("chau") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: Advanced xử lý ít prompt hơn Baseline nhiều, mà hội thoại vẫn đầy đủ."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    messages = ["Mình tên là Ngọc An."] + [
        ("Tin tức kỹ thuật và bối cảnh dài về một hệ thống phần mềm. " * 10) + str(i) for i in range(35)
    ]
    for message in messages:
        baseline.reply("reader", "long", message)
        advanced.reply("reader", "long", message)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    base_prompt = baseline.prompt_token_usage("long")
    adv_prompt = advanced.prompt_token_usage("long")
    assert 0 < adv_prompt < base_prompt
    # Baseline gửi lại cả lịch sử mỗi lượt nên tăng bậc hai; Advanced phải rẻ rõ rệt (< 50%).
    assert adv_prompt * 2 < base_prompt

    # Mức giảm KHÔNG đến từ việc bỏ bớt hội thoại: cùng input, cùng response -> cùng token.
    assert advanced.token_usage("long") == baseline.token_usage("long")

    # Và nén không làm mất fact: sang thread mới Advanced vẫn nhớ tên đã nói ở đầu thread dài.
    assert "ngọc an" in answer(advanced, "reader", "fresh", "Mình tên gì?")


# Các ca NGOÀI dataset: cách diễn đạt khác, nhiễu dạng giả định, và ca "chống nhầm" để chắc rằng
# luật mới không biến câu bình thường thành fact sai. Mỗi ca: (câu đã nói, câu hỏi ở thread mới,
# chuỗi phải có, chuỗi không được có).
GENERALIZATION_CASES = [
    # nhiễu dạng giả định phải bị bỏ, không được ghi đè nơi ở thật
    (["Tôi sống ở Huế.", "Tôi chỉ đùa thôi, ví dụ tôi ở Tokyo."], "Tôi ở đâu?", ["huế"], ["tokyo"]),
    (["Giả sử tôi sống ở Tokyo thì sao?", "Tôi sống ở Huế."], "Tôi ở đâu?", ["huế"], ["tokyo"]),
    # cách nói khác cho cùng một field
    (["Tôi làm việc như một backend developer."], "Tôi làm nghề gì?", ["backend developer"], []),
    (["Tôi làm nhà thiết kế đồ họa."], "Tôi làm nghề gì?", ["nhà thiết kế"], []),
    (["Đồ uống ưa thích của tôi là trà đào."], "Đồ uống yêu thích của tôi là gì?", ["trà đào"], []),
    (["Tôi có một chú chó tên Lu."], "Tôi nuôi con gì?", ["chó tên lu"], []),
    # câu hỏi dạng mệnh lệnh (không có dấu hỏi) vẫn phải được hiểu là yêu cầu nhắc lại
    (["Tên tôi là Quốc Bảo."], "Cho tôi biết tên của tôi.", ["quốc bảo"], []),
    # chống nhầm: "ví dụ thực tế" không phải nhiễu; "làm việc" và chó vô danh không thành fact
    (["Tôi ở Huế, hãy cho ví dụ thực tế khi giải thích."], "Tôi ở đâu?", ["huế"], []),
    (["Hôm nay tôi làm việc rất nhiều."], "Tôi làm nghề gì?", ["chưa có thông tin"], []),
    (["Tôi có một chú chó rất ngoan."], "Tôi nuôi con gì?", ["chưa có thông tin"], []),
]


@pytest.mark.parametrize("said,question,must,must_not", GENERALIZATION_CASES)
def test_extraction_generalizes_beyond_dataset(tmp_path: Path, said, question, must, must_not) -> None:
    """Hồi quy cho bộ trích fact: cách diễn đạt ngoài dataset, nhiễu giả định và ca chống nhầm."""

    config = make_config(tmp_path)
    for message in said:
        AdvancedAgent(config, force_offline=True).reply("person", "learn", message)
    # Instance MỚI + thread MỚI: câu trả lời chỉ có thể đến từ User.md.
    reply = answer(AdvancedAgent(config, force_offline=True), "person", "fresh", question)
    for text in must:
        assert text in reply, f"thiếu {text!r} trong: {reply}"
    for text in must_not:
        assert text not in reply, f"không được có {text!r} trong: {reply}"
