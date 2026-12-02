# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Trần Thái Hưng
- MSSV: 2A202603557
- Link repo và commit code đã chạy: [ĐIỀN: link repo] · commit `[ĐIỀN: git rev-parse --short HEAD sau khi chạy xong]`
- Môi trường: Windows 11, Python 3.14.2, PowerShell. Cài đặt và chạy từ root repo:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
```

## Thiết kế CP1–CP3

**Ba lớp nhớ.** (1) *Within-session*: các message gần nhất của thread, nằm trong `CompactMemoryManager.messages`. (2) *Persistent*: file `User.md` riêng từng user, đọc lại được khi tạo instance mới. (3) *Compact*: summary của phần lịch sử cũ trong thread dài. Persistent khác summary ở chỗ sống qua phiên; summary chỉ phục vụ một thread và nằm trên RAM.

**Estimator** (`estimate_tokens`, `memory_store.py`): `ceil(len(text.strip()) / 4)`, rỗng thì 0. Cả hai agent và benchmark dùng chung nên các cột token so sánh được. Đây là xấp xỉ, không phải hoá đơn API.

**Hồ sơ `User.md`** (`UserProfileStore`, `AdvancedAgent._update_profile`): mỗi field một dòng `- Nhãn: giá trị` theo `PROFILE_FIELDS`. Chọn lưu có cấu trúc thay vì lưu nguyên câu vì correction chỉ cần thay đúng dòng, nên file không chứa giá trị cũ và nhỏ hơn. Chỉ ghi file khi nội dung đổi. Field dạng danh sách (style, interests) được *gộp* thay vì ghi đè, để một câu nhắc ngắn không xoá style đã lưu đầy đủ.

**Trích fact** (`extract_profile_updates`): bỏ câu hỏi; tách câu thành mệnh đề; bỏ mệnh đề có phủ định ("không còn ở…") hoặc nhiễu ("chỉ là câu đùa", nơi đi họp); khớp pattern theo field; fact đến sau ghi đè fact trước. Xử lý riêng "từ Huế sang Đà Nẵng" (lấy địa danh cuối) và mốc cũ "lúc đầu mình nói hiện ở Huế" (bỏ qua).

**Tách user/thread và bảo vệ đường dẫn:** đường dẫn `root/<slug>-<hash>/User.md`; slug chỉ giữ ký tự an toàn, hash của ID gốc làm hai user khác nhau (kể cả `a/b` và `a_b`, hoặc hoa/thường trên Windows) không bao giờ trùng file; có kiểm tra `is_relative_to(root)`. Session/thread của hai agent khoá theo `(user_id, thread_id)`.

**Compact** (`CompactMemoryManager.append`): nén khi token(summary + messages) > `threshold_tokens` *và* số message > `keep_messages`. Giữ nguyên văn `keep_messages` tin cuối; phần cũ qua `summarize_messages` rồi `_merge_summaries` với summary trước đó (không viết lại từ đầu nên fact đầu hội thoại không mất qua nhiều lần nén). Summary có hai phần: `Facts:` (đã trích, mới ghi đè cũ) và `Gist:` (~60 ký tự đầu của vài tin gần nhất, có trần).

**Baseline** (`agent_baseline.py`): fact chỉ rút từ chính thread, thread mới bắt đầu rỗng; không tạo hồ sơ. **Advanced** (`agent_advanced.py`) theo thứ tự: trích fact → ghi `User.md` → append user → đo prompt (User.md + summary + recent) → sinh response từ hồ sơ → append assistant → cộng counter. Hai agent dùng chung `compose_offline_reply` nên chỉ khác phạm vi nhớ.

## Hai bảng benchmark CP4

**Standard** (10 conversation, 101 lượt, 14 câu recall):

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2463 | 10863 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2557 | 20216 | 1.00 | 5.00 | 461 | 0 |

**Long-Context Stress** (1 conversation, 16 lượt, 3 câu recall):

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2587 | 21484 | 0.00 | 0.00 | 0 | 0 |
| Advanced | 2626 | 8772 | 1.00 | 5.00 | 295 | 8 |

Nguồn: `lab/results/benchmark.txt`.

**Công thức và phạm vi đo** (`benchmark.py`):

- *Recall mỗi câu:* chuẩn hoá NFC + `casefold()` rồi so khớp; đủ mọi chuỗi kỳ vọng = 1, một phần = 0.5, không có = 0, danh sách kỳ vọng rỗng = 0. Cross-session recall = trung bình các câu.
- *Quality (0–5):* `4 × coverage + 0.5 × (không rỗng) + 0.5 × (≤ 300 ký tự)`, hai khoản thưởng chỉ tính khi `coverage > 0`; `coverage` là tỉ lệ chuỗi kỳ vọng có mặt. Giới hạn: đây là heuristic so khớp chuỗi, không phải đánh giá ngữ nghĩa; không phát hiện được fact đúng nhưng ngữ cảnh sai và thưởng câu ngắn bất kể văn phong.
- *Agent tokens only:* tổng user + assistant của mọi lượt (gồm thread học và mọi thread recall), mỗi tin đúng một lần.
- *Prompt tokens processed:* tổng ngữ cảnh thực sự dùng ở mọi lượt. Baseline: toàn bộ lịch sử thread mỗi lượt. Advanced: `User.md` + summary + recent, tin hiện tại đúng một lần.
- *Memory growth:* tổng kích thước hồ sơ của mọi user trong suite, sau trừ trước. Baseline = 0.
- *Compactions:* tổng số lần nén trên mọi thread học và recall.
- *Giao thức:* sau từng conversation, mỗi câu recall dùng một thread mới; `expected_contains` chỉ đi vào hàm chấm, không vào agent; mỗi suite và mỗi agent dùng `TemporaryDirectory` riêng nên lần chạy nào cũng bắt đầu với state sạch.
- *Đối chiếu hai lần chạy:* có. Hai lần `python lab/src/benchmark.py` liên tiếp cho đầu ra giống hệt nhau từng ký tự, và khớp với `lab/results/benchmark.txt` đã lưu.

## Phân tích và test CP5

**Recall qua instance mới:** hồ sơ nằm trên đĩa nên `AdvancedAgent` tạo mới vẫn đọc được; Baseline không có hồ sơ nên ở thread mới nó quên đúng như thiết kế. Số liệu khớp: Cross-session recall của Baseline là 0.00 ở cả hai suite, còn Advanced là 1.00 (14/14 câu Standard và 3/3 câu Stress đạt đủ chuỗi kỳ vọng). Lưu ý điểm tuyệt đối này chưa chứng minh bộ trích fact tổng quát: luật được viết sau khi đối chiếu với chính dataset, nên với cách diễn đạt khác dataset kết quả có thể thấp hơn.

**Ngắn và dài:** ở hội thoại ngắn, Advanced có thể tốn prompt hơn Baseline vì mỗi lượt phải mang thêm `User.md` và summary, trong khi lịch sử còn chưa đủ dài để nén có lợi. Ở thread dài, Baseline gửi lại cả lịch sử mỗi lượt (tăng theo bậc hai) còn Advanced bị chặn bởi recent + summary + hồ sơ. Số liệu: ở Standard (101 lượt ngắn, 0 lần nén) Advanced xử lý 20216 prompt token, gấp khoảng 1.9 lần Baseline (10863). Ở Stress (16 lượt dài, 8 lần nén) Advanced chỉ 8772, giảm khoảng 59% so với Baseline (21484). Agent tokens only gần như bằng nhau ở cả hai suite (2557 so với 2463; 2626 so với 2587), nên mức giảm ở Stress đến từ ngữ cảnh được nén, không phải từ việc bỏ bớt hội thoại.

**Memory growth:** hồ sơ là chi phí thật và lớn dần theo số fact: 461 bytes sau 10 conversation của một user (Standard) và 295 bytes ở Stress, Baseline luôn 0. Field danh sách được gộp nên có thể tích luỹ; chưa có cơ chế quên (decay).

**Giới hạn và rủi ro:**
- Trích fact dựa trên regex và từ khoá nên có thể sót hoặc nhầm với cách diễn đạt khác dataset; đây là rủi ro lớn nhất của bài.
- Summary chỉ giữ fact khớp luật và vài đoạn đầu ngắn; nội dung thường (ví dụ diễn giải về tin tức trong Stress) bị rút gọn mạnh, nên recall chuỗi không chứng minh summary giữ đủ ý.
- So khớp chuỗi không phân biệt fact đúng với fact cũ; vì vậy test correction kiểm tra cả giá trị không được xuất hiện.
- Offline là mô phỏng xác định để kiểm chứng kiến trúc memory, không đo chất lượng một LLM thật hay chi phí hoá đơn.

**Bốn test cốt lõi + một test hồi quy 10 ca** (`lab/tests/student/test_agents.py`), mỗi test có assertion phủ định để bắt cài đặt sai:
1. `test_user_markdown_read_write_edit`: CRUD, edit đúng một lần (`Quê: Huế` còn nguyên), chuỗi không có → `False` và file không đổi, hai user không lẫn; qua agent, correction phải xoá giá trị cũ khỏi file.
2. `test_compact_trigger`: dưới ngưỡng *không* nén; trên ngưỡng nén, giữ đúng 2 tin cuối, giữ fact "Ngọc An" trong summary, summary ngắn hơn phần thay thế, thread khác không chung counter.
3. `test_cross_session_recall`: dữ liệu ngoài dataset (Minh Châu, Cần Thơ → Vũng Tàu, data engineer); Advanced nhớ sau instance mới, không chứa giá trị cũ, không lẫn user khác, câu hỏi không ghi đè nơi ở; Baseline quên ở thread mới.
4. `test_compact_reduces_prompt_load_on_long_thread`: 36 tin dài, Advanced < 50% prompt của Baseline, token hội thoại hai bên bằng nhau (giảm không đến từ bỏ hội thoại), fact đầu thread vẫn nhớ.
5. `test_extraction_generalizes_beyond_dataset` (tham số hoá 10 ca): cách diễn đạt ngoài dataset ("làm việc như một…", "nhà thiết kế", "ưa thích", "có một chú chó tên…", câu hỏi dạng mệnh lệnh "Cho tôi biết…"), nhiễu giả định ("ví dụ tôi ở Tokyo", "giả sử…") và ca chống nhầm ("ví dụ thực tế", "làm việc rất nhiều", chó không tên không được lưu thành thú cưng). Mỗi ca tạo instance và thread mới để câu trả lời chỉ có thể đến từ `User.md`.

Log: `lab/results/pytest-core.txt` và `lab/results/pytest-student.txt`. Kết quả: autograder 27 passed, test cá nhân 14 passed (4 test cốt lõi + 10 ca hồi quy), chạy toàn bộ `python lab/tools/test_lab.py -q` được 61 passed; `python lab/tools/check_frozen.py` báo `FROZEN OK: 39/39 protected files match`. Cả bốn lệnh (`check_frozen.py`, autograder, test cá nhân, `benchmark.py`) đều thoát mã 0. Ba file log được chạy lại ngày 2026-12-02 trên đúng code nộp và lưu bằng chuyển hướng `> file 2>&1` của Python với `-X utf8`, nên là văn bản ASCII/UTF-8 không lẫn dòng `NativeCommandError`.

**Một lỗi đã tìm được và cách sửa:** khi đối chiếu bộ trích fact với dataset Stress bằng cách dò tay trước khi chạy test, tôi thấy turn 14 ("Lúc đầu mình nói hiện ở Huế… cập nhật từ Huế sang Đà Nẵng") sẽ làm hồ sơ giữ **Huế** thay vì Đà Nẵng, vì code lấy địa danh đầu tiên. Cách sửa: nhận diện mẫu "từ X sang Y" (lấy Y) và mốc cũ "lúc đầu/trước đó" đứng trước địa danh (bỏ qua mệnh đề). Hai lỗi cùng đợt: "3 bullet" bị rút thành "bullet", và câu "Nghề nghiệp **thì** vẫn là…" không khớp pattern. Bằng chứng kiểm lại (code đã sửa): chạy 16 turn của conversation Stress qua `AdvancedAgent` rồi in `User.md` sau từng mốc.

```python
# chạy từ root repo, trong thư mục state tạm
for i, turn in enumerate(conv["turns"], 1):
    agent.reply(conv["user_id"], "stress-train", turn)
    if i in (1, 14, 16):
        print(agent.profile_store.read_text(conv["user_id"]))
```

| Mốc | Nơi ở hiện tại trong `User.md` | Style trả lời |
|---|---|---|
| Sau turn 1 | Huế | ngắn gọn, 3 bullet |
| Sau turn 14 (correction) | **Đà Nẵng** | ngắn gọn, 3 bullet, ví dụ thực chiến, có cấu trúc |
| Sau turn 16 (cuối) | Đà Nẵng | như trên |

Tên (`DũngCT Stress`) và nghề (`MLOps engineer`) giữ nguyên ở cả ba mốc, tức correction chỉ thay đúng field nơi ở. Kết quả cuối khớp log benchmark: Cross-session recall Stress = 1.00, trong đó câu hỏi cần "Đà Nẵng" và "3 bullet" đều đạt. Lưu ý: tôi **không** có output trước khi sửa; chỗ lỗi cũ (hồ sơ giữ Huế) được phát hiện bằng đọc dữ liệu và suy luận từ code, không phải do một lần chạy thất bại.

**Lỗi thứ hai, lần này có đo trước và sau.** Sau khi benchmark đạt 1.00, tôi thử 21 câu diễn đạt khác dataset (tên, nơi ở, nghề, đồ uống, thú cưng, style, nhiễu) qua `AdvancedAgent` ở thread và instance mới. Kết quả **trước khi sửa: 15/21 đạt**. Ca nặng nhất: "Tôi chỉ đùa thôi, ví dụ tôi ở Tokyo." làm `User.md` ghi nơi ở = **Tokyo** (mệnh đề "ví dụ tôi ở Tokyo" không chứa từ nhiễu nào nên lọt qua bộ lọc). Năm ca nhẹ hơn: câu hỏi dạng mệnh lệnh "Cho tôi biết tên của tôi." không được nhận ra là yêu cầu nhắc lại; "đồ uống **ưa** thích"; "làm việc như một backend developer"; "làm nhà thiết kế…"; "có một chú chó tên Lu".

Cách sửa (`memory_store.py`, `agent_baseline.py`): thêm vào `_NOISE` mẫu "ví dụ + chủ ngữ" và "giả sử/giả dụ/tưởng tượng" (cố ý **không** loại "ví dụ thực tế" hay "ví dụ địa phương" vì chúng có trong dataset); mở rộng `_RECALL_CUE` với "cho tôi/mình/em biết", "nói lại"; thêm "ưa thích" vào pattern đồ uống và món ăn; thêm pattern "làm việc như/với vai trò…" và các từ nghề trong `_ROLE_WORDS`; thêm pattern "có một chú/bé/con … tên …" cho thú cưng. **Sau khi sửa: 21/21 đạt, cộng thêm 5 ca chống nhầm, tổng 26/26.** Benchmark không đổi (cùng các số ở hai bảng, hai lần chạy vẫn giống hệt), và các ca này đã được đưa vào test hồi quy số 5 ở trên.

## Bonus và tự đánh giá

Không thực hiện bonus (B1 confidence threshold, B2 decay, B3 live mode). Phần live là code TODO tuỳ chọn và để nguyên `NotImplementedError`.

**Tự chấm bắt buộc: 98/100. Bonus: 0/10.** Điểm dựa trên việc đối chiếu từng điều kiện của `docs/RUBRIC.md` với code, log và hai đợt thử thêm 21 + 5 cách diễn đạt ngoài dataset; không suy từ số test pass. Đây là điểm tự đánh giá, người chấm quyết định điểm cuối.

| Mã | Tiêu chí | Tự chấm | Căn cứ và điểm chưa chắc |
|---|---|---:|---|
| C1 | CP1 — estimator dùng chung | 5/5 | `estimate_tokens` = `ceil(len/4)`, rỗng = 0, cùng một hàm ở cả hai agent và benchmark. Test `cp1` estimator pass. |
| C2 | CP1 — CRUD hồ sơ và đường dẫn | 10/10 | `UserProfileStore`: đọc lại qua store mới, `edit_text` chỉ thay một lần, hai user không lẫn; `path_for` dùng slug + hash + `is_relative_to`. Test CRUD, path containment (`../../outside`, `C:/outside`) và test cá nhân #1 pass. |
| C3 | CP1 — compact có tác dụng | 15/15 | `CompactMemoryManager`: giữ đúng recent, summary có nội dung và kế thừa qua nhiều lần nén (`_merge_summaries`), counter theo thread, prompt giảm ở thread dài (Stress −59%). Điểm yếu đã nêu: summary chỉ giữ fact khớp luật nên mất nội dung không-phải-fact. |
| C4 | CP2 — Baseline và counter | 10/10 | Nhớ cùng thread, quên thread mới, `memory_file_size` = 0, không tạo `User.md`; hai counter cộng đủ mọi lượt. Test `cp2` pass. |
| C5 | CP3 — persistent recall | 15/15 | Tạo `AdvancedAgent` mới vẫn nhớ; prompt gồm `User.md` + summary + recent; fact nằm trên đĩa, không chỉ trên RAM. Recall 1.00 ở Standard và Stress. |
| C6 | CP3 — correction, nhiễu, tách user | 9/10 | Correction, nhiễu và tách user đạt (test `cp3`, test cá nhân #3 và #5 pass). Thử 26 cách diễn đạt ngoài dataset: lần đầu 15/21 (có ca nhiễu "ví dụ tôi ở Tokyo" ghi sai nơi ở), sau khi sửa 26/26. Trừ 1 điểm vì còn giới hạn đã kiểm chứng: tên dạng "Tôi là Minh Anh" và "Tên mình: Lan" chưa được nhận; địa danh ngoài danh sách chỉ nhận khi viết hoa ("quảng ngãi" viết thường không nhận); giá trị nghề có thể giữ chữ "một" ("một kỹ sư phần mềm"). |
| C7 | CP4 — định nghĩa chỉ số | 10/10 | `recall_points` 0/0.5/1 sau NFC + `casefold`; `heuristic_quality` trong 0–5 với công thức và giới hạn được ghi rõ; đủ 6 cột, cùng một estimator. |
| C8 | CP4 — giao thức benchmark | 10/10 | Mỗi câu recall một thread mới, cộng cả thread recall, `expected_contains` chỉ vào hàm chấm, state tạm riêng mỗi suite; test spy pass; hai lần chạy giống hệt. |
| C9 | CP5 — test cá nhân | 5/5 | Cả 4 test cốt lõi có assertion kiểm tra kết quả quan sát được, gồm cả assertion phủ định; thêm test hồi quy 10 ca ngoài dataset; không xoá hay skip test. |
| C10 | CP5 — báo cáo và bằng chứng | 9/10 | Đủ hai bảng, công thức quality, ngắn/dài, memory growth, giới hạn heuristic, khai báo AI; log chạy lại sạch, bằng chứng turn 14 đã dán. Trừ 1 điểm vì còn các ô tác giả tự khai (link/commit, phần AI tự viết) và vì chưa có held-out set để đo overfit. |
| | **Tổng** | **98/100** | |

Điểm C6 còn trừ 1 điểm vì các giới hạn trích fact đã nêu ở bảng; chúng chưa được sửa vì chúng cần quyết định thiết kế (ví dụ "Tôi là X" dễ nhầm giữa tên và nghề) chứ không phải thêm một dòng regex.

Phần còn thiếu: chưa có cơ chế decay và confidence (bonus B1, B2); chưa làm live mode (B3); chưa có held-out set độc lập để đo overfit của bộ trích fact (26 ca ngoài dataset do chính tôi viết, nên cũng chưa phải đo khách quan).

## AI, tài liệu tham khảo và khó khăn

**Công cụ AI:** tôi dùng Claude Code (Anthropic) trong VS Code để hỗ trợ: giải thích đề, đề xuất phương án thiết kế (có so sánh các cách làm), viết bản nháp code CP1–CP5 và bản nháp báo cáo này. [ĐIỀN: phần bạn tự viết/sửa/đọc hiểu và cách bạn kiểm chứng, ví dụ tự chạy test, tự dò từng hàm.] Theo RULES, tôi phải tự kiểm chứng, hiểu và giải thích được code nộp; các quyết định nào tôi chưa giải thích được thì cần xem lại trước khi nộp.

**Nguồn tham khảo:** `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, `docs/RUBRIC.md` của đề; dataset `lab/raw-data/`.

**Khó khăn và quyết định:**
- Chọn lưu fact có cấu trúc thay vì lưu nguyên câu, để correction thay được giá trị cũ và file nhỏ.
- Chọn nén theo vị trí (giữ `keep_messages` tin cuối) kèm trích fact, thay vì xoá lịch sử cũ hay nối nguyên văn vào summary; hai cách sau lần lượt mất fact hoặc không giảm token.
- Trong quá trình làm, `docs/RULES.md` trong working tree bị lệch so với `FROZEN.sha256`; tôi khôi phục từ bản đề trước khi chạy test, không sửa manifest. Sau khi khôi phục, `python lab/tools/check_frozen.py` báo `FROZEN OK: 39/39 protected files match` (kiểm lại ngày 2026-12-02).
