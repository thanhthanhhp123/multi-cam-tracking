# 2026-11-26 — Số và ảnh cho slide bảo vệ: LOSO sau sửa lỗi, hai baseline của tài liệu, demo

- **Mốc:** M6 → chuẩn bị bảo vệ | **Máy:** máy dev (macOS, venv 3.10 `mct-test`, `mct-eval` + TrackEval) | **Thời lượng:** ~1 ngày

## Mục tiêu phiên

GVHD muốn slide có động cơ, thiết lập, dữ liệu, model, đóng góp, demo ca đúng/sai cụ thể, và **so sánh với
phương pháp của người khác**. Việc cần làm:
1. Chạy lại LOSO 8 buổi s2 sau 5 sửa lỗi M4 (`2ebaf65`).
2. Cài hai baseline liên kết của tài liệu, chạy trên cùng tracklet và embedding.
3. Lập bảng 4 dòng và chạy nhóm giữ riêng một lần.
4. Vẽ ảnh demo bằng Global ID của engine, có làm mờ mặt.
5. Làm deck tiếng Anh theo template PHENIKAA.

## Đã làm

- **Việc 1:** chạy LOSO từ worktree đóng băng ở `2ebaf65` (`data/lab/s47/loso_sys.sh`). Kết quả trùng phiên
  46 từng trường. Giải thích nằm ở `docs/report/defense_numbers.md`; điểm chính là đường sửa #2 có 29 lần có
  cơ hội nhưng 0 lần ghép thật trên s2.
- **Việc 2:**
  - Thêm `src/mct/baselines.py` với hai lớp `OnlineAppearance` (Gaikwad & Karmakar, baseline của Specker &
    Beyerer 2022) và `OfflineHAC` (Szűcs et al. 2023, `regob/vehicle_mtmc`).
  - `mct/__main__.py`: `build_engine` đổi associator khi config có khối `baseline:`, và `Engine.finish()` gọi
    `finalize()` nếu associator có hàm đó.
  - `eval/loso_eval.py` thêm cờ `--no-ttid-limit` cho baseline offline.
  - Test mới: `tests/test_baselines.py` (5 test) và 1 test trong `tests/test_loso_eval.py`.
  - Đã commit ở `b019bbd`.
- **Việc 3:**
  - Chạy LOSO cho hai baseline: online chọn ngưỡng 0.45 ở cả 8 fold, offline chọn 0.35 ở cả 8 fold.
  - Trần LC cho s2 tính bằng `data/lab/s46/ceiling/ceiling.py`.
  - Nhóm giữ riêng chạy **một lần** cho cả 4 dòng bằng `data/lab/s47/heldout47.py`. Đây là **lần nhìn thứ 7**.
- **Việc 4:**
  - Viết `data/lab/report_media/2026-11-26/render_engine.py`. Công cụ vẽ ID tra từ SQLite của engine, làm mờ
    đầu theo hộp GT và hộp của cả 3 lần chạy, và có `--extra` để làm mờ người ở xa mà detector bỏ sót.
  - Đã vẽ 6 ảnh: `ok_overlap`, `ok_non_overlap`, `ok_return`, `fail_provisional`, `fail_crowd`,
    `fail_samecolor`. Mỗi ảnh được kiểm bằng mắt, có phóng to vùng hành lang xa.
  - Cost của từng ca lấy bằng cách phát lại engine (`replay_case.py`, ở scratchpad, không commit).
- **Deck:**
  - Script `data/lab/report_media/2026-11-26/build_deck.py`, mọi số đọc từ `numbers.json`.
  - Kết quả `defense_en.pptx`, 23 slide.
  - Quick Look treo khi render trên máy này, nên chưa xem trước được hết các slide.
- Ảnh, deck và script dưới `data/` không vào git (đúng quy tắc quyền riêng tư). Số liệu đã chép vào
  `docs/report/defense_numbers.md`.

## Quyết định kỹ thuật

- **Baseline chỉ thay bước liên kết.** Tracklet builder, lọc vùng sàn, OSNet, SQLite và chuỗi chấm giữ
  nguyên. Nhờ vậy chênh lệch giữa các dòng chỉ đến từ thuật toán liên kết.
  - Loại phương án chạy code gốc của tác giả trên đầu vào khác: chênh lệch khi đó lẫn cả detector/tracker.
- **Hai chỗ lệch khỏi bản gốc** (ghi trong docstring):
  - online xét cả track đang hoạt động ở camera KHÁC. Nếu chỉ xét track đang ngủ, mọi bàn giao chồng lấn
    đều hỏng, tức là cách đọc này rộng tay với baseline.
  - offline cho phép nhiều tracklet cùng camera trong một cụm nếu không trùng thời gian. Lý do: người quay
    lại được, còn xe trong bài gốc thì không.
  - Đặc trưng tracklet là trung bình thường, vì engine không giữ diện tích hộp theo từng embedding.
- **Ngưỡng baseline chọn bằng cùng LOSO, cùng lưới.** Offline bỏ điều kiện p95 < 1 s vì nó không có ID trong
  thời gian thực.
- **Offline gom cụm không phải đối thủ cùng điều kiện.** Nó là tham chiếu cho chế độ trễ (xem lại cả buổi).
  Đề tài yêu cầu ID trong < 1 s, nên so sánh cùng điều kiện là với baseline online.
- **`configs/lab/lab.mct.yaml` giữ nguyên**, vì LOSO sau sửa lỗi chọn y hệt phiên 46.

## Số liệu đo được

Cấu hình: fixture pipeline thật phiên 42 (RTX A4000, YOLO11s 640, NvDCF, OSNet x1_0 MSMT17, 3 luồng 1080p,
3 lần chạy mỗi buổi); chấm nghiêm; bảng đầy đủ ở `docs/report/defense_numbers.md`.

| | HOTA s2 LOSO | bàn giao s2 | HOTA giữ riêng | bàn giao giữ riêng | p95 tới ID |
|---|---|---|---|---|---|
| online chỉ ngoại hình | 63.9 | 59% [52–65] | 45.6 | 30% [25–36] | 679 ms |
| offline gom cụm | 81.2 | 89% [85–92] | 70.9 | 70% [64–75] | – (sau khi hết buổi) |
| **hệ thống** | **79.5** | **82% [77–86]** | **61.2** | **57% [50–63]** | 679 ms |
| trần LC | 82.5 | 95% [92–97] | 75.2 | 75% [69–80] | – |

Nhận xét:
- Dòng hệ thống ở nhóm giữ riêng trùng phiên 46 (61.2 / 67.2 / 57%).
- Bàn giao không chồng lấn ở nhóm giữ riêng là 33% (12/36), đã chẩn đoán:
  - s3_1: hai người vào cam03 cùng lúc;
  - s4_1: cùng áo xanh. Cosine OSNet giữa hai người là 0.84, so với 0.67 ở s2; cùng người là 0.96.
- Test: 946 passed, 5 skipped (Python 3.10). `ruff check` và `ruff format --check` sạch.

## Vướng mắc / chưa xong

- Tên sinh viên và tên GVHD trên slide 1 còn TBD, cần người dùng điền vào `numbers.json`.
- Chưa xem trước được toàn bộ deck vì Quick Look treo; cần mở bằng PowerPoint để kiểm bố cục.
- Nhóm giữ riêng đã nhìn 7 lần. Mọi cải tiến tiếp theo cần **buổi quay mới** để có số không thiên lệch.
- Đề bài gợi ý khung 395 của s3_1 cho ca cảnh đông, nhưng ở khung đó engine đúng hết. Ảnh lỗi dùng khung 800.

## Bước tiếp theo

- Mở `defense_en.pptx` trong PowerPoint, kiểm bố cục slide 9–10 (bảng 4 dòng) và 13–18 (demo). Điền tên.
- Nếu GVHD hỏi vì sao offline cao hơn: nhắc tới yêu cầu < 1 s và trần LC.

## Bổ sung 2026-11-30 — ảnh minh hoạ cho slide

- Vẽ lại các sơ đồ Graphviz bằng ChatGPT (gói Free, Claude in Chrome điều khiển; chỉ gửi prompt chữ,
  không gửi ảnh quay thật). Kết quả: 10 ảnh 1672×941 ở `docs/figures/ai/`:
  - `pipeline`, `architecture`, `association`, `camera_layout`, `data_workflow`, `eval_protocol`;
  - 4 kịch bản `s1` … `s4`.
- `association` có đủ ba cải tiến phiên 45–46 mà `03-association-algorithm` cũ thiếu: ID tạm + xét lại 50 khung,
  cửa sổ transit mềm, điểm chân ước từ đầu.
- Đã kiểm từng chữ/số so với repo. Một chỗ lệch nhỏ: `eval_protocol` ghi nhóm giữ riêng là "S1, S3, S3, S4"
  (thật ra là s1_1, s3_1, s3_2, s4_1); slide ghi rõ ở phụ đề.
- Ảnh AI chỉ dùng cho slide; báo cáo viết vẫn dùng sơ đồ Graphviz (tái tạo được từ `.dot`).
- Deck `defense_en.pptx` lên 27 slide:
  - thay ảnh ở Motivation, Architecture, Contribution;
  - thêm slide pipeline, kịch bản 2×2, quy trình dữ liệu, giao thức đánh giá.
- Cạm bẫy: Chrome bật "hỏi nơi lưu mỗi tệp" thì mọi lệnh tải (kể cả nút Download của ChatGPT) mở hộp thoại
  Save mà tác tử không bấm được; trang chatgpt.com chặn `fetch` tới 127.0.0.1 nên không gửi thẳng về máy được.

## Bổ sung 2026-12-05 — sơ đồ luồng vẽ bằng shape PowerPoint

- GVHD góp ý: sơ đồ pipeline nên vẽ bằng khối trong PowerPoint, không dùng ảnh AI.
- `build_deck.py` vẽ lại 5 sơ đồ bằng shape gốc, sửa được trực tiếp trong PowerPoint: pipeline, kiến trúc,
  thuật toán liên kết, quy trình dữ liệu, giao thức đánh giá. Tham số đối chiếu với `configs/lab/lab.mct.yaml`
  (`min_frames` 5, `homography_weight` 0.2, `max_ground_dist_m` 3.0, `revise_after_frames` 50).
- Giao thức đánh giá giờ ghi đúng tên buổi (s2_1 … s2_3b; giữ riêng s1_1, s3_1, s3_2, s4_1). Lỗi "S1, S3, S3, S4"
  của ảnh AI không còn.
- Ảnh AI chỉ còn dùng cho bố trí camera và 4 kịch bản S1–S4 (hình minh hoạ, không phải sơ đồ luồng).
- Tiêu đề slide tự co cỡ chữ (28 → tối thiểu 18) để vừa một dòng; khung tiêu đề của template chỉ rộng 8.06M EMU.
- Video demo `data/lab/report_media/2026-11-26/demo_s2_1.mp4` (88 s, s2_1 r1, 3 camera + bảng Global ID), dựng bằng
  `render_video.py` cùng thư mục (không vào git). Làm mờ: vùng đầu theo hộp GT nội suy + hộp detector r1..r3,
  khối pixel tỉ lệ cỡ hộp; cả hộp khi chạm mép khung; đệm 15 khung trước/sau mỗi track (người ló vào từ mép trước
  khi detector bắt được); vùng cố định ở cuối 3 hành lang. Bản cuối (thêm vùng cố định) chưa được kiểm bằng mắt.

## Bổ sung 2026-12-06 — dashboard thật, góp ý GVHD

- **Sửa lỗi vùng phủ dashboard** (`mct/homography.py::ground_polygon`): hàm cũ coi `w ≤ 0` ở đáy khung là
  "mặt phẳng sau camera". Nhưng H và −H là cùng một phép chiếu, và `findHomography` trả w âm trên sàn cho
  cam02/cam03 của lab, nên dashboard chỉ vẽ vùng phủ cam01. Giờ chỉ yêu cầu w giữ cùng dấu với hàng đáy
  (dừng khi qua đường chân trời). Engine dùng `apply_homography` (không phụ thuộc dấu) nên **mọi số đánh
  giá không đổi**. Test: 947 passed, 5 skipped.
- Ảnh dashboard thật (phát lại `lab_s2_1_r1`, chụp bằng Chrome headless) ở
  `data/lab/report_media/2026-11-26/dashboard_s2_1_t30.png` (không vào git).
- **Góp ý GVHD:**
  - video chiếu nội bộ không cần che mặt: `render_video.py --no-blur` → `demo_s2_1_noblur.mp4`. Bản có làm mờ
    vẫn giữ cho mọi chỗ công khai. Ảnh tĩnh trong deck vẫn là bản làm mờ;
  - slide bớt chữ: mỗi slide 2–4 ý, chi tiết chuyển xuống speaker notes, bỏ cột AssA ở bảng so sánh. Bản
    nhiều chữ giữ ở `build_deck_long.py`.
- **Lỗi chưa sửa:** `tools/replay_metadata.py --realtime-ts` tính lại độ lệch cho từng tin, nên `ts_ms` giữa
  các camera bị xáo (engine chia thành hơn 10 ID, transit âm). Khi phát lại cho dashboard thì bỏ cờ này.
  Hướng sửa: tính độ lệch một lần trước vòng lặp.
