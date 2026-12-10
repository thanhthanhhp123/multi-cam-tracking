# 2026-12-09 — Hiệu năng trên phần cứng yếu (T4), ngưỡng gãy tài nguyên, tách stage + drop-oldest

- **Mốc:** sau M6 (chuẩn bị báo cáo) | **Máy:** máy dev + 3 instance Vast.ai (Tesla T4, đã huỷ hết) | **Thời lượng:** ~1 ngày (phần lớn là chờ máy)

## Mục tiêu phiên

- Chứng minh hệ thống chạy được trên phần cứng không mạnh (đo thông lượng + độ trễ trên T4, giữ bằng chứng; ảnh bằng chứng KHÔNG vào báo cáo).
- Giả lập thiếu VRAM / RAM / CPU để tìm ngưỡng gãy và kiểu gãy theo từng stage.
- Tách các stage thành luồng riêng, bỏ khung CŨ nhất khi quá tải để giữ realtime; đo xem cơ chế có lợi không.
- Phụ: báo cáo capstone (`docs/report/capstone/`, theo mẫu Phenikaa) dựng xong dạng docx + PDF, đã bỏ làm mờ ảnh theo yêu cầu (xem Vướng mắc).

## Đã làm

- **Đo T4** (`data/lab/fps_evidence/2026-12-09/`): chạy `docker/vast_lab.sh engine|fps|run` trên s2_1, 3 luồng; chấm lại HOTA/bàn giao cùng `lab.mct.yaml`; so với A4000 của phiên cũ. `notes.md` trong thư mục ghi lệnh và cách đọc cờ throttle.
- **Ngưỡng gãy** (`.../constrained/`, `results.md`): giữ chỗ VRAM bằng `cudaMalloc` (`vram_ballast.py`), RAM bằng mlock (`ram_ballast.py`), CPU bằng `taskset`, giảm số luồng; đo cả bước build engine TensorRT.
- **Code mới, mặc định TẮT** (kết quả đo cũ không đổi):
  - `src/mct/realtime.py` (mới) + nhánh trong `src/mct/__main__.py`: khối `realtime:` (luồng đọc riêng, hàng đợi có trần bỏ cũ nhất, bỏ khung có lag > `max_lag_ms`, publish `mct:global` qua hàng đợi nền; ghi SQLite không bao giờ bỏ).
  - `src/common/streams.py`: `FrameConsumer.server_time_ms()` (giờ Redis `TIME`).
  - `src/ds_pipeline/builder.py`, `probes.py`, `__main__.py`: khối `queues:` (`queue leaky=2` sau streammux và giữa nvinfer/nvtracker, probe đếm khung vào/ra, `--stats`).
  - `configs/lab/lab.mct.yaml`, `streams_lab.yaml` (khoá mẫu giá trị tắt); test: `tests/test_realtime.py`, `tests/test_pipeline_configs.py`.
- **Thí nghiệm tắt/bật cờ** (`.../stage_decoupling/`, `results.md`): 2 mức quá tải giả lập × 3 tổ hợp cờ × 3 lần + ca đối chứng; thử thêm nguồn RTSP sống (GstRtspServer) cho mức B.

## Quyết định kỹ thuật

- **Bỏ khung theo lag tính bằng giờ Redis (`TIME` trừ giờ trong entry ID), không dùng `ts_ms`.** Vì đồng hồ camera/máy GPU và máy engine lệch nhau (đã biết ở phiên 32). Khung bị bỏ vẫn được ACK để không kẹt pending.
- **Bỏ CŨ, giữ MỚI** vì hệ thống trả lời "người đó đang ở đâu"; mất một khung chỉ tạo lỗ trong quỹ đạo mà `TrackletBuilder` vốn chịu được. Hàng đợi có trần để mất bao nhiêu thì BIẾT bấy nhiêu (không phình RAM im lặng).
- **Ghi SQLite không bao giờ bỏ**: lịch sử là dữ liệu để chấm, chỉ đường phát realtime mới được bỏ.
- **`realtime:` mặc định tắt, `queues:` mặc định tắt**; kết luận ở dưới: `realtime:` có bằng chứng, `queues:` chưa nên bật mặc định.
- Loại: không dùng `ulimit -v` để giả lập RAM (làm hỏng CUDA).

## Số liệu đo được

Cấu hình chung: Tesla T4 15 GB, driver 560.35.03, DeepStream 7.1, YOLO11s 640 TRT FP16 b3 + NvDCF + OSNet x1.0, 3 luồng 1920×1080, s2_1 (25 fps); `configs/lab/lab.mct.yaml`.

**1. Throughput / độ trễ trên T4 (so A4000)**

| | T4 | A4000 |
|---|---|---|
| FPS gộp, async (2 lần) | 323.8 / 322.3 (~108/luồng, ~4.3× thời gian thực) | — |
| Thời gian thực: khung vào/ra | 6610 / 6610, không rớt | — |
| p95 độ trễ theo khung (3 lần) | 205.3 / 205.4 / 204.8 ms | 203.6 / 203.6 / 204.4 ms |
| p95 tới Global ID | r2 739, r3 715 ms; **r1 2220 ms** (khởi động) | 670 / 684; r1 2278 ms |
| HOTA / IDF1 / bàn giao | 86.11 / 97.72 / 27/27 | 86.16 / 97.76 / 27/27 |
| VRAM | ~1.13 GB | — |

SM clock min 1065–1125 MHz, nhiệt tối đa 61 °C, cờ throttle 0x4 = giới hạn công suất 70 W (bình thường). Lần chạy 1 của p95 tới Global ID vượt 1 s ở CẢ HAI card: do khởi động (người đã có mặt ở khung đầu, 15 tracklet/lần chạy).

**2. Ngưỡng gãy (3 luồng, engine có sẵn, mỗi ca 1 lần chạy)**

| Trục | Còn chạy | Gãy | Kiểu gãy |
|---|---|---|---|
| VRAM trống | ≥ 1200 MiB (~106 FPS/luồng) | 1000 / 800 MiB | nvtracker/ReID hết VRAM |
| | | 600 MiB | **treo im lặng** (GPU 0%, không lỗi) |
| | | 400 MiB | nvinfer không nạp nổi engine, segfault 139 |
| RAM trống | ≥ 1 GB (pipeline dùng 1.12 GB) | 512 MiB | OOM-killer (137) sau 4 s |
| CPU | 8/4/2/1 lõi: 331/328/320/326 FPS gộp | không gãy | decode ở NVDEC |

2 luồng chạy được ở 1000 MiB, 1 luồng ở 800 MiB (cần ~1130 / 960 / 780 MiB cho 3/2/1 luồng). Build engine: 2 GB trống build được (413 s); 1 GB: ReID hết VRAM; 512 MiB: >2650 lỗi OutOfMemory. Theo stage: ở mọi ca còn chạy được, deepstream ~81 ms/khung, associate < 5 ms, HOTA 86.155 (VRAM 1200: 86.105). Hai ca ép RAM còn 2 GB cho p95 tới Global ID 2.2 s (1 lần chạy, chưa lặp).

**3. Tắt/bật cờ (T4, 3 lần/ô, s2_1, 3 luồng thời gian thực)**

| Mức | Cờ | p95 theo khung | HOTA | Bàn giao |
|---|---|---|---|---|
| không quá tải | tắt | 205.8 ms | 86.09 | 27/27 |
| không quá tải | queues+realtime | 206.5 ms | 86.09 | 27/27 |
| A (engine ghim ~5% một lõi) | tắt | 4078 ± 1233 ms | 86.09 | 27/27 |
| A | realtime | 253.6 ± 4.6 ms | 78.33 ± 0.90 | 27/27 |
| B (pipeline ghim 2 lõi, ~19 FPS/luồng) | tắt | 314.7 ms | 86.09 | 27/27 |
| B | queues | 326.0 ms (0 khung bỏ) | 86.09 | 27/27 |
| B | queues+realtime | 334.9 ms (0 khung bỏ) | 85.19 ± 1.57 | 27/27 |

`realtime:` ở mức A bỏ ~5.6% khung, đổi lấy p95 4078 → 254 ms, mất ~7.8 HOTA. Chi phí tắt/bật khi không quá tải ≈ 0.

Chi phí thuê: ~$0.06 (đo T4) + ~$0.28 (ngưỡng gãy) + ~$0.55 (tắt/bật cờ) ≈ $0.9; credit $1.97 → $1.27.

## Vướng mắc / chưa xong

- **`queues:` chưa chứng minh được lợi ích.** Nguồn file: backpressure đẩy lên decoder nên hàng đợi không đầy, 0 khung bỏ. Thử RTSP sống: số khung vào dao động 12–19 FPS/luồng, lớn hơn mọi khác biệt do cờ; pipeline cắt ở 100 s nên không có `--stats`. Quá tải mới giả lập bằng ép CPU, chưa phải GPU/VRAM nghẽn thật.
- p95 tới Global ID quá nhiễu (725–2500 ms giữa các lần cùng cấu hình, 16–20 tracklet) — không dùng để so cờ; hai ca RAM 2 GB (2.2 s) cần lặp ≥ 3 lần.
- Ngưỡng gãy mỗi ca chỉ 1 lần chạy; `taskset` không hạ xung CPU nên chưa phản ánh CPU yếu thật; chưa thử tổ hợp ép tới mức gãy.
- `python -m ds_pipeline` thoát mã 0 dù không khung nào qua probe → script/CI không biết nó gãy (chưa sửa).
- `tests/test_record_rtsp.py::test_check_dung_het_thi_khong_fail` fail — có SẴN trên HEAD trước phiên này (đã kiểm), chưa tìm nguyên nhân.
- Giá trị `max_lag_ms` (1500), `read_queue_max`, `max_size_buffers` chưa tinh chỉnh; khi bật `realtime:`, `t4` trong log độ trễ là lúc xếp hàng publish, không phải lúc Redis ghi xong. Chưa có test so Global ID giữa cờ tắt/bật trên fixture thật.
- `render_evidence.png` là ảnh RENDER từ log (không phải chụp màn hình thật), lỗi phông ở vài ký tự tiếng Việt; bằng chứng chính là log thô.
- **Quyền riêng tư:** báo cáo capstone mặc định (`report.docx/pdf`) dùng ảnh KHÔNG làm mờ theo yêu cầu người dùng; bản làm mờ là `report_blur.*` (`BLUR=1 ./build.sh`). Ngoại lệ này CHƯA được ghi vào CLAUDE.md §11 và bản không làm mờ không được đăng/chia sẻ. `media_nb/`, `report_blur.*` chưa nằm trong `.gitignore`.
- Báo cáo capstone vẫn còn `[TODO]` (tên, MSSV, GVHD, mã môn...) và chưa chèn số T4 / ngưỡng gãy / drop-oldest (số A4000 cũ vẫn trong 4.1).
- Chưa commit gì.

## Bước tiếp theo

1. Thêm `docs/report/capstone/media_nb/`, `report_blur.*` vào `.gitignore`; quyết định có ghi ngoại lệ không làm mờ của báo cáo vào CLAUDE.md §11.
2. Chèn mục "Hiệu năng trên phần cứng yếu + ngưỡng gãy + drop-oldest" vào chương 4 của báo cáo (nhớ ghi rõ giới hạn: ép CPU chứ không phải GPU nghẽn thật; `queues:` chưa chứng minh).
3. Nếu muốn chốt `queues:`: thí nghiệm GPU bị tranh chấp thật (hoặc 2 tiến trình dùng chung GPU) với nguồn RTSP có EOS, lặp ≥ 3 lần; lặp lại ca RAM 2 GB.
4. Sửa `ds_pipeline` thoát mã ≠ 0 khi 0 khung; tìm nguyên nhân test `test_record_rtsp` fail.
