# 2026-12-10 — Lặp lại ngưỡng gãy trên T4 (n = 3), CPU quota, GPU tranh chấp thật, watchdog ds_pipeline

## Mục tiêu phiên

Làm các mục còn treo ở phiên 49: lặp ngưỡng gãy ≥ 3 lần, ép CPU thật (quota thay `taskset`), tổ hợp
thiếu cùng lúc, thử `queues:` khi GPU bị tranh chấp thật, và sửa lỗi `ds_pipeline` thoát mã 0 khi treo.

## Đã làm

- **Watchdog** `src/ds_pipeline/watchdog.py` (không import gi, test ở `tests/test_ds_watchdog.py`) + nối vào
  `__main__.py`: thoát **1** lỗi GStreamer, **2** treo (`--startup-timeout-s` 900 chờ khung đầu,
  `--stall-timeout-s` 60 giữa hai khung), **3** không khung nào qua probe. Khi treo, `set_state(NULL)` cũng
  treo theo phần tử GPU đã kẹt → thêm `threading.Timer(30 s)` gọi `os._exit(2)` (subagent phát hiện và sửa
  trên máy thật, nằm trong commit 4cfb7dd).
- Đo trên T4 (vast offer 13790357, cùng loại máy `constrained/` phiên 49): bằng chứng ở
  `data/lab/fps_evidence/2026-12-10/` (`results.md`, `summary_runs.md`, `notes.md`, log thô ~1.2 GB).

## Quyết định kỹ thuật

- Ép CPU bằng `cpulimit -p <pid ds_pipeline> -l N` (trần tổng mọi luồng). Không dùng được `docker --cpus`
  (instance là container) hay `cpu.max` (cgroup chỉ đọc). Engine và Redis KHÔNG bị ép.
- Tranh chấp GPU tạo bằng 4 tiến trình `trtexec` lặp trên engine YOLO b3 (hiệu chuẩn: 1/2/4/6 tiến trình
  → trần async 130/80.7/48.6/33.1 FPS gộp).
- **`queues:` giữ tắt mặc định, kết luận: không có tác dụng với nguồn file** kể cả GPU nghẽn thật.

## Số liệu đo được

Tesla T4 15 GB, driver 560.35.03, CUDA 12.6, DeepStream 7.1, YOLO11s 640 FP16 b3 + NvDCF + OSNet, 3 luồng
s2_1 1920×1080, `configs/lab/lab.mct.yaml`. Nhiệt tối đa 73 °C, throttle chỉ 0x4. Mỗi ca 3 lần.

| Ca | Kết quả | Mã thoát | FPS gộp (async) | p95 theo khung (rt) | HOTA (rt) |
|---|---|---|---|---|---|
| đối chứng (n = 1) | chạy | 0 | 318.9 | — | — |
| VRAM trống 1200 MiB | chạy 3/3 | 0 | 329.3 ± 1.4 | 205.0 ± 0.3 ms | 86.12, 27/27 |
| VRAM 1000 MiB | gãy 3/3 (nvtracker `cudaMallocPitch`) | 1/1/1 | — | — | — |
| VRAM 600 MiB | treo 3/3 (GPU 0%) | 124 (mã cũ) / 2 / 2 | — | — | — |
| RAM trống 1 GB | chạy 3/3 | 0 | 328.7 ± 1.3 | 205.3 ± 0.9 ms | 86.16, 27/27 |
| RAM 512 MiB | OOM-killer 3/3 | 137 ×3 | — | — | — |
| RAM 2 GB | chạy 3/3 | 0 | — | 205.1 ± 0.3 ms | 86.16, 27/27 |
| CPU quota 1 lõi | chạy 3/3 | 0 | 194.0 ± 5.7 (61%) | 208.3 ± 5.0 ms | 86.16, 27/27 |
| CPU quota 0.5 lõi | chạy, xuống cấp | 0 | 98.3 ± 1.8 (31%) | **465 ± 212 ms**; p95 tới GID > 1 s cả 3 lần | 86.16, 27/27 |
| VRAM 1200 + RAM 1 GB + 2 lõi | chạy 3/3 | 0 | 326.5 ± 1.4 | 205.5 ± 0.6 ms | 86.14, 27/27 |
| GPU tranh chấp (4 trtexec), `queues` tắt | chạy | 0 | 47.3 ± 0.7 | 346.1 ± 3.5 ms | 86.16 |
| GPU tranh chấp, `queues` bật | 0 khung bỏ 3/3 | 0 | 47.5 ± 0.3 | 344.3 ± 4.3 ms | 86.16 |

- Ngưỡng phiên 49 lặp lại đúng cả 3 lần mọi ca.
- **p95 tới Global ID 2.2 s ở RAM 2 GB (phiên 49) là nhiễu, không phải do RAM:** 15 lần chạy rt chia hai cụm
  (10 lần 627–739 ms, 5 lần 2200–2518 ms) rải đều các ca; chỉ 16 tracklet/lần.
- Chi phí: $0.40 (credit 1.27 → 0.87).

## Vướng mắc / chưa xong

- VRAM 600 với watchdog MẶC ĐỊNH (900 s) trên mã đã sửa chưa đo (r2/r3 dùng 120 s); dự kiến mã 2 sau ~935 s.
  Ca treo ngay từ đầu dùng ngưỡng startup, không phải stall 60 s.
- Đường `os._exit` chưa có test (cần gi).
- `queues:` với nguồn RTSP sống dưới GPU nghẽn chưa thử. Đối chứng không ép chỉ 1 lần.
- Cạm bẫy đo trên máy yếu: CPU 0.5 lõi làm pipeline khởi động chậm 12–15 s, engine hết `--idle-limit 15`
  của `vast_lab.sh` → thoát trước khung đầu (rt_q50_r3, đã chạy bù r4). Nên nâng idle-limit khi ép tài nguyên.
- Còn treo từ phiên 49: ngoại lệ không làm mờ của báo cáo capstone; `[TODO]` trong `report.md`; chèn mục
  phần cứng yếu vào chương 4.

## Bước tiếp theo

1. Chèn mục "phần cứng yếu + ngưỡng gãy + watchdog" (bảng trên) vào chương 4 báo cáo capstone; ghi rõ giới
   hạn (cpulimit chỉ ép ds_pipeline; `queues:` không có tác dụng với nguồn file).
2. Quyết ngoại lệ làm mờ của báo cáo; điền `[TODO]`.
