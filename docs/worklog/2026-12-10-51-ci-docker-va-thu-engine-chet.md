# 2026-12-10 — CI, làm chắc Docker Compose, thử engine chết giữa chừng

## Mục tiêu phiên

Bù phần "kỹ thuật vận hành" so với hệ thống doanh nghiệp: CI, đóng gói chạy một lệnh, và đo hành vi
khi tiến trình chết (consumer chết). Không dùng GPU.

## Đã làm

- **CI** `.github/workflows/ci.yml`: pytest + `ruff check` + `ruff format --check` trên Python 3.10,
  build `docker/engine.Dockerfile` và thử import engine/dashboard trong image. Lần chạy đầu xanh.
  Badge CI thật trong README thay badge tĩnh.
- Bộ test trên bản clone sạch có 1 test hỏng (`test_time_to_id_datatime::test_phat_lai_fixture_that`
  đọc `tests/fixtures/two_cam_walk.jsonl`, file bị gitignore) → test tự sinh fixture vào `tmp_path`.
- **Compose:** `restart: unless-stopped` cho redis/engine/dashboard; healthcheck dashboard qua
  `/health` (python urllib, image slim không có curl). **Demo một lệnh** `docker/compose.demo.yml`
  (`make demo`): replay vòng lặp fixture tổng hợp + engine + dashboard với homography của cảnh tổng hợp.
- **Lỗi thật tìm ra khi chạy demo:** `configs/mct.yaml` có `db_path: ${MCT_DB_PATH}` nhưng
  `mct.__main__.load_config` không expand biến môi trường → trong container engine ghi SQLite vào file
  tên đúng là `${MCT_DB_PATH}` ở `/app`, dashboard (đọc `/data/mct.sqlite3`) không bao giờ thấy lịch
  sử. Sửa: `load_config` gọi `common.config.expand_env`; biến chưa đặt thì `StoreConfig` về mặc định
  thay vì tạo file `${...}`. Test ở `tests/test_store.py`. Ngoài Docker, các lần chấm trước đều truyền
  `--db` nên không bị ảnh hưởng.
- **Thí nghiệm engine chết** (`data/lab/fault/2026-12-10/`: `run_case.sh`, `score.sh`, log, DB, eval).

## Quyết định kỹ thuật

- Không làm Kubernetes: một máy GPU + vài container, K8s chỉ thêm độ phức tạp.
- Engine không có healthcheck HTTP: chết thì `restart:` lo; treo chưa có bằng chứng xảy ra (YAGNI).
- Chưa sửa mất trạng thái khi khởi động lại (xem Vướng mắc) — chờ người dùng quyết.

## Số liệu đo được

Fixture pipeline thật `rt_combo_r1` (s2_1, T4 phiên 50, 6610 message, 85.5 s), `configs/lab/lab.mct.yaml`,
engine chạy trên máy dev (Mac, venv 3.10), Redis trong Docker, replay tốc độ 2×. Giết engine bằng
SIGKILL sau N giây replay rồi khởi động lại ngay (cùng consumer group). Chấm online như phiên 50
(`eval.run_lab_eval`, GT `lab_s2_1_gt`).

| Ca | HOTA | AssA | IDF1 | Số ID | Bàn giao (đúng/tổng) | tách | nhầm |
|---|---|---|---|---|---|---|---|
| đối chứng r1 | 86.11 | 86.51 | 97.72 | 3 | 9/9 | 0 | 0 |
| đối chứng r2 | 86.11 | 86.51 | 97.72 | 3 | 9/9 | 0 | 0 |
| giết ở 10 s (~25%) | 66.20 | 51.69 | 66.72 | 6 | 7/9 | 2 | 0 |
| giết ở 20 s (~50%) | 62.44 | 45.89 | 59.33 | 6 | 8/9 | 1 | 0 |
| giết ở 30 s (~75%) | 66.33 | 51.54 | 69.07 | 6 | 9/9 | 0 | 0 |

- **Không mất khung:** XPENDING lúc chết 0–1 tin, được giao lại khi khởi động; cuối mọi ca pending = 0,
  tổng message hai tiến trình = 6610. Global ID không trùng số cũ (`reserve_ids_from`).
- **Mất trạng thái trong RAM:** gallery và tracklet đang mở mất theo tiến trình → mọi người đang có mặt
  nhận Global ID mới (số ID 3 → 6), HOTA ~86 → 62–66. Lỗi là TÁCH, không có NHẦM người.

## Vướng mắc / chưa xong

- **Khôi phục trạng thái sau khi engine chết chưa có.** SQLite không lưu embedding/quỹ đạo nên không dựng
  lại gallery từ DB được. Hai hướng: (a) checkpoint định kỳ trạng thái engine ra `/data` + chỉ ack tới
  mốc checkpoint, khởi động lại thì nạp checkpoint và đọc lại phần chưa ack; (b) khi khởi động đọc lại
  vài phút gần nhất của `mct:frames` (stream còn giữ ~22 phút ở MAXLEN 100000 với 3 luồng 25 fps) để
  dựng lại gallery mà không ghi/phát lại.
- Redis tắt persistence (`--save "" --appendonly no`): Redis chết là mất stream. Chưa đo.
- Camera rớt (`rtsp-reconnect-interval 30`) chưa đo, cần GPU.
- Mỗi ca giết chỉ 1 lần chạy (engine tất định nên đối chứng trùng từng chữ số; điểm giết thì phụ thuộc
  thời điểm).

## Bước tiếp theo

1. Quyết hướng khôi phục trạng thái (a hoặc b) hoặc ghi là giới hạn trong báo cáo.
2. Chèn mục "xử lý lỗi" (bảng trên + phần cứng yếu phiên 50) vào chương 4 báo cáo capstone.
