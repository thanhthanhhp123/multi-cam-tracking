# 2026-12-08 — Video demo dọc 1080×1920 (vidgen/)

- **Mốc:** sau M6, chuẩn bị bảo vệ | **Máy:** máy dev (macOS, venv `vidgen` 3.10)

## Đã làm
- `vidgen/`: `dump_meta.py` (metadata + sự kiện + liệt kê đoạn ID sai so với GT), `run.py`/`render.py`, `widgets/`.
  Cách chạy ở `vidgen/README.md`. Test `tests/test_vidgen_events.py`; 950 passed, 5 skipped. Chưa commit.
- Video s2_1 giây 31–60 ở `data/lab/vidgen/s2_1/` (bản mờ và không mờ).

## Quyết định kỹ thuật
- Dùng fixture pipeline phiên 42 + phát lại engine, không gắn pad probe: không đổi logic gốc, không thuê GPU.
- `sim` là cosine embedding thật, không phải `1 − cost` (cost có cộng khoảng cách mặt sàn).
- Đăng công khai không làm mờ: ngoại lệ ghi ở CLAUDE.md §11.

## Số liệu đo được
- s2_1 r1: ID sai ở 0–30,6 s (cam01/cam02) và từ 60,4 s (cam03); giây 31–60 không thấy sai ở khung có GT.

## Vướng mắc / chưa xong
- `docs/m6/phieu-dong-thuan.md` (mẫu) ghi chỉ dùng học thuật, không đăng mạng xã hội, làm mờ mặt.
  Nếu người tham gia đã ký đúng mẫu này thì cần đồng ý mới bằng văn bản trước khi đăng.
