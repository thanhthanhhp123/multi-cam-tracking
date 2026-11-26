# Số và ảnh cho slide bảo vệ (phiên 47, 2026-11-26)

Mọi số dưới đây lấy từ cùng một bộ fixture pipeline thật:
- YOLO11s 640 + NvDCF + OSNet (x1_0 MSMT17 DG), DeepStream 7.1;
- sinh trên RTX A4000 ở phiên 42: `data/lab/gpu_s42/`, 3 camera Tiandy TC-C131N;
- mỗi buổi chạy pipeline 3 lần (r1–r3).

Cách chấm:
- TrackEval HOTA/AssA/IDF1 trên chuỗi ảo ghép 3 camera, IoU 0.5, `--only-gt-frames` (GT gán mỗi 5 khung);
- bàn giao danh tính bằng `eval.eval_handover`, khoảng tin cậy Wilson 95%;
- **chấm nghiêm**: khi bật xét lại, các khung trước lần sửa vẫn tính theo ID tạm (`eval.strict_revise_score`).

Thời gian tới Global ID tính trên đồng hồ fixture: p50 / p95. Số đồng hồ thật trên GPU nằm ở phiên 43/45.

## Việc 1 — LOSO 8 buổi s2 sau các sửa lỗi M4 (commit `2ebaf65`)

Giao thức trùng phiên 46:
- 8 fold bỏ một buổi;
- mô hình chân học lại trên 7 buổi;
- chọn ứng viên có HOTA train trung bình cao nhất trong số các ứng viên có p95 thời gian tới ID < 1 s;
- chạy từ worktree đóng băng ở `2ebaf65`.

Kết quả: `data/lab/s47/loso_sys/loso.md`.

| bước | HOTA | AssA | IDF1 | chồng lấn | không chồng lấn | quay lại | tổng [Wilson 95%] | đúng/tách/nhầm | tới Global ID p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| phiên 46 (trước sửa) | 79.5 | 75.8 | 90.4 | 94% (99/105) | 80% (79/99) | 58% (26/45) | 82% [77–86] | 204/30/15 | 439 / 679 |
| **phiên 47 (`2ebaf65`)** | **79.5** | **75.8** | **90.4** | 94% (99/105) | 80% (79/99) | 58% (26/45) | 82% [77–86] | 204/30/15 | 439 / 679 |

Hai dòng **trùng từng trường**. Các fold cũng chọn giống hệt: t35rv25 ×4, t35rv50 ×4. Lý do năm sửa lỗi
không đổi gì trên s2:
- **#1 (nhảy ID khi ghi tiếp DB):** mỗi lượt chấm dùng một DB mới.
- **#2 (hai mảnh nối tiếp trong cùng `assign()`):** trên 24 lần chạy s2, đường này có 29 lần "có cơ hội"
  (một hàng gặp track vừa tạo trong cùng vòng) nhưng **0 lần ghép thật**.
- **#3a (mốc đầu theo khung sớm nhất):** fixture tới đúng thứ tự thời gian.
- **#4:** chỉ sửa docstring.
- **#5 (kiểm cỡ khung so với homography):** chỉ cảnh báo, mà nguồn đúng 1080p.

Nhóm giữ riêng cũng cho đúng số phiên 46 (61.2 / 67.2 / 57%, bảng dưới).
`configs/lab/lab.mct.yaml` giữ nguyên.

## Việc 2 — hai baseline liên kết của tài liệu

Code ở `src/mct/baselines.py`, test ở `tests/test_baselines.py`. Bật bằng khối `baseline:` trong config.
Chỉ bước liên kết bị thay; tracklet, lọc vùng sàn, embedding OSNet, SQLite và toàn bộ chuỗi chấm
giữ nguyên.

**Online, chỉ ngoại hình** (Gaikwad & Karmakar 2021, baseline của Specker & Beyerer, EUSIPCO 2022):
- track toàn cục có hai trạng thái, hoạt động và ngủ;
- cosine + Hungarian theo từng camera, một ngưỡng;
- không homography, không cửa sổ transit, không xét lại.

**Offline gom cụm phân cấp** (Szűcs et al. 2023, `regob/vehicle_mtmc`):
- chạy sau khi hết buổi;
- liên kết trung bình, gộp tham lam cặp tốt nhất trước;
- cấm gộp hai tracklet cùng camera trùng thời gian;
- với cặp camera không chồng lấn, cần ít nhất một cặp tracklet nằm trong cửa sổ transit của topology.

Ngưỡng `max_cost` của cả hai được chọn bằng chính LOSO đó, trên lưới 0.20, 0.25, 0.30, 0.35, 0.40,
0.45, 0.50, 0.60:
- online chọn 0.45 ở cả 8 fold;
- offline chọn 0.35 ở cả 8 fold.

Baseline offline không ra ID trong thời gian thực, nên chọn ngưỡng cho nó bỏ điều kiện độ trễ
(`loso_eval --no-ttid-limit`).

## Việc 3 — so sánh 4 dòng

LC là trần liên kết hoàn hảo: dùng đúng tracklet NvDCF thật, mỗi tracklet nhận đúng người của nó theo GT
(`data/lab/s46/ceiling/ceiling.py`).

### Nhóm chọn (8 buổi s2, LOSO, 249 lần bàn giao)

| phương pháp | HOTA | AssA | IDF1 | chồng lấn | không chồng lấn | quay lại | tổng [Wilson 95%] | đúng/tách/nhầm | tới Global ID p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| online, chỉ ngoại hình [G&K] | 63.9 | 50.1 | 72.9 | 61% (64/105) | 60% (59/99) | 51% (23/45) | 59% [52–65] | 146/49/54 | 439 / 679 |
| offline gom cụm [Szűcs] | 81.2 | 78.8 | 93.6 | 94% (99/105) | 85% (84/99) | 87% (39/45) | 89% [85–92] | 222/24/3 | – (chỉ sau khi hết buổi) |
| **hệ thống (online)** | **79.5** | **75.8** | **90.4** | 94% (99/105) | 80% (79/99) | 58% (26/45) | 82% [77–86] | 204/30/15 | 439 / 679 |
| trần LC | 82.5 | 81.4 | 95.4 | 97% (102/105) | 97% (96/99) | 87% (39/45) | 95% [92–97] | 237/9/3 | – |

### Nhóm giữ riêng (s1_1, s3_1, s3_2, s4_1; chạy MỘT lần cho cả 4 dòng, lần nhìn thứ 7; 240 lần bàn giao)

Cấu hình đóng băng trước khi chạy:
- hệ thống là `lab.mct.yaml` ở `2ebaf65`;
- hai baseline dùng ngưỡng LOSO trên cả 8 buổi.

Script: `data/lab/s47/heldout47.py`. Kết quả: `data/lab/s47/heldout/scores.json`.

| phương pháp | HOTA | AssA | IDF1 | chồng lấn | không chồng lấn | quay lại | tổng [Wilson 95%] | đúng/tách/nhầm | tới Global ID p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| online, chỉ ngoại hình [G&K] | 45.6 | 26.1 | 47.0 | 29% (48/168) | 19% (7/36) | 47% (17/36) | 30% [25–36] | 72/85/83 | 434 / 679 |
| offline gom cụm [Szűcs] | 70.9 | 62.7 | 79.2 | 64% (108/168) | 75% (27/36) | 92% (33/36) | 70% [64–75] | 168/69/3 | – |
| **hệ thống (online)** | **61.2** | **47.6** | **67.2** | 54% (91/168) | 33% (12/36) | 92% (33/36) | 57% [50–63] | 136/47/57 | 436 / 680 |
| trần LC | 75.2 | 70.9 | 88.3 | 68% (114/168) | 100% (36/36) | 83% (30/36) | 75% [69–80] | 180/39/21 | – |

HOTA theo buổi:

| phương pháp | s1_1 | s3_1 | s3_2 | s4_1 |
|---|---|---|---|---|
| online | 48.9 | 44.5 | 46.0 | 42.8 |
| offline | 70.9 | 75.5 | 66.2 | 70.9 |
| hệ thống | 74.4 | 54.4 | 54.0 | 62.2 |
| LC | 81.9 | 78.4 | 66.2 | 74.1 |

Đọc bảng:
- **Cùng lớp online, hệ thống hơn baseline chỉ ngoại hình ở cả hai nhóm.**
  - nhóm chọn: +15.6 HOTA, +23 điểm bàn giao;
  - nhóm giữ riêng: +15.6 HOTA, +27 điểm bàn giao.
- **Offline gom cụm cao hơn hệ thống.**
  - Nhóm chọn chỉ hơn 1.7 HOTA, nằm trong nhiễu của khoảng Wilson.
  - Nhóm giữ riêng hơn 9.7 HOTA.
  - Lợi thế của nó là nhìn trọn buổi trước khi quyết định. Đổi lại nó không cho ID trong thời gian thực,
    nên không đạt yêu cầu < 1 s của đề tài.
  - Vai trò của nó là tham chiếu cho chế độ trễ, không phải đối thủ cùng điều kiện.
  - Nó gần như không bao giờ nhận nhầm (3 lần), nhưng tách nhiều hơn.
- **Khoảng cách tới trần LC giãn ra ở nhóm giữ riêng:** 3.0 HOTA ở nhóm chọn, 14.0 HOTA ở nhóm giữ riêng.
  - Phần mất nằm ở liên kết online trong cảnh đông và quần áo giống nhau.
  - Hai tình huống này nhóm chọn không có: s2 chỉ có 2–5 người, không ai mặc giống ai.
- Ở nhóm giữ riêng, bàn giao **không chồng lấn chỉ 33% (12/36)**. Các ca hỏng:
  - **s3_1:** P01 và P02 rời cam01 cách nhau 1.6 s rồi cùng vào cam03 ở khung 1320. P02 nhận ID của P01,
    còn P01 nhận ID của người khác (cả 3 lần chạy).
  - **s3_2:** P01 cam02 → cam03 bị nhận nhầm.
  - **s4_1:** hai người mặc cùng áo xanh (ca `fail_samecolor` dưới đây).

## Việc 4 — ảnh demo (`data/lab/report_media/2026-11-26/`)

Cách vẽ ảnh:
- Vẽ **Global ID của engine** (không phải GT) trên hộp pipeline thật, công cụ `render_engine.py`.
- Đầu người được làm mờ: mọi hộp GT, hộp phát hiện của r1–r3, và các vùng người ở xa mà detector bỏ sót
  (`--extra`).
- **Đã kiểm bằng mắt từng ảnh**, có phóng to vùng hành lang xa. Ở `fail_crowd` có làm mờ thêm tên in
  trên áo số 16.
- Ảnh cặp camera đặt cạnh nhau trên khung 1920×1080.

Nhóm chọn dùng DB `data/lab/s47/final_s2/runs/final/<s>/base/base_r1/mct.db`. Nhóm giữ riêng dùng
`data/lab/s47/heldout/runs/system/<s>/base/base_<r>/mct.db`. Cost lấy bằng cách phát lại engine trên
fixture ROI tương ứng.

| ảnh | dòng 1 | dòng 2 |
|---|---|---|
| `ok_overlap.png` | s2_1 r1, khung 650, cam01 \| cam02. P01 mang ID 1 ở cả hai góc nhìn chồng lấn. | Tracklet cam02 ghép vào ID 1 (tạo ở cam01) với cost 0.270 = ngoại hình + 0.2 × khoảng cách mặt đất; ứng viên kế tiếp 0.667. |
| `ok_non_overlap.png` | s2_1 r1, cam01 khung 765 → cam03 khung 950. P01 đi qua đoạn mù 6.8 s, giữ ID 1. | Quyết định lúc vào cam03 (khung 942): ID 1 cost 0.163 < τ 0.40, trong cửa sổ transit; ID 2 của P02 cost 0.461. Xét lại xác nhận (0.187). |
| `ok_return.png` | s2_1 r1, cam03 khung 1030 → 1520. P01 rời cam03 rồi quay lại sau 17.2 s, vẫn ID 1. | Quyết định lúc vào lại (khung 1507): ID 1 cost 0.424, dưới ngưỡng 0.90 cho ô có bằng chứng vị trí; xét lại ở 57 khung xác nhận (0.131). |
| `fail_provisional.png` | s2_1b r1, cam03 khung 1160 (44.2 s). P02 vào cùng chỗ 2.3 s sau khi P01 rời đi, nhận ID tạm 3 của P01 (cost 0.280 < ID đúng 1 ở 0.389). | Xét lại sau 54 khung (khung 1213) đổi sang ID 1 (cost 0.269), tức **đã tự sửa**. ID sai hiện 2.1 s, và chấm nghiêm vẫn tính là một lần nhận nhầm. |
| `fail_crowd.png` | s3_1 r1, khung 800, 4 người trong vùng chồng lấn cam01/cam02. P01 đúng (ID 1 ở cả hai). P05 ở cam02 nhận ID 7, là ID của P02 ở cam01 (cost 0.486 < 0.90; ID đúng 2 cost 1.21). | P02 mất ứng viên tốt nhất vào tay P05 nên nhận ID mới 9; P07 tách thành 6 / 8. Xét lại giữ nguyên: mọi người đứng quá sát trên mặt sàn nên vị trí không tách được. |
| `fail_samecolor.png` | s4_1 r3, P01 rời cam01 và vào cam03 sau 7.4 s (khung 2441). ID đúng 1 cost 0.402, vừa trên τ 0.40; ID 3 của P02 (lần cuối ở cam03) được nhận với 0.413, dưới ngưỡng 0.90. | Nguyên nhân đã xác minh là cùng áo xanh. Cosine OSNet trung bình P01↔P02 khác camera là 0.84 ở s4_1, so với 0.67–0.68 ở s2_1/s2_3b (cùng người: 0.96). Xét lại sau 58 khung đổi sang ID 1 (0.042); ID sai hiện 2.3 s. |

Ghi chú về ảnh:
- **Ca cảnh đông:** ở khung 395 mà đề bài gợi ý, engine lại **đúng**: cả 4 người mang cùng ID ở cam01 và
  cam02 (P01 = 1, P02 = 3, P05 = 2, P07 = 6). Khung này dùng được làm ca đúng trong cảnh đông nếu cần.
  Hoán đổi xảy ra muộn hơn, khi đoàn quay lại vùng chồng lấn, nên ảnh lỗi lấy khung 800.
- **Ca quần áo giống nhau:** trong r1 của s4_1, lần hỏng không chồng lấn duy nhất là một lần *tách*
  (P02 cam03 → cam01), không phải nhận nhầm. Vì vậy ảnh lấy từ r3, lần chạy có nhận nhầm do áo giống.
- **Cách kiểm nguyên nhân embedding:** lấy trung bình embedding theo (người, camera), chỉ dùng hộp khớp GT
  với IoU ≥ 0.5, rồi tính cosine.

Deck tiếng Anh theo template PHENIKAA: `data/lab/report_media/2026-11-26/defense_en.pptx`, 23 slide.
Mọi số trong deck đọc từ `numbers.json` cùng thư mục. Hai ô còn TBD là tên sinh viên và tên GVHD.
