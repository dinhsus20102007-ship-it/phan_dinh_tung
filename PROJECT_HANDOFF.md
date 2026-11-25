# PROJECT_HANDOFF: Trạng thái hiện tại & Lộ trình tiếp theo

> Cập nhật: 2026-11-25  
> Bối cảnh cố định của dự án: xem [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).  
> Yêu cầu tích hợp PACS (Orthanc + OHIF Viewer): xem [Meeting.txt](Meeting.txt).

---

## 1. Tóm tắt tình hình hiện tại (Hoàn tất 100% Pipeline 1 — Dữ liệu Pilot)

Phần **Pipeline 1 (Chuẩn bị dữ liệu 3D cho mô hình nnU-Net + PyTorch Lightning — Cách B)** đã hoàn thiện, chạy trọn vẹn và vượt qua toàn bộ kiểm định độc lập cho giai đoạn **pilot 100 bệnh nhân (108 series CT)**.

### Kết quả đã xác minh (`run_id: lidc_full_20261124_01`, QC `pre9_schema3`)

| Hạng mục | Kết quả hiện tại | Ghi chú |
|---|---:|---|
| Dữ liệu thô đã kiểm kê | **100 BN / 108 series** (25.882 file `.dcm`) | 0 lỗi header, 0 trùng SOP UID |
| QC hình học (Module 2) | **106 PASS / 2 REVIEW** | 2 ca lỗi thật: `LIDC-IDRI-0418`, `0085` (trùng lát, spacing lệch) |
| QC cường độ HU & padding (Module 3 `pre9_schema3`) | **69 PASS / 34 WARNING / 5 REVIEW** | Đã sửa rule padding theo 2 tầng (metadata → khoảng HU trong/ngoài FOV) + fallback tách phổi 2D (cứu 6/6 ca hở biên 3D) |
| Consensus Mask (`pylidc`, ngưỡng `>50%`) | **98/108 series có mask hợp lệ** | 9 ca không có contour trong XML, 1 ca lệch SOP UID (`0365`) |
| **Series đủ điều kiện & đã xuất NIfTI 3D** | **94 / 108 (87,0%)** *(95,9% số ca có mask)* | Tăng từ 42 → **94 ca**; 0 lỗi export |
| **Độ phủ hãng máy (đã xóa scanner bias)** | **GE 53 · SIEMENS 31 · TOSHIBA 6 · Philips 4** | Trước `pre9_schema3` bị lệch 100% GE |
| **Chia tập theo Patient ID (seed 42, 0 rò rỉ)** | **Train 67 (62 BN) · Val 14 (13 BN) · Test 13 (13 BN)** | Cả 2 scan của cùng bệnh nhân luôn cùng 1 tập |
| **Offline Resampling** | **94/94 ca về `1.0 × 1.0 × 1.0 mm`** | CT: `linear` (`float32` HU), Mask: `nearest` (`uint8` `{0,1}`), 0 ca mất mask |
| **Chuẩn hóa CT (nnU-Net, chỉ fit trên 67 ca train)** | `clip: [-824.95, 358.73] HU`, `mean: -157.37`, `std: 252.47` | Fit trên 147.814 voxel foreground; `val_test_used_for_fitting = false` |
| **Kiểm thử đơn vị (`pytest`)** | **67 / 67 PASSED** | 62 test QC/manifest + 5 test preprocessing/augment/DataModule |

### Dữ liệu đầu ra chính thức (KHÔNG sửa trực tiếp `data/raw/`)
- Bản **native spacing** (giữ nguyên làm gốc đối chiếu cho inverse resample / PACS):  
  `data/processed/lidc_full/export/` (`manifests/{train,validation,test}.csv`, `cases/`, `summary.json`, `exclusions.csv`)
- Bản **đã resample `1.0 mm` cho model train**:  
  `data/processed/lidc_full/export_preprocessed/`
  - Manifests: `manifests/train.csv` (67), `manifests/validation.csv` (14), `manifests/test.csv` (13)
  - Thống kê chuẩn hóa (bắt buộc lưu kèm checkpoint model): `normalization_stats.json`
- Backup bản chạy cũ `pre8_schema3`: `data/processed/lidc_full_backup_20261123_02/`

---

## 2. Chạy lại toàn bộ Pipeline 1 bằng 1 lệnh duy nhất (`run_pipeline.py`)

Toàn bộ **15 bước** (từ chọn số lượng bệnh nhân `1..1010` + tự động tải ca còn thiếu từ TCIA → kiểm kê → QC `pre9_schema3` → consensus mask → chia tập → export NIfTI → resample `1.0 mm` → xác minh `LIDCDataModule`) đã được gom vào `run_pipeline.py` ở thư mục gốc và **không còn phụ thuộc vào bất kỳ file pilot nào trong `metadata/`**:

```powershell
# Xem danh sách 15 bước
.\.venv\Scripts\python.exe run_pipeline.py --list-steps

# Chạy thử dry-run (chỉ in lệnh, không thực thi)
.\.venv\Scripts\python.exe run_pipeline.py --n-patients 200 --dry-run

# Chạy 100 bệnh nhân (tận dụng 100% dữ liệu có sẵn trên đĩa, 0 tải lại) và promote sang data/processed/lidc_full
.\.venv\Scripts\python.exe run_pipeline.py --n-patients 100 --workers 4 --promote

# Chọn 250 bệnh nhân bất kỳ (tự bỏ qua 100 BN đã có, chỉ tải thêm 150 BN mới từ TCIA rồi xử lý trọn bộ)
.\.venv\Scripts\python.exe run_pipeline.py --n-patients 250 --workers 4 --promote

# Tải và xử lý TOÀN BỘ 1.010 bệnh nhân CT của LIDC-IDRI
.\.venv\Scripts\python.exe run_pipeline.py --all-patients --workers 4 --promote

# Chạy tiếp từ một bước bất kỳ trong thư mục staging có sẵn
.\.venv\Scripts\python.exe run_pipeline.py --staging-dir data/processed/lidc_full_staging_YYYYMMDD --from-step m3_hu_qc --workers 4
```

---

## 3. Hợp đồng bàn giao cho đội Model (Cách B: nnU-Net 3D + PyTorch Lightning)

Đội model chỉ cần dùng trực tiếp:
- Config Hydra: `configs/data/lidc.yaml`
- DataModule: `src/data/lidc_datamodule.py` (`LIDCDataModule`)
- Dataset: `src/data/components/lidc_dataset.py` (`LIDCNiftiDataset`)

### Lưu ý khi train & đánh giá
1. **Tốc độ tải batch**: `configs/data/lidc.yaml` đang để `num_workers: 0` để an toàn trên Windows local. Trên máy train (Linux/GPU), nên override `data.num_workers=4` (hoặc `8`) để chạy song song augment 3D (`flip`, `rot90`, `affine ±15° / scale 0.9–1.1×`, `noise`, `contrast/brightness`).
2. **Tỷ lệ lấy mẫu patch**: tập `train` mặc định `foreground_prob: 0.67` (67% patch chứa nốt có jitter vị trí + 33% patch ngẫu nhiên để giảm dương tính giả); `val` và `test` luôn tắt augmentation (`augment=False`).
3. **Hai chế độ đánh giá (`eval_mode`)**:
   - `eval_mode: patch` (mặc định): cắt patch `128×128×128` quanh trọng tâm mask, chạy nhanh trong lúc train (`batch_size=3`).
   - `eval_mode: full_volume`: trả nguyên khối 3D `[1, 1, D, H, W]` (tự động ép `batch_size=1`) để đội model chạy **sliding-window inference** và tính Dice/FROC thật trên toàn phổi.
4. **Tính nhất quán khi inference**: bất kỳ model nào train từ dữ liệu này **bắt buộc** phải dùng đúng `target_spacing_mm = [1.0, 1.0, 1.0]` và đúng 4 thông số trong `data/processed/lidc_full/export_preprocessed/normalization_stats.json`.

---

## 4. Lộ trình công việc tiếp theo (sau khi model chạy xong và có kết quả)

### Giai đoạn 2 — Postprocessing & Khôi phục hình học (Day 6)
*Triển khai sau khi nhận được probability map / prediction của model trên tập `validation` (14 ca).*

1. **Phân tích lỗi thực tế trên tập `validation` (KHÔNG tune trên `test`)**:
   - Xem phân bố false positive (mạch máu, thành ngực, nhiễu biên) và false negative (nốt nhỏ `3–5 mm`, nốt kính mờ GGO).
2. **Xây dựng module Postprocessing (`src/postprocessing/` hoặc `scripts/postprocess_lidc.py`)**:
   - **Thresholding**: quét ngưỡng xác suất trên tập `val` để chọn ngưỡng tối ưu (Dice / sensitivity / FP-per-scan).
   - **Lọc thành phần liên thông 3D**: chỉ loại bỏ component nhỏ hơn ngưỡng thể tích vật lý (`mm³`) nếu có bằng chứng cải thiện trên tập `val` (không tự ý đặt ngưỡng cảm tính).
   - **Tùy chọn lọc theo vùng phổi (Lung-ROI filtering)**: nếu model có FP nằm ngoài nhu mô phổi, tận dụng lung mask 3D/2D đã có để loại FP ngoài phổi.
3. **Khôi phục hình học về không gian DICOM gốc (Inverse Resample — BẮT BUỘC)**:
   - Resample kết quả dự đoán từ lưới `1.0 × 1.0 × 1.0 mm` ngược về đúng **`size`, `spacing`, `origin`, `direction` native** của từng ca (lấy tham chiếu từ `data/processed/lidc_full/export/cases/<patient>/<uid>/<patient>_0000.nii.gz` hoặc DICOM series gốc):
     - Nếu resample probability map → dùng `sitkLinear` rồi mới threshold.
     - Nếu resample binary mask → dùng **`sitkNearestNeighbor`** (`uint8` `{0, 1}`).
   - Viết unit test round-trip (`native → 1.0 mm → inverse resample về native`) xác nhận khớp tuyệt đối `size`, `spacing`, `origin`, `direction`.
4. **Đánh giá cuối cùng & Kiểm tra trực quan 3D Slicer**:
   - Chạy đánh giá đúng 1 lần trên tập `test` (13 ca) sau khi chốt toàn bộ tham số trên `val`.
   - Mở cặp CT native + Ground Truth mask + Prediction mask trên **3D Slicer** để xác nhận hiển thị khớp 3D trên cả 4 hãng máy.

### Giai đoạn 3 — Mở rộng lên Full Dataset LIDC-IDRI (1.010 bệnh nhân)
*Khi đội model đã xác nhận pipeline train hội tụ tốt trên pilot 94 ca:*
1. Tải nốt ~910 bệnh nhân CT còn lại bằng TCIA NBIA Data Retriever theo manifest gốc `data/manifests/TCIA_LIDC-IDRI_20200921.tcia`.
2. Chạy lại `run_pipeline.py` với manifest/download report full (pipeline tự chạy QC `pre9_schema3`, chia tập không rò rỉ bệnh nhân, resample `1.0 mm` và **fit lại `normalization_stats.json`** trên tập train mới).

### Giai đoạn 4 — Tích hợp PACS (Orthanc + OHIF Viewer) & Đóng gói Repo (Day 7)
1. **Adapter PACS ↔ AI** (theo [Meeting.txt](Meeting.txt)):
   - Đầu vào: lấy DICOM CT series từ Orthanc → chuyển HU → resample `1.0 mm` → normalize bằng `normalization_stats.json` → sliding-window inference.
   - Đầu ra: postprocessing + inverse resample về native DICOM grid → xuất **DICOM-SEG** (mask 3D) và **DICOM-SR** (bảng tóm tắt số lượng, đường kính, thể tích `mm³`, tọa độ lát của từng nốt) → đẩy ngược lên Orthanc và xem trên OHIF Viewer.
2. **Dọn dẹp & version hóa repo**:
   - Khôi phục `.gitignore` (hiện đang bị xóa trong `git status`) để chặn commit nhầm `.venv/`, `data/raw/`, `data/processed/`.
   - Commit toàn bộ code, config, unit tests, `run_pipeline.py`, `PROJECT_HANDOFF.md` và báo cáo QC.
