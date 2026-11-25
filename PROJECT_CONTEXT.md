# PROJECT_CONTEXT: Bối cảnh cố định

> Cập nhật: 2026-11-21. Tiến độ: xem `PROJECT_STATUS.md`. Bàn giao chat mới: xem `PROJECT_HANDOFF.md`.
> Claude KHÔNG truy cập được máy người dùng. Mọi thông tin về máy/repo/dữ liệu đến từ kết quả lệnh người dùng dán vào chat. Mục ghi **CHƯA XÁC MINH** = chưa có bằng chứng.

## 1. Tổng quan

| Mục | Nội dung |
|---|---|
| Mục tiêu cuối | Ứng dụng AI phân đoạn khối u phổi từ CT (hiển thị vùng nghi ngờ trên ảnh) |
| Phạm vi của người dùng | **Chỉ phần dữ liệu**: lọc, xử lý, chia tập train/val/test, kiểm soát chất lượng. Người khác train mô hình |
| Mô hình | **nnU-Net** (người dùng từng viết "UUNet", sau đó xác nhận là nnU-Net). Không phải việc của người dùng |
| Dữ liệu chính | TCIA LIDC-IDRI (DICOM + XML), xử lý 3D bằng SimpleITK |
| Chiến lược | Tải/xử lý pilot ~100 bệnh nhân trước, sau đó chạy toàn bộ dữ liệu |
| Định dạng đầu ra cho đội train | **CHƯA CHỐT** (2D/3D, NIfTI/npy/PNG, spacing, chuẩn hóa). Cần hỏi đội train |

Pipeline đích:
`Raw LIDC → Extraction → Annotation → Mask → QC → Patient split → Preprocessing → Dataset → (DataModule) → DataLoader`

Hậu xử lý (postprocessing) cũng nằm trong phạm vi học (Day 6) để phục vụ đánh giá.

## 2. Tech stack

| Công nghệ | Vai trò |
|---|---|
| Python 3.12 (`.venv`) | Môi trường chính. Python 3.14.6 toàn cục: **không dùng** |
| pandas, numpy, openpyxl | Xử lý bảng, đọc digest Excel |
| pydicom | Đọc metadata DICOM |
| SimpleITK | Đọc DICOM series thành khối 3D, hình học ảnh |
| matplotlib | Trực quan hóa |
| pytest | Kiểm thử đơn vị (`tests_data/`) |
| 3D Slicer | Kiểm tra trực quan (Day 6) |
| lightning-hydra-template, Hydra, PyTorch Lightning, MONAI | Dành cho Day 5 trở đi, **chưa cài trong `.venv`** (CHƯA XÁC MINH sau 2026-11-14) |
| TCIA NBIA Data Retriever | Tải dữ liệu từ file manifest `.tcia` |

Phần cứng/OS: Windows, PowerShell, GPU NVIDIA RTX 3050 4 GB, driver hỗ trợ CUDA 13.3, không có `nvcc` (không cần để chạy PyTorch). Torch toàn cục hiện là bản CPU (2.15.0+cpu).

## 3. Dữ liệu nguồn: TCIA LIDC-IDRI (Version 4, 2020-09-21)

Trang: https://www.cancerimagingarchive.net/collection/lidc-idri/. Giấy phép CC BY 3.0, **bắt buộc trích dẫn** (DOI 10.7937/K9/TCIA.2015.LO9QL9SX).

| Số liệu | Giá trị | Nguồn xác nhận |
|---|---|---|
| Tổng series | 1.308 (manifest và digest đều khớp) | Đã đối chiếu |
| CT | 1.018 series, 1.010 bệnh nhân, tổng 128,41 GB (thập phân) | Digest |
| DX + CR (X-quang) | 237 + 53 = 290, **phải loại** | Digest |
| Bệnh nhân có 2 series CT | 8: LIDC-IDRI-0132, 0151, 0315, 0332, 0355, 0365, 0442, 0484 | Digest |
| Số ảnh mỗi series CT | 65 đến 764 (trung bình 239,6; trung vị 203,5) | Digest |
| `Annotations Flag` | 918 series = 1,0; 100 series trống. **Ý nghĩa của giá trị trống CHƯA XÁC MINH** | Digest |

Manifest `.tcia`: 6 dòng header (`downloadServerUrl`, `includeAnnotation=true`, `noOfrRetry=4`, `databasketId`, `manifestVersion=3.0`, `ListOfSeriesToDownload=`) rồi mỗi dòng một Series UID. Cột digest dùng trong code: `Patient ID`, `Series Instance UID`, `Modality`, `Image Count`, `File Size`, `Annotations Flag` (đọc sheet `Metadata`).

Ghi chú của TCIA về XML (đọc ở trang bộ dữ liệu): `044.xml` và `191.xml` thiếu thuộc tính đánh giá cho một nodule ≥3 mm; LIDC-IDRI-0396 từng có SOP UID sai (đã sửa 2018); LIDC-IDRI-0510 có `internalStructure` = 5 không hợp lệ; thứ tự bác sĩ trong XML **không nhất quán giữa các ca**. TCIA khuyên dùng `pylidc` hoặc bộ DICOM-LIDC-IDRI-Nodules thay vì tự viết parser. Khả năng `pylidc` chạy với Python 3.12 + NumPy 2.x: **CHƯA XÁC MINH**.

Bản Kaggle PNG (`data/LIDC-IDRI-slices`, nguồn Kaggle `zhangweiled/lidcidri`): chỉ là mẫu xem thử, 77.740 file `.png` theo cấu trúc `LIDC-IDRI-XXXX/nodule-N/images|mask-M/slice-K.png`. Không có DICOM/XML. **Không dùng cho pipeline chính.** Nội dung đầy đủ của link Kaggle CHƯA XÁC MINH.

## 4. Cấu trúc thư mục

```
lightning-hydra-template/          (template ở commit bddbc24, remote origin = repo riêng của người dùng)
  .venv/                           Python 3.12
  configs/ src/ tests/ scripts/    Của template. `tests/conftest.py` import hydra
  data/                            (nên bị .gitignore, CHƯA XÁC MINH bằng git check-ignore)
    manifests/                     manifest đầy đủ, digest xlsx, pilot_*.tcia, LIDC-XML-only.zip
    raw/LIDC-IDRI/lidc_idri/<PatientID>/<study>/<series>/*.dcm   DICOM thô, KHÔNG SỬA
    raw/LIDC-IDRI/metadata/*.csv   File metadata do Data Retriever ghi
    raw/LIDC-XML/                  XML: tcia-lidc-xml/<n>/<n>.xml và 161-resubmitted-correction-3-9-12.xml
    LIDC-IDRI-slices/              Mẫu Kaggle PNG (chỉ để xem thử)
  metadata/                        CSV nguồn sự thật (nên commit)
  reports/figures/                 Ảnh kết quả
  scripts/                         Script xử lý dữ liệu (xem bảng dưới)
  tests_data/                      Test cho script dữ liệu (tách khỏi tests/ của template)
```

Tên file XML là số và **không chứa Patient ID**, nên phải ghép XML với series bằng nội dung bên trong file (Day 2).

| Script / file | Chức năng |
|---|---|
| `scripts/make_pilot_manifest.py` | Lọc CT, chọn N bệnh nhân (10 ID đầu + mọi bệnh nhân >1 series + phần còn lại ngẫu nhiên có seed), ghi manifest và CSV |
| `scripts/verify_pilot_download.py` | Đối chiếu thư mục DICOM với CSV bằng Series UID đọc từ header, ghi `metadata/pilot_100_download_report.csv` |
| `scripts/build_pilot_index.py` | Tạo `metadata/pilot_index.csv` từ báo cáo (chỉ series đạt mọi kiểm tra) |
| `scripts/day1_read_series.py` | Day 1 Module 1: đọc một series bằng SimpleITK |
| `scripts/module3_review.py` | Ảnh ghép lát giữa để xem tay các series cần xem lại (Claude đã đưa, **CHƯA xác nhận đã chạy**) |
| `scripts/make_missing_manifest.py` | Tạo manifest cho series thiếu (hiện không cần) |
| `metadata/pilot_index.csv` | **Nguồn sự thật** cho các bước sau: `patient_id, series_uid, folder, n_files, annotations_flag` |
| Script Module 2 và Module 3 của người dùng | Tên và nội dung **CHƯA XEM** |

## 5. Kế hoạch học và triển khai 7 ngày (rút gọn từ master prompt)

| Day | Nội dung | Sản phẩm |
|---|---|---|
| 1 | Pixel/voxel, DICOM metadata, HU, hình học và volume | DICOM → metadata → HU → volume → hiển thị |
| 2 | Annotation LIDC, contour, PyLIDC/XML, tạo mask | CT + mask khớp, báo cáo phương pháp ground truth |
| 3 | Windowing, normalization, orientation/resampling, crop/pad | Pipeline preprocessing giữ khớp CT-mask |
| 4 | Tổ chức dataset, chia tập theo bệnh nhân, QC | train/val/test CSV, báo cáo QC |
| 5 | PyTorch Dataset, DataLoader, MONAI, DataModule/Hydra | Rút gọn: xuất đúng định dạng đội train yêu cầu và kiểm tra |
| 6 | Postprocessing, khôi phục hình học, xuất NIfTI/NRRD | Xem được trên 3D Slicer |
| 7 | Tích hợp, kiểm thử, báo cáo | Pipeline tái lập có test và báo cáo chất lượng |

Chu trình mỗi module: Explain → Demonstrate → Implement → Execute → Verify → Apply → Check understanding. Không sang module mới khi module hiện tại còn lỗi nghiêm trọng ảnh hưởng dữ liệu.

## 6. Quyết định đã được người dùng xác nhận

| Quyết định | Ghi chú |
|---|---|
| Dữ liệu chính là TCIA LIDC-IDRI (DICOM), xử lý 3D bằng SimpleITK | Thay phương án PNG 2D |
| Làm pilot ~100 bệnh nhân rồi mới chạy toàn bộ | |
| Cách B: tạo manifest bằng code từ digest | |
| Mô hình là nnU-Net, đội khác train; người dùng chỉ làm dữ liệu | |
| Claude viết code và giải thích chi tiết để người dùng đánh giá | |
| Bỏ qua 5 series không tải được (bệnh nhân 0548, 0618, 0952, 0916, 0683) | |
| Chia tập theo Patient ID, cả hai scan của một bệnh nhân cùng một tập | Quy tắc trong master prompt |

## 7. Quy ước và ràng buộc (không tự ý thay đổi)

1. Không giả định bản Kaggle giống TCIA. Không tạo nhãn/mask giả. Không dùng dữ liệu giả thay sản phẩm thật.
2. Không sửa dữ liệu raw (`data/raw`). Mọi đầu ra ghi chỗ khác.
3. Chia tập theo Patient ID; không để cùng bệnh nhân ở nhiều tập; không augmentation trên val/test; không dùng thông tin val/test để fit tham số preprocessing.
4. Bảo toàn Image Geometry; resampling mask dùng nearest-neighbor; kiểm tra khớp ảnh-mask sau mọi biến đổi không gian.
5. Không tự quyết phương pháp consensus của annotation trước khi phân tích; không tự loại vùng nhỏ khi chưa có cơ sở.
6. Cấu hình bằng Hydra, không hard-code đường dẫn trong pipeline cuối (script hiện tại dùng hằng số theo `ROOT`, sẽ chuyển sang config ở Day 5/7).
7. Phân biệt offline preprocessing, online preprocessing, augmentation, postprocessing. Ưu tiên code modular, dễ kiểm thử.
8. "Hoàn thành" cần bằng chứng (số liệu, hình, kết quả kiểm tra), không chỉ "chạy không lỗi".
9. PowerShell, không dùng cú pháp bash. Khi tạo script bằng here-string, dùng ASCII (không dấu) để tránh lỗi mã hóa.
10. Không `pip install hydra` (sai gói; Hydra của template là `hydra-core`).

## 8. Đặc điểm dữ liệu đã quan sát trên pilot (95 bệnh nhân, chưa chắc đúng cho toàn bộ)

- Bốn kiểu mã hóa (Rescale Intercept, BitsStored, PixelRepresentation): (−1024, 12, 0) 34 series; (−1024, 16, 1) 53; (−1000, 12, 0) 4; (0, 16, 1) 10. Sau khi đổi sang HU, đỉnh phổi trung vị quanh −865 đến −875 và đỉnh mô mềm quanh 45 đến 60 ở cả bốn nhóm, nên việc đổi HU nhất quán (theo bản tóm tắt Module 3, 101 series).
- Giá trị padding ngoài vùng quét khác nhau theo máy: −3024, −1024, 62512 (= 65536 − 3024, nghi ngờ tràn số không dấu), hoặc không phát hiện. Nếu cắt cửa sổ mà không xử lý, 62512 sẽ thành giá trị sáng.
- Độ nhiễu vùng đồng nhất khác nhau giữa các nhóm (nhóm intercept 0 thấp hơn); nguyên nhân CHƯA XÁC MINH.
