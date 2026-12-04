# Phân loại ảnh mô bệnh học tuyến vú với BreakHis

[![Kiểm thử](https://github.com/nguyenchaunhutcan/ChanDoanBenhUngThuVu/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenchaunhutcan/ChanDoanBenhUngThuVu/actions/workflows/ci.yml) [![Giấy phép MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Pipeline PyTorch để huấn luyện, đánh giá và trực quan hóa dự đoán trên ảnh nhuộm H&E của bộ dữ liệu BreakHis. Dự án phục vụ học tập và nghiên cứu mô bệnh học số.

| Thành phần | Hỗ trợ |
| --- | --- |
| Bài toán | Phân loại lành tính / ác tính hoặc 8 phân nhóm mô bệnh học |
| Mô hình | ResNet-50, EfficientNet-B3, Swin-Tiny |
| Dữ liệu | Ảnh ở 40×, 100×, 200× và 400×. Chia train, validation và test theo bệnh nhân |
| Tiền xử lý | Chuẩn hóa màu nhuộm Macenko tùy chọn và suy luận từ ba vùng cắt |
| Đánh giá | Chỉ số theo ảnh, theo bệnh nhân và theo độ phóng đại. Có thể gộp dự đoán từ các mô hình riêng cho từng độ phóng đại |
| Demo | Gradio hiển thị xác suất theo lớp và vùng ảnh đóng góp vào dự đoán qua Grad-CAM |

## Cài đặt

Dùng Python 3.11. Có thể chạy trên CPU. GPU tương thích CUDA giúp rút ngắn thời gian huấn luyện.

~~~bash
git clone https://github.com/nguyenchaunhutcan/ChanDoanBenhUngThuVu.git
cd ChanDoanBenhUngThuVu
python -m venv .venv
~~~

Kích hoạt môi trường bằng `.\.venv\Scripts\Activate.ps1` trên PowerShell hoặc `source .venv/bin/activate` trên macOS/Linux. Với GPU, chọn bản PyTorch và torchvision tương thích với máy. [Hướng dẫn cài PyTorch](https://pytorch.org/get-started/locally/)

~~~bash
python -m pip install -r requirements.txt
~~~

## Huấn luyện và chạy demo

**1. Chuẩn bị dữ liệu.** Tải BreakHis từ UFPR rồi giải nén vào `data/BreaKHis_v1/`. Giữ nguyên tên tệp ảnh để chương trình đọc nhãn, mã bệnh nhân và độ phóng đại. [Trang dữ liệu BreakHis](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/)

**2. Huấn luyện mô hình 8 lớp.** Lệnh dưới đây dùng cả bốn độ phóng đại và chọn checkpoint theo macro-F1 trên tập validation. Đổi `--task subtype` thành `--task binary` để huấn luyện mô hình hai lớp.

~~~bash
python -m src.train --data-root data/BreaKHis_v1 --out models/resnet50_subtype --backbone resnet50 --task subtype --selection-metric macro_f1 --epochs 30 --batch-size 16 --num-workers 0
~~~

**3. Đánh giá và mở demo.** Đầu ra huấn luyện gồm `best.pt` để suy luận và `last.pt` để tiếp tục huấn luyện bằng `--resume`.

~~~bash
python -m src.evaluate --ckpt models/resnet50_subtype/best.pt --split test --out results/resnet50_subtype
python app.py --ckpt models/resnet50_subtype/best.pt
~~~

Mở địa chỉ Gradio in trong terminal. Để lưu ảnh Grad-CAM từ dòng lệnh, dùng `python -m src.gradcam --help`. Xem tùy chọn gộp mô hình theo độ phóng đại với `python -m src.multi_mag_fusion --help`.

## Cấu trúc mã nguồn

| Đường dẫn | Vai trò |
| --- | --- |
| [src/dataset.py](src/dataset.py) | Đọc tên tệp, gán nhãn và chia tập theo bệnh nhân |
| [src/transforms.py](src/transforms.py), [src/stain_norm.py](src/stain_norm.py) | Biến đổi ảnh và chuẩn hóa màu nhuộm |
| [src/models.py](src/models.py), [src/train.py](src/train.py) | Kiến trúc mô hình, huấn luyện và checkpoint |
| [src/evaluate.py](src/evaluate.py), [src/multi_mag_fusion.py](src/multi_mag_fusion.py) | Đánh giá và gộp dự đoán |
| [app.py](app.py), [src/gradcam.py](src/gradcam.py) | Demo Gradio và trực quan hóa Grad-CAM |
| [tests/](tests/) | Kiểm thử với dữ liệu tổng hợp |

## Kiểm thử

GitHub Actions chạy bộ kiểm thử trên Python 3.11. Có thể chạy lệnh tương tự tại máy với môi trường đã cài đặt.

~~~bash
python -m unittest discover -s tests -v
~~~

## Nguồn và giấy phép

Mã nguồn phát triển từ [BreakHis Multi-Magnification Breast Cancer Classifier](https://github.com/nurnabi-boop/BreakHis-MultiMagnification-BreastCancer-Classifier) của Nur Nabi Rahman và được phân phối theo [giấy phép MIT](LICENSE). Dữ liệu BreakHis tuân theo điều khoản riêng của UFPR.
