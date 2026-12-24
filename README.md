# Semantic Segmentation — So sánh CNN, Transformer và SAM

Đồ án tốt nghiệp (Robotics): phân đoạn ngữ nghĩa (semantic segmentation) ảnh, so sánh ba hướng tiếp cận kiến trúc khác nhau và đánh giá khả năng triển khai trên thiết bị nhúng.

**Demo trực tuyến:** https://huggingface.co/spaces/abcdgcc/semantic-seg-demo
**Lab report chi tiết (tiếng Anh, có ảnh + GIF demo):** [docs/LAB_REPORT.md](docs/LAB_REPORT.md)

## Bối cảnh

Phản hồi của mentor yêu cầu bổ sung vào đề tài phân đoạn ngữ nghĩa (vốn đã cài đặt DeepLabV3):

1. Thử nghiệm kiến trúc ViT (Vision Transformer)
2. Thử nghiệm SAM / SAM2 cho cùng bài toán
3. Phân tích khả năng triển khai trên thiết bị nhúng

Repo này cài đặt và so sánh 3 mô hình để trả lời các yêu cầu trên.

## Bài toán & tập dữ liệu

- **Pascal VOC 2012**, 21 lớp (background + 20 lớp vật thể), tập val 1449 ảnh
- Metric: **mIoU** (mean Intersection over Union) và **pixel accuracy**
- Nhãn 255 (viền giữa các vật thể) bị bỏ qua khi tính mIoU

## Ba mô hình so sánh

| Model | Kiến trúc | Tham số/Kích thước | mIoU | Biết tên lớp? |
|---|---|---|---|---|
| **DeepLabV3** (ResNet50) | CNN + ASPP (atrous conv đa tỉ lệ) | ~160 MB | ~0.75–0.78 (VOC) | ✅ |
| **SegFormer-B0** | Transformer (Mix Transformer encoder + MLP decoder) | ~15 MB | ~0.80+ (ADE20K, định tính) | ✅ |
| **SAM (ViT-B) + CLIP** | ViT encoder (tách vùng) + CLIP (gán nhãn zero-shot) | ~375 MB + ~600 MB | — (instance segmentation, không mIoU trực tiếp) | ✅ (qua CLIP) |

### Nhận xét chính

- **DeepLabV3 (CNN):** receptive field cục bộ, ASPP mở rộng tầm nhìn bằng dilated convolution ở nhiều scale cố định (6/12/18) — nhưng vẫn giới hạn, dễ bỏ sót vật thể nhỏ/bất thường và nhòe viền.
- **SegFormer (Transformer):** self-attention cho mỗi patch nhìn toàn ảnh ngay từ đầu — hiểu ngữ cảnh tốt hơn, nhẹ hơn 10 lần so với DeepLabV3 mà vẫn chính xác hơn.
- **SAM:** tách vùng (instance segmentation) cực chính xác nhưng **không tự gán được tên lớp** — phải ghép thêm classifier (ở đây dùng CLIP, zero-shot) mới dùng được cho semantic segmentation. Đây là điểm khác biệt quan trọng cần làm rõ khi so sánh với 2 model trên.
- *(Đang xem xét nâng cấp lên **SAM3** — model mới nhất của Meta (11/2025) hỗ trợ segmentation theo text prompt trực tiếp, không cần ghép CLIP. Yêu cầu truy cập gated model trên HuggingFace.)*

## Phân tích triển khai thiết bị nhúng

| Model | Kích thước | Raspberry Pi 4 (CPU) | Jetson Nano | Jetson Orin/Xavier |
|---|---|---|---|---|
| DeepLabV3-R50 | ~160 MB | ~8 s/ảnh (không khả thi) | ~0.5 s/ảnh | ~0.1 s/ảnh |
| SegFormer-B0 | ~15 MB | ~2 s/ảnh | ~0.2 s/ảnh | ~0.05 s/ảnh |
| SAM ViT-B | ~375 MB | Không khả thi | ~3 s/ảnh | ~0.5 s/ảnh |

**Kết luận:** SegFormer-B0 là lựa chọn tối ưu cho triển khai thời gian thực trên robot (Jetson Nano, ~10 FPS khả thi với TensorRT). SAM quá nặng cho thiết bị nhúng, phù hợp hơn với server/cloud.

## Cấu trúc project

```
.
├── B3_inference.ipynb   # Notebook chính: load model, chạy inference, tính mIoU, demo SAM
├── B3_unet_voc.ipynb    # Thử nghiệm U-Net (phụ)
├── app_gradio.py        # Web demo chạy local (DeepLabV3 + SegFormer), CPU
└── hf_space/            # Source code deploy lên Hugging Face Spaces (ZeroGPU)
    ├── app.py
    ├── requirements.txt
    └── README.md         # Metadata cho HF Spaces
```

## Chạy thử local

```bash
cd hf_space  # hoặc dùng app_gradio.py ở thư mục gốc
pip install -r requirements.txt
python3 app.py
```

Mở `http://127.0.0.1:7860`.

> Lưu ý: `hf_space/app.py` được viết cho hardware ZeroGPU của HF Spaces (gọi `.to("cuda")` ngay khi import) — chạy local cần máy có GPU, hoặc dùng `app_gradio.py` (bản tương đương chạy CPU) để test trên máy không có GPU.

## Deploy

App được deploy trên **Hugging Face Spaces** (hardware ZeroGPU — miễn phí, có GPU A10G theo yêu cầu) tại:
👉 https://huggingface.co/spaces/abcdgcc/semantic-seg-demo

Deploy bằng Hugging Face CLI (`hf upload`), không qua git push, để tránh phải cấu hình git credential riêng.

## Giấy phép

Mã nguồn trong repo này dùng cho mục đích học thuật (đồ án tốt nghiệp). Các model pretrained (DeepLabV3, SegFormer, SAM, CLIP) giữ nguyên giấy phép gốc của tác giả.
