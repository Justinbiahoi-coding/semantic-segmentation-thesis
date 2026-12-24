"""Web demo Gradio cho 2 model phân đoạn ngữ nghĩa đã dùng trong B3_inference.ipynb.
Chạy: python3 app_gradio.py  ->  mở link http://127.0.0.1:7860
SAM không đưa vào vì không gán được tên lớp (đã quyết định ngoài phạm vi, xem notebook Cell 6).
"""
import torch
import torch.nn.functional as F
import numpy as np
import gradio as gr
from PIL import Image
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

# Chặn decompression bomb nếu app này được share công khai (share=True / deploy).
Image.MAX_IMAGE_PIXELS = 20_000_000  # ~20MP

dev = "cuda" if torch.cuda.is_available() else "cpu"
MAX_SIDE = 1024  # cạnh dài nhất cho phép đưa vào model

# --- DeepLabV3 (giống hệt notebook Cell 3) ---
w = DeepLabV3_ResNet50_Weights.DEFAULT
deeplab = deeplabv3_resnet50(weights=w).eval().to(dev)
prep = w.transforms()

@torch.no_grad()
def run_deeplab(img):
    x = prep(img).unsqueeze(0).to(dev)
    lo = deeplab(x)["out"]
    lo = F.interpolate(lo, img.size[::-1], mode="bilinear")
    return lo.argmax(1)[0].cpu().numpy()

VOC_NAMES = ["nền", "máy bay", "xe đạp", "chim", "thuyền", "chai", "xe buýt", "ô tô", "mèo", "ghế", "bò",
             "bàn ăn", "chó", "ngựa", "xe máy", "người", "cây cảnh", "cừu", "sofa", "tàu hỏa", "tivi"]

# --- SegFormer-B0 (giống hệt notebook Cell "tùy chọn") ---
SEG = "nvidia/segformer-b0-finetuned-ade-512-512"
seg_proc = SegformerImageProcessor.from_pretrained(SEG)
segformer = SegformerForSemanticSegmentation.from_pretrained(SEG).eval().to(dev)
ade = segformer.config.id2label

@torch.no_grad()
def run_segformer(img):
    x = seg_proc(images=img, return_tensors="pt").to(dev)
    lo = segformer(**x).logits
    lo = F.interpolate(lo, img.size[::-1], mode="bilinear")
    return lo.argmax(1)[0].cpu().numpy()

# --- bảng màu (giống hệt notebook Cell 4) ---
def cmap(n=256):
    c = np.zeros((n, 3), np.uint8)
    for i in range(n):
        r = g = b = 0
        k = i
        for j in range(8):
            r |= ((k >> 0) & 1) << (7 - j)
            g |= ((k >> 1) & 1) << (7 - j)
            b |= ((k >> 2) & 1) << (7 - j)
            k >>= 3
        c[i] = (r, g, b)
    return c
CM = cmap()


def predict(img):
    if img is None:
        return None, None, "Chưa chọn ảnh."
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    w_, h_ = img.size
    if min(w_, h_) < 32 or max(w_, h_) / min(w_, h_) > 4:
        return None, None, "Ảnh không hợp lệ: kích thước quá nhỏ hoặc tỉ lệ cạnh quá lệch."
    d = run_deeplab(img)
    s = run_segformer(img)

    deeplab_classes = ", ".join(VOC_NAMES[k] for k in np.unique(d))
    top5 = np.bincount(s.ravel(), minlength=150).argsort()[::-1][:5]
    segformer_classes = ", ".join(ade[k] for k in top5)

    info = (f"**DeepLabV3 (VOC, 21 lớp) thấy:** {deeplab_classes}\n\n"
            f"**SegFormer-B0 (ADE20K, 150 lớp) — 5 lớp chiếm nhiều pixel nhất:** {segformer_classes}")
    return CM[d], CM[s], info


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Ảnh đầu vào"),
    outputs=[
        gr.Image(label="DeepLabV3 (VOC)"),
        gr.Image(label="SegFormer-B0 (ADE20K)"),
        gr.Markdown(label="Các lớp nhận diện được"),
    ],
    title="So sánh Semantic Segmentation: DeepLabV3 vs SegFormer-B0",
    description="Upload 1 ảnh để xem kết quả phân đoạn của 2 model. Chạy trên " + dev.upper() + ".",
)

if __name__ == "__main__":
    demo.launch()
