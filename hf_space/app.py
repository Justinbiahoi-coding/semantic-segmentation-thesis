"""Web demo Gradio cho 3 model phân đoạn ngữ nghĩa (thesis B3).
Deploy trên Hugging Face Spaces (Gradio SDK, hardware ZeroGPU).
Tab 3 (SAM + CLIP): SAM tự nó không gán được tên lớp (instance segmentation thuần),
nên ghép thêm CLIP làm classifier zero-shot cho từng vùng SAM tách ra -> gần giống "Grounded SAM".
"""
import os
import urllib.request

import spaces  # ZeroGPU: phải import trước torch
import torch
import torch.nn.functional as F
import numpy as np
import gradio as gr
from PIL import Image
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation, CLIPModel, CLIPProcessor
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# Chặn decompression bomb: app public trên internet, ảnh upload có thể giả mạo
# kích thước giải nén cực lớn để làm tràn RAM. Giới hạn số pixel tối đa khi mở ảnh.
Image.MAX_IMAGE_PIXELS = 20_000_000  # ~20MP, đủ cho ảnh thường

# Space này chạy hardware ZeroGPU: GPU chỉ thực sự gắn vào trong lúc hàm
# @spaces.GPU chạy, nhưng .to("cuda") ở ngoài (module-level) vẫn hợp lệ nhờ spaces patch torch.
dev = "cuda"
MAX_SIDE = 1024  # cạnh dài nhất cho phép đưa vào model, tránh ảnh khổng lồ làm nghẽn CPU free tier

# --- DeepLabV3 ---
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

# --- SegFormer-B0 ---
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

# --- SAM (tách vùng, không biết tên lớp) + CLIP (gán nhãn zero-shot) ---
SAM_CKPT = "sam_vit_b.pth"
if not os.path.exists(SAM_CKPT):
    urllib.request.urlretrieve(
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth", SAM_CKPT)
sam = sam_model_registry["vit_b"](checkpoint=SAM_CKPT).to(dev)
mask_gen = SamAutomaticMaskGenerator(sam, points_per_side=16)

CLIP_NAME = "openai/clip-vit-base-patch32"
clip_proc = CLIPProcessor.from_pretrained(CLIP_NAME)
clip_model = CLIPModel.from_pretrained(CLIP_NAME).to(dev)

# Nhãn tiếng Anh để CLIP phân loại (CLIP được train chủ yếu trên text tiếng Anh).
CLIP_LABELS = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
               "chair", "cow", "dining table", "dog", "horse", "motorbike", "person", "potted plant",
               "sheep", "sofa", "train", "tv monitor"]
MAX_MASKS = 12       # chỉ phân loại N vùng lớn nhất -> demo nhanh hơn
MIN_CONF = 0.3        # bỏ qua vùng CLIP không chắc chắn

@torch.no_grad()
def classify_crop(crop):
    inputs = clip_proc(text=[f"a photo of a {c}" for c in CLIP_LABELS],
                        images=crop, return_tensors="pt", padding=True).to(dev)
    probs = clip_model(**inputs).logits_per_image.softmax(dim=1)[0]
    idx = probs.argmax().item()
    return CLIP_LABELS[idx], probs[idx].item()


@spaces.GPU
def run_sam_clip(img):
    if img is None:
        return None, "Chưa chọn ảnh."
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    w_, h_ = img.size
    if min(w_, h_) < 32 or max(w_, h_) / min(w_, h_) > 4:
        return None, "Ảnh không hợp lệ: kích thước quá nhỏ hoặc tỉ lệ cạnh quá lệch."

    img_np = np.array(img)
    masks = sorted(mask_gen.generate(img_np), key=lambda m: m["area"], reverse=True)[:MAX_MASKS]

    overlay = img_np.copy().astype(float)
    rng = np.random.default_rng(0)
    found = []
    for m in masks:
        ys, xs = np.where(m["segmentation"])
        if len(xs) == 0:
            continue
        crop = img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        label, conf = classify_crop(crop)
        if conf < MIN_CONF:
            continue
        color = rng.integers(50, 255, 3).astype(float)
        overlay[m["segmentation"]] = overlay[m["segmentation"]] * 0.4 + color * 0.6
        found.append(f"{label} ({conf:.0%})")

    info = "**SAM + CLIP nhận diện:** " + (", ".join(found) if found else "không có vùng nào đủ tin cậy")
    return overlay.astype(np.uint8), info


# --- bảng màu VOC ---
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


@spaces.GPU
def predict(img):
    if img is None:
        return None, None, "Chưa chọn ảnh."
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))  # thu nhỏ trước khi vào model, chặn ảnh quá lớn
    w_, h_ = img.size
    # DeepLabV3 resize theo cạnh ngắn (520px) rồi giữ tỉ lệ -> ảnh tỉ lệ cực đoan (vd 1024x1)
    # sau thumbnail vẫn khiến cạnh dài bị phóng to lại. Chặn luôn tỉ lệ cạnh bất thường.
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


THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="emerald", neutral_hue="slate")

with gr.Blocks(theme=THEME, title="Semantic Segmentation Demo") as demo:
    gr.Markdown(
        """
        # 🧩 Semantic Segmentation — Thesis B3
        So sánh các hướng tiếp cận phân đoạn ngữ nghĩa: **CNN** (DeepLabV3), **Transformer** (SegFormer-B0),
        và **tách vùng + gán nhãn zero-shot** (SAM + CLIP).
        """
    )

    with gr.Tab("🔵 CNN vs Transformer"):
        gr.Markdown("Upload ảnh để so sánh cách DeepLabV3 (CNN) và SegFormer-B0 (Transformer) phân đoạn cùng một bức ảnh.")
        with gr.Row():
            with gr.Column(scale=1):
                inp1 = gr.Image(type="pil", label="📷 Ảnh đầu vào", height=320)
                btn1 = gr.Button("🚀 Chạy phân đoạn", variant="primary", size="lg")
            with gr.Column(scale=2):
                with gr.Row():
                    out1a = gr.Image(label="DeepLabV3 · CNN · VOC 21 lớp")
                    out1b = gr.Image(label="SegFormer-B0 · Transformer · ADE20K 150 lớp")
                info1 = gr.Markdown()
        btn1.click(predict, inputs=inp1, outputs=[out1a, out1b, info1])

    with gr.Tab("🟢 SAM + CLIP (zero-shot)"):
        gr.Markdown(
            "SAM tách vùng tự động (không biết tên lớp) → CLIP gán nhãn zero-shot theo 21 lớp VOC cho từng vùng. "
            "Chậm hơn tab trên vì SAM khá nặng."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp2 = gr.Image(type="pil", label="📷 Ảnh đầu vào", height=320)
                btn2 = gr.Button("🚀 Tách vùng + gán nhãn", variant="primary", size="lg")
            with gr.Column(scale=2):
                out2a = gr.Image(label="SAM + CLIP overlay")
                info2 = gr.Markdown()
        btn2.click(run_sam_clip, inputs=inp2, outputs=[out2a, info2])

    gr.Markdown("---\n*Đồ án tốt nghiệp — Phân đoạn ngữ nghĩa trong Robotics*")

if __name__ == "__main__":
    demo.launch()
