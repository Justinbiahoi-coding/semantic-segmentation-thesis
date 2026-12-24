"""Web demo Gradio cho 3 model phân đoạn ngữ nghĩa (thesis B3).
Deploy trên Hugging Face Spaces (Gradio SDK, hardware ZeroGPU).
Tab 3 dùng SAM3 (Meta, 11/2025) - model mới hỗ trợ segmentation trực tiếp theo text
concept prompt (vd "person", "bicycle"), không cần ghép thêm classifier như SAM1/SAM2.
"""
import spaces  # ZeroGPU: phải import trước torch
import torch
import torch.nn.functional as F
import numpy as np
import gradio as gr
from PIL import Image
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation, Sam3Model, Sam3Processor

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

# --- SAM3: segmentation theo text concept prompt, không cần classifier riêng ---
SAM3_NAME = "facebook/sam3"
sam3_model = Sam3Model.from_pretrained(SAM3_NAME).to(dev)
sam3_proc = Sam3Processor.from_pretrained(SAM3_NAME)

# Concept tiếng Anh để dò theo 21 lớp VOC (SAM3 nhận noun phrase tiếng Anh).
SAM3_CONCEPTS = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "boat",
                 "bird", "cat", "dog", "horse", "sheep", "cow", "bottle", "chair", "sofa",
                 "dining table", "potted plant", "tv monitor"]
SAM3_THRESHOLD = 0.5  # ngưỡng confidence để giữ lại 1 object


@spaces.GPU
def run_sam3(img):
    if img is None:
        return None, "Chưa chọn ảnh."
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    w_, h_ = img.size
    if min(w_, h_) < 32 or max(w_, h_) / min(w_, h_) > 4:
        return None, "Ảnh không hợp lệ: kích thước quá nhỏ hoặc tỉ lệ cạnh quá lệch."

    img_inputs = sam3_proc(images=img, return_tensors="pt").to(dev)
    with torch.no_grad():
        vision_embeds = sam3_model.get_vision_features(pixel_values=img_inputs.pixel_values)

    overlay = np.array(img).copy().astype(float)
    rng = np.random.default_rng(0)
    found = []
    for concept in SAM3_CONCEPTS:
        text_inputs = sam3_proc(text=concept, return_tensors="pt").to(dev)
        with torch.no_grad():
            outputs = sam3_model(vision_embeds=vision_embeds, **text_inputs)
        results = sam3_proc.post_process_instance_segmentation(
            outputs, threshold=SAM3_THRESHOLD, mask_threshold=0.5,
            target_sizes=img_inputs.get("original_sizes").tolist(),
        )[0]
        if len(results["masks"]) == 0:
            continue
        color = rng.integers(50, 255, 3).astype(float)
        for mask, score in zip(results["masks"], results["scores"]):
            mask_np = mask.squeeze().cpu().numpy().astype(bool)
            overlay[mask_np] = overlay[mask_np] * 0.4 + color * 0.6
            found.append(f"{concept} ({score.item():.0%})")

    info = "**SAM3 nhận diện:** " + (", ".join(found) if found else "không tìm thấy vật thể nào khớp 21 lớp VOC")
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
        và **SAM3** (Meta, 11/2025 — segmentation trực tiếp theo text concept prompt).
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

    with gr.Tab("🟣 SAM3 (concept prompt)"):
        gr.Markdown(
            "SAM3 dò tìm trực tiếp theo 21 concept tiếng Anh (person, bicycle, car...) — "
            "một model duy nhất vừa tách vùng vừa gán nhãn, không cần ghép thêm classifier."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp2 = gr.Image(type="pil", label="📷 Ảnh đầu vào", height=320)
                btn2 = gr.Button("🚀 Dò tìm theo concept", variant="primary", size="lg")
            with gr.Column(scale=2):
                out2a = gr.Image(label="SAM3 overlay")
                info2 = gr.Markdown()
        btn2.click(run_sam3, inputs=inp2, outputs=[out2a, info2])

    gr.Markdown("---\n*Đồ án tốt nghiệp — Phân đoạn ngữ nghĩa trong Robotics*")

if __name__ == "__main__":
    demo.launch(show_error=True)  # TODO: debug SAM3, remove before final submission
