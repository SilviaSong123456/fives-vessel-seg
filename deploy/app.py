"""Gradio demo: upload a colour fundus photo, get the vessel overlay, the binary mask and the latency.

    python app.py                      # http://localhost:7860
    ORT_PROVIDER=CUDAExecutionProvider python app.py
    GRADIO_SHARE=1 python app.py       # public *.gradio.live link (e.g. from Colab)
For research demonstration only - not a medical device.
"""
from __future__ import annotations

import os

import gradio as gr
import numpy as np

from infer import VesselSegmenter, overlay

provider = os.getenv("ORT_PROVIDER", "CPUExecutionProvider")
seg = VesselSegmenter(providers=[provider, "CPUExecutionProvider"] if provider != "CPUExecutionProvider" else None)


def run(image, use_tta):
    if image is None:
        return None, None, "请先上传一张眼底图"
    seg.use_tta = bool(use_tta)
    rgb = image[..., :3].astype(np.uint8)                 # gradio gives (H, W, 3) RGB uint8
    mask, _, sec = seg.predict(rgb)
    info = (f"推理耗时 {sec:.2f} s | 输入 {rgb.shape[1]}×{rgb.shape[0]} | {seg.provider} | "
            f"镜像 TTA {'开' if seg.use_tta else '关'}")
    return overlay(rgb, mask), mask * 255, info


with gr.Blocks(title="FIVES 视网膜血管分割") as demo:
    gr.Markdown("## FIVES 视网膜血管分割（nnU-Net v2 → ONNX Runtime）\n"
                "上传一张彩色眼底照片（建议 2048×2048，FIVES 格式）。**仅供研究演示，不可用于临床诊断。**")
    with gr.Row():
        inp = gr.Image(type="numpy", label="眼底图")
        with gr.Column():
            tta = gr.Checkbox(value=True, label="镜像 TTA（与 README 中 Dice 0.908 的设置一致；关闭约快 4 倍）")
            btn = gr.Button("分割", variant="primary")
            info = gr.Textbox(label="信息")
    with gr.Row():
        out_ov = gr.Image(label="血管叠加图（绿色）")
        out_mask = gr.Image(label="血管 mask")
    btn.click(run, [inp, tta], [out_ov, out_mask, info])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)),
                share=os.getenv("GRADIO_SHARE") == "1")
