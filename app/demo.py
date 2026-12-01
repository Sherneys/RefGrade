"""Live demo: upload a photo and a reference, get sliders, the edited photo
and a Lightroom preset.

    uv run python app/demo.py            # then open http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from refgrade import sliders as S
from refgrade.api import METHOD_LABELS, grade, pick_device
from refgrade.color import srgb_to_linear
from refgrade.io import pil_to_srgb, to_uint8
from refgrade.model import load_model
from refgrade.preprocess import pyramid_downsample
from refgrade.xmp import save_xmp

MAX_SIDE = 2048  # keep the demo responsive on large uploads


def build(checkpoint: Path, device: torch.device) -> gr.Blocks:
    model = load_model(checkpoint, device) if checkpoint.exists() else None
    choices = [(label, key) for key, label in METHOD_LABELS.items() if model is not None or key not in ("m2", "a2")]

    def run(source: Image.Image | None, reference: Image.Image | None, method: str):
        if source is None or reference is None:
            raise gr.Error("Upload both a photo and a reference image.")
        src = pyramid_downsample(srgb_to_linear(pil_to_srgb(source)), MAX_SIDE)
        ref = pyramid_downsample(pil_to_srgb(reference), MAX_SIDE)
        result = grade(src, ref, method, model=model, device=device)
        status = f"**{METHOD_LABELS[method]}** - {result.seconds:.2f} s"
        if result.theta is None:
            note = status + "\n\nReinhard transfers pixels only, so there are no slider values or preset to show."
            return to_uint8(result.image), [], None, note
        table = [[S.label(name), value] for name, value in S.to_lightroom(result.theta).items() if value != 0]
        preset = save_xmp(result.theta, Path(tempfile.mkdtemp()) / "RefGrade.xmp", name="RefGrade")
        return to_uint8(result.image), table or [["(no change)", 0]], str(preset), status

    with gr.Blocks(title="RefGrade") as demo:
        gr.Markdown("# RefGrade\nRecover the photo-editing sliders behind a look, from a reference image of any scene.")
        with gr.Row():
            source = gr.Image(label="Your photo", type="pil", height=320)
            reference = gr.Image(label="Reference (the look you want)", type="pil", height=320)
        method = gr.Radio(choices, value="m1", label="Estimator")
        if model is None:
            gr.Markdown(f"_M2 and the hybrid appear here once trained weights exist at `{checkpoint}`._")
        button = gr.Button("Match the look", variant="primary")
        status = gr.Markdown()
        with gr.Row():
            edited = gr.Image(label="Edited photo", height=420)
            with gr.Column():
                sliders = gr.Dataframe(headers=["Slider", "Lightroom value"], label="Recovered sliders (non-zero)", interactive=False)
                preset = gr.File(label="Lightroom preset (.xmp)")
        button.click(run, [source, reference, method], [edited, sliders, preset, status])
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/m2_full/best.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build(Path(args.checkpoint), pick_device(args.device)).launch(server_name="127.0.0.1", server_port=args.port)
