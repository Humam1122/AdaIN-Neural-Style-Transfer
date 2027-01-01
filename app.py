import gradio as gr
import torch

from pathlib import Path
from torchvision import transforms
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "checkpoints" / "adain_decoder_balanced.pth"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 256

transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=transforms.InterpolationMode.BICUBIC
    ),
    transforms.ToTensor()
])


# ============================================================
# MODEL
# ============================================================

from src.model import AdaINStyleTransfer


def load_model():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    network = AdaINStyleTransfer(pretrained=True).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT, map_location=DEVICE, weights_only=False
    )

    if isinstance(checkpoint, dict):
        state = None

        for key in (
            "decoder_state_dict",
            "decoder",
            "state_dict",
            "model_state_dict"
        ):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state = checkpoint[key]
                break

        if state is None:
            state = checkpoint

        if any(k.startswith("decoder.") for k in state):
            state = {
                k.removeprefix("decoder."): v
                for k, v in state.items()
                if k.startswith("decoder.")
            }

        state = {k.removeprefix("module."): v for k, v in state.items()}

        network.decoder.load_state_dict(state)

    network.eval()
    return network


print("Loading AdaIN model...")
model = load_model()
print(f"Model loaded successfully on {DEVICE}.")


# ============================================================
# IMAGE GENERATION
# ============================================================

def generate(content, style, alpha):

    if content is None:
        raise gr.Error("Please upload a content image first.")

    if style is None:
        raise gr.Error("Please upload a style reference first.")

    content_tensor = transform(content.convert("RGB")).unsqueeze(0).to(DEVICE)
    style_tensor = transform(style.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        result = model(content_tensor, style_tensor, alpha=float(alpha))

    result = result.squeeze(0).cpu().clamp(0, 1)
    result_image = transforms.ToPILImage()(result)

    output_path = OUTPUT_DIR / "adain_generated.png"
    result_image.save(output_path)

    return result_image, str(output_path)


# ============================================================
# DESIGN
# ============================================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@700&display=swap');

/* One light palette, even when the browser is in dark mode */
:root, .dark, .gradio-container, .dark .gradio-container {
    color-scheme: light;
    --body-background-fill: #f5f7ff;
    --background-fill-primary: #ffffff;
    --background-fill-secondary: #ffffff;
    --block-background-fill: #ffffff;
    --panel-background-fill: #ffffff;
    --input-background-fill: #ffffff;
    --block-label-background-fill: #ffffff;
    --block-title-background-fill: transparent;
    --body-text-color: #111631;
    --body-text-color-subdued: #444c6b;
    --block-label-text-color: #111631;
    --block-title-text-color: #111631;
    --block-info-text-color: #444c6b;
    --border-color-primary: #d9def0;
    --block-border-color: #d9def0;
    --color-accent: #3346e8;
    --color-accent-soft: #e9ecff;
    --slider-color: #3346e8;
    --button-secondary-background-fill: #ffffff;
    --button-secondary-text-color: #111631;
    --table-odd-background-fill: #ffffff;
    --table-even-background-fill: #f5f7ff;
}

body, .gradio-container {
    background: #f5f7ff !important;
    color: #111631 !important;
    font-family: 'Inter', sans-serif !important;
}

.gradio-container main {
    max-width: 1320px !important;
    margin: auto !important;
    padding: 0 24px 32px !important;
}

footer { display: none !important; }

#hero {
    margin: 20px 0 8px;
    padding: 30px 32px;
    border-radius: 18px;
    background: #111631;
}
#hero div, #hero h1, #hero p { color: #ffffff !important; }
#hero .brand {
    font: 700 18px 'Space Grotesk', sans-serif;
    margin-bottom: 22px;
}
#hero .brand i {
    display: inline-block;
    width: 14px;
    height: 14px;
    margin-right: 9px;
    border-radius: 4px;
    background: #ff6b57;
}
#hero h1 {
    font: 700 clamp(28px, 4vw, 44px)/1.15 'Space Grotesk', sans-serif;
    margin: 0 0 8px;
}
#hero p { font-size: 15px; margin: 0; }

#workspace { gap: 20px !important; align-items: flex-start !important; }

.panel {
    background: #ffffff !important;
    border: 1px solid #d9def0 !important;
    border-radius: 16px !important;
    padding: 18px !important;
}
.panel .styler, .panel .form, .panel .block {
    background: #ffffff !important;
}
.panel .styler { gap: 14px !important; }

.section-title {
    font: 700 18px 'Space Grotesk', sans-serif;
    color: #111631;
}

/* Upload and result boxes: white with dark text */
#content-upload, #style-upload {
    border: 2px dashed #aab4ee !important;
    border-radius: 12px !important;
}
#result-preview {
    border: 1px solid #d9def0 !important;
    border-radius: 12px !important;
}
#content-upload *, #style-upload *, #result-preview * {
    color: #111631 !important;
}
#content-upload .image-container, #content-upload button,
#style-upload .image-container, #style-upload button,
#result-preview .image-container {
    background-color: #ffffff !important;
}
#content-upload img, #style-upload img, #result-preview img {
    object-fit: contain !important;
}

#generate-btn {
    min-height: 52px !important;
    border: none !important;
    border-radius: 10px !important;
    background: #3346e8 !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
#generate-btn:hover { background: #2433bd !important; }
#generate-btn:focus-visible {
    outline: 3px solid #ff6b57 !important;
    outline-offset: 2px;
}

@media (max-width: 900px) {
    #workspace { flex-direction: column !important; }
    #workspace > .column { width: 100% !important; }
}
"""


# ============================================================
# FRONTEND
# ============================================================

with gr.Blocks(
    title="Inkshift",
    theme=gr.themes.Base(primary_hue="indigo", neutral_hue="slate"),
    css=CSS,
    fill_width=True
) as demo:

    gr.HTML("""
    <div id="hero">
        <div class="brand"><i></i>Inkshift</div>
        <h1>Repaint your photo in any art style</h1>
        <p>Add a photograph and an artwork, then choose how strong the style should be.</p>
    </div>
    """)

    with gr.Row(elem_id="workspace"):

        with gr.Column(scale=4, elem_classes=["column"]):
            with gr.Group(elem_classes=["panel"]):

                gr.HTML('<div class="section-title">Your images</div>')

                content_input = gr.Image(
                    type="pil",
                    label="Photograph",
                    height=220,
                    elem_id="content-upload"
                )

                style_input = gr.Image(
                    type="pil",
                    label="Style artwork",
                    height=220,
                    elem_id="style-upload"
                )

                alpha_slider = gr.Slider(
                    minimum=0,
                    maximum=1,
                    value=1,
                    step=0.05,
                    label="Style strength",
                    info="0 keeps the photo's look, 1 applies the full style."
                )

                generate_button = gr.Button(
                    "Generate artwork",
                    variant="primary",
                    elem_id="generate-btn"
                )

        with gr.Column(scale=7, elem_classes=["column"]):
            with gr.Group(elem_classes=["panel"]):

                gr.HTML('<div class="section-title">Result</div>')

                result_image = gr.Image(
                    label="Generated artwork",
                    type="pil",
                    height=520,
                    interactive=False,
                    elem_id="result-preview"
                )

                download_file = gr.File(label="Download")

    generate_button.click(
        fn=generate,
        inputs=[content_input, style_input, alpha_slider],
        outputs=[result_image, download_file]
    )


# ============================================================
# LAUNCH
# ============================================================

if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True
    )