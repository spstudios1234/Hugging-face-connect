import os
import tempfile
import time

import gradio as gr
import spaces
import torch
from gradio_client import Client, handle_file

TRELLIS_SPACE = "microsoft/TRELLIS.2"


def format_bytes(value):
    if value is None:
        return "Not reported"
    return f"{value / (1024 ** 3):.2f} GB"


@spaces.GPU(duration=30)
def run_gpu_test():
    if not torch.cuda.is_available():
        return "## GPU unavailable\nCheck the Space hardware settings and try again."

    device = torch.device("cuda")
    properties = torch.cuda.get_device_properties(device)
    size = 1024
    started = time.perf_counter()
    a = torch.rand((size, size), device=device)
    b = torch.rand((size, size), device=device)
    result = torch.matmul(a, b)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    return (
        "## GPU test completed\n"
        f"- **GPU:** {torch.cuda.get_device_name(device)}\n"
        f"- **CUDA:** {torch.version.cuda}\n"
        f"- **Matrix test:** {size} × {size}\n"
        f"- **Compute time:** {elapsed:.3f} seconds\n"
        f"- **GPU memory:** {format_bytes(properties.total_memory)}\n"
        f"- **Result check:** {float(result[0, 0].item()):.6f}\n\n"
        "This checks GPU compute; it does not measure game streaming performance."
    )


def create_3d_model(image, resolution, texture_size):
    if image is None:
        raise gr.Error("Please upload an image first.")

    try:
        client = Client(TRELLIS_SPACE, verbose=False)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp:
            image.save(temp.name, format="PNG")
            source_path = temp.name

        try:
            # Use the official Space's own background-removal/preprocessing step.
            processed = client.predict(
                handle_file(source_path),
                api_name="/preprocess_image",
            )
            if isinstance(processed, (list, tuple)):
                processed = processed[0]
            if not processed:
                raise RuntimeError("The image preprocessing step returned no image.")

            # Call Microsoft's actual TRELLIS.2 generation endpoint.
            glb_path = client.predict(
                handle_file(processed),
                0,
                str(resolution),
                7.5, 0.7, 12, 5.0,
                7.5, 0.5, 12, 3.0,
                1.0, 0.0, 12, 3.0,
                300000,
                int(texture_size),
                api_name="/generate_glb",
            )
        finally:
            try:
                os.remove(source_path)
            except OSError:
                pass

        if not glb_path or not os.path.exists(glb_path):
            raise RuntimeError("TRELLIS.2 did not return a downloadable GLB file.")
        return glb_path, glb_path, "## Model generated successfully\nYour GLB model is ready to preview and download."
    except Exception as exc:
        message = str(exc).strip() or exc.__class__.__name__
        raise gr.Error(
            "Image-to-3D could not finish. The free TRELLIS.2 Space may be busy, "
            "queued, or its API may have changed. Try again later. Details: " + message[:700]
        )


with gr.Blocks(title="Game Hub Studio", theme=gr.themes.Base()) as demo:
    gr.Markdown("# 🎮 Game Hub Studio")
    gr.Markdown("GPU diagnostics and AI-powered 3D asset creation.")

    with gr.Tabs():
        with gr.Tab("GPU Test"):
            gr.Markdown("Check GPU access for future Game Hub workloads.")
            gpu_button = gr.Button("⚡ Run GPU Test", variant="primary")
            gpu_output = gr.Markdown()
            gpu_button.click(run_gpu_test, inputs=[], outputs=gpu_output)

        with gr.Tab("Image → 3D"):
            gr.Markdown(
                "## 🧊 Create a 3D asset inside Game Hub Studio\n"
                "Upload one clear image of a single object. Game Hub sends it to "
                "Microsoft TRELLIS.2 on Hugging Face and brings the generated GLB "
                "back here for preview and download."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    image_input = gr.Image(
                        label="Upload object image",
                        type="pil",
                        image_mode="RGB",
                        sources=["upload"],
                        height=320,
                    )
                    resolution = gr.Radio(
                        choices=["512", "1024", "1536"],
                        value="512",
                        label="Generation resolution",
                    )
                    texture_size = gr.Radio(
                        choices=[1024, 2048, 4096],
                        value=1024,
                        label="Texture size",
                    )
                    generate_button = gr.Button("✨ Generate 3D Model", variant="primary")
                    status = gr.Markdown()
                with gr.Column(scale=1):
                    model_view = gr.Model3D(label="3D model preview", height=420)
                    download_file = gr.File(label="Download generated GLB")

            generate_button.click(
                create_3d_model,
                inputs=[image_input, resolution, texture_size],
                outputs=[model_view, download_file, status],
            )

            gr.Markdown(
                "**Free service note:** Hugging Face ZeroGPU may have a queue or usage limits. "
                "Generation runs on Microsoft's TRELLIS.2 Space; this Game Hub Space acts as "
                "the interface and does not host the 4B model weights. Do not upload private images.\n\n"
                "[Open the official TRELLIS.2 Space](https://huggingface.co/spaces/microsoft/TRELLIS.2)"
            )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch()
