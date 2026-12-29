import time
import gradio as gr
import spaces
import torch


TRELLIS_URL = "https://huggingface.co/spaces/microsoft/TRELLIS.2"


def format_bytes(value):
    if value is None:
        return "Not reported"
    return f"{value / (1024 ** 3):.2f} GB"


@spaces.GPU(duration=30)
def run_gpu_test():
    if not torch.cuda.is_available():
        return "## GPU unavailable\nCheck ZeroGPU hardware settings and try again."

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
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
        f"- **GPU:** {gpu_name}\n"
        f"- **CUDA:** {torch.version.cuda}\n"
        f"- **Matrix test:** {size} × {size}\n"
        f"- **Compute time:** {elapsed:.3f} seconds\n"
        f"- **GPU memory:** {format_bytes(properties.total_memory)}\n"
        f"- **Result check:** {float(result[0, 0].item()):.6f}\n\n"
        "This is a GPU diagnostic, not a game streaming server."
    )


with gr.Blocks(title="Game Hub Studio") as demo:
    gr.Markdown("# 🎮 Game Hub Studio")
    gr.Markdown("GPU diagnostics and AI 3D creation tools.")

    with gr.Tabs():
        with gr.Tab("GPU Test"):
            gr.Markdown("Check whether this Space can access a GPU.")
            button = gr.Button("⚡ Run GPU Test", variant="primary")
            output = gr.Markdown()
            button.click(run_gpu_test, inputs=[], outputs=output)

        with gr.Tab("Image → 3D"):
            gr.Markdown(
                "## 🧊 Turn an image into a 3D model\n"
                "Upload an image in the TRELLIS.2 studio to generate a textured "
                "3D asset. You can preview it and export a GLB model."
            )
            gr.Markdown(
                "[**🚀 Open the free Hugging Face TRELLIS.2 3D Studio**]"
                "(https://huggingface.co/spaces/microsoft/TRELLIS.2)"
            )
            gr.HTML(
                """
                <div style="width:100%;height:760px;border:1px solid #555;border-radius:12px;overflow:hidden">
                  <iframe
                    src="https://microsoft-trellis-2.hf.space"
                    title="Hugging Face TRELLIS.2 Image to 3D"
                    style="width:100%;height:100%;border:0"
                    allow="clipboard-read; clipboard-write"
                    loading="lazy">
                  </iframe>
                </div>
                <p style="font-size:0.9em;opacity:0.8">
                  If the embedded studio does not load, use the link above.
                  Free ZeroGPU access can have queues and account usage limits.
                  Avoid uploading private photos.
                </p>
                """
            )


if __name__ == "__main__":
    demo.queue().launch()
