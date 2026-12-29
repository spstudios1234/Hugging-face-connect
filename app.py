import time
import gradio as gr
import spaces
import torch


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


with gr.Blocks(title="Game Hub GPU Test") as demo:
    gr.Markdown("# 🎮 Game Hub — GPU Test")
    gr.Markdown("Check whether this Space can access a GPU.")
    button = gr.Button("⚡ Run GPU Test", variant="primary")
    output = gr.Markdown()
    button.click(run_gpu_test, inputs=[], outputs=output)


if __name__ == "__main__":
    demo.queue().launch()
