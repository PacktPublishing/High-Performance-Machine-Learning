"""Execute the Chapter 6 companion notebook on a Modal T4 GPU and write back the
executed notebook (with outputs) so results can be verified.

Usage:
    modal run run_on_modal.py
"""
import modal

# Match the chapter's pinned stack: PyTorch 2.5 + Triton 3.1 on CUDA.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "triton==3.1.0",
        "numpy<2",
        "nbclient==0.10.0",
        "nbformat==5.10.4",
        "ipykernel==6.29.5",
    )
)

app = modal.App("hpml-ch6-triton", image=image)

NOTEBOOK = "chapter06_companion.ipynb"


@app.function(gpu="T4", timeout=1800)
def run_notebook(nb_bytes: bytes) -> bytes:
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.reads(nb_bytes.decode("utf-8"), as_version=4)
    client = NotebookClient(
        nb,
        timeout=1200,
        kernel_name="python3",
        allow_errors=True,  # keep going so we can see every cell's result
    )
    client.execute()
    return nbformat.writes(nb).encode("utf-8")


@app.local_entrypoint()
def main():
    with open(NOTEBOOK, "rb") as f:
        nb_bytes = f.read()
    executed = run_notebook.remote(nb_bytes)
    out_path = NOTEBOOK.replace(".ipynb", "_executed.ipynb")
    with open(out_path, "wb") as f:
        f.write(executed)
    print(f"Wrote executed notebook to {out_path}")
