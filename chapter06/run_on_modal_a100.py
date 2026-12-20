import os
"""Execute the Chapter 6 v4 companion notebook on a Modal A100 80GB GPU and write
back the executed notebook plus the results/ directory (CSVs + environment.json).

This is the A100 sibling of run_on_modal.py / .ch6_modal/run_nb.py. The A100 is
compute-capability 8.0, the minimum current Triton supports, so BF16 rows light up
automatically (the notebook gates BF16 on `not IS_TURING`).

Usage:
    modal run run_on_modal_a100.py
"""
import modal, pathlib

# Same known-good stack that ran the T4 recording, now on an A100.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "numpy<2", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("triton==3.2.0", "papermill", "ipykernel", "nbformat", "matplotlib")
)
app = modal.App("ch6-runner-a100", image=image)

BASE = os.path.dirname(os.path.abspath(__file__))
NB_LOCAL = f"{BASE}/chapter06_companion_v4.ipynb"


@app.function(gpu="A100-80GB", timeout=3600)
def run(nb_bytes: bytes):
    import papermill as pm, pathlib, io, os, tarfile
    work = pathlib.Path("/root/work"); work.mkdir(exist_ok=True)
    inp = work / "in.ipynb"; out = work / "out.ipynb"
    inp.write_bytes(nb_bytes)
    os.chdir(work)
    os.environ["CH6_REPO_RELEASE"] = "ch6-modal-a100-run"
    err = None
    try:
        pm.execute_notebook(str(inp), str(out), kernel_name="python3",
                            progress_bar=False, log_output=True, stdout_file=None)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    executed = out.read_bytes() if out.exists() else b""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        r = work / "results"
        if r.exists():
            tar.add(str(r), arcname="results")
    return {"error": err, "executed": executed, "results_tar": buf.getvalue()}


@app.local_entrypoint()
def main():
    nb = pathlib.Path(NB_LOCAL).read_bytes()
    res = run.remote(nb)
    outdir = pathlib.Path(BASE)
    if res["executed"]:
        (outdir / "chapter06_companion_v4_executed.ipynb").write_bytes(res["executed"])
        print("WROTE executed notebook: chapter06_companion_v4_executed.ipynb")
    if res["results_tar"]:
        import io, tarfile
        # Extract into results_a100/ so the T4 results/ stays intact for comparison.
        target = outdir / "results_a100"
        target.mkdir(exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(res["results_tar"]), mode="r:gz") as tar:
            for m in tar.getmembers():
                # strip the leading "results/" arcname component
                m.name = m.name.split("results/", 1)[-1] if "results/" in m.name else m.name
                tar.extract(m, str(target))
        print(f"EXTRACTED results into {target}")
    print("ERROR:", res["error"])
