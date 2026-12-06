"""Modal job: G6 W5 Design Task 5: Muon NS cost on dryrun2 config.

Wraps run_dryrun2_muon_ns.py on one cloud GPU (40 GB).
Streams bench output to Modal logs; writes result_muon_ns.json locally.

Usage from repo root (--gpu is required):
  modal run teams/06-performance/jobs/modal_muon_ns.py --gpu <gpu>
  modal run teams/06-performance/jobs/modal_muon_ns.py --gpu <gpu> --smoke

  # Provisional V5 shape (width 4096, seq 4096, batch+layers for a 40 GB GPU):
  modal run teams/06-performance/jobs/modal_muon_ns.py --gpu <gpu> \\
      --width 4096 --seq 4096 --layers 12 --n-batch 2

  # Re-time with head.weight on AdamW (production KAS head picture):
  modal run teams/06-performance/jobs/modal_muon_ns.py --gpu <gpu> \\
      --width 4096 --layers 8 --seq 4096 --n-batch 1 --experts 12 --no-head \\
      --out result_muon_ns_d4096_adamw_head.json

  # Pin a specific ref (branch or tag); default is class main:
  modal run teams/06-performance/jobs/modal_muon_ns.py --gpu <gpu> --ref main
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

REPO_URL = "https://github.com/theschoolofai/era-v5-lab.git"

app = modal.App("g6-muon-ns-cost")

image = (
    modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime")
    .apt_install("git")
    .pip_install("triton==3.1.0", "pyyaml")
)


@app.function(image=image, timeout=1800)
def bench(steps: int = 20, warmup: int = 5, smoke: bool = False,
          seeds: str = "1234,4321", batch: str = "B8T2048",
          ref: str = "main", repo: str = "", extra_overrides=None) -> dict:
    import subprocess, json as _json, os
    from pathlib import Path as P

    if extra_overrides is None:
        extra_overrides = []

    clone_url = repo if repo else REPO_URL
    repo_dir = P("/tmp/era")
    out_dir  = P("/tmp/muon_ns_out")
    out_dir.mkdir(exist_ok=True)

    # Clone the given ref.
    print(f"[modal] cloning {ref} from {clone_url} ...", flush=True)
    subprocess.run(
        ["git", "clone", "--branch", ref, "--depth", "1", clone_url, str(repo_dir)],
        check=True, capture_output=True,
    )
    commit = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"], text=True,
    ).strip()
    print(f"[modal] commit {commit}", flush=True)

    import torch
    print(f"[modal] {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB  "
          f"torch {torch.__version__}", flush=True)

    perf_dir = repo_dir / "teams" / "06-performance"

    if smoke:
        extra = ["--steps", "3", "--warmup", "1", "--seeds", "1234", *extra_overrides]
    else:
        extra = ["--steps", str(steps), "--warmup", str(warmup), "--seeds", seeds,
                 "--batch", batch, *extra_overrides]

    cmd = [
        sys.executable, "-B",
        str(perf_dir / "jobs" / "run_dryrun2_muon_ns.py"),
        "--synthetic", "--out", str(out_dir),
        *extra,
    ]
    print(f"[modal] CMD: {' '.join(cmd)}", flush=True)

    proc = subprocess.Popen(
        cmd, cwd=str(perf_dir),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(f"bench failed exit={proc.returncode}")

    return _json.loads((out_dir / "result_muon_ns.json").read_text())


@app.local_entrypoint()
def main(
    gpu: str,
    ref: str = "main",
    repo: str = "",
    smoke: bool = False,
    steps: int = 20,
    warmup: int = 5,
    out: str = "result_muon_ns.json",
    seeds: str = "1234,4321",
    batch: str = "B8T2048",
    width: int = 0,
    layers: int = 0,
    experts: int = 0,
    seq: int = 0,
    n_batch: int = 0,
    no_head: bool = False,
):
    extra_overrides = []
    if width > 0:
        extra_overrides.append(f"model.n_embd={width}")
    if layers > 0:
        extra_overrides.append(f"model.n_layer={layers}")
    if experts > 0:
        extra_overrides.append(f"model.moe.num_experts={experts}")
    if seq > 0:
        extra_overrides.append(f"model.block_size={seq}")
    if n_batch > 0:
        extra_overrides.append(f"run.batch_size={n_batch}")
    if no_head:
        extra_overrides.append("optim.muon_no_head=true")

    fn = bench.with_options(gpu=gpu)

    result = fn.remote(steps=steps, warmup=warmup, smoke=smoke, seeds=seeds, batch=batch,
                       ref=ref, repo=repo, extra_overrides=extra_overrides)

    out_path = Path(out)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\n[modal] wrote {out_path}")

    # Summary table.
    hdr = (f"{'config':<12} {'impl':<10} {'step_ms':>8} {'tok/s':>8} {'pos/s':>8} "
           f"{'bytes/s':>9} {'mem_gb':>7} {'NS_ms':>8} {'NS%step':>8} "
           f"{'NS%muon':>8} {'calls':>7}")
    sep = "-" * len(hdr)
    print(f"\n{hdr}")
    print(sep)
    for c in result["cases"]:
        bps_str = f"{c.get('bytes_per_s', 0) / 1e6:.0f}M"
        print(
            f"{c.get('config', '?'):<12} {c['impl']:<10} "
            f"{c['step_ms_clean']:>8.1f} {c['tokens_per_s']:>8.0f} "
            f"{c.get('positions_per_s', 0):>8.0f} {bps_str:>9} "
            f"{c.get('peak_mem_gb', 0):>7.1f} "
            f"{c['opt_muon_ns_ms']:>8.2f} {c['opt_muon_ns_pct_of_step']:>7.1f}% "
            f"{c['opt_muon_ns_pct_of_muon']:>7.1f}% {c['ns_calls_per_step']:>7}"
        )
    print(sep)
    for cfg_label, sp in result.get("by_config", {}).items():
        print(
            f"{cfg_label}: step {sp.get('speedup_loop_to_batched')}x   "
            f"NS {sp.get('ns_speedup_loop_to_batched')}x"
        )
