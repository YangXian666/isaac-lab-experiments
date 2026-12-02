"""Pick the least-busy GPU on a shared multi-GPU machine.

Usage (before creating AppLauncher):

    from gpu_select import apply_auto_device
    args_cli = parser.parse_args()
    apply_auto_device(args_cli)          # sets args_cli.device = "cuda:N" unless --device was given
    app_launcher = AppLauncher(args_cli)

Why UUID matching: nvidia-smi numbers GPUs by PCI bus order, while CUDA/PyTorch
use "fastest first" order by default. On this machine they differ
(e.g. nvidia-smi GPU 0 is cuda:2), so we match GPUs by UUID.
"""

import subprocess
import sys
import time


def _query_nvidia_smi():
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=True, timeout=10,
    ).stdout
    gpus = []
    for line in out.strip().splitlines():
        idx, uuid, name, util, used, total = [x.strip() for x in line.split(",")]
        gpus.append({
            "smi_index": int(idx),
            "uuid": uuid.removeprefix("GPU-"),
            "name": name,
            "util": float(util),
            "mem_used": float(used),
            "mem_total": float(total),
        })
    return gpus


def _cuda_index_by_uuid():
    import torch

    return {
        str(torch.cuda.get_device_properties(i).uuid): i
        for i in range(torch.cuda.device_count())
    }


def pick_best_gpu(samples=5, interval=0.5, min_free_mib=4096, verbose=True):
    """Return "cuda:N" for the GPU with the lowest average utilization
    (ties broken by most free memory). Falls back to "cuda:0" on any error."""
    try:
        # utilization is instantaneous, so average several samples
        stats = {}
        for s in range(samples):
            for g in _query_nvidia_smi():
                acc = stats.setdefault(g["uuid"], {**g, "util_sum": 0.0})
                acc["util_sum"] += g["util"]
                acc["mem_used"] = g["mem_used"]
            if s < samples - 1:
                time.sleep(interval)

        cuda_map = _cuda_index_by_uuid()
        candidates = []
        for g in stats.values():
            if g["uuid"] not in cuda_map:  # not visible to CUDA (e.g. CUDA_VISIBLE_DEVICES)
                continue
            g["util_avg"] = g["util_sum"] / samples
            g["mem_free"] = g["mem_total"] - g["mem_used"]
            g["cuda_index"] = cuda_map[g["uuid"]]
            candidates.append(g)
        if not candidates:
            raise RuntimeError("no CUDA-visible GPU found")

        roomy = [g for g in candidates if g["mem_free"] >= min_free_mib] or candidates
        best = min(roomy, key=lambda g: (g["util_avg"], -g["mem_free"]))

        if verbose:
            print("[gpu_select] GPU status (avg of %d samples):" % samples)
            for g in sorted(candidates, key=lambda g: g["smi_index"]):
                mark = "  <-- selected" if g is best else ""
                print(
                    f"  nvidia-smi {g['smi_index']} = cuda:{g['cuda_index']}  {g['name']:<55} "
                    f"util {g['util_avg']:5.1f}%  free {g['mem_free'] / 1024:5.1f} GiB{mark}"
                )
        return f"cuda:{best['cuda_index']}"
    except Exception as e:  # never block training because of GPU selection
        print(f"[gpu_select] auto selection failed ({e}); falling back to cuda:0")
        return "cuda:0"


def apply_auto_device(args_cli, argv=None):
    """Set args_cli.device automatically unless the user passed --device explicitly."""
    argv = sys.argv[1:] if argv is None else argv
    if any(a == "--device" or a.startswith("--device=") for a in argv):
        print(f"[gpu_select] using user-specified device: {args_cli.device}")
        return args_cli.device
    args_cli.device = pick_best_gpu()
    return args_cli.device
