"""Pick the least-used GPU(s) on a shared multi-GPU machine (nvidia-smi based).

Isaac Lab 3.0 usage (before launch_simulation / any CUDA use):

    from gpu_select import add_gpu_args, apply_gpu_selection
    add_gpu_args(parser)                 # adds --gpus / --num_gpus
    args_cli, overrides = parser.parse_known_args()
    apply_gpu_selection(args_cli)        # sets CUDA_VISIBLE_DEVICES + args_cli.device

How it works:
  1. Query nvidia-smi a few times: model name, utilization, memory for every GPU, and print a table.
  2. Rank GPUs by average utilization, then by memory used (least used first); skip GPUs with less
     than ``min_free_mib`` free memory. When several GPUs are requested, prefer GPUs of the same model.
  3. Export ``CUDA_VISIBLE_DEVICES=<GPU UUIDs>`` so the process can *only* see the chosen GPU(s), and
     set ``--device cuda:0``. This avoids two problems seen on this machine:
       * nvidia-smi and CUDA may number GPUs differently (mixed GPU models), and
       * Isaac Sim otherwise creates a CUDA context (~275 MiB) on every GPU and may render on cuda:0.

Indices in ``--gpus`` are **nvidia-smi indices** (what you see in ``nvidia-smi``).
"""

import os
import subprocess
import sys
import time
from collections import defaultdict


# --------------------------------------------------------------------------- query
def query_gpus(samples=5, interval=0.5):
    """Return one dict per GPU with averaged utilization (nvidia-smi index order)."""
    acc = {}
    for s in range(samples):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout
        for line in out.strip().splitlines():
            idx, uuid, name, util, used, total = [x.strip() for x in line.split(",")]
            g = acc.setdefault(int(idx), {"index": int(idx), "uuid": uuid, "name": name.replace("NVIDIA ", ""),
                                          "util_sum": 0.0, "mem_total": float(total)})
            g["util_sum"] += float(util)
            g["mem_used"] = float(used)
        if s < samples - 1:
            time.sleep(interval)
    gpus = []
    for g in acc.values():
        g["util"] = g.pop("util_sum") / samples
        g["mem_free"] = g["mem_total"] - g["mem_used"]
        gpus.append(g)
    return sorted(gpus, key=lambda g: g["index"])


# --------------------------------------------------------------------------- select
def _rank_key(g):
    # Utilization in 10% buckets (a few % difference is sampling noise), then least memory used.
    return (int(g["util"] // 10), g["mem_used"])


def select_gpus(gpus, num=1, min_free_mib=4096):
    """Pick ``num`` least-used GPUs, preferring a single GPU model when ``num > 1``."""
    roomy = [g for g in gpus if g["mem_free"] >= min_free_mib] or list(gpus)
    if num <= 1:
        return [min(roomy, key=_rank_key)]
    by_model = defaultdict(list)
    for g in roomy:
        by_model[g["name"]].append(g)
    same_model = [sorted(v, key=_rank_key)[:num] for v in by_model.values() if len(v) >= num]
    if same_model:  # best-scoring group of identical GPUs
        return min(same_model, key=lambda grp: sum(_rank_key(g)[0] for g in grp))
    return sorted(roomy, key=_rank_key)[:num]  # not enough identical GPUs: mix models


def print_gpu_table(gpus, selected=()):
    sel = {g["index"] for g in selected}
    print("[gpu_select] nvidia-smi GPUs (utilization averaged over a few samples):", flush=True)
    print(f"  {'idx':>3}  {'model':<44} {'util':>6} {'mem used / total':>18}", flush=True)
    for g in gpus:
        mark = "  <-- selected" if g["index"] in sel else ""
        print(f"  {g['index']:>3}  {g['name'][:44]:<44} {g['util']:5.1f}% "
              f"{g['mem_used'] / 1024:7.1f} / {g['mem_total'] / 1024:5.1f} GiB{mark}", flush=True)


# --------------------------------------------------------------------------- CLI glue
def add_gpu_args(parser):
    group = parser.add_argument_group("GPU selection (gpu_select.py)")
    group.add_argument("--gpus", type=str, default="auto",
                       help="'auto' (default) or nvidia-smi indices, e.g. '2' or '1,3'")
    group.add_argument("--num_gpus", type=int, default=1,
                       help="How many GPUs to pick in auto mode (this training script uses one)")


def _user_passed(flag, argv):
    return any(a == flag or a.startswith(flag + "=") for a in argv)


def apply_gpu_selection(args_cli, argv=None, min_free_mib=4096):
    """Choose GPU(s), restrict the process to them, and point ``args_cli.device`` at the first one.

    Must run before anything initializes CUDA (torch.cuda, warp, Isaac Sim).
    Returns the list of selected GPU dicts (empty if selection was skipped).
    """
    argv = sys.argv[1:] if argv is None else argv
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        print(f"[gpu_select] CUDA_VISIBLE_DEVICES already set ({os.environ['CUDA_VISIBLE_DEVICES']}); "
              f"using device {args_cli.device}", flush=True)
        return []
    if _user_passed("--device", argv):
        print(f"[gpu_select] --device {args_cli.device} given explicitly (CUDA numbering, no isolation). "
              "Prefer --gpus <nvidia-smi index>.", flush=True)
        return []
    if str(getattr(args_cli, "device", "cuda")).startswith("cpu"):
        return []

    try:
        gpus = query_gpus()
    except Exception as e:  # never block training because of GPU selection
        print(f"[gpu_select] nvidia-smi query failed ({e}); using {args_cli.device}", flush=True)
        return []

    spec = str(getattr(args_cli, "gpus", "auto")).strip().lower()
    if spec == "auto":
        selected = select_gpus(gpus, num=max(1, getattr(args_cli, "num_gpus", 1)), min_free_mib=min_free_mib)
    else:
        wanted = [int(x) for x in spec.split(",") if x.strip()]
        by_idx = {g["index"]: g for g in gpus}
        missing = [i for i in wanted if i not in by_idx]
        if missing:
            raise ValueError(f"--gpus {spec}: no such nvidia-smi index {missing}; available {sorted(by_idx)}")
        selected = [by_idx[i] for i in wanted]

    print_gpu_table(gpus, selected)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(g["uuid"] for g in selected)
    args_cli.device = "cuda:0"  # first (and usually only) visible GPU
    names = ", ".join(f"nvidia-smi {g['index']} ({g['name']})" for g in selected)
    print(f"[gpu_select] using {names}; CUDA_VISIBLE_DEVICES set, device=cuda:0", flush=True)
    if len(selected) > 1:
        print("[gpu_select] note: a single-process script only computes on cuda:0; multi-GPU training "
              "needs distributed launch (torchrun + Isaac Lab --distributed).", flush=True)
    return selected


def pin_renderer_to_device(args_cli):
    """Isaac Lab 3.0: make the Isaac Sim RTX renderer use the same GPU as the simulation.

    For single-GPU runs Isaac Lab only sets ``/renderer/multiGpu/activeCudaGpus`` in distributed
    mode, so Kit may render on a different GPU than ``--device``. The setting takes a CUDA index
    (same numbering as ``--device``). Only matters when Isaac Sim (Kit) is launched.
    """
    device = str(getattr(args_cli, "device", "") or "")
    if not device.startswith("cuda"):
        return
    idx = int(device.split(":")[1]) if ":" in device else 0
    setting = "--/renderer/multiGpu/activeCudaGpus"
    kit_args = getattr(args_cli, "kit_args", None) or ""
    if setting in kit_args:  # user already chose one
        return
    args_cli.kit_args = f"{kit_args} {setting}={idx},".strip()  # trailing comma keeps it string-typed


# --------------------------------------------------------------------------- legacy (Isaac Lab 2.3 script)
def apply_auto_device(args_cli, argv=None):
    """Legacy helper used by train_ppo_cartpole_lab2.py: sets args_cli.device to a CUDA index
    (no CUDA_VISIBLE_DEVICES isolation). Maps nvidia-smi -> CUDA numbering via GPU UUID."""
    argv = sys.argv[1:] if argv is None else argv
    if _user_passed("--device", argv):
        print(f"[gpu_select] using user-specified device: {args_cli.device}", flush=True)
        return args_cli.device
    try:
        import torch

        gpus = query_gpus()
        best = select_gpus(gpus)[0]
        cuda_by_uuid = {"GPU-" + str(torch.cuda.get_device_properties(i).uuid): i
                        for i in range(torch.cuda.device_count())}
        print_gpu_table(gpus, [best])
        args_cli.device = f"cuda:{cuda_by_uuid[best['uuid']]}"
    except Exception as e:
        print(f"[gpu_select] auto selection failed ({e}); falling back to cuda:0", flush=True)
        args_cli.device = "cuda:0"
    print(f"[gpu_select] device={args_cli.device}", flush=True)
    return args_cli.device
