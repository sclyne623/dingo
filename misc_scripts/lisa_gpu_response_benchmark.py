#!/usr/bin/env python
"""Time ProjectLISAModes variants on real training batches, without training.

Takes a few batches of packed lisabeta modes from the training DataLoader of a checkpoint
(lisa_gpu_response on), then on the GPU:

1. Accuracy: every variant against a reference implementation (an older
   lisa_gpu_transforms.py, given by --reference-module, or the eager variant), all in
   complex128: max mismatch and max |difference| / max |reference| per channel.
2. Timing: seconds per batch (synchronized, after a warm-up that includes compilation),
   time of the first call, and peak GPU memory, in complex64 as in training.
3. A torch.profiler table of the GPU kernels of selected variants.

Read-only for the training run. Writes <outdir>/benchmark.json and profile_*.txt.
"""

import argparse
import importlib.util
import json
import os
import socket
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lisa_gpu_response_validation import configure, current_stage, log, to_device  # noqa


CUDA = torch.cuda.is_available()


def sync():
    if CUDA:
        torch.cuda.synchronize()


def gpu_memory(peak=False):
    if not CUDA:
        return 0
    return torch.cuda.max_memory_allocated() if peak else torch.cuda.memory_allocated()


def load_module(path):
    spec = importlib.util.spec_from_file_location("reference_lisa_gpu_transforms", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mismatch(a, b):
    overlap = torch.sum(a.conj() * b, -1).real
    norm = torch.sqrt(torch.sum(abs(a) ** 2, -1) * torch.sum(abs(b) ** 2, -1))
    return 1 - overlap / norm


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--local-settings", required=True)
    parser.add_argument("--outdir", required=True, help="New directory.")
    parser.add_argument("--reference-module", help="Older lisa_gpu_transforms.py")
    parser.add_argument("--num-workers", type=int, default=46)
    parser.add_argument("--n-batches", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--variants",
        default="ref:256,eager:256,eager:512,eager:1024,eager:2048,compile:512,compile:2048",
        help="kind:chunk_size, kind in ref, eager, compile",
    )
    parser.add_argument("--profile", default="ref:256,eager:1024,compile:2048")
    args = parser.parse_args()

    from dingo.gw.training.train_pipeline import initialize_stage, prepare_training_resume
    from dingo.gw.transforms import ProjectLISAModes, ProjectOntoSpaceDetectors

    os.makedirs(args.outdir, exist_ok=False)
    with open(args.local_settings) as f:
        local_settings = yaml.safe_load(f)
    local_settings.pop("wandb", None)
    local_settings.pop("lisa_gpu_response", None)
    pm, wfd = prepare_training_resume(args.checkpoint, local_settings, args.outdir)
    stage = current_stage(pm)
    data_settings = pm.metadata["train_settings"]["data"]
    device = pm.device

    # The projector of the CPU path holds the settings that ProjectLISAModes reads.
    configure(wfd, data_settings, stage["asd_dataset_path"], False)
    projector = next(
        t for t in wfd.transform.transforms if isinstance(t, ProjectOntoSpaceDetectors)
    )
    configure(wfd, data_settings, stage["asd_dataset_path"], True)
    loader, _, _ = initialize_stage(pm, wfd, stage, args.num_workers, resume=True)
    log(f"Collecting {args.n_batches} batches")
    batches = []
    for batch in loader:
        batches.append(to_device(batch["lisa_modes"], device))
        if len(batches) == args.n_batches:
            break
    del loader
    modes = batches[0]
    shapes = {k: list(v.shape) for k, v in modes.items()}
    log(f"Packed shapes: {shapes}")

    reference = load_module(args.reference_module) if args.reference_module else None

    def make(variant, dtype):
        kind, chunk = variant.split(":")
        if kind == "ref":
            if reference is None:
                kind = "eager"
            else:
                return reference.ProjectLISAModes(projector, int(chunk), dtype)
        return ProjectLISAModes(projector, int(chunk), dtype, compile=kind == "compile")

    variants = args.variants.split(",")
    out = {
        "host": socket.gethostname(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name() if CUDA else None,
        "torch": torch.__version__,
        "checkpoint": args.checkpoint,
        "reference_module": args.reference_module,
        "batch_size": int(modes["t0_s"].shape[0]),
        "n_frequencies": len(projector.domain.sample_frequencies),
        "packed_shapes": shapes,
        "variants": {},
    }

    def save():
        with open(os.path.join(args.outdir, "benchmark.json"), "w") as f:
            json.dump(out, f, indent=2)

    # 1. Accuracy, on the first batch.
    log("Accuracy against " + variants[0])
    expected = make(variants[0], torch.complex128)({"lisa_modes": modes})["waveform"]
    for variant in variants:
        result = out["variants"].setdefault(variant, {})
        try:
            got = make(variant, torch.complex128)({"lisa_modes": modes})["waveform"]
        except Exception as e:  # report, and go on with the other variants
            result["error"] = f"{type(e).__name__}: {e}"
            log(f"{variant}: {result['error']}")
            continue
        result["accuracy"] = {
            c: {
                "max_mismatch": float(mismatch(expected[c], got[c]).nan_to_num(1.0).max()),
                "max_rel_diff": float(
                    (got[c] - expected[c]).abs().max() / expected[c].abs().max()
                ),
                "same_zeros": bool(torch.equal(got[c] == 0, expected[c] == 0)),
            }
            for c in expected
        }
        log(f"{variant}: {result['accuracy']}")
        del got
        if CUDA:
            torch.cuda.empty_cache()
    save()

    # 2. Timing, in complex64.
    for variant in variants:
        result = out["variants"][variant]
        if "error" in result:
            continue
        transform = make(variant, torch.complex64)
        if CUDA:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        base = gpu_memory()
        sync()
        t = time.perf_counter()
        transform({"lisa_modes": batches[0]})
        sync()
        result["first_call_s"] = time.perf_counter() - t
        times = []
        for _ in range(args.repeats):
            for b in batches:
                sync()
                t = time.perf_counter()
                transform({"lisa_modes": b})
                sync()
                times.append(time.perf_counter() - t)
        result["s_per_batch"] = float(np.median(times))
        result["s_per_batch_all"] = times
        result["peak_extra_gpu_gb"] = (gpu_memory(peak=True) - base) / 1e9
        log(
            f"{variant}: {result['s_per_batch']:.4f} s/batch, first call "
            f"{result['first_call_s']:.2f} s, peak +{result['peak_extra_gpu_gb']:.1f} GB"
        )
        save()

    # 3. Kernel profiles.
    from torch.profiler import ProfilerActivity, profile

    for variant in args.profile.split(","):
        if "error" in out["variants"].get(variant, {"error": 1}):
            continue
        transform = make(variant, torch.complex64)
        transform({"lisa_modes": batches[0]})
        sync()
        with profile(activities=[ProfilerActivity.CPU] + [ProfilerActivity.CUDA] * CUDA) as prof:
            transform({"lisa_modes": batches[1 % len(batches)]})
            sync()
        averages = prof.key_averages()
        out["variants"][variant]["profile"] = {
            "aten_calls": sum(e.count for e in averages if e.key.startswith("aten::")),
            "cuda_kernels": sum(
                e.count for e in averages if getattr(e, "device_type", None) is not None
                and "CUDA" in str(e.device_type)
            ),
        }
        name = variant.replace(":", "_")
        with open(os.path.join(args.outdir, f"profile_{name}.txt"), "w") as f:
            f.write(averages.table(sort_by="cuda_time_total" if CUDA else "cpu_time_total", row_limit=40))
            f.write("\n\n")
            f.write(averages.table(sort_by="count", row_limit=25))
        log(f"{variant}: {out['variants'][variant]['profile']}")
        save()

    log("variant          s/batch  first call  peak GB  max mismatch")
    for variant, r in out["variants"].items():
        if "error" in r:
            log(f"{variant:<16} {r['error']}")
            continue
        mm = max(v["max_mismatch"] for v in r["accuracy"].values())
        log(
            f"{variant:<16} {r.get('s_per_batch', float('nan')):>8.4f} "
            f"{r.get('first_call_s', float('nan')):>10.2f} "
            f"{r.get('peak_extra_gpu_gb', float('nan')):>8.1f}  {mm:.2e}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
