#!/usr/bin/env python
"""Validate and time the GPU LISA response (local setting lisa_gpu_response) on the cluster.

Read-only with respect to the training run: loads a checkpoint, never saves a model, and
writes only <outdir>/results.json and <outdir>/mismatches.npz. Weights are updated in
memory during the timed steps, which does not matter for timing.

1. Accuracy: the same lisabeta modes and extrinsic parameters through the CPU path
   (ProjectOntoSpaceDetectors) and the GPU path (PackLISAModes + ProjectLISAModes), with
   the checkpoint's own settings. Per sample and channel: mismatch and ||dh||^2, whitened
   with a training ASD so that the noise has unit variance per real component.
2. Timing: real training steps from the live DataLoader for the CPU path and, for each
   worker count, the GPU path. Per batch: wait for data, step, total. Then the GPU path's
   parts with synchronization, and the DataLoader alone.

Exit code 0 only if the accuracy limits hold and (unless skipped) the timing ran.
"""

import argparse
import copy
import gc
import json
import multiprocessing as mp
import os
import socket
import sys
import time

import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

MAX_MISMATCH = 1e-10
MAX_DH2 = 1e-4


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def summarize(x):
    x = np.asarray(x, dtype=float)
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p90": float(np.percentile(x, 90)),
        "max": float(x.max()),
    }


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def to_device(x, device):
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    return x.to(device, non_blocking=True)


def configure(wfd, data_settings, asd_path, lisa_gpu_response):
    from dingo.gw.training.train_builders import (
        configure_lisa_gpu_response,
        set_train_transforms,
    )

    configure_lisa_gpu_response(
        wfd, {"lisa_gpu_response": lisa_gpu_response}, data_settings
    )
    set_train_transforms(wfd, data_settings, asd_path, print_output=False)


# ----------------------------------------------------------------------------------------
# 1. Accuracy
# ----------------------------------------------------------------------------------------

_STATE = {}


def _both_paths(task):
    """Runs in a forked worker: one set of modes, CPU projection and packing."""
    import bilby

    from dingo.gw.transforms import SelectAsTensors

    seed, indices = task
    np.random.seed(seed)
    torch.manual_seed(seed)
    bilby.core.utils.random.seed(seed)
    s = _STATE
    sample = s["extrinsic"](s["wfd"].__getitems__(indices))
    packed = s["pack"](copy.deepcopy(sample))
    t0 = time.perf_counter()
    cpu = s["project"](sample)
    t1 = time.perf_counter()
    same = all(
        np.array_equal(packed["parameters"][k], v) for k, v in cpu["parameters"].items()
    )
    # numpy, not tensors: no shared-memory handles for a few large chunks
    return packed["lisa_modes"], cpu["waveform"], same, (t1 - t0) / len(indices)


def accuracy(
    wfd, data_settings, asd_path, device, n_samples, n_proc, gpu_setting, chunk=32,
    seed=20261217,
):
    from dingo.gw.transforms import ProjectOntoSpaceDetectors

    settings = copy.deepcopy(data_settings)
    configure(wfd, settings, asd_path, False)
    extrinsic, project, noise_asd, whiten = wfd.transform.transforms[:4]
    assert isinstance(project, ProjectOntoSpaceDetectors)
    configure(wfd, settings, asd_path, gpu_setting)
    pack, project_gpu = wfd.transform.transforms[1], wfd.device_transform.transforms[0]
    # Raw batched modes from __getitems__.
    wfd.transform = wfd.device_transform = None
    wfd.returns_batched_output = True
    _STATE.update(wfd=wfd, extrinsic=extrinsic, project=project, pack=pack)

    min_idx = project.domain.min_idx
    scale = {
        c: noise_asd.asd_dataset.asds[c][0] * whiten.scale_factor for c in project.channels
    }
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(wfd), min(n_samples, len(wfd)), replace=False)
    tasks = [
        (seed + i, indices[i : i + chunk].tolist()) for i in range(0, len(indices), chunk)
    ]
    mismatch = {c: [] for c in project.channels}
    dh2 = {c: [] for c in project.channels}
    snr2 = {c: [] for c in project.channels}
    same, cpu_seconds = True, []
    # fork: the workers inherit wfd. They never touch CUDA.
    with mp.get_context("fork").Pool(n_proc) as pool:
        for modes, cpu, same_, seconds in pool.imap(_both_paths, tasks):
            same &= same_
            cpu_seconds.append(seconds)
            modes = {k: torch.as_tensor(v, device=device) for k, v in modes.items()}
            gpu = project_gpu({"lisa_modes": modes})["waveform"]
            for c in project.channels:
                a = (cpu[c] / scale[c])[:, min_idx:]
                b = (gpu[c].cpu().numpy().astype(complex) / scale[c])[:, min_idx:]
                aa, bb = np.sum(abs(a) ** 2, 1), np.sum(abs(b) ** 2, 1)
                mismatch[c].append(1 - np.sum(a.conj() * b, 1).real / np.sqrt(aa * bb))
                dh2[c].append(np.sum(abs(a - b) ** 2, 1))
                snr2[c].append(aa)
    _STATE.clear()
    mismatch, dh2, snr2 = (
        {c: np.concatenate(v) for c, v in d.items()} for d in (mismatch, dh2, snr2)
    )
    result = {
        "n_samples": len(indices),
        "response_thinning": project.response_thinning,
        "parameters_identical": bool(same),
        "mismatch": {c: summarize(v) for c, v in mismatch.items()},
        "dh2": {c: summarize(v) for c, v in dh2.items()},
        "h2": {c: summarize(v) for c, v in snr2.items()},
        "limits": {"mismatch": MAX_MISMATCH, "dh2": MAX_DH2},
        "cpu_projection_s_per_sample": float(np.mean(cpu_seconds)),
    }
    # Written so that NaN fails.
    result["passed"] = bool(
        same
        and all(np.all(v < MAX_MISMATCH) for v in mismatch.values())
        and all(np.all(v < MAX_DH2) for v in dh2.values())
    )
    arrays = {"indices": indices}
    for c in project.channels:
        arrays.update(
            {f"mismatch_{c}": mismatch[c], f"dh2_{c}": dh2[c], f"h2_{c}": snr2[c]}
        )
    return result, arrays


# ----------------------------------------------------------------------------------------
# 2. Timing
# ----------------------------------------------------------------------------------------


def memory_gb():
    """Proportional set size of this process and its children (Linux), in GB."""
    total = 0
    try:
        pid = os.getpid()
        with open(f"/proc/{pid}/task/{pid}/children") as f:
            pids = [pid] + [int(p) for p in f.read().split()]
        for p in pids:
            with open(f"/proc/{p}/smaps_rollup") as f:
                total += sum(int(x.split()[1]) for x in f if x.startswith("Pss:"))
    except OSError:
        return None
    return total * 1024 / 1e9


def training_step(pm, data, clipper):
    """The body of train_epoch after the data are on the device."""
    loss = pm.loss(data[0], *data[1:])
    loss.backward()
    if clipper is None or clipper.clip(pm.network.parameters()):
        pm.optimizer.step()
    return loss.detach().item()


def time_configuration(pm, wfd, stage, gpu_response, num_workers, clipper, n_batches, n_parts):
    from dingo.gw.training.train_builders import configure_lisa_gpu_response
    from dingo.gw.training.train_pipeline import initialize_stage

    device = pm.device
    configure_lisa_gpu_response(
        wfd,
        {"lisa_gpu_response": gpu_response},
        pm.metadata["train_settings"]["data"],
    )
    loader, _, _ = initialize_stage(pm, wfd, stage, num_workers, resume=True)
    transform = wfd.device_transform
    pm.network.train()
    # Batches the workers prepare ahead; they must be used up before timing.
    drain = 2 * num_workers + 5
    needed = 2 * drain + 2 * n_batches + n_parts
    if len(loader) < needed:
        raise ValueError(f"Epoch has {len(loader)} batches; {needed} are needed.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    batches = iter(loader)

    def step():
        pm.optimizer.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        batch = next(batches)
        t1 = time.perf_counter()
        data = to_device(batch, device) if transform else [to_device(x, device) for x in batch]
        if transform:
            with torch.no_grad():
                data = transform(data)
        loss = training_step(pm, data, clipper)
        return t1 - t0, time.perf_counter() - t1, loss

    for _ in range(drain):
        step()
    start = time.perf_counter()
    wait, network, losses = zip(*[step() for _ in range(n_batches)])
    total = (time.perf_counter() - start) / n_batches
    result = {
        "lisa_gpu_response": bool(gpu_response),
        "num_workers": num_workers,
        "batch_size": stage["batch_size"],
        "batches_per_epoch": len(loader),
        "seconds_per_batch": total,
        "minutes_per_train_epoch": total * len(loader) / 60,
        "wait_s": summarize(wait),
        "step_s": summarize(network),
        "mean_loss": float(np.mean(losses)),
        "memory_pss_gb": memory_gb(),
    }
    if device.type == "cuda":
        result["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        result["peak_gpu_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 1e9

    # Parts of a batch, with synchronization after each.
    parts = {"copy_to_device": [], "training_step": []}
    for _ in range(n_parts):
        batch = next(batches)
        sync(device)
        t = time.perf_counter()
        data = to_device(batch, device) if transform else [to_device(x, device) for x in batch]
        sync(device)
        parts["copy_to_device"].append(time.perf_counter() - t)
        if transform:
            with torch.no_grad():
                for tr in transform.transforms:
                    t = time.perf_counter()
                    data = tr(data)
                    sync(device)
                    parts.setdefault(type(tr).__name__, []).append(time.perf_counter() - t)
        pm.optimizer.zero_grad(set_to_none=True)
        t = time.perf_counter()
        training_step(pm, data, clipper)
        sync(device)
        parts["training_step"].append(time.perf_counter() - t)
    result["parts_s"] = {k: summarize(v) for k, v in parts.items()}

    # The DataLoader alone: how fast the workers can go.
    del data, batch
    for _ in range(drain):
        next(batches)
    t = time.perf_counter()
    for _ in range(n_batches):
        next(batches)
    result["loader_only_s_per_batch"] = (time.perf_counter() - t) / n_batches
    del batches, loader
    gc.collect()
    return result


def current_stage(pm):
    """The stage that a resumed run would continue with (see train_stages)."""
    stages = pm.metadata["train_settings"]["training"]
    end, n = 0, 0
    while f"stage_{n}" in stages:
        end += stages[f"stage_{n}"]["epochs"]
        if pm.epoch + 1 <= end:
            return stages[f"stage_{n}"]
        n += 1
    return stages[f"stage_{n - 1}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--local-settings", required=True, help="local_settings.yaml")
    parser.add_argument("--outdir", required=True, help="New directory.")
    parser.add_argument("--n-samples", type=int, default=8192)
    parser.add_argument("--n-proc", type=int, default=46)
    parser.add_argument("--workers-cpu-path", default="46", help="'' to skip")
    parser.add_argument("--workers-gpu-path", default="46,32,24", help="'' to skip")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--compile", action="store_true", help="lisa_gpu_response compile")
    parser.add_argument("--n-batches", type=int, default=100)
    parser.add_argument("--n-parts", type=int, default=20)
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args()

    import dingo
    from dingo.core.posterior_models.base_model import GradientClipper
    from dingo.gw.training.train_pipeline import prepare_training_resume

    os.makedirs(args.outdir, exist_ok=False)
    with open(args.local_settings) as f:
        local_settings = yaml.safe_load(f)
    local_settings.pop("wandb", None)
    local_settings.pop("lisa_gpu_response", None)
    log(f"dingo {dingo.__file__}; checkpoint {args.checkpoint}")
    pm, wfd = prepare_training_resume(args.checkpoint, local_settings, args.outdir)
    stage = current_stage(pm)
    out = {
        "checkpoint": args.checkpoint,
        "epoch": pm.epoch,
        "host": socket.gethostname(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "chunk_size": args.chunk_size,
        "compile": args.compile,
    }

    def save():
        with open(os.path.join(args.outdir, "results.json"), "w") as f:
            json.dump(out, f, indent=2)

    gpu_setting = {"chunk_size": args.chunk_size, "compile": args.compile}
    with threadpool_limits(limits=1, user_api="blas"):
        log("Accuracy")
        out["accuracy"], arrays = accuracy(
            wfd,
            pm.metadata["train_settings"]["data"],
            stage["asd_dataset_path"],
            pm.device,
            args.n_samples,
            args.n_proc,
            gpu_setting,
        )
        np.savez(os.path.join(args.outdir, "mismatches.npz"), **arrays)
        save()
        log(json.dumps(out["accuracy"], indent=2))
        if not out["accuracy"]["passed"]:
            log("ACCURACY FAILED; timing skipped.")
            return 1
        if args.skip_timing:
            return 0

        clipping = local_settings.get("gradient_clipping", stage.get("gradient_clipping"))
        runs = [(False, int(n)) for n in args.workers_cpu_path.split(",") if n]
        runs += [
            (gpu_setting, int(n))
            for n in args.workers_gpu_path.split(",")
            if n
        ]
        out["timing"] = []
        for gpu_response, num_workers in runs:
            log(f"Timing: {'GPU' if gpu_response else 'CPU'} response, {num_workers} workers")
            clipper = GradientClipper.from_settings(clipping)
            result = time_configuration(
                pm, wfd, stage, gpu_response, num_workers, clipper,
                args.n_batches, args.n_parts,
            )
            out["timing"].append(result)
            save()
            log(json.dumps(result, indent=2))

    log("response  workers  s/batch   wait   step  loader-only  min/epoch  PSS GB  GPU GB")
    for r in out["timing"]:
        log(
            f"{'GPU' if r['lisa_gpu_response'] else 'CPU':>8} {r['num_workers']:>8} "
            f"{r['seconds_per_batch']:>8.3f} {r['wait_s']['mean']:>6.3f} "
            f"{r['step_s']['mean']:>6.3f} {r['loader_only_s_per_batch']:>12.3f} "
            f"{r['minutes_per_train_epoch']:>10.1f} {r['memory_pss_gb'] or 0:>7.0f} "
            f"{r.get('peak_gpu_memory_gb', 0):>7.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
