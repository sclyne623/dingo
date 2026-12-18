# LISA: response on the GPU, lisabeta waveforms on the CPU

Implementation: `dingo/gw/transforms/lisa_gpu_transforms.py`. The DataLoader workers only
generate the lisabeta modes and sample the extrinsic parameters. The LISA response, the
splines onto the DINGO domain, the mode sum, the time shift, the whitening and the noise
run on the training device, in `train_epoch` and `test_epoch`.

It is a **local** setting, off by default. It does not change the training data, so it can
be switched on or off when resuming a run (edit `<train_dir>/local_settings.yaml`):

```yaml
local:
  lisa_gpu_response: True        # = {chunk_size: 1024, compile: True}
```

* `chunk_size`: samples projected at once. Larger chunks mean fewer kernel launches, which
  set most of the time; lower it if the GPU runs out of memory.
* `compile`: fuse the spline set-up, the spline evaluation and the mode sum with
  `torch.compile` (Triton). The first batches take ~30 s longer while it compiles. Set it
  to False if Triton is not available on the node.
* `data.lisa_settings` applies unchanged, including `response_thinning`, `frozenLISA` and
  `DeltatL` / `Deltat` priors. Only `responseapprox: full` is supported.
* Not supported (raises): BBHx waveforms, tokenization, `two_gpu_split`.
* Building an SVD always uses the CPU path.
* In the training log, the response now counts as "Time Network", not "Time Dataloader".

## Speed

12 weeks, 5 modes, batch 2048, A100-80GB, 24 workers (jobs 3347108, 3351591, 3370373):

| response | projection s/batch | training s/batch | min/epoch | RAM (PSS) |
|---|---|---|---|---|
| CPU workers | - | 1.665 | 103 | 538 GB |
| GPU, first version (chunk 256) | 0.76 | 1.59 | 98.5 | |
| GPU, chunk 2048, eager | 0.56 | 1.41 | 87 | 254 GB |
| GPU, chunk 2048, compile | 0.158 | 1.015 | 63 | 237 GB |

With compile, the data wait is ~1 ms: the step is set by the network (0.75 s) and the
projection; the workers alone would deliver a batch every 0.67 s. The default chunk 1024
projects in 0.163 s with 5.9 GB extra GPU memory (2048: 10.5 GB).

## Validation

* `pytest tests/gw/transforms/test_lisa_gpu_transforms.py` (needs lisabeta; also runs on
  the GPU if there is one).
* Cluster: `sbatch misc_scripts/lisa_gpu_response_validation.sh`. Compares both paths on
  real waveforms, then times training steps for both and for several worker counts.
* Cluster: `sbatch misc_scripts/lisa_gpu_response_benchmark.sh`. Times only the projection,
  for several chunk sizes, with and without compile, against an older implementation;
  then validates the fastest settings as above.
