# LISA: response on the GPU, lisabeta waveforms on the CPU

Implementation: `dingo/gw/transforms/lisa_gpu_transforms.py`. The DataLoader workers only
generate the lisabeta modes and sample the extrinsic parameters. The LISA response, the
splines onto the DINGO domain, the mode sum, the time shift, the whitening and the noise
run on the training device, in `train_epoch` and `test_epoch`.

It is a **local** setting, off by default. It does not change the training data, so it can
be switched on or off when resuming a run (edit `<train_dir>/local_settings.yaml`):

```yaml
local:
  lisa_gpu_response: True        # or {chunk_size: 256, compile: False}
```

* `chunk_size`: samples projected at once. Larger chunks mean fewer kernel launches, which
  set most of the time; lower it if the GPU runs out of memory.
* `compile`: fuse the spline evaluation and mode sum with `torch.compile` (Triton). The
  first batch then takes longer while it compiles.
* `data.lisa_settings` applies unchanged, including `response_thinning`, `frozenLISA` and
  `DeltatL` / `Deltat` priors. Only `responseapprox: full` is supported.
* Not supported (raises): BBHx waveforms, tokenization, `two_gpu_split`.
* Building an SVD always uses the CPU path.
* In the training log, the response now counts as "Time Network", not "Time Dataloader".

## Validation

* `pytest tests/gw/transforms/test_lisa_gpu_transforms.py` (needs lisabeta; also runs on
  the GPU if there is one).
* Cluster: `sbatch misc_scripts/lisa_gpu_response_validation.sh`. Compares both paths on
  real waveforms, then times training steps for both and for several worker counts.
* Cluster: `sbatch misc_scripts/lisa_gpu_response_benchmark.sh`. Times only the projection,
  for several chunk sizes, with and without compile, against an older implementation;
  then validates the fastest settings as above.
