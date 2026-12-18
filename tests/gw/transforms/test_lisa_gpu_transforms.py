"""GPU LISA response (lisa_gpu_transforms) against lisabeta and ProjectOntoSpaceDetectors.

Needs lisabeta (for pyresponse and pyspline). Runs on the CPU, and also on the GPU if one
is available. The modes are synthetic: smooth, chirping, with realistic grid sizes.
"""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("lisabeta.lisa.pyresponse")
pytest.importorskip("lisabeta.tools.pyspline")

import lisabeta.lisa.pyresponse as pyresponse
import lisabeta.tools.pyspline as pyspline

from dingo.gw.transforms.detector_transforms import ProjectOntoSpaceDetectors
from dingo.gw.transforms.lisa_gpu_transforms import (
    LISA_ARM_LENGTH,
    YRSID_SI,
    PackLISAModes,
    ProjectLISAModes,
    SelectAsTensors,
    lisa_tdi_response,
    spline_interpolate,
)

T0_S = 47337224.645318404
MODES = [(2, 2), (2, 1), (3, 3), (3, 2), (4, 4)]
MTSUN = 4.925491025543576e-06
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def lisa_settings(**kwargs):
    return {
        "LISAconst": "Proposal",
        "responseapprox": "full",
        "frozenLISA": False,
        "TDIrescaled": True,
        "response_thinning": 8,
        **kwargs,
    }


def random_angles(rng, n):
    return dict(
        inc=np.arccos(rng.uniform(-1, 1, n)),
        phi=rng.uniform(-np.pi, np.pi, n),
        lambd=rng.uniform(-np.pi, np.pi, n),
        beta=np.arcsin(rng.uniform(-1, 1, n)),
        psi=rng.uniform(0, np.pi, n),
    )


def make_modes(rng, batch_size, n_range=(3000, 7900)):
    """PN-like modes, each on its own grid, in the layout of the LISAWaveformGenerator."""
    waveform = {}
    masses = 10 ** rng.uniform(5.5, 6.5, batch_size) * MTSUN
    for lm in MODES:
        m = lm[1]
        mode = {"freq": [], "amp": [], "phase": [], "tf": []}
        for i in range(batch_size):
            M = masses[i]
            n = int(rng.integers(*n_range))
            # Non-uniform steps. Some modes start above f_min, as early higher modes do.
            steps = np.exp(0.3 * np.sin(np.linspace(0, 20, n - 1)))
            u = np.concatenate([[0.0], np.cumsum(steps)]) / np.sum(steps)
            f_low = m / 2 * 1.2e-4 * (M / (1e6 * MTSUN)) ** (-5 / 8)
            f = f_low * (0.25 * m / 2 / M / f_low) ** u
            v = np.pi * M * f * 2 / m
            inspiral = 3 / (128 * 0.22) * v ** (-5 / 3)
            mode["freq"].append(f)
            mode["phase"].append(-m / 2 * inspiral + rng.uniform(-3, 3))
            mode["tf"].append(m / 2 * 5 / 3 * inspiral / f / (2 * np.pi) * -1)
            amp = 1e-20 * f ** (-7 / 6) / (1 + (v / 0.4) ** 4) * rng.uniform(0.1, 1)
            if lm == (3, 2):
                # As in lisabeta's IMRPhenomXHM: complex, from mode mixing.
                amp = amp * np.exp(1j * (0.5 + 2 * np.arctan(v / 0.2)))
            mode["amp"].append(amp)
        waveform[lm] = mode
    return waveform


def make_sample(rng, batch_size, time_shift="DeltatL", **kwargs):
    a = random_angles(rng, batch_size)
    sample = {
        "waveform": make_modes(rng, batch_size, **kwargs),
        "parameters": {
            "inc": a["inc"],
            "phi": a["phi"],
            "dist": np.full(batch_size, 1e5),
            "Deltat": np.zeros(batch_size),
        },
        "extrinsic_parameters": {
            "dist": rng.uniform(2e5, 3e5, batch_size),
            "lambda": a["lambd"],
            "beta": a["beta"],
            "psi": a["psi"],
            "geocent_time": np.full(batch_size, T0_S),
        },
    }
    if time_shift is not None:
        sample["extrinsic_parameters"][time_shift] = rng.uniform(-150, 150, batch_size)
    return sample


def make_domain(n=6000):
    return SimpleNamespace(
        f_min=1.5e-4, sample_frequencies=np.linspace(0, 1, n) ** 2 * 5e-2
    )


def to_device(x, device):
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    return x.to(device)


def project_with_torch(projector, sample, device="cpu", **kwargs):
    packed = PackLISAModes(projector)(sample)
    data = to_device(SelectAsTensors(["lisa_modes"])(packed), device)
    out = ProjectLISAModes(projector, **kwargs)(data)
    return {k: v.cpu().numpy() for k, v in out["waveform"].items()}, packed


def mismatch(a, b):
    overlap = np.sum(a.conj() * b, -1).real
    return 1 - overlap / np.sqrt(np.sum(abs(a) ** 2, -1) * np.sum(abs(b) ** 2, -1))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("rescaled", [True, False])
@pytest.mark.parametrize("const", ["Proposal", "2010"])
def test_response_matches_lisabeta(device, frozen, rescaled, const):
    rng = np.random.default_rng(1)
    n_sources, n_freq = 20, 200
    a = random_angles(rng, n_sources)
    f = np.sort(10 ** rng.uniform(np.log10(2e-5), np.log10(0.1), (n_sources, n_freq)))
    tf = np.sort(rng.uniform(-1e7, 1e3, (n_sources, n_freq)))
    t0_yr = rng.uniform(0, 3, n_sources)
    t0_s = (t0_yr * YRSID_SI)[:, None]
    t = np.broadcast_to(t0_s, tf.shape).copy() if frozen else tf + t0_s
    tensors = {k: torch.as_tensor(v, device=device) for k, v in a.items()}
    for l, m in MODES + [(3, 1), (2, 0), (2, -2)]:
        delay, transfers = lisa_tdi_response(
            torch.as_tensor(f, device=device),
            torch.as_tensor(t, device=device),
            l, m, **tensors, arm_length=LISA_ARM_LENGTH[const], rescaled=rescaled,
        )
        for i in range(n_sources):
            expected = pyresponse.LISAFDresponseTDI3Chan(
                f[i], tf[i], t0_yr[i], l, m, *(a[k][i] for k in a),
                "TDIAET", const, "full", frozen, rescaled,
            ).get_response()
            np.testing.assert_allclose(
                delay[i].cpu().numpy(), expected[0], atol=1e-9, rtol=1e-12
            )
            for channel, e in zip(("chan1", "chan2", "chan3"), expected[1:]):
                ours = transfers[channel][i].cpu().numpy()
                assert np.max(abs(ours - e)) < 1e-11 * np.max(abs(e))


@pytest.mark.parametrize("device", DEVICES)
def test_spline_matches_lisabeta_on_padded_rows(device):
    rng = np.random.default_rng(2)
    lengths = [4, 5, 6, 7, 40, 941, 940, 300]
    N = 960
    x, y = np.full((len(lengths), N), 7.0), np.full((len(lengths), 3, N), 1e30)
    for i, n in enumerate(lengths):
        x[i, :n] = np.cumsum(rng.uniform(0.2, 2.0, n)) / n
        for r in range(3):
            y[i, r, :n] = np.sin((r + 2) * x[i, :n] + r) + (r == 2) * rng.normal(size=n)
    # Includes points exactly on the first and last knots, and outside.
    x_new = np.sort(
        np.concatenate([np.linspace(-0.1, 2.5, 4000)] + [x[i, [0, n - 1]] for i, n in enumerate(lengths)])
    )
    values, inside = spline_interpolate(
        *(torch.as_tensor(v, device=device) for v in (x, y, np.array(lengths), x_new))
    )
    values = (values * inside[:, None]).cpu().numpy()
    for i, n in enumerate(lengths):
        for r in range(3):
            spline = pyspline.CubicSpline(x[i, :n].copy(), y[i, r, :n].copy()).get_spline()
            expected = pyspline.spline_eval_vector(spline, x_new, extrapol_zero=True)
            np.testing.assert_allclose(
                values[i, r], expected, atol=1e-11 * np.max(abs(expected)), rtol=0
            )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "settings, time_shift",
    [
        ({}, "DeltatL"),
        ({}, "Deltat"),
        ({}, None),
        ({"response_thinning": 1}, "DeltatL"),
        ({"frozenLISA": True}, "DeltatL"),
        ({"TDIrescaled": False}, "DeltatL"),
    ],
)
def test_projection_matches_cpu_path(device, settings, time_shift):
    rng = np.random.default_rng(3)
    sample = make_sample(rng, 7, time_shift)
    channels = ["chan1", "chan2", "chan3"]
    projector = ProjectOntoSpaceDetectors(
        "TDIAET", make_domain(), 0.0, channels, lisa_settings(**settings)
    )
    # The CPU transform rescales the mode amplitudes in place.
    cpu = projector(copy.deepcopy(sample))
    ours, packed = project_with_torch(
        projector, sample, device, chunk_size=3, dtype=torch.complex128
    )
    assert list(ours) == channels
    for channel in channels:
        ref = cpu["waveform"][channel]
        assert ours[channel].shape == ref.shape
        np.testing.assert_array_equal(ours[channel] == 0, ref == 0)
        assert np.max(mismatch(ours[channel], ref)) < 1e-13
        assert np.max(abs(ours[channel] - ref)) < 1e-6 * np.max(abs(ref))
    assert packed["parameters"].keys() == cpu["parameters"].keys()
    for k, v in cpu["parameters"].items():
        np.testing.assert_array_equal(packed["parameters"][k], v)
    assert packed["extrinsic_parameters"] == cpu["extrinsic_parameters"] == {}


def test_chunk_size_and_string_mode_keys_do_not_matter():
    sample = make_sample(np.random.default_rng(4), 5, n_range=(500, 900))
    projector = ProjectOntoSpaceDetectors(
        "TDIAET", make_domain(1000), 0.0, ["chan1", "chan2"], lisa_settings()
    )
    a, _ = project_with_torch(projector, sample, chunk_size=1)
    sample["waveform"] = {str(k): v for k, v in sample["waveform"].items()}
    b, _ = project_with_torch(projector, sample, chunk_size=64)
    assert list(a) == ["chan1", "chan2"]
    for k in a:
        assert a[k].dtype == np.complex64
        assert np.max(abs(a[k] - b[k])) < 1e-6 * np.max(abs(a[k]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compile is meant for CUDA")
def test_compiled_projection_matches_eager():
    sample = make_sample(np.random.default_rng(8), 7, n_range=(500, 900))
    projector = ProjectOntoSpaceDetectors(
        "TDIAET", make_domain(1000), 0.0, ["chan1", "chan2"], lisa_settings()
    )
    # Chunks of 4 and 3: the compiled function must handle a second shape.
    kwargs = dict(device="cuda", chunk_size=4, dtype=torch.complex128)
    eager, _ = project_with_torch(projector, copy.deepcopy(sample), **kwargs)
    compiled, _ = project_with_torch(projector, sample, compile=True, **kwargs)
    for k in eager:
        assert np.max(abs(compiled[k] - eager[k])) < 1e-12 * np.max(abs(eager[k]))
        np.testing.assert_array_equal(compiled[k] == 0, eager[k] == 0)


def test_complex_mode_amplitude_is_kept():
    """lisabeta's XHM (3,2) amplitude is complex; dropping its imaginary part must show."""
    sample = make_sample(np.random.default_rng(7), 3, n_range=(500, 900))
    projector = ProjectOntoSpaceDetectors(
        "TDIAET", make_domain(1000), 0.0, ["chan1"], lisa_settings()
    )
    packed = PackLISAModes(projector)(sample)["lisa_modes"]
    i = [tuple(lm) for lm in packed["lm"]].index((3, 2))
    assert np.iscomplexobj(packed["resp_amp"])
    assert np.max(abs(packed["resp_amp"][i].imag)) > 0.1 * np.max(abs(packed["resp_amp"][i]))
    with pytest.raises(ValueError):
        sample["waveform"][(2, 2)]["tf"][0] = sample["waveform"][(2, 2)]["tf"][0] + 0j
        PackLISAModes(projector)(sample)


def test_packing_does_not_modify_the_input():
    sample = make_sample(np.random.default_rng(5), 3, n_range=(500, 900))
    amp = sample["waveform"][(2, 2)]["amp"][0].copy()
    keys = set(sample["extrinsic_parameters"])
    projector = ProjectOntoSpaceDetectors(
        "TDIAET", make_domain(1000), 0.0, ["chan1"], lisa_settings()
    )
    PackLISAModes(projector)(sample)
    np.testing.assert_array_equal(sample["waveform"][(2, 2)]["amp"][0], amp)
    assert set(sample["extrinsic_parameters"]) == keys


@pytest.mark.parametrize(
    "settings", [{"responseapprox": "lowf"}, {"LISAconst": "Unknown"}]
)
def test_unsupported_settings_raise(settings):
    projector = ProjectOntoSpaceDetectors(
        "TDIAET", make_domain(1000), 0.0, ["chan1"], lisa_settings(**settings)
    )
    with pytest.raises(NotImplementedError):
        PackLISAModes(projector)


# ----------------------------------------------------------------------------------------
# End to end: set_train_transforms -> DataLoader -> train_epoch / test_epoch
# ----------------------------------------------------------------------------------------

BATCH_SIZE = 4


class RecordingModel:
    """Stands in for the posterior model; keeps what the network would be given."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.epoch = 1
        self.network = torch.nn.Linear(1, 1).to(device)
        self.optimizer = torch.optim.SGD(self.network.parameters(), lr=0.0)
        self.batches = []

    def loss(self, theta, *context):
        self.batches.append([x.detach().cpu().numpy() for x in (theta, *context)])
        return self.network(theta[:, :1]).mean()


def build_wfd(n_samples):
    from dingo.gw.dataset.waveform_dataset import WaveformDataset
    from dingo.gw.domains import UniformFrequencyDomain

    domain = UniformFrequencyDomain(f_min=2e-4, f_max=2e-2, delta_f=1e-5)
    rng = np.random.default_rng(6)
    a = random_angles(rng, n_samples)
    parameters = pd.DataFrame(
        {
            "Mchirp": rng.uniform(1e6, 2e6, n_samples),
            "inc": a["inc"],
            "phi": a["phi"],
            "dist": 1e5,
            "Deltat": 0.0,
        }
    )
    return WaveformDataset(
        dictionary={
            "parameters": parameters,
            "polarizations": make_modes(rng, n_samples, n_range=(500, 900)),
            "settings": {
                "domain": domain.domain_dict,
                "waveform_generator": {"LISA": True},
            },
        }
    )


def data_settings(**kwargs):
    return {
        "detector_type": "LISA",
        "detectors": ["chan1", "chan2"],
        "lisa_settings": lisa_settings(),
        "ref_time": 0.0,
        "window": {"type": "tukey", "f_s": 0.2, "T": 1e5, "roll_off": 1e4},
        "extrinsic_prior": {
            "dist": "bilby.core.prior.Uniform(minimum=2e5, maximum=3e5)",
            "lambda": "bilby.core.prior.Uniform(minimum=-np.pi, maximum=np.pi)",
            "beta": "bilby.core.prior.Uniform(minimum=-np.pi/2, maximum=np.pi/2)",
            "psi": "bilby.core.prior.Uniform(minimum=0.0, maximum=np.pi)",
            "geocent_time": f"bilby.core.prior.analytical.DeltaFunction({T0_S})",
            "DeltatL": "bilby.core.prior.Uniform(minimum=-150.0, maximum=150.0)",
        },
        "inference_parameters": ["Mchirp", "inc", "dist", "lambda", "beta", "DeltatL"],
        **kwargs,
    }


def run_epochs(wfd, device, num_workers=0):
    import bilby
    from dingo.core.posterior_models.base_model import test_epoch, train_epoch
    from dingo.core.utils.torchutils import build_train_and_test_loaders

    torch.manual_seed(0)
    np.random.seed(0)
    bilby.core.utils.random.seed(0)
    train, test, _ = build_train_and_test_loaders(wfd, 0.75, BATCH_SIZE, num_workers)
    pm = RecordingModel(device)
    train_epoch(pm, train)
    test_epoch(pm, test)
    return pm.batches


@pytest.fixture
def asd_path(tmp_path):
    from dingo.gw.noise.asd_dataset import ASDDataset

    domain = build_wfd(1).domain
    asd = np.full((1, len(domain)), 3e-20)
    path = str(tmp_path / "asds.hdf5")
    ASDDataset(
        dictionary={
            "asds": {"chan1": asd, "chan2": 2 * asd},
            "gps_times": {"chan1": np.zeros(1), "chan2": np.zeros(1)},
            "settings": {"domain_dict": domain.domain_dict},
        }
    ).to_file(path)
    return path


def configured_wfd(asd_path, gpu, settings, n_samples=3 * BATCH_SIZE):
    from dingo.gw.training.train_builders import (
        configure_lisa_gpu_response,
        set_train_transforms,
    )

    wfd = build_wfd(n_samples)
    if gpu:
        # torch.compile is on by default; on the CPU it needs a working C++ compiler.
        gpu = {"compile": False, **(gpu if isinstance(gpu, dict) else {})}
    configure_lisa_gpu_response(wfd, {"lisa_gpu_response": gpu}, settings)
    set_train_transforms(wfd, settings, asd_path, print_output=False)
    return wfd


@pytest.mark.parametrize("device", DEVICES)
def test_network_input_matches_cpu_path(asd_path, device):
    settings = data_settings(zero_noise=True)
    reference = run_epochs(configured_wfd(asd_path, False, settings), device)
    gpu = {"chunk_size": 3, "compile": device == "cuda"}
    ours = run_epochs(configured_wfd(asd_path, gpu, settings), device)
    assert [len(b[0]) for b in ours] == [4, 4, 1, 3]  # 9 training, 3 test samples
    assert len(reference) == len(ours)
    for batch, ref in zip(ours, reference):
        assert len(batch) == len(ref) == 2
        for a, b in zip(batch, ref):
            assert a.shape == b.shape and a.dtype == b.dtype == np.float32
        np.testing.assert_array_equal(batch[0], ref[0])
        np.testing.assert_allclose(
            batch[1], ref[1], rtol=0, atol=2e-6 * np.max(abs(ref[1][:, :, :2]))
        )
        np.testing.assert_allclose(batch[1][:, :, 2], ref[1][:, :, 2], rtol=1e-6)


def test_noise_and_worker_processes(asd_path):
    noisy = configured_wfd(asd_path, True, data_settings())
    clean = configured_wfd(asd_path, True, data_settings(zero_noise=True))
    noise = [
        a[1][:, :, :2] - b[1][:, :, :2]
        for a, b in zip(run_epochs(noisy, "cpu"), run_epochs(clean, "cpu"))
    ]
    assert np.std(noise[0]) == pytest.approx(1, abs=0.02)
    batches = run_epochs(noisy, "cpu", num_workers=2)
    assert [len(b[0]) for b in batches] == [4, 4, 1, 3]


def test_svd_path_is_unaffected(asd_path):
    from dingo.gw.training.train_builders import set_train_transforms
    from dingo.gw.transforms import AddWhiteNoiseComplex, UnpackDict

    settings = data_settings()
    wfd = configured_wfd(asd_path, True, settings)
    assert wfd.device_transform is not None
    set_train_transforms(
        wfd, settings, asd_path, [AddWhiteNoiseComplex, UnpackDict], print_output=False
    )
    assert wfd.device_transform is None and not wfd.returns_batched_output
    names = [type(t).__name__ for t in wfd.transform.transforms]
    assert "ProjectOntoSpaceDetectors" in names and "PackLISAModes" not in names


def test_default_settings():
    from dingo.gw.training.train_builders import configure_lisa_gpu_response

    wfd = SimpleNamespace(settings={"waveform_generator": {}})
    configure_lisa_gpu_response(wfd, {"lisa_gpu_response": True}, data_settings())
    assert wfd.lisa_gpu_response == {"chunk_size": 1024, "compile": True}
    configure_lisa_gpu_response(
        wfd, {"lisa_gpu_response": {"compile": False}}, data_settings()
    )
    assert wfd.lisa_gpu_response == {"chunk_size": 1024, "compile": False}


@pytest.mark.parametrize(
    "local, settings, generator",
    [
        ({"lisa_gpu_response": {"chunksize": 3}}, {}, {}),
        ({"lisa_gpu_response": True}, {}, {"BBHx": True}),
        ({"lisa_gpu_response": True}, {"tokenization": {}}, {}),
        ({"lisa_gpu_response": True, "two_gpu_split": True}, {}, {}),
    ],
)
def test_invalid_configurations_raise(local, settings, generator):
    from dingo.gw.training.train_builders import configure_lisa_gpu_response

    wfd = SimpleNamespace(settings={"waveform_generator": generator})
    with pytest.raises((ValueError, NotImplementedError)):
        configure_lisa_gpu_response(wfd, local, data_settings(**settings))
