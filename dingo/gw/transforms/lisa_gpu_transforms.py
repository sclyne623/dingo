"""
LISA response and projection on the GPU, for lisabeta modes generated on the CPU.

ProjectOntoSpaceDetectors does everything in the DataLoader workers. Here the work is
split in two:

* PackLISAModes (worker, numpy): turns a batch of lisabeta modes into padded arrays.
  Only the mode generation itself stays on the CPU.
* ProjectLISAModes (training process, torch): LISA response on the thinned grid, splines
  onto the DINGO domain, sum over modes, coalescence-time shift.

The result is the same as ProjectOntoSpaceDetectors with the same response_thinning, up to
floating-point rounding. The response is a batched port of lisabeta's
EvalLISAFDresponseTDI3Chan (lisabeta/lisa/LISAresponse.c, Marsat et al. arXiv:2003.00357)
for TDIAET, responseapprox = "full". The splines are lisabeta's not-a-knot cubic splines
(lisabeta/tools/spline.c); the tridiagonal systems are solved by parallel cyclic reduction,
since a sequential sweep is slow on a GPU.

Do not replace lisa_tdi_response by BBHx's LISATDIResponse without checking it against
lisabeta first: the formula in its source (v1.1.0 and later) does not agree with lisabeta.
"""

import ast
from math import factorial

import numpy as np
import torch

from dingo.gw.transforms.detector_transforms import (
    ProjectOntoSpaceDetectors,
    response_thinning_indices,
)

__all__ = [
    "PackLISAModes",
    "ProjectLISAModes",
    "SelectAsTensors",
    "check_gpu_response_supported",
    "lisa_tdi_response",
    "spline_interpolate",
]

# lisabeta/constants.h
C_SI = 299792458.0
AU_SI = 149597870700.0
YRSID_SI = 31558149.763545600
EARTH_ORBIT_OMEGA_SI = 1.9909865927683785e-07

# Arm length (m) of the lisabeta constellations in pyresponse.LISAconstDict.
LISA_ARM_LENGTH = {"Proposal": 2.5e9, "2010": 5e9}

SQRT3 = np.sqrt(3.0)
CHANNELS = ("chan1", "chan2", "chan3")


# ----------------------------------------------------------------------------------------
# Response
# ----------------------------------------------------------------------------------------


def spin_weighted_ylm(l, m, theta, phi):
    """Spin-weight -2 spherical harmonic, lisabeta convention. theta, phi: real tensors."""
    s = -2
    c, sn = torch.cos(theta / 2), torch.sin(theta / 2)
    norm = np.sqrt(
        (2 * l + 1) / (4 * np.pi)
        * factorial(l + m) * factorial(l - m) * factorial(l + s) * factorial(l - s)
    )
    total = torch.zeros_like(theta)
    for k in range(max(0, m + s), min(l + m, l + s) + 1):
        denominator = (
            factorial(l + m - k) * factorial(l + s - k) * factorial(k) * factorial(k - s - m)
        )
        total = total + (-1) ** k / denominator * c ** (2 * l + m + s - 2 * k) * sn ** (
            2 * k - s - m
        )
    return torch.polar(torch.ones_like(phi), m * phi) * (norm * total)


def _cexp(x):
    return torch.polar(torch.ones_like(x), x)


def lisa_tdi_response(
    f, t, l, m, inc, phi, lambd, beta, psi, arm_length=2.5e9, rescaled=True, channels=CHANNELS
):
    """
    LISA TDI A, E, T transfer functions for one mode and a batch of sources.

    Parameters
    ----------
    f, t : tensors [B, K], float64
        Frequencies (Hz) and SSB times t(f) (s), including the orbital reference time t0.
    l, m : int
    inc, phi, lambd, beta, psi : tensors [B], float64
    arm_length : float
    rescaled : bool
        lisabeta's TDIrescaled.
    channels : tuple of "chan1" (A), "chan2" (E), "chan3" (T)

    Returns
    -------
    phaseRdelay : tensor [B, K]
    transfers : dict channel -> complex tensor [B, K]
    """
    inc, phi, lambd, beta, psi = (x[:, None] for x in (inc, phi, lambd, beta, psi))

    # Source frame: h = H+ (u u - v v) + Hx (u v + v u), propagating along k.
    cl, sl, cb, sb = torch.cos(lambd), torch.sin(lambd), torch.cos(beta), torch.sin(beta)
    cp, sp = torch.cos(psi), torch.sin(psi)
    u = (cp * sl - cl * sb * sp, -cl * cp - sb * sl * sp, cb * sp)
    v = (-cl * cp * sb - sl * sp, -cp * sb * sl + cl * sp, cb * cp)
    k = (-cb * cl, -cb * sl, -sb)

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    ylm = spin_weighted_ylm(l, m, inc, phi)
    ylmm = (-1) ** l * spin_weighted_ylm(l, -m, inc, phi).conj()
    y_plus = 0.5 * (ylm + ylmm)
    y_cross = 0.5j * (ylm - ylmm)

    # Spacecraft positions relative to the constellation centre, in units of the arm length.
    alpha = EARTH_ORBIT_OMEGA_SI * t
    c, s = torch.cos(alpha), torch.sin(alpha)
    a = 1 / (2 * SQRT3)
    p1 = (-a * (1 + s * s), a * c * s, -a * SQRT3 * c)
    p2 = (
        a / 2 * (SQRT3 * c * s + 1 + s * s),
        a / 2 * (-c * s - SQRT3 * (1 + c * c)),
        -a * SQRT3 / 2 * (SQRT3 * s - c),
    )
    p3 = (
        a / 2 * (-SQRT3 * c * s + 1 + s * s),
        a / 2 * (-c * s + SQRT3 * (1 + c * c)),
        -a * SQRT3 / 2 * (-SQRT3 * s - c),
    )

    x = np.pi * arm_length / C_SI * f
    # exp(-i phaseRdelay) is scaled out of the transfer functions, as in lisabeta, so the
    # positions above must be relative to the centre (not SSB positions).
    phaseRdelay = 2 * np.pi * AU_SI / C_SI * f * (k[0] * c + k[1] * s)

    def one_arm(pa, pb):
        """G_ab and G_ba for the arm from spacecraft a to b."""
        n = tuple(q - p for p, q in zip(pa, pb))
        kn = dot(k, n)
        nu, nv = dot(n, u), dot(n, v)
        common = (
            1j * x
            * ((nu * nu - nv * nv) * y_plus + 2 * nu * nv * y_cross)
            * _cexp(x * (1 + dot(k, pa) + dot(k, pb)))
        )
        # torch.sinc(y) = sin(pi y) / (pi y)
        return (
            common * torch.sinc(x / np.pi * (1 - kn)),
            common * torch.sinc(x / np.pi * (1 + kn)),
        )

    G12, G21 = one_arm(p1, p2)
    G23, G32 = one_arm(p2, p3)
    G31, G13 = one_arm(p3, p1)

    z = _cexp(2 * x)
    if rescaled:
        factor_AE = factor_T = 1.0
    else:
        factor_AE = 1j * np.sqrt(2) * torch.sin(2 * x) * z
        factor_T = 2 * np.sqrt(2) * torch.sin(2 * x) * torch.sin(x) * _cexp(3 * x)

    transfers = {}
    for channel in channels:
        if channel == "chan1":
            transfers[channel] = factor_AE * (
                (1 + z) * (G31 + G13) - G23 - z * G32 - G21 - z * G12
            )
        elif channel == "chan2":
            transfers[channel] = factor_AE / SQRT3 * (
                (1 - z) * (G13 - G31) + (2 + z) * (G12 - G32) + (1 + 2 * z) * (G21 - G23)
            )
        elif channel == "chan3":
            transfers[channel] = factor_T * 2 / np.sqrt(6) * (
                G21 - G12 + G32 - G23 + G13 - G31
            )
        else:
            raise ValueError(f"Unknown LISA channel {channel!r}.")
    return phaseRdelay, transfers


# ----------------------------------------------------------------------------------------
# Batched cubic splines on padded grids
# ----------------------------------------------------------------------------------------


def _shift(x, s):
    """x[..., i - s], with zeros where i - s is out of range."""
    out = torch.zeros_like(x)
    if s > 0:
        out[..., s:] = x[..., :-s]
    else:
        out[..., :s] = x[..., -s:]
    return out


# Parallel cyclic reduction steps. Each one squares the (already < 1) ratio of off-diagonal
# to diagonal elements, so after 7 steps the couplings are far below float64 precision and
# the remaining steps would change nothing.
PCR_STEPS = 7


def notaknot_second_coefficients(x, y, n):
    """
    Quadratic coefficients of lisabeta's not-a-knot cubic splines (BuildNotAKnotSpline).

    Parameters
    ----------
    x : tensor [B, N]
        Knots; row i is increasing up to n[i] points. Values beyond are ignored.
    y : tensor [B, R, N]
        R functions on the same knots.
    n : integer tensor [B]
        Number of knots per row, >= 4.

    Returns
    -------
    tensor [B, R, N], zero beyond n[i].
    """
    N = x.shape[-1]
    last = n[:, None]
    i = torch.arange(N, device=x.device)[None]
    h = torch.where(i[:, :-1] < last - 1, x[:, 1:] - x[:, :-1], 1.0)
    slope = (y[..., 1:] - y[..., :-1]) / h[:, None]

    # Row j is the equation for the coefficient at knot j + 1, j = 0 ... n - 3.
    j = i[:, : N - 2]
    valid = j <= last - 3
    h0, h1 = h[:, :-1], h[:, 1:]
    diag = 2 * (h0 + h1)
    lower = h0.clone()
    upper = h1.clone()
    # Not-a-knot conditions at both ends.
    first, final = j == 0, j == last - 3
    diag = diag + torch.where(first, h0 + h0**2 / h1, 0.0)
    upper = upper - torch.where(first, h0**2 / h1, 0.0)
    diag = diag + torch.where(final, h1 + h1**2 / h0, 0.0)
    lower = lower - torch.where(final, h1**2 / h0, 0.0)
    lower = torch.where(valid & ~first, lower / diag, 0.0)[:, None]
    upper = torch.where(valid & ~final, upper / diag, 0.0)[:, None]
    rhs = 3 * (slope[..., 1:] - slope[..., :-1]) / diag[:, None]
    rhs = torch.where(valid[:, None], rhs, 0.0)

    shift = 1
    for _ in range(PCR_STEPS):
        if shift >= N - 2:
            break
        scale = 1 / (1 - lower * _shift(upper, shift) - upper * _shift(lower, -shift))
        rhs = scale * (rhs - lower * _shift(rhs, shift) - upper * _shift(rhs, -shift))
        lower, upper = (
            -scale * lower * _shift(lower, shift),
            -scale * upper * _shift(upper, -shift),
        )
        shift *= 2

    out = torch.zeros_like(y)
    out[..., 1:-1] = rhs
    out[..., 0] = out[..., 1] - (h[:, :1] / h[:, 1:2]) * (out[..., 2] - out[..., 1])

    def at(a, offset):
        index = (n + offset)[:, None, None].expand(-1, a.shape[1], 1)
        return torch.gather(a, -1, index)

    h_ = h[:, None]
    end = at(out, -2) + at(h_, -2) / at(h_, -3) * (at(out, -2) - at(out, -3))
    out.scatter_(-1, (n - 1)[:, None, None].expand(-1, y.shape[1], 1), end)
    return out


def spline_interpolate(x, y, n, x_new):
    """
    Interpolate with lisabeta's not-a-knot cubic splines.

    Parameters
    ----------
    x, y, n : see notaknot_second_coefficients
    x_new : tensor [F], increasing

    Returns
    -------
    values : tensor [B, R, F]
        Outside the knots of a row the values are meaningless; use the mask.
    inside : bool tensor [B, F]
    """
    B, R, N = y.shape
    p2 = notaknot_second_coefficients(x, y, n)
    i = torch.arange(N, device=x.device)[None]
    knots = torch.where(i < n[:, None], x, torch.inf)
    x_new = x_new[None].expand(B, -1)
    # Segment i with knots[i] < x_new <= knots[i + 1], as in EvalCubicSplineOnVector.
    seg = torch.searchsorted(knots, x_new.contiguous()) - 1
    seg = torch.minimum(seg.clamp(min=0), (n - 2)[:, None])
    x_end = torch.gather(x, 1, (n - 1)[:, None])
    inside = (x_new >= x[:, :1]) & (x_new <= x_end)

    x0 = torch.gather(x, 1, seg)
    h = (torch.gather(x, 1, seg + 1) - x0)[:, None]
    dx = (x_new - x0)[:, None]
    seg = seg[:, None].expand(-1, R, -1)
    y0, y1 = torch.gather(y, 2, seg), torch.gather(y, 2, seg + 1)
    a0, a1 = torch.gather(p2, 2, seg), torch.gather(p2, 2, seg + 1)
    b = (y1 - y0) / h - h / 3 * (a1 + 2 * a0)
    values = y0 + dx * (b + dx * (a0 + dx * (a1 - a0) / (3 * h)))
    return values, inside


# ----------------------------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------------------------


def _pad_stack(rows, multiple=64, dtype=np.float64):
    """Stack 1D arrays of different lengths, repeating the last value of each row."""
    n = max(len(r) for r in rows)
    n = -(-n // multiple) * multiple
    out = np.empty((len(rows), n), dtype=dtype)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
        out[i, len(r) :] = r[-1]
    return out


def _real_array(x, name):
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise ValueError(f"Expected a real {name!r} array from lisabeta, got {x.dtype}.")
    return x.astype(np.float64, copy=False).ravel()


class PackLISAModes(object):
    """
    Pack a batch of lisabeta modes for ProjectLISAModes (runs in the DataLoader workers).

    Replaces sample["waveform"] by sample["lisa_modes"], a flat dict of arrays:

        lm                                int64   [M, 2]
        freq, phase                       float64 [M, B, N]   each mode's full grid
        n                                 int64   [M, B]      points used in freq, phase
        resp_freq, resp_tf                float64 [M, B, K]   thinned grid
        resp_amp                          complex128 [M, B, K]
        resp_n                            int64   [M, B]
        t0_s, inc, phi, lambda, beta, psi float64 [B]
        time_shift                        float64 [B]         only with Deltat / DeltatL

    The amplitudes are already rescaled to the sampled distance. sample["parameters"] is
    updated exactly as by ProjectOntoSpaceDetectors.

    Parameters
    ----------
    projector : ProjectOntoSpaceDetectors
        Supplies the LISA settings (including response_thinning) and parameter handling.
    """

    def __init__(self, projector: ProjectOntoSpaceDetectors):
        check_gpu_response_supported(projector)
        self.projector = projector

    def __call__(self, input_sample):
        sample = input_sample.copy()
        parameters = sample["parameters"].copy()
        extrinsic_parameters = sample["extrinsic_parameters"].copy()
        waveform = sample.pop("waveform")
        rp = self.projector._pop_response_parameters(parameters, extrinsic_parameters)

        modes = list(waveform.keys())
        batch_size = len(waveform[modes[0]]["freq"])

        def per_sample(v):
            v = np.asarray(v, dtype=np.float64).ravel()
            return np.broadcast_to(v, (batch_size,)).copy()

        d_ratio = per_sample(np.asarray(rp["d_ref"]) / np.asarray(rp["d_new"]))
        # t0 in years is what lisabeta receives; it converts back with YRSID_SI.
        packed = {
            "t0_s": per_sample(rp["t0"]) * YRSID_SI,
            "inc": per_sample(rp["inc"]),
            "phi": per_sample(rp["phi"]),
            "lambda": per_sample(rp["lambd"]),
            "beta": per_sample(rp["beta"]),
            "psi": per_sample(rp["psi"]),
        }
        if rp["time_shift"] is not None:
            packed["time_shift"] = per_sample(rp["time_shift"])

        keys = ("freq", "phase", "resp_freq", "resp_tf", "resp_amp")
        rows = {key: [] for key in keys}
        n, resp_n = [], []
        for lm in modes:
            mode = waveform[lm]
            for i in range(batch_size):
                freq, phase, tf = (
                    _real_array(mode[key][i], key) for key in ("freq", "phase", "tf")
                )
                # lisabeta's XHM (3,2) mode has a complex amplitude.
                amp = np.asarray(mode["amp"][i], dtype=np.complex128).ravel()
                sel = response_thinning_indices(
                    len(freq), self.projector.response_thinning
                )
                rows["freq"].append(freq)
                rows["phase"].append(phase)
                rows["resp_freq"].append(freq[sel])
                rows["resp_tf"].append(tf[sel])
                rows["resp_amp"].append(amp[sel] * d_ratio[i])
                n.append(len(freq))
                resp_n.append(len(sel))
        shape = (len(modes), batch_size)
        for key in keys:
            dtype = np.complex128 if key == "resp_amp" else np.float64
            packed[key] = _pad_stack(rows[key], dtype=dtype).reshape(*shape, -1)
        packed["n"] = np.array(n, dtype=np.int64).reshape(shape)
        packed["resp_n"] = np.array(resp_n, dtype=np.int64).reshape(shape)
        packed["lm"] = np.array(
            [ast.literal_eval(lm) if isinstance(lm, str) else lm for lm in modes],
            dtype=np.int64,
        )

        self.projector._store_response_parameters(parameters, rp)
        sample["parameters"] = parameters
        sample["extrinsic_parameters"] = extrinsic_parameters
        sample["lisa_modes"] = packed
        return sample


def check_gpu_response_supported(projector: ProjectOntoSpaceDetectors):
    """Raise if the LISA settings are not covered by lisa_tdi_response."""
    if projector.detector_type != "TDIAET":
        raise NotImplementedError(
            f"The GPU LISA response supports TDIAET, not {projector.detector_type}."
        )
    if projector.responseapprox != "full":
        raise NotImplementedError(
            "The GPU LISA response supports responseapprox='full', not "
            f"{projector.responseapprox!r}."
        )
    if projector.LISAconst not in LISA_ARM_LENGTH:
        raise NotImplementedError(
            f"The GPU LISA response supports LISAconst in {list(LISA_ARM_LENGTH)}, not "
            f"{projector.LISAconst!r}."
        )


class ProjectLISAModes(object):
    """
    LISA response and projection of packed lisabeta modes, in torch.

    Takes sample["lisa_modes"] from PackLISAModes, as tensors on the target device, and
    returns sample["waveform"] = {channel: complex tensor [B, F]}.

    Parameters
    ----------
    projector : ProjectOntoSpaceDetectors
        Supplies domain, channels and LISA settings.
    chunk_size : int
        Samples processed at once. Bounds the memory for intermediate results.
    dtype : torch.dtype
        Precision of the output strain. Everything before is float64. complex64 is enough
        for training, where the network input is float32.
    """

    def __init__(self, projector, chunk_size=256, dtype=torch.complex64):
        check_gpu_response_supported(projector)
        self.arm_length = LISA_ARM_LENGTH[projector.LISAconst]
        self.rescaled = bool(projector.TDIrescaled)
        self.frozen = bool(projector.frozenLISA)
        self.channels = tuple(c for c in CHANNELS if c in projector.channels)
        self.chunk_size = int(chunk_size)
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        self.dtype = dtype
        self.f_min = float(projector.domain.f_min)
        self.frequencies = np.asarray(projector.domain.sample_frequencies, dtype=np.float64)
        self._frequency_cache = {}

    def _domain_frequencies(self, device):
        if device not in self._frequency_cache:
            self._frequency_cache[device] = torch.as_tensor(self.frequencies, device=device)
        return self._frequency_cache[device]

    @torch.no_grad()
    def __call__(self, input_sample):
        sample = input_sample.copy()
        packed = sample.pop("lisa_modes")
        batch_size = len(packed["t0_s"])
        f = self._domain_frequencies(packed["t0_s"].device)
        strain = torch.empty(
            (len(self.channels), batch_size, len(f)), dtype=self.dtype, device=f.device
        )
        lm = packed["lm"].tolist()
        for start in range(0, batch_size, self.chunk_size):
            chunk = slice(start, min(start + self.chunk_size, batch_size))
            strain[:, chunk] = self._project(packed, lm, chunk, f)
        sample["waveform"] = dict(zip(self.channels, strain))
        # SampleNoiseASD reads the batch size from sample["parameters"].
        sample.setdefault("parameters", {"t0_s": packed["t0_s"]})
        return sample

    def _project(self, packed, lm, chunk, f):
        angles = [packed[k][chunk] for k in ("inc", "phi", "lambda", "beta", "psi")]
        t0_s = packed["t0_s"][chunk, None]
        total = torch.zeros(
            (len(self.channels), len(t0_s), len(f)), dtype=torch.complex128, device=f.device
        )
        for i, (l, m) in enumerate(lm):
            resp_f, resp_tf, resp_amp = (
                packed[k][i, chunk] for k in ("resp_freq", "resp_tf", "resp_amp")
            )
            t = t0_s.expand_as(resp_tf) if self.frozen else resp_tf + t0_s
            delay, transfers = lisa_tdi_response(
                resp_f, t, l, m, *angles,
                arm_length=self.arm_length, rescaled=self.rescaled, channels=self.channels,
            )
            # Smooth response quantities on the thinned grid ...
            y = [delay]
            for channel in self.channels:
                camp = resp_amp * transfers[channel]
                y += [camp.real, camp.imag]
            smooth, inside = spline_interpolate(
                resp_f, torch.stack(y, 1), packed["resp_n"][i, chunk], f
            )
            # ... and the mode's phase on its full grid.
            phase, _ = spline_interpolate(
                packed["freq"][i, chunk],
                packed["phase"][i, chunk][:, None],
                packed["n"][i, chunk],
                f,
            )
            phasor = _cexp(phase[:, 0] + smooth[:, 0]) * (inside & (f >= self.f_min))
            for j in range(len(self.channels)):
                total[j] += torch.complex(smooth[:, 1 + 2 * j], smooth[:, 2 + 2 * j]) * phasor
        if "time_shift" in packed:
            total *= _cexp(2 * np.pi * f * packed["time_shift"][chunk, None])
        return total


class SelectAsTensors(object):
    """
    Keep selected_keys and convert (nested dicts of) numpy arrays to torch tensors, so the
    DataLoader hands them over in shared memory instead of pickling them.
    """

    def __init__(self, selected_keys):
        self.selected_keys = selected_keys

    def _convert(self, x):
        if isinstance(x, dict):
            return {k: self._convert(v) for k, v in x.items()}
        return torch.as_tensor(x)

    def __call__(self, input_sample):
        return {k: self._convert(input_sample[k]) for k in self.selected_keys}
