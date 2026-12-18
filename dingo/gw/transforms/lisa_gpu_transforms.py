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
    y_plus, y_cross = plus_cross_factors(l, m, inc, phi)
    return tdi_transfer_functions(
        f, t, y_plus, y_cross, lambd, beta, psi, arm_length, rescaled, channels
    )


def plus_cross_factors(l, m, inc, phi):
    """
    Factors of h+ and hx in mode (l, m), as in lisabeta: [B] complex each.

    h+ = y_plus h_lm and hx = y_cross h_lm for a mode with only positive frequencies.
    """
    ylm = spin_weighted_ylm(l, m, inc, phi)
    ylmm = (-1) ** l * spin_weighted_ylm(l, -m, inc, phi).conj()
    return 0.5 * (ylm + ylmm), 0.5j * (ylm - ylmm)


def tdi_transfer_functions(
    f, t, y_plus, y_cross, lambd, beta, psi, arm_length=2.5e9, rescaled=True,
    channels=CHANNELS,
):
    """
    lisa_tdi_response with the mode's plus_cross_factors given, so that rows of f and t
    can belong to different modes. y_plus, y_cross: [B] complex; the rest as there.
    """
    y_plus, y_cross, lambd, beta, psi = (
        x[:, None] for x in (y_plus, y_cross, lambd, beta, psi)
    )

    # Source frame: h = H+ (u u - v v) + Hx (u v + v u), propagating along k.
    cl, sl, cb, sb = torch.cos(lambd), torch.sin(lambd), torch.cos(beta), torch.sin(beta)
    cp, sp = torch.cos(psi), torch.sin(psi)
    u = (cp * sl - cl * sb * sp, -cl * cp - sb * sl * sp, cb * sp)
    v = (-cl * cp * sb - sl * sp, -cp * sb * sl + cl * sp, cb * cp)
    k = (-cb * cl, -cb * sl, -sb)

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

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
    if s > 0:
        return torch.nn.functional.pad(x[..., :-s], (s, 0))
    return torch.nn.functional.pad(x[..., -s:], (0, -s))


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


def spline_tables(x, y, n):
    """
    Polynomial coefficients of lisabeta's not-a-knot cubic splines, segment by segment.

    Parameters
    ----------
    x, y, n : see notaknot_second_coefficients

    Returns
    -------
    tensor [B, 4, R, N]
        On [x_i, x_i+1], y = sum_j table[:, j, :, i] (x - x_i)^j. Columns i >= n - 1 are
        never used by spline_evaluate.
    """
    a = notaknot_second_coefficients(x, y, n)
    B, R, N = y.shape
    i = torch.arange(N - 1, device=x.device)[None]
    h = torch.where(i < n[:, None] - 1, x[:, 1:] - x[:, :-1], 1.0)[:, None]
    a0, a1 = a[..., :-1], a[..., 1:]
    table = y.new_zeros((B, 4, R, N))
    table[:, 0] = y
    table[:, 1, :, :-1] = (y[..., 1:] - y[..., :-1]) / h - h / 3 * (a1 + 2 * a0)
    table[:, 2] = a
    table[:, 3, :, :-1] = (a1 - a0) / (3 * h)
    return table


def spline_segments(x, n, x_new):
    """
    Where to evaluate splines on knots x [B, N] (n [B] used) at x_new [F], increasing.

    Returns
    -------
    seg : int64 tensor [B, F]
        Segment i with x_i < x_new <= x_i+1, as in lisabeta's EvalCubicSplineOnVector,
        clamped to the first and last segment.
    dx : tensor [B, F]
        x_new - x_seg.
    inside : bool tensor [B, F]
        x_0 <= x_new <= x_n-1. Outside, spline values are extrapolations; mask them.
    """
    B, N = x.shape
    i = torch.arange(N, device=x.device)[None]
    knots = torch.where(i < n[:, None], x, torch.inf)
    seg = torch.searchsorted(knots, x_new[None].expand(B, -1).contiguous()) - 1
    seg = torch.minimum(seg.clamp(min=0), (n - 2)[:, None])
    x_end = torch.gather(x, 1, (n - 1)[:, None])
    inside = (x_new >= x[:, :1]) & (x_new <= x_end)
    return seg, x_new - torch.gather(x, 1, seg), inside


def spline_evaluate(table, seg, dx):
    """Values [B, R, F] of the splines in table [B, 4, R, N] (see spline_tables)."""
    B, _, R, _ = table.shape
    c = torch.gather(table, 3, seg[:, None, None].expand(B, 4, R, -1))
    dx = dx[:, None]
    return c[:, 0] + dx * (c[:, 1] + dx * (c[:, 2] + dx * c[:, 3]))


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
    seg, dx, inside = spline_segments(x, n, x_new)
    return spline_evaluate(spline_tables(x, y, n), seg, dx), inside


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


def _add_mode(total_re, total_im, resp_table, resp_seg, resp_dx, phase_table, phase_seg,
              phase_dx, weight):
    """
    Add one mode to the strain: total_re/im [C, B, F] += A_c exp(i (phase + delay)).

    resp_table holds the splines of phaseRdelay and of Re, Im of amp * transfer for each
    channel, on the thinned grid; phase_table the mode phase on its full grid. weight [B, F]
    (bool) masks frequencies outside the mode's grid or below f_min. Written so that
    torch.compile can fuse it into a few kernels.
    """
    resp = spline_evaluate(resp_table, resp_seg, resp_dx)
    arg = spline_evaluate(phase_table, phase_seg, phase_dx)[:, 0] + resp[:, 0]
    c = torch.where(weight, torch.cos(arg), 0.0)
    s = torch.where(weight, torch.sin(arg), 0.0)
    for j in range(total_re.shape[0]):
        re, im = resp[:, 1 + 2 * j], resp[:, 2 + 2 * j]
        total_re[j] += re * c - im * s
        total_im[j] += re * s + im * c


class ProjectLISAModes(object):
    """
    LISA response and projection of packed lisabeta modes, in torch.

    Takes sample["lisa_modes"] from PackLISAModes, as tensors on the target device, and
    returns sample["waveform"] = {channel: complex tensor [B, F]}.

    All modes of a chunk go through the response and spline set-up together, so that the
    number of kernel launches per batch stays small: on a GPU, launches and not arithmetic
    set the time of a per-mode, per-quantity implementation.

    Parameters
    ----------
    projector : ProjectOntoSpaceDetectors
        Supplies domain, channels and LISA settings.
    chunk_size : int
        Samples processed at once. Bounds the memory for intermediate results: about
        6 MB per sample at 6 modes and 19k frequencies, without compile.
    dtype : torch.dtype
        Precision of the output strain. Everything before is float64. complex64 is enough
        for training, where the network input is float32.
    compile : bool
        Fuse the spline set-up (spline_tables), the spline evaluation and the mode sum with
        torch.compile (needs a working Triton on CUDA, or a C++ compiler on the CPU).
        Compiles on the first batches. Off here, on by default in training
        (configure_lisa_gpu_response). On an A100 (12 weeks, 5 modes, batch 2048) it takes
        the projection from 0.56 to 0.16 s per batch and lowers the memory per sample.
    """

    def __init__(self, projector, chunk_size=256, dtype=torch.complex64, compile=False):
        check_gpu_response_supported(projector)
        self.arm_length = LISA_ARM_LENGTH[projector.LISAconst]
        self.rescaled = bool(projector.TDIrescaled)
        self.frozen = bool(projector.frozenLISA)
        self.channels = tuple(c for c in CHANNELS if c in projector.channels)
        self.chunk_size = int(chunk_size)
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        self.dtype = dtype
        self.compile = bool(compile)
        self.f_min = float(projector.domain.f_min)
        self.frequencies = np.asarray(projector.domain.sample_frequencies, dtype=np.float64)
        self._frequency_cache = {}
        self._add_mode = self._spline_tables = None

    def __getstate__(self):
        # A compiled function cannot be pickled (DataLoader workers on spawn).
        state = self.__dict__.copy()
        state["_add_mode"] = state["_spline_tables"] = None
        state["_frequency_cache"] = {}
        return state

    def _domain_frequencies(self, device):
        if device not in self._frequency_cache:
            f = torch.as_tensor(self.frequencies, device=device)
            self._frequency_cache[device] = (f, f >= self.f_min)
        return self._frequency_cache[device]

    @torch.no_grad()
    def __call__(self, input_sample):
        if self._add_mode is None:
            if self.compile:
                self._add_mode = torch.compile(_add_mode, dynamic=True)
                self._spline_tables = torch.compile(spline_tables, dynamic=True)
            else:
                self._add_mode, self._spline_tables = _add_mode, spline_tables
        sample = input_sample.copy()
        packed = sample.pop("lisa_modes")
        batch_size = len(packed["t0_s"])
        f, f_ok = self._domain_frequencies(packed["t0_s"].device)
        strain = torch.empty(
            (len(self.channels), batch_size, len(f)), dtype=self.dtype, device=f.device
        )
        lm = [tuple(x) for x in packed["lm"].tolist()]
        for start in range(0, batch_size, self.chunk_size):
            chunk = slice(start, min(start + self.chunk_size, batch_size))
            strain[:, chunk] = self._project(packed, lm, chunk, f, f_ok)
        sample["waveform"] = dict(zip(self.channels, strain))
        # SampleNoiseASD reads the batch size from sample["parameters"].
        sample.setdefault("parameters", {"t0_s": packed["t0_s"]})
        return sample

    def _project(self, packed, lm, chunk, f, f_ok):
        M = len(lm)
        inc, phi, lambd, beta, psi = (
            packed[k][chunk] for k in ("inc", "phi", "lambda", "beta", "psi")
        )
        b = len(inc)

        # Response on the thinned grids of all modes at once: rows are (mode, sample).
        def rows(key):
            return packed[key][:, chunk].flatten(0, 1)

        factors = [plus_cross_factors(l, m, inc, phi) for l, m in lm]
        y_plus = torch.cat([p for p, _ in factors])
        y_cross = torch.cat([c for _, c in factors])
        resp_f, resp_tf, resp_amp, resp_n = (
            rows(k) for k in ("resp_freq", "resp_tf", "resp_amp", "resp_n")
        )
        t0_s = packed["t0_s"][chunk].repeat(M)[:, None]
        t = t0_s.expand_as(resp_tf) if self.frozen else resp_tf + t0_s
        delay, transfers = tdi_transfer_functions(
            resp_f, t, y_plus, y_cross, lambd.repeat(M), beta.repeat(M), psi.repeat(M),
            arm_length=self.arm_length, rescaled=self.rescaled, channels=self.channels,
        )
        # Smooth response quantities on the thinned grid ...
        y = [delay]
        for channel in self.channels:
            camp = resp_amp * transfers[channel]
            y += [camp.real, camp.imag]
        resp_table = self._spline_tables(resp_f, torch.stack(y, 1), resp_n)
        # ... and the mode's phase on its full grid.
        freq, n = rows("freq"), rows("n")
        phase_table = self._spline_tables(freq, rows("phase")[:, None], n)
        del y, transfers, delay, t, resp_tf, resp_amp

        def mode(x, i):
            return x[i * b : (i + 1) * b]

        total_re = torch.zeros(
            (len(self.channels), b, len(f)), dtype=torch.float64, device=f.device
        )
        total_im = torch.zeros_like(total_re)
        for i in range(M):
            resp_seg, resp_dx, inside = spline_segments(
                mode(resp_f, i), mode(resp_n, i), f
            )
            phase_seg, phase_dx, _ = spline_segments(mode(freq, i), mode(n, i), f)
            self._add_mode(
                total_re, total_im,
                mode(resp_table, i), resp_seg, resp_dx,
                mode(phase_table, i), phase_seg, phase_dx,
                inside & f_ok,
            )
        total = torch.complex(total_re, total_im)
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
