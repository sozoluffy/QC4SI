"""Exact O(d)-per-pair fidelity of a diagonal one-dimensional quantum feature map.

|psi(x)> = exp(i*s*[sum x_j Z_j + beta*sum x_j*x_(j+1) Z_j Z_(j+1)]) |+>^d.
The two-state transfer contraction sums all 2**d spin configurations exactly.
Beta=0 reduces to product_j cos(s*(x_j-y_j))**2. The scale s=sqrt(gamma)
makes the small-angle product kernel approach exp(-gamma*||x-y||**2).
No exponential state vector, approximation, shot sampling or hardware is used.

Two backends compute the same recurrence. The C++ one is compiled with clang++
on first use and cached in the system temporary directory. If no compiler is
available, or QC4EO_CHAIN_BACKEND=numpy is set, a NumPy version is used instead;
it agrees with the compiled one to rounding and is about ten times slower on the chain.
"""
import ctypes
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import warnings
import numpy as np

_LIBRARY = None
_COMPILE_FAILED = False


def library():
    """The compiled evaluator, or None when it cannot be built on this machine."""
    global _LIBRARY, _COMPILE_FAILED
    if _LIBRARY is None and not _COMPILE_FAILED:
        source = Path(__file__).with_suffix('.cpp')
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        target = Path(tempfile.gettempdir()) / f'qc4eo_chain_{digest}.so'
        try:
            if not target.exists():
                subprocess.run(['clang++', '-std=c++17', '-O3', '-shared', '-fPIC', str(source), '-o', str(target)],
                               check=True, capture_output=True)
            _LIBRARY = ctypes.CDLL(str(target))
        except (OSError, subprocess.CalledProcessError) as error:
            _COMPILE_FAILED = True
            warnings.warn(f'chain kernel: compiled backend unavailable ({type(error).__name__}); using NumPy')
            return None
        ptr = ctypes.POINTER(ctypes.c_double)
        _LIBRARY.fidelity.argtypes = [ptr, ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ptr]
        _LIBRARY.fidelity.restype = None
    return _LIBRARY


def _numpy_fidelity(x, y, scale, coupling, rows=256):
    """The recurrence of chain_kernel.cpp, vectorized over pairs and looped over input dimensions."""
    out = np.empty((len(x), len(y)), dtype=np.float64)
    d = x.shape[1]
    for start in range(0, len(x), rows):
        a = x[start:start + rows]
        if coupling == 0.0:
            k = np.ones((len(a), len(y)))
            for t in range(d):
                c = np.cos(scale * (a[:, t, None] - y[None, :, t]))
                k *= c * c
            out[start:start + rows] = k
            continue
        plus = 0.5 * np.exp(1j * scale * (a[:, 0, None] - y[None, :, 0]))
        minus = plus.conj()
        for t in range(1, d):
            field = np.exp(1j * scale * (a[:, t, None] - y[None, :, t]))
            bond = np.exp(1j * scale * coupling * ((a[:, t - 1] * a[:, t])[:, None] - (y[:, t - 1] * y[:, t])[None, :]))
            plus, minus = (0.5 * field * (plus * bond + minus * bond.conj()),
                           0.5 * field.conj() * (plus * bond.conj() + minus * bond))
        out[start:start + rows] = np.abs(plus + minus) ** 2
    return out


def fidelity_kernel(x, y, gamma, coupling=0., workers=3, backend=None):
    """Kernel matrix |<psi(x_i)|psi(y_j)>|^2. ``backend`` is None (compiled if possible), 'native' or 'numpy'."""
    x, y = np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or x.shape[1] == 0:
        raise ValueError('Inputs must be two matrices with the same nonzero feature count')
    if gamma < 0 or not np.isfinite(gamma) or not np.isfinite(coupling):
        raise ValueError('gamma must be finite and nonnegative; coupling must be finite')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Inputs must be finite')
    backend = backend or os.environ.get('QC4EO_CHAIN_BACKEND', 'auto')
    if backend not in ('auto', 'native', 'numpy'):
        raise ValueError("backend must be 'auto', 'native' or 'numpy'")
    compiled = None if backend == 'numpy' else library()
    if compiled is None:
        if backend == 'native':
            raise RuntimeError('compiled chain-kernel backend requested but clang++ is unavailable')
        return _numpy_fidelity(x, y, float(np.sqrt(gamma)), float(coupling))
    out = np.empty((len(x), len(y)), dtype=np.float64)
    function = compiled.fidelity
    ptr = ctypes.POINTER(ctypes.c_double)
    def chunk(bounds):
        start, stop = bounds
        function(x[start:stop].ctypes.data_as(ptr), y.ctypes.data_as(ptr), stop-start, len(y), x.shape[1],
                 float(np.sqrt(gamma)), float(coupling), out[start:stop].ctypes.data_as(ptr))
    bounds = [(start, min(start+32,len(x))) for start in range(0,len(x),32)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(chunk, bounds))
    return out
