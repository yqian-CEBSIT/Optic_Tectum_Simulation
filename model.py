import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from functools import lru_cache
import warnings

import brainpy as bp
import brainpy.math as bm
from brainpy._src.math.object_transform.naming import clear_name_cache
from numba import njit
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parent
TASKS = ('looming', 'smd')
LEVELS = {0:'0', .01:'001', .05:'005', .1:'01', .2:'02', .5:'05'}
NAMES = np.array([
    'RGC_SO', 'RGC_S12', 'RGC_S34', 'RGC_S56', 'RGC_SGC',
    'RGC_SAC', 'E_SO', 'E_SO_S56', 'E_SO_S56_SGC', 'E_S12',
    'E_S12_S34_S56', 'E_S12_S34_S56_SGC', 'E_S12_S56', 'E_S12_S56_SGC', 'E_S12_SGC',
    'E_S34', 'E_S34_S56', 'E_S34_S56_SGC', 'E_S34_SGC', 'E_S34_SGC_SAC',
    'E_S56', 'E_S56_SGC', 'E_S56_SGC_SAC', 'E_SGC', 'E_SAC',
    'E_ns', 'I_SO', 'I_SO_S12', 'I_SO_S12_S56', 'I_SO_S56',
    'I_SO_S56_SGC', 'I_S12', 'I_S12_S34_S56_SGC', 'I_S12_S34_SGC', 'I_S12_S56',
    'I_S12_S56_SGC', 'I_S12_SGC', 'I_S34', 'I_S34_S56', 'I_S34_S56_SGC',
    'I_S34_SGC', 'I_S34_SGC_SAC', 'I_S56', 'I_S56_SGC', 'I_S56_SGC_SAC',
    'I_S56_SAC', 'I_SGC', 'I_SGC_SAC', 'I_ns', 'I_SIN',
    'TPN_E', 'TPN_O'
])


@lru_cache(maxsize=40)
def matrix(figure, sheet):
    book = ROOT/f'Figure{figure}'/'inputs.xlsx'
    return pd.read_excel(book, sheet_name=sheet, header=None).to_numpy()


def save(tables):
    out = Path('results/Source_data.xlsx')
    out.parent.mkdir(exist_ok=True)
    options = dict(mode='a', if_sheet_exists='replace') if out.exists() else {}
    with pd.ExcelWriter(out, engine='openpyxl', **options) as book:
        for key, data in tables.items():
            data.to_excel(book, sheet_name=key, index=False)


CELLS = matrix(2,'cells').ravel().astype(int)
PROB = matrix(2,'intact')
NORMAL = np.full(len(CELLS), -50.)
warnings.filterwarnings('ignore', message='All named models and their ids are cleared.')
bm.enable_x64()
bm.set_platform('cpu')


@njit(cache=True)
def targets(npre, npost, k, seed):
    np.random.seed(seed)
    out = np.empty((npre, k), np.int32)
    for i in range(npre):
        out[i] = np.random.choice(npost, k, replace=False)
    return out.ravel()


def build(seed, prob=PROB, sizes=CELLS, decimals=3):
    np.random.seed(int(seed))
    bm.random.seed(int(seed))
    clear_name_cache()
    pars = dict(V_rest=-60., V_th=-50., V_reset=-60., tau=20., tau_ref=5.,
                R=1., V_initializer=bp.init.Normal(-55., 2.), method='exp_auto')
    cells = [bp.dyn.LifRef(int(n), **pars) for n in sizes]
    # The solver takes long long offsets, including on Windows (NumPy 1.x).
    bounds = np.r_[0, np.cumsum(sizes, dtype=np.int64)].astype(np.int64, copy=False)
    p = prob.round(decimals)
    p[sizes == 0, :] = p[:, sizes == 0] = 0
    blocks = {}
    for i, j in zip(*np.where(p > 0)):
        a, b = cells[i].num, cells[j].num
        rng = bp.conn.FixedProb(p[i,j], pre=a, post=b)._nprand
        k = int(b * p[i,j])
        ix = targets(a, b, k, int(rng.randint(0, 10**8)))
        blocks[i,j] = sparse.csr_matrix((np.ones(len(ix), np.uint8), ix, np.arange(a+1)*k), (a,b))
    rows = [sparse.hstack([blocks.get((i,j), sparse.csr_matrix((a,b), dtype=np.uint8))
                           for j,b in enumerate(sizes)], format='csr') for i,a in enumerate(sizes)]
    net = sparse.vstack(rows, format='csr')
    return dict(indices=net.indices, indptr=net.indptr.astype(np.int64), bounds=bounds,
                weights=np.repeat(np.where(np.char.startswith(NAMES,'I_'), -6.7, .6), sizes),
                V=np.concatenate([np.asarray(c.V) for c in cells]),
                t_last=np.concatenate([np.asarray(c.t_last_spike) for c in cells]),
                ge=np.zeros(bounds[-1]), gi=np.zeros(bounds[-1]), spike=np.zeros(bounds[-1],bool))


@lru_cache(maxsize=6)
def calcium(figure, sheet, seconds=60, delay_ms=0, visual=False):
    raw = matrix(figure,sheet).astype(float)
    t, x = raw[:,0], raw[:,1:7]
    dt = np.median(np.diff(t))
    est, spikes = np.zeros(6), np.zeros_like(x)
    alpha, beta = np.exp(-dt/.5), max(dt/.5, 1.e-6)
    for i in range(1,len(t)):
        pred = est * alpha
        spikes[i] = np.maximum(0, (x[i]-pred)/beta)
        est = pred + spikes[i]*beta
    smooth = gaussian_filter1d(spikes, max(.1/dt,1.), axis=0)
    def interp(y):
        return interp1d(t*1000+delay_ms, y, axis=0, bounds_error=False,
                        fill_value=(y[0],y[-1]))(np.arange(0,seconds*1000,.1))
    u = np.column_stack([interp(y) for y in smooth.T]) if visual else interp(smooth)
    return u * np.array([1,1,1,3,3,1]) * 65


def visual(task):
    name = 'Looming' if task == 'looming' else 'SD'
    return calcium(2,name+'_Ex', visual=True)


def noise(task, level):
    name = ('NLooming' if task == 'looming' else 'NSD') + LEVELS[level]
    return calcium(3, name, 30, 2000)


def profiles():
    dl, sl = matrix(4,'mV').T
    return dict(control=NORMAL, DL=dl, SL=sl)


def blocks(full):
    for key in ('none', 'TPN_E', 'TPN_O', 'e_TIN', 'i_TIN'):
        mask = np.char.startswith(NAMES, key[0].upper()+'_') if key.endswith('_TIN') else NAMES == key
        yield key, np.where(mask, NORMAL, full)


def response(g, events, threshold=NORMAL, gated=False):
    opts = dict(stimulus_onset=150000, stimulus_thresholds=threshold) if gated else {}
    counts = simulate(g, events, NORMAL if gated else threshold, **opts)
    return rates(counts, np.diff(g['bounds'])[-2:])


def auc(hz):
    return hz[300000:450000].sum(0)*.0001


def snr(hz, split=150000):
    baseline = hz[:split].sum(0)*.0001
    signal = hz[split:].sum(0)*.0001
    return signal, baseline, signal/np.maximum(baseline, 1./CELLS[-2:])


def pi(e, o):
    return (e-o)/(e+o) if e+o else 0.


_tmp = tempfile.TemporaryDirectory()
_so = Path(_tmp.name)/('solver.dll' if os.name == 'nt' else 'solver.so')
_compiler = os.getenv('CXX') or ('cl' if os.name == 'nt' and shutil.which('cl') else 'c++')
if os.name == 'nt' and Path(_compiler).stem.lower() == 'cl':
    exports = ['rgc_events', 'free_events', 'replay', 'replay_stimulus']
    subprocess.run([_compiler, '/nologo', '/LD', '/O2', '/EHsc', '/fp:strict',
                    '/std:c++17', str(ROOT/'solver.cpp'), '/link', '/OUT:solver.dll',
                    *['/EXPORT:' + name for name in exports]], cwd=_tmp.name, check=True)
else:
    subprocess.run([_compiler, '-O3','-std=c++17','-ffp-contract=off','-shared',
                    '-fPIC', str(ROOT/'solver.cpp'), '-o', str(_so)], check=True)
i32 = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
i64 = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
lib = ct.CDLL(str(_so))
if os.name == 'nt':
    # Release the DLL before TemporaryDirectory tries to remove it at exit.
    import atexit
    from _ctypes import FreeLibrary
    atexit.register(FreeLibrary, lib._handle)
lib.rgc_events.argtypes = [ct.c_int, ct.c_int, i64, f64, f64, f64, ct.c_double, i32]
lib.rgc_events.restype = ct.POINTER(ct.c_int)
lib.free_events.argtypes = [ct.POINTER(ct.c_int)]
lib.free_events.restype = None
lib.replay.argtypes = [ct.c_int]*3 + [i64,i32,i64] + [f64]*5 + [i32,i32,f64] + [ct.c_double]*3 + [i32]
lib.replay.restype = None
factor = np.expm1(-.1/20.)


def rgc_events(graph, inputs):
    bounds = graph['bounds']
    if np.any(graph['indices'] < bounds[6]) or np.any(graph['ge']) or np.any(graph['gi']) or np.any(graph['spike']):
        raise ValueError('Expected afferent-only RGCs and a fresh initial state')
    inputs = np.ascontiguousarray(inputs, dtype=np.float64)
    offsets = np.empty(len(inputs)+1, np.int32)
    ptr = lib.rgc_events(len(inputs), int(bounds[6]), bounds, graph['V'][:bounds[6]].copy(),
                         graph['t_last'][:bounds[6]].copy(), inputs, factor, offsets)
    try:
        indices = np.ctypeslib.as_array(ptr, shape=(int(offsets[-1]),)).copy()
    finally:
        lib.free_events(ptr)
    return offsets, indices


def simulate(graph, events, thresholds, *, stimulus_onset=None, stimulus_thresholds=None):
    bounds = graph['bounds']
    thresholds = np.ascontiguousarray(thresholds, dtype=np.float64)
    if thresholds.shape != (len(bounds)-1,) or np.any(thresholds[:6] != -50):
        raise ValueError('Expected one threshold per population and unmodulated RGCs')
    offsets, indices = events
    counts = np.zeros((len(offsets)-1,2), np.int32)
    args = (len(counts), len(graph['V']), len(thresholds), bounds, graph['indices'],
               graph['indptr'], graph['weights'], graph['V'].copy(), graph['t_last'].copy(),
               graph['ge'].copy(), graph['gi'].copy(), offsets, indices, thresholds,
               np.exp(-.1/5), np.exp(-.1/10), factor, counts)
    if stimulus_onset is None and stimulus_thresholds is None:
        lib.replay(*args)
    else:
        if not isinstance(stimulus_onset,(int,np.integer)) or not 0 <= stimulus_onset < len(counts):
            raise ValueError('Provide a stimulus onset step inside the recording')
        active = np.ascontiguousarray(stimulus_thresholds, dtype=np.float64)
        if active.shape != thresholds.shape or np.any(active[:6] != -50) or not np.isfinite(active).all():
            raise ValueError('Invalid stimulus thresholds for these populations')
        lib.replay_stimulus.argtypes = lib.replay.argtypes + [ct.c_int, f64]
        lib.replay_stimulus.restype = None
        lib.replay_stimulus(*args, int(stimulus_onset), active)
    return counts


def rates(counts, sizes):
    step = np.arange(len(counts))
    prefix = np.vstack([np.zeros((1,2),np.int64), np.cumsum(counts, axis=0, dtype=np.int64)])
    return (prefix[np.minimum(step+5001,len(step))]-prefix[np.maximum(step-5000,0)]) / sizes
