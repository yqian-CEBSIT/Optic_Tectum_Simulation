"""CPU evaluator for the original fixed-step Whole_OT CUBA model, starting at t=0.

Build once with c++ -O3 -ffp-contract=off -shared -fPIC fixed_graph.cpp -o libfixed_graph.so
"""
import ctypes as ct
from pathlib import Path
import numpy as np

i32 = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
i64 = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
f64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
lib = ct.CDLL(str(Path(__file__).with_name('libfixed_graph.so')))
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
