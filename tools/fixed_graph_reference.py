"""Fixed-graph diagnostics; unchanged, previously validated LIF dynamics.

Only output recording changes: sum population spikes into nonoverlapping 10-ms
bins. Lesions are literal deletion of incident CSR entries, without resampling.
"""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def integrate_threshold(v, last, ge, gi, spike, indices, indptr, weights, bounds,
              inputs, thresholds, start=0, bin_steps=100):
    n = len(v)
    channel = np.zeros(bounds[6], np.int32)
    for ch in range(6):
        channel[bounds[ch]:bounds[ch+1]] = ch
    de, di = np.exp(-.1/5.), np.exp(-.1/10.)
    factor = np.expm1(-.1/20.)
    counts = np.zeros((len(inputs)//bin_steps, 2), np.int32)
    for step in range(len(inputs)):
        t = start + step
        for cell in range(n):
            ge[cell] *= de
            gi[cell] *= di
            if abs(ge[cell]) < 2.2250738585072014e-308:
                ge[cell] = 0.
            if abs(gi[cell]) < 2.2250738585072014e-308:
                gi[cell] = 0.
            current = ge[cell] + gi[cell]
            if cell < bounds[6]:
                current += inputs[step, channel[cell]]
            new = v[cell] + factor*(v[cell] + 60. - current)
            if t-last[cell] <= 5.:
                new = v[cell]
            spike[cell] = new >= thresholds[cell]
            if spike[cell]:
                v[cell] = -60.
                last[cell] = t
            else:
                v[cell] = new
        for src in range(n):
            if spike[src]:
                w = weights[src]
                if w < 0:
                    for pos in range(indptr[src], indptr[src+1]):
                        gi[indices[pos]] += w
                else:
                    for pos in range(indptr[src], indptr[src+1]):
                        ge[indices[pos]] += w
        counts[step//bin_steps, 0] += np.sum(spike[bounds[-3]:bounds[-2]])
        counts[step//bin_steps, 1] += np.sum(spike[bounds[-2]:bounds[-1]])
    return counts

