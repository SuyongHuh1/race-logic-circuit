"""Which difference between the float model and the integer B3 model hurts?
variants (parity3, [32,32], 10 seeds):
  b3        : integer delays, B3 tick noise (std ~ sqrt(n(1-p)) ticks), noisy late rail
  b3_detlate: same but the late rail arrives exactly T ticks (signal source timing)
  gauss_int : integer delays, rounded Gaussian noise with the float schedule 8->1 ticks
  gauss_cont: same Gaussian noise, no rounding of arrivals (ties impossible)
"""
import numpy as np, json, sys
import race_int as RI
from race_int import IntRaceNet, train_int
from racesim import task

variant = sys.argv[1]; name = sys.argv[2]; layers=[int(v) for v in sys.argv[3].split(',')]
th = tuple(int(v) for v in sys.argv[4].split(',')); seeds=[int(s) for s in sys.argv[5].split(',')]
epochs = int(sys.argv[6])
X, Y = task(name)

class V(IntRaceNet):
    sigma = 8.0
    def encode(self, x, p, rng):
        if variant == 'b3':
            return super().encode(x, p, rng)
        t = np.full(self.n_src + self.n_cells, np.inf)
        T = RI.T_TICKS
        for i, b in enumerate(x):
            t[2*i] = 0.0 if b else T
            t[2*i+1] = T if b else 0.0
        t[2*self.n_bits_in] = 0.0
        return t
    def forward(self, x, p=1.0, rng=None, mode='edge'):
        if variant in ('b3', 'b3_detlate'):
            return super().forward(x, p, rng, mode)
        if variant.startswith('dither'):
            # random start phase per EDGE: r ~ U{0..K}, K = 2^k - 1 (LFSR & mask)
            rng = rng or np.random.default_rng(0)
            t = IntRaceNet.encode(self, x, 1.0, rng) if variant == 'dither' else self.encode(x, p, rng)
            cause = np.zeros(self.n_cells, dtype=np.int64)
            K = 0 if p >= 1.0 else self.K
            for c in range(self.n_cells):
                a = t[self.src[c]] + self.dly[c]
                if K > 0:
                    if variant == 'dither_cell':      # one phase per receiving cell (shared)
                        a = a + rng.integers(0, K + 1)
                    else:
                        a = a + rng.integers(0, K + 1, size=len(a))
                order = np.lexsort((np.arange(len(a)), a))
                j = order[self.theta[c]-1]
                t[self.n_src+c] = a[j]; cause[c] = j
            return t, cause
        rng = rng or np.random.default_rng(0)
        t = self.encode(x, p, rng)
        cause = np.zeros(self.n_cells, dtype=np.int64)
        sig = 0.0 if p >= 1.0 else self.sigma
        for c in range(self.n_cells):
            a = t[self.src[c]] + self.dly[c]
            if sig > 0:
                noise = rng.normal(0, sig, size=len(a))
                a = a + (np.round(noise) if variant == 'gauss_int' else noise)
            order = np.lexsort((np.arange(len(a)), a))
            j = order[self.theta[c]-1]
            t[self.n_src+c] = a[j]; cause[c] = j
        return t, cause

def sched_dither(ep, E):
    sig = 8.0 * (1.0/8.0) ** (ep/max(1,E-1))
    K = sig * np.sqrt(12.0)                       # uniform std = K/sqrt(12)
    k = int(round(np.log2(K + 1)))                # power-of-two mask (hardware)
    V.K = 2 ** k - 1
    return 0.999

def sched(ep, E):
    s = 8.0 * (1.0/8.0) ** (ep/max(1,E-1))   # float model schedule in ticks
    V.sigma = s
    return 0.999   # p<1 marks training; margin test (tw-tr)*p < 6 stays ~6 ticks

out=[]
for seed in seeds:
    net = V(len(X[0]), len(Y[0]), layers, fan_in=6, theta_choices=th, seed=seed)
    if variant.startswith('dither'):
        r = train_int(net, X, Y, epochs=epochs, rng=np.random.default_rng(seed+100), schedule=sched_dither)
    elif variant.startswith('gauss'):
        r = train_int(net, X, Y, epochs=epochs, rng=np.random.default_rng(seed+100), schedule=sched)
    else:
        r = train_int(net, X, Y, epochs=epochs, rng=np.random.default_rng(seed+100))
    out.append(r['acc'])
print(variant, name, 'success', np.mean([a==1.0 for a in out]), 'mean', round(float(np.mean(out)),3), flush=True)
