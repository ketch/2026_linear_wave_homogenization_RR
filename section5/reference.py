"""High-precision description of the acoustic Bloch branch.

For k = eps*xi in (0, k1], we compute in mpmath precision, at Chebyshev
points in s = k^2,

  R_ex(s)  = W(k)^2 / (c0^2 k^2)          (exact squared phase-speed ratio)
  P_ex(ik) = -k u0 / (W Lbar sigma0)      (exact effective compliance factor)

where (sigma0, u0) are the cell averages of the Bloch mode with W > 0.
P_ex is the exact counterpart of the series P of Proposition prop:normalform:
a plane wave of the normal form satisfies -i omega Lbar P sigma0 = i xi u0.
Since Re P(ik) is even and Im P(ik) is odd in k, we interpolate
Pe(s) = Re P_ex(ik) and Po(s) = Im P_ex(ik)/k.

The interpolants are polynomials in s (barycentric form), accurate to close to
the working precision on [0, k1^2]; their Taylor coefficients at s = 0 are the
Bloch values of r_n.
"""
import json
import os
import numpy as np
import mpmath as mp

import bloch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
DPS = 40


class AcousticBranch:
    K_DEFAULT = {'smooth': 16, 'ap': 24}

    def __init__(self, medium, k1=1.0, n=48, K=None):
        self.med, self.k1, self.n = medium, k1, n
        self.K = K or self.K_DEFAULT.get(medium.name, 16)
        self.path = os.path.join(OUT, 'branch_%s.json' % medium.name)

    # ------------------------------------------------------------ building
    def build(self, verbose=True):
        mp.mp.dps = DPS
        n, s1 = self.n, mp.mpf(self.k1)**2
        # Chebyshev points of the first kind on (0, s1)
        nodes = [s1*(1 - mp.cos((2*j + 1)*mp.pi/(2*n)))/2 for j in range(n)]
        dbl = bloch.solver(self.med, precise=False, K=max(self.K, 24))
        hp = bloch.solver(self.med, precise=True, K=self.K)
        c0sq = 1/(mp.mpf(self.med.Lbar)*mp.mpf(self.med.rbar))
        Lbar = mp.mpf(self.med.Lbar)
        R, Pe, Po = [], [], []
        for j, s in enumerate(nodes):
            k = mp.sqrt(s)
            if self.med.kind == 'layers':
                Wd = dbl.acoustic(float(k))[0]
                W, s0, u0 = hp.acoustic(k, Wd)
            else:
                W, s0, u0 = hp.acoustic(k)
            P = -k*u0/(W*Lbar*s0)
            R.append(W**2/(c0sq*s))
            Pe.append(mp.re(P))
            Po.append(mp.im(P)/k)
            if verbose and j % 8 == 0:
                print('  %s node %d/%d  k=%.4f' % (self.med.name, j, n, float(k)), flush=True)
        data = {'medium': self.med.name, 'k1': self.k1, 'n': n, 'K': self.K, 'dps': DPS,
                'nodes': [str(x) for x in nodes], 'R': [str(x) for x in R],
                'Pe': [str(x) for x in Pe], 'Po': [str(x) for x in Po]}
        os.makedirs(OUT, exist_ok=True)
        with open(self.path, 'w') as f:
            json.dump(data, f, indent=0)
        return self.load()

    def load(self):
        mp.mp.dps = DPS
        with open(self.path) as f:
            d = json.load(f)
        assert d['medium'] == self.med.name and d['n'] == self.n and d['k1'] == self.k1
        self.nodes = [mp.mpf(x) for x in d['nodes']]
        self.vals = {key: [mp.mpf(x) for x in d[key]] for key in ('R', 'Pe', 'Po')}
        n = self.n
        self.w = [(-1)**j*mp.sin((2*j + 1)*mp.pi/(2*n)) for j in range(n)]
        self.nodes_f = np.array([float(x) for x in self.nodes])
        self.w_f = np.array([float(x) for x in self.w])
        self.vals_f = {key: np.array([float(x) for x in v]) for key, v in self.vals.items()}
        return self

    def get(self):
        return self.load() if os.path.exists(self.path) else self.build()

    # ------------------------------------------------------------ evaluation
    def eval_mp(self, key, s):
        s = mp.mpf(s)
        num = den = mp.mpf(0)
        for x, w, v in zip(self.nodes, self.w, self.vals[key]):
            if s == x:
                return v
            c = w/(s - x)
            num += c*v
            den += c
        return num/den

    def eval(self, key, s):
        """Vectorized double-precision evaluation (values are accurate to ~1e-16
        relative, since the interpolated quantities are O(1))."""
        s = np.atleast_1d(np.asarray(s, float))
        C = self.w_f[None, :]/(s[:, None] - self.nodes_f[None, :])
        out = (C @ self.vals_f[key])/C.sum(axis=1)
        hit = np.isclose(s[:, None], self.nodes_f[None, :], rtol=0, atol=0)
        if hit.any():
            i, j = np.nonzero(hit)
            out[i] = self.vals_f[key][j]
        return out

    def P_mp(self, k):
        s = mp.mpf(k)**2
        return mp.mpc(self.eval_mp('Pe', s), mp.mpf(k)*self.eval_mp('Po', s))

    def taylor(self, key, nmax):
        """Taylor coefficients at s = 0 of the interpolant of `key`."""
        mp.mp.dps = DPS + 20
        c = mp.taylor(lambda s: self.eval_mp(key, s), 0, nmax)
        mp.mp.dps = DPS
        return c
