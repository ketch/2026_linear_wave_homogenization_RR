"""Periodic media used in Section 5.

A medium is given on the unit cell 0 <= y < 1 by the compliance L(y) and the
density rho(y).  Two kinds are supported:

* FourierMedium: smooth coefficients, given by exact Fourier coefficients
  c_m (m in Z) as mpmath numbers, f(y) = sum_m c_m exp(2 pi i m y);
* LayeredMedium: piecewise-constant coefficients (layers).
"""
import numpy as np
import mpmath as mp


class FourierMedium:
    kind = 'fourier'

    def __init__(self, name, cL, crho, fL, frho, mmax):
        """cL, crho: functions m -> mp Fourier coefficient (exact);
        fL, frho: numpy functions of y; mmax: |m| beyond which the
        coefficients are negligible at the working precision."""
        self.name, self._cL, self._cr = name, cL, crho
        self.fL, self.frho, self.mmax = fL, frho, mmax
        self.Lbar = float(mp.re(cL(0)))
        self.rbar = float(mp.re(crho(0)))
        self.c0 = 1.0/np.sqrt(self.Lbar*self.rbar)

    def coeffs_mp(self, M):
        """mp Fourier coefficients for m = -M..M of L and rho."""
        cl = [self._cL(m) if abs(m) <= self.mmax else mp.mpc(0) for m in range(-M, M+1)]
        cr = [self._cr(m) if abs(m) <= self.mmax else mp.mpc(0) for m in range(-M, M+1)]
        return cl, cr

    def coeffs(self, M):
        cl, cr = self.coeffs_mp(M)
        return (np.array([complex(c) for c in cl]), np.array([complex(c) for c in cr]))


class LayeredMedium:
    kind = 'layers'

    def __init__(self, name, widths, Ls, rhos):
        assert abs(sum(widths) - 1) < 1e-15
        self.name, self.widths, self.Ls, self.rhos = name, list(widths), list(Ls), list(rhos)
        self.edges = np.concatenate([[0.0], np.cumsum(widths)])
        self.edges[-1] = 1.0
        self.Lbar = float(np.dot(widths, Ls))
        self.rbar = float(np.dot(widths, rhos))
        self.c0 = 1.0/np.sqrt(self.Lbar*self.rbar)

    def fL(self, y):
        return self._pw(y, self.Ls)

    def frho(self, y):
        return self._pw(y, self.rhos)

    def _pw(self, y, vals):
        y = np.mod(y, 1.0)
        idx = np.searchsorted(self.edges, y, side='right') - 1
        return np.asarray(vals)[np.clip(idx, 0, len(vals)-1)]

    def coeffs(self, M):
        """Exact Fourier coefficients (complex128) for m = -M..M."""
        out = []
        for vals in (self.Ls, self.rhos):
            c = np.zeros(2*M+1, complex)
            for v, a, b in zip(vals, self.edges[:-1], self.edges[1:]):
                for i, m in enumerate(range(-M, M+1)):
                    if m == 0:
                        c[i] += v*(b-a)
                    else:
                        c[i] += v*(np.exp(-2j*np.pi*m*b) - np.exp(-2j*np.pi*m*a))/(-2j*np.pi*m)
            out.append(c)
        return tuple(out)


def _exp_sin(a):
    """exp(a sin(2 pi y)) = sum_m I_m(a) (-i)^m e^{2 pi i m y}."""
    return lambda m: mp.besseli(abs(m), a)*(mp.mpc(0, -1))**m


def _exp_cos(a, phase):
    """exp(a cos(2 pi y + phase)) = sum_m I_m(a) e^{i m phase} e^{2 pi i m y}."""
    return lambda m: mp.besseli(abs(m), a)*mp.expj(m*phase)


def smooth():
    """Main example: both coefficients vary and the cell has no symmetry."""
    a, b, ph = mp.mpf(3)/2, mp.mpf(3)/2, mp.mpf(1)/2
    return FourierMedium('smooth', _exp_sin(a), _exp_cos(b, ph),
                         lambda y: np.exp(1.5*np.sin(2*np.pi*y)),
                         lambda y: np.exp(1.5*np.cos(2*np.pi*y + 0.5)), mmax=60)


def abdulle_pouchon():
    """Benchmark of Abdulle & Pouchon (2020), Sec. 4: rho = 1 and
    L = 1/a with a(y) = sqrt(2) - cos(2 pi y).  With A = sqrt(2) and
    beta = A - sqrt(A^2-1), 1/(A - cos t) = (1 + 2 sum beta^m cos m t)/sqrt(A^2-1)."""
    A = mp.sqrt(2)
    beta = A - mp.sqrt(A**2 - 1)
    cL = lambda m: beta**abs(m)/mp.sqrt(A**2 - 1)
    crho = lambda m: mp.mpf(1) if m == 0 else mp.mpf(0)
    return FourierMedium('ap', cL, crho,
                         lambda y: 1.0/(np.sqrt(2) - np.cos(2*np.pi*y)),
                         lambda y: np.ones_like(np.asarray(y, float)), mmax=120)


def two_layer():
    """Two layers of equal width, (L, rho) = (1, 1) and (1/4, 8)."""
    return LayeredMedium('layers', [0.5, 0.5], [1.0, 0.25], [1.0, 8.0])


# --- media used only in tests ---------------------------------------------
def constant_impedance():
    """L = rho = exp(0.8 cos(2 pi y)): impedance sqrt(rho/L) = 1."""
    a = mp.mpf(4)/5
    c = _exp_cos(a, mp.mpf(0))
    f = lambda y: np.exp(0.8*np.cos(2*np.pi*y))
    return FourierMedium('constZ', c, c, f, f, mmax=50)


def symmetric():
    """L and rho both even about y = 0, not of constant impedance."""
    cL = _exp_cos(mp.mpf(1), mp.mpf(0))
    crho = lambda m: {0: mp.mpf(2), 1: mp.mpf(1)/2, -1: mp.mpf(1)/2}.get(m, mp.mpf(0))
    return FourierMedium('symmetric', cL, crho,
                         lambda y: np.exp(np.cos(2*np.pi*y)),
                         lambda y: 2 + np.cos(2*np.pi*y), mmax=50)


ALL = {'smooth': smooth, 'ap': abdulle_pouchon, 'layers': two_layer}
