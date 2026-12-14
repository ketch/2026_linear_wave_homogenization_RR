"""Exact (Bloch) description of the periodic medium, independent of the
homogenized equations.

Scaled variables: the cell has length 1, k = eps*xi is the Bloch wavenumber
and W = eps*omega the frequency.  A Bloch wave is
(sigma, u)(y) e^{-i W t/eps} with (sigma, u)(y + 1) = e^{i k} (sigma, u)(y), i.e.
-i W L sigma = u',  -i W rho u = sigma'.
Its cell averages are the zeroth Fourier coefficients of e^{-i k y}(sigma, u)(y).

* Fourier media: Galerkin truncation |n| <= K of the periodic part; the block
  for k is the generalized Hermitian problem  -Kmat v = W Bmat v.
* Layered media: transfer matrices (exact).
Both are available in double precision and, for the acoustic branch, in
mpmath precision.
"""
import numpy as np
import scipy.linalg as sla
import scipy.optimize as sopt
import mpmath as mp


# ------------------------------------------------------------------ Galerkin
class Galerkin:
    def __init__(self, medium, K):
        self.med, self.K = medium, K
        cl, cr = medium.coeffs(2*K)
        idx = np.arange(-K, K + 1)
        d = idx[:, None] - idx[None, :] + 2*K
        self.LT, self.RT = cl[d], cr[d]
        Z = np.zeros_like(self.LT)
        self.B = np.block([[self.LT, Z], [Z, self.RT]])
        self.n = idx

    def block(self, k):
        """Eigenvalues W (ascending) and B-orthonormal eigenvectors for Bloch wavenumber k."""
        Dg = np.diag(k + 2*np.pi*self.n).astype(complex)
        Z = np.zeros_like(Dg)
        Km = np.block([[Z, Dg], [Dg, Z]])
        return sla.eigh(-Km, self.B)

    def acoustic(self, k):
        """W > 0 and cell averages (sigma0, u0) of the acoustic mode, 0 < k <= pi."""
        W, V = self.block(k)
        i = np.argmin(np.abs(W - self.med.c0*k))
        K = self.K
        return W[i], V[K, i], V[2*K + 1 + K, i]

    def evolve(self, k, w0, times, eps):
        """Solution in the block k for initial coefficient vector w0 (length
        2(2K+1): sigma_n then u_n), at the given times; returns array
        (len(times), 2(2K+1))."""
        W, V = self.block(k)
        a = V.conj().T @ (self.B @ w0)
        ph = np.exp(-1j*np.outer(times, W)/eps)
        return (ph*a) @ V.T


class GalerkinMP:
    """Acoustic branch of the Galerkin problem in mpmath precision, by Rayleigh
    quotient iteration started from the double-precision eigenpair."""

    def __init__(self, medium, K):
        self.med, self.K = medium, K
        cl, cr = medium.coeffs_mp(2*K)
        n = 2*K + 1
        self.B = mp.zeros(2*n, 2*n)
        for p in range(n):
            for q in range(n):
                self.B[p, q] = cl[p - q + 2*K]
                self.B[n + p, n + q] = cr[p - q + 2*K]
        self.dbl = Galerkin(medium, K)

    def acoustic(self, k, tol=None):
        K, n = self.K, 2*self.K + 1
        k = mp.mpf(k)
        W0, _, _ = self.dbl.acoustic(float(k))
        _, V = self.dbl.block(float(k))
        i = np.argmin(np.abs(_ - W0))
        v = mp.matrix([mp.mpc(complex(c)) for c in V[:, i]])
        Km = mp.zeros(2*n, 2*n)
        for p in range(n):
            d = k + 2*mp.pi*(p - K)
            Km[p, n + p] = -d
            Km[n + p, p] = -d          # Km here is -Kmat
        W = mp.mpf(W0)
        tol = tol or mp.mpf(10)**(-mp.mp.dps + 5)
        for it in range(8):
            Bv = self.B*v
            v = mp.lu_solve(Km - W*self.B, Bv)
            v = v/mp.norm(v)
            Wn = mp.re((v.H*Km*v)[0]/(v.H*self.B*v)[0])
            done = abs(Wn - W) < tol*abs(Wn)
            W = Wn
            if done and it >= 1:
                break
        else:
            raise RuntimeError('Rayleigh quotient iteration did not converge at k=%s' % k)
        return W, v[K], v[n + K]


# ------------------------------------------------------------ transfer matrix
class Layers:
    """Exact Bloch waves of a layered medium; works with float or mpmath via
    the module `m` (numpy-like functions sin, cos, sqrt, exp)."""

    def __init__(self, medium, use_mp=False):
        self.med, self.mp = medium, use_mp
        M = mp if use_mp else np
        cv = (lambda x: mp.mpf(x)) if use_mp else float
        self.h = [cv(w) for w in medium.widths]
        self.s = [M.sqrt(cv(L)*cv(r)) for L, r in zip(medium.Ls, medium.rhos)]   # slowness
        self.Z = [M.sqrt(cv(r)/cv(L)) for L, r in zip(medium.Ls, medium.rhos)]   # impedance

    def _T(self, W, j, y):
        M = mp if self.mp else np
        th = W*self.s[j]*y
        c, s, Z = M.cos(th), M.sin(th), self.Z[j]
        I = mp.mpc(0, 1) if self.mp else 1j
        return [[c, -I*Z*s], [-I*s/Z, c]]

    def monodromy(self, W):
        T = [[1, 0], [0, 1]]
        for j, h in enumerate(self.h):
            A = self._T(W, j, h)
            T = [[A[0][0]*T[0][0] + A[0][1]*T[1][0], A[0][0]*T[0][1] + A[0][1]*T[1][1]],
                 [A[1][0]*T[0][0] + A[1][1]*T[1][0], A[1][0]*T[0][1] + A[1][1]*T[1][1]]]
        return T

    def discriminant(self, W):
        T = self.monodromy(W)
        r = T[0][0] + T[1][1]
        return mp.re(r) if self.mp else np.real(r)

    def first_band_edge(self):
        """Smallest W > 0 with discriminant = -2 (double precision)."""
        f = lambda W: float(self.discriminant(W)) + 2
        Ws = np.linspace(1e-6, 20, 20001)
        v = np.array([f(W) for W in Ws])
        i = np.argmax(v <= 0)
        return sopt.brentq(f, Ws[i - 1], Ws[i], xtol=1e-15)

    def acoustic(self, k, W_guess=None):
        """W > 0 on the acoustic branch, and the cell averages (sigma0, u0)."""
        if self.mp:
            k = mp.mpf(k)
            f = lambda W: self.discriminant(W) - 2*mp.cos(k)
            W = mp.findroot(f, mp.mpf(W_guess))
        else:
            Wb = self.first_band_edge() if not hasattr(self, '_Wb') else self._Wb
            self._Wb = Wb
            W = sopt.brentq(lambda W: self.discriminant(W) - 2*np.cos(k), 1e-300, Wb, xtol=1e-300, rtol=1e-15)
        return (W,) + self.cell_average(W, k)

    def cell_average(self, W, k):
        """(sigma0, u0) of the Bloch eigenvector at (W, k)."""
        M = mp if self.mp else np
        I = mp.mpc(0, 1) if self.mp else 1j
        T = self.monodromy(W)
        lam = M.exp(I*k)
        # eigenvector of T for lam: (T - lam I) v = 0
        a, b = T[0][0] - lam, T[0][1]
        v = [b, -a] if abs(b) > abs(a) else [T[1][1] - lam, -T[1][0]]
        y0, avg = 0, [0, 0]
        for j, h in enumerate(self.h):
            # state(y0 + x) = T_j(x) v for 0 <= x <= h;  integrate e^{-ik(y0+x)} T_j(x) v
            q = W*self.s[j]
            Z = self.Z[j]

            def E(beta):   # int_0^h e^{i beta x} dx
                return h if beta == 0 else (M.exp(I*beta*h) - 1)/(I*beta)
            ep, em = E(q - k), E(-q - k)
            ic = (ep + em)/2                 # int e^{-ikx} cos(qx)
            is_ = (ep - em)/(2*I)            # int e^{-ikx} sin(qx)
            ph = M.exp(-I*k*y0)
            avg[0] += ph*(ic*v[0] - I*Z*is_*v[1])
            avg[1] += ph*(-I*is_/Z*v[0] + ic*v[1])
            A = self._T(W, j, h)
            v = [A[0][0]*v[0] + A[0][1]*v[1], A[1][0]*v[0] + A[1][1]*v[1]]
            y0 += h
        return avg[0], avg[1]


def solver(medium, precise=False, K=None):
    """Object with .acoustic(k) -> (W, sigma0, u0)."""
    if medium.kind == 'layers':
        return Layers(medium, use_mp=precise)
    K = K or 24
    return GalerkinMP(medium, K) if precise else Galerkin(medium, K)
