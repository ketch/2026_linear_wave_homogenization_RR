"""Plane-wave building blocks for the long-time experiments.

Initial data sigma = 0, u = g(x) on a periodic domain of length D; g has the
Fourier coefficients ghat_j at xi_j = 2 pi j / D.

* Prepared data (the heterogeneous solution consists of acoustic Bloch modes
  only, with cell averages (sigma_bar, u_bar)(0) = (0, g)):
      u_bar_j(t)     = ghat_j cos(omega_ex t),
      sigma_bar_j(t) = -i ghat_j (sigma0/u0) sin(omega_ex t),
  with sigma0/u0 = -k/(W Lbar P_ex(ik)), k = eps xi, W = eps omega_ex.
* Stable system of order N with (sigma~, u~)(0) = (0, g):
      u~_j(t)     = ghat_j cos(omega_N t),   omega_N = c0 xi / |F_N(ik)|,
      sigma~_j(t) = -i ghat_j (-k/(W_N Lbar F_N(ik))) sin(omega_N t),
  and the reconstructed average stress is T_N(ik) sigma~_j.
"""
import numpy as np
import mpmath as mp

import homogenized as H
import reference
import bloch


class Model:
    def __init__(self, medium, Nmax=6):
        self.med = medium
        h = H.Homogenized(medium, 8)
        self.r, _ = h.dispersion_ratio(4)
        self.P = h.normal_form(8)[0]
        self.F = {N: H.F_poly(self.r, N) for N in range(0, Nmax + 1)}
        self.T = {N: H.T_poly(self.F[N], self.P, N) for N in range(0, Nmax + 1)}


class Exact:
    """Exact acoustic branch: high precision for k <= k1 (interpolant), double
    precision (Galerkin or transfer matrix) beyond."""

    def __init__(self, medium):
        self.med = medium
        self.br = reference.AcousticBranch(medium).load()
        self.dbl = bloch.solver(medium, precise=False, K=32)

    def R_P(self, k):
        """(R_ex(k^2), P_ex(ik)) as mp numbers."""
        if k <= self.br.k1:
            s = mp.mpf(k)**2
            return self.br.eval_mp('R', s), self.br.P_mp(k)
        W, s0, u0 = self.dbl.acoustic(float(k))
        return (mp.mpf(W**2/(self.med.c0*k)**2),
                mp.mpc(-k*u0/(W*self.med.Lbar*s0)))


def polyval_mp(c, z):
    return mp.polyval([mp.mpf(x) for x in c[::-1]], z)


def gaussian_hat(xi, D, w=1.0):
    """Fourier coefficients on a periodic domain of length D of exp(-(x/w)^2)."""
    return np.sqrt(np.pi)*w*np.exp(-(w*xi)**2/4)/D


def u_errors(exact, model, eps, D, times, Ns, w=1.0, ximax=None):
    """Relative L2 errors of u~ against the prepared u_bar, for each N, at the
    given times.  Phases are computed in mp so that tiny frequency differences
    survive at very long times."""
    mp.mp.dps = reference.DPS
    c0 = mp.mpf(1)/mp.sqrt(mp.mpf(exact.med.Lbar)*mp.mpf(exact.med.rbar))
    ximax = ximax or 2*np.sqrt(np.log(1e17))/w
    J = int(ximax*D/(2*np.pi))
    js = np.arange(1, J + 1)
    xi = 2*np.pi*js/D
    assert eps*xi[-1] < np.pi, 'wavenumbers outside the first Brillouin zone'
    gh = gaussian_hat(xi, D, w)
    g0 = gaussian_hat(0.0, D, w)
    om_ex, om_N = [], {N: [] for N in Ns}
    for x in xi:
        k = eps*x
        R, _ = exact.R_P(k)
        oe = c0*mp.mpf(x)*mp.sqrt(R)
        om_ex.append(oe)
        for N in Ns:
            om_N[N].append(c0*mp.mpf(x)/abs(polyval_mp(model.F[N], mp.mpc(0, k))))
    err = {N: np.zeros(len(times)) for N in Ns}
    for it, t in enumerate(times):
        t = mp.mpf(t)
        a = [mp.fmod(oe*t, 2*mp.pi) for oe in om_ex]
        den = g0**2 + 2*np.sum(gh**2*np.array([float(mp.cos(x))**2 for x in a]))
        for N in Ns:
            d = [2*mp.sin((oe - on)*t/2)*mp.sin((oe + on)*t/2) for oe, on in zip(om_ex, om_N[N])]
            num = 2*np.sum(gh**2*np.array([float(x)**2 for x in d]))
            err[N][it] = np.sqrt(num/den)
    return err, xi, gh


def stress_errors(exact, model, eps, D, t, Ns, w=1.0):
    """Relative L2 errors of sigma~ and of T_N sigma~ against the prepared
    sigma_bar at time t."""
    mp.mp.dps = reference.DPS
    Lbar = mp.mpf(exact.med.Lbar)
    c0 = mp.mpf(1)/mp.sqrt(Lbar*mp.mpf(exact.med.rbar))
    J = int(2*np.sqrt(np.log(1e17))/w*D/(2*np.pi))
    t = mp.mpf(t)
    ref, raw, rec = [], {N: [] for N in Ns}, {N: [] for N in Ns}
    assert eps*2*np.pi*J/D < np.pi, 'wavenumbers outside the first Brillouin zone'
    for j in range(1, J + 1):
        x = 2*mp.pi*j/D
        k = eps*x
        gh = mp.mpf(gaussian_hat(float(x), D, w))
        R, P = exact.R_P(float(k))
        We = c0*k*mp.sqrt(R)
        sb = -1j*gh*(-k/(We*Lbar*P))*mp.sin(We/eps*t)
        ref.append(sb)
        for N in Ns:
            Fk = polyval_mp(model.F[N], mp.mpc(0, k))
            WN = c0*k/abs(Fk)
            st = -1j*gh*(-k/(WN*Lbar*Fk))*mp.sin(WN/eps*t)
            raw[N].append(st)
            rec[N].append(polyval_mp(model.T[N], mp.mpc(0, k))*st)
    nr = mp.sqrt(sum(abs(z)**2 for z in ref))
    e_raw = {N: float(mp.sqrt(sum(abs(a - b)**2 for a, b in zip(raw[N], ref)))/nr) for N in Ns}
    e_rec = {N: float(mp.sqrt(sum(abs(a - b)**2 for a, b in zip(rec[N], ref)))/nr) for N in Ns}
    return e_raw, e_rec
