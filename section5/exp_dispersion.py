"""E2: dispersion of the stable systems against the exact (Bloch) acoustic
branch (growth rates of the truncated systems: exp_growth.py).
Usage: python exp_dispersion.py [smooth|layers]   (default smooth)
Output: output/E2_dispersion_<medium>.log, figures/fig_dispersion_<medium>.pdf"""
import sys
import numpy as np
import mpmath as mp
import matplotlib.pyplot as plt

import common, media, homogenized as H, bloch, reference

name = sys.argv[1] if len(sys.argv) > 1 else 'smooth'
common.Tee('E2_dispersion_' + name)
med = media.ALL[name]()
NS = [0, 2, 4, 6]
h = H.Homogenized(med, 8)
r, _ = h.dispersion_ratio(4)
F = {N: H.F_poly(r, N) for N in NS}
br = reference.AcousticBranch(med).load()
dbl = bloch.solver(med, precise=False, K=48)
print('medium', name, ' c0 = %.6f' % med.c0, ' r =', r)
for N in NS:
    print('F_%d coefficients:' % N, F[N])

Fabs2 = lambda N, k: np.abs(np.polynomial.polynomial.polyval(1j*k, F[N]))**2


def R_exact_dbl(k):
    W = dbl.acoustic(k)[0]
    return W**2/(med.c0*k)**2


# (a) phase speed over the first Brillouin zone
ka = np.linspace(1e-3, np.pi, 400)
Ra = np.array([R_exact_dbl(k) for k in ka])

# (b) relative error of the squared phase-speed ratio
kb = np.logspace(np.log10(0.05), np.log10(np.pi), 120)
errb = {N: np.zeros_like(kb) for N in NS}
mp.mp.dps = reference.DPS
for i, k in enumerate(kb):
    if k <= br.k1:
        Rk = br.eval_mp('R', mp.mpf(k)**2)
        for N in NS:
            Fk = mp.polyval([mp.mpf(c) for c in F[N][::-1]], mp.mpc(0, k))
            errb[N][i] = float(abs(1/abs(Fk)**2 - Rk)/Rk)
    else:
        Rk = R_exact_dbl(k)
        for N in NS:
            errb[N][i] = abs(1/Fabs2(N, k) - Rk)/Rk
sel = (kb > 0.1) & (kb < 0.4)
for N in NS:
    sl = np.polyfit(np.log(kb[sel]), np.log(errb[N][sel]), 1)[0]
    print('N=%d: fitted slope of the relative error on 0.1 < eps*xi < 0.4: %.3f (expected %d)' % (N, sl, N + 2))
for kq in [0.5, 1.0, 2.0, np.pi]:
    i = np.argmin(abs(kb - kq))
    print('  eps*xi=%.3f  rel. errors ' % kb[i] + ' '.join('N=%d: %.2e' % (N, errb[N][i]) for N in NS))

# ---------------------------------------------------------------- figure
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax = axs[0]
ax.plot(ka, np.sqrt(Ra), color=common.INK, lw=2.2, alpha=0.35, label='exact')
for N in NS:
    ax.plot(ka, 1/np.sqrt(Fabs2(N, ka)), color=common.NCOL[N], ls=common.NLS[N], label='stable, $N=%d$' % N)
ax.set_xlabel(r'$\varepsilon\xi$'); ax.set_ylabel(r'$c/c_0$')
ax.set_xlim(0, np.pi); ax.grid(True, axis='y'); ax.legend(fontsize=7, loc='lower left')
ax.set_title('(a) Phase speed')
ax = axs[1]
for N in NS:
    ax.loglog(kb, errb[N], color=common.NCOL[N], ls=common.NLS[N], label='$N=%d$' % N)
ax.set_xlabel(r'$\varepsilon\xi$'); ax.set_ylabel(r'relative error in $(c/c_0)^2$')
ax.set_ylim(1e-16, 1); ax.grid(True, which='major', axis='y'); ax.legend(fontsize=7, loc='lower right')
ax.set_title('(b) Error of the stable systems')
fig.tight_layout()
common.savefig(fig, 'fig_dispersion_' + name)
