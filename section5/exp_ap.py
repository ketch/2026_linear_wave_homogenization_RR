"""E7: the benchmark of Abdulle & Pouchon (Found. Comput. Math. 20 (2020),
Sec. 4): rho = 1, a = 1/L = sqrt(2) - cos(2 pi y), eps = 1/10, periodic domain
(-84, 84), initial displacement exp(-4x^2) and zero initial velocity, error
||u^eps - u~||_{L2} / ||u^eps||_{L2} with u^eps not averaged, for t <= eps^-4.
With rho = 1 our velocity u solves their equation u_tt = (a u_x)_x, so their
data correspond to u = exp(-4x^2), sigma = 0.  The heterogeneous solution is
computed exactly in time by Bloch decomposition (Galerkin, |n| <= K).
Output: output/E7_ap.log, figures/fig_ap.pdf"""
import numpy as np
import matplotlib.pyplot as plt

import common, media, longtime as LT, bloch

common.Tee('E7_ap')
med = media.abdulle_pouchon()
mo = LT.Model(med)
eps, D, w = 0.1, 168.0, 0.5
NS = [0, 2, 4]
times = np.unique(np.concatenate([np.logspace(-1, 4, 101), [1e2, 1e3, 1e4]]))
print('A&P medium: Lbar=%.6f c0=%.6f r=' % (med.Lbar, med.c0), mo.r)
for K in [24, 40]:
    gal = bloch.Galerkin(med, K)
    J = int(2*np.sqrt(np.log(1e17))/w*D/(2*np.pi))
    xi = 2*np.pi*np.arange(1, J + 1)/D
    gh = LT.gaussian_hat(xi, D, w)
    g0 = LT.gaussian_hat(0.0, D, w)
    n0 = 2*K + 1 + K
    full2 = np.zeros(len(times))      # ||u^eps||^2 (all Bloch components)
    osc2 = np.zeros(len(times))       # oscillating part (n != 0)
    err2 = {N: np.zeros(len(times)) for N in NS}
    err2avg = {N: np.zeros(len(times)) for N in NS}
    avg2 = np.zeros(len(times))
    for j, x in enumerate(xi):
        w0 = np.zeros(2*(2*K + 1), complex)
        w0[n0] = gh[j]
        U = gal.evolve(eps*x, w0, times, eps)[:, 2*K + 1:]
        full2 += 2*np.sum(np.abs(U)**2, axis=1)
        osc2 += 2*(np.sum(np.abs(U)**2, axis=1) - np.abs(U[:, K])**2)
        avg2 += 2*np.abs(U[:, K])**2
        for N in NS:
            FN = np.abs(np.polynomial.polynomial.polyval(1j*eps*x, mo.F[N]))
            uN = gh[j]*np.cos(med.c0*x/FN*times)
            err2avg[N] += 2*np.abs(U[:, K] - uN)**2
    full2 += g0**2; avg2 += g0**2
    err = {N: np.sqrt((err2avg[N] + osc2)/full2) for N in NS}
    erra = {N: np.sqrt(err2avg[N]/avg2) for N in NS}
    print('K=%d (%d Bloch blocks)' % (K, J))
    for T in [1.0, 10.0, 1e2, 1e3, 1e4]:
        i = np.argmin(abs(times - T))
        print('  t=%-7g  A&P measure: ' % T + ' '.join('N=%d %.3e' % (N, err[N][i]) for N in NS) +
              '   averaged: ' + ' '.join('N=%d %.3e' % (N, erra[N][i]) for N in NS) +
              '   ||osc||/||u||=%.3e' % np.sqrt(osc2[i]/full2[i]))

fig, ax = plt.subplots(figsize=(3.6, 2.7))
for N in NS:
    ax.semilogx(times, err[N], color=common.NCOL[N], ls=common.NLS[N], label='$N=%d$' % N)
ax.set_xlabel('$t$'); ax.set_ylabel(r'$\|u^\varepsilon-\tilde u\|_{L^2}/\|u^\varepsilon\|_{L^2}$')
ax.set_xlim(times[0], 1e4); ax.grid(True, axis='y'); ax.legend(fontsize=7, loc='upper left')
fig.tight_layout()
common.savefig(fig, 'fig_ap')
