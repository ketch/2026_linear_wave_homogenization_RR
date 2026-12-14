"""E2b: plane waves of the truncated homogenized equations (homogenized-compact)
of orders N = 1..4 grow: largest imaginary part of the roots omega of
det M_N, for the smooth and the two-layer media, and the growth rate at
xi = 0 predicted in Remark rem:spuriousmodes for N = 2.
Output: output/E2b_growth.log, figures/fig_growth.pdf"""
import numpy as np
import matplotlib.pyplot as plt

import common, media, homogenized as H

common.Tee('E2b_growth')
kc = np.linspace(1e-3, np.pi, 600)
NG = [1, 2, 3, 4]
LS = {'smooth': '-', 'layers': (0, (4, 2))}
fig, ax = plt.subplots(figsize=(3.6, 2.7))
for name in ['smooth', 'layers']:
    med = media.ALL[name]()
    h = H.Homogenized(med, 4)
    L, rho = H.cell_functions(med)
    gam = ((L.db()*rho).db()*L).mean(); gamt = ((rho.db()*L).db()*rho).mean(); alp = (rho.db()*L).mean()
    S = med.Lbar*gamt + med.rbar*gam + alp**2
    mu = np.roots([gam*gamt, S, med.Lbar*med.rbar]) if abs(gam*gamt) > 1e-14 else np.array([-med.Lbar*med.rbar/S])
    print('%s: Remark rem:spuriousmodes, N=2, eps*Re(lambda) at xi=0: %.4f' % (name, np.max(np.real(np.sqrt(mu.astype(complex))))))
    for N in NG:
        g = np.array([np.max(np.imag(h.plane_wave_W(N, k))) for k in kc])
        unst = kc[g > 1e-10]
        print('  N=%d: eps*max Im(omega) on (0,pi]: min %.4f, max %.4f; unstable for eps*xi > %s'
              % (N, g.min(), g.max(), '%.4f' % unst.min() if len(unst) else 'never'))
        ax.plot(kc, g, color=common.NCOL[N], ls=LS[name], lw=1.3,
                label=('$N=%d$' % N) if name == 'smooth' else None)
ax.plot([], [], color=common.MUTED, ls=LS['smooth'], label='smooth')
ax.plot([], [], color=common.MUTED, ls=LS['layers'], label='two layers')
ax.set_xlabel(r'$\varepsilon\xi$'); ax.set_ylabel(r'$\varepsilon\,\max\,\mathrm{Im}\,\omega$')
ax.set_xlim(0, np.pi); ax.set_ylim(-0.3, 9); ax.grid(True, axis='y')
ax.legend(fontsize=7, loc='upper right', ncol=3, columnspacing=0.8, handlelength=1.8)
fig.tight_layout()
common.savefig(fig, 'fig_growth')
