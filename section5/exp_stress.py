"""E5: the average stress is recovered from the stable variables by T_N
(Claim 3 of Theorem thm:stableform).  Smooth (asymmetric) medium, prepared
data sigma_bar = 0, u_bar = exp(-x^2), errors at t = 1 for several eps.
Output: output/E5_stress.log, figures/fig_stress.pdf"""
import numpy as np
import matplotlib.pyplot as plt

import common, media, longtime as LT

common.Tee('E5_stress')
med = media.smooth()
ex, mo = LT.Exact(med), LT.Model(med)
NS = [0, 1, 2, 3, 4]
EPS = np.array([0.2, 0.1, 0.05, 0.025, 0.0125])
D, t = 80.0, 1.0
print('p_1 = %.6e;  T_N coefficients:' % mo.P[1])
for N in NS:
    print('  T_%d =' % N, mo.T[N])
raw = {N: [] for N in NS}
rec = {N: [] for N in NS}
for eps in EPS:
    er, ec = LT.stress_errors(ex, mo, eps, D, t, NS)
    for N in NS:
        raw[N].append(er[N]); rec[N].append(ec[N])
    print('eps=%-7g  sigma~: ' % eps + ' '.join('%.2e' % er[N] for N in NS) +
          '   T_N sigma~: ' + ' '.join('%.2e' % ec[N] for N in NS))
for N in NS:
    sr = np.polyfit(np.log(EPS[1:]), np.log(raw[N][1:]), 1)[0]
    sc = np.polyfit(np.log(EPS[1:]), np.log(rec[N][1:]), 1)[0]
    print('N=%d: slopes (eps <= 0.1): sigma~ %.2f, T_N sigma~ %.2f (expected 1 and %d)' % (N, sr, sc, N + 1))

fig, ax = plt.subplots(figsize=(3.6, 2.7))
for N in NS:
    ax.loglog(EPS, rec[N], color=common.NCOL[N], ls=common.NLS[N] if N % 2 == 0 else '-',
              marker='o', ms=2.5, label=(r'$\tilde\sigma$' if N == 0 else r'$T_%d\tilde\sigma$' % N))
ax.set_xticks(EPS); ax.set_xticklabels(['%g' % e for e in EPS]); ax.minorticks_off()
ax.set_xlabel(r'$\varepsilon$'); ax.set_ylabel(r'relative error in $\overline{\sigma}$')
ax.grid(True, which='major', axis='y'); ax.legend(fontsize=7, loc='lower right', ncol=2)
ax.set_title('(a) Recovering the average stress')
fig.tight_layout()
common.savefig(fig, 'fig_stress')
