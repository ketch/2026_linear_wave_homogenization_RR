"""E3 (errors over long times, several eps, prepared data), E6 (unprepared
data) and E4 (snapshot).  Initial data sigma = 0, u = exp(-x^2).
Output: output/E3_longtime.log, figures/fig_longtime.pdf, fig_unprepared.pdf,
fig_snapshot.pdf, and output/E3_errors.npz."""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

import common, media, longtime as LT, bloch

common.Tee('E3_longtime')
EPS = [0.2, 0.1, 0.05, 0.025]
NS = [0, 2, 4]
D = 80.0
times = np.logspace(0, 12, 121)
ECOL = {0.2: common.BLUE, 0.1: common.ORANGE, 0.05: common.AQUA, 0.025: common.PURPLE}

# ------------------------------------------------------------- E3: prepared
res = {}
for name in ['smooth', 'layers']:
    med = media.ALL[name]()
    ex, mo = LT.Exact(med), LT.Model(med)
    for eps in EPS:
        err, xi, gh = LT.u_errors(ex, mo, eps, D, times, NS)
        res[name, eps] = err
    print('%s: errors of u~ against the prepared cell average (relative L2)' % name)
    for N in NS:
        print('  N=%d' % N)
        for eps in EPS:
            e = res[name, eps][N]
            # time at which the error first exceeds 1% and 10%, and the constant
            # C in error ~ C eps^(N+2) t in the linear regime (error < 1e-2)
            t1 = times[np.argmax(e > 0.01)] if (e > 0.01).any() else np.inf
            t10 = times[np.argmax(e > 0.1)] if (e > 0.1).any() else np.inf
            lin = e < 1e-2
            C = np.median(e[lin]/(eps**(N + 2)*times[lin]))
            print('    eps=%-6g  t(err>1%%)=%.2e  t(err>10%%)=%.2e  eps^(N+2)*t(err>1%%)=%.2e  C=%.3e'
                  % (eps, t1, t10, eps**(N + 2)*t1, C))
np.savez(common.OUT + '/E3_errors.npz', times=times, eps=EPS,
         **{'%s_%g_N%d' % (n, e, N): res[n, e][N] for (n, e) in res for N in NS})

fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for ax, N in zip(axs, NS):
    for eps in EPS:
        ax.loglog(eps**(N + 2)*times, res['smooth', eps][N], color=ECOL[eps], label=r'$\varepsilon=%g$' % eps)
        ax.loglog(eps**(N + 2)*times, res['layers', eps][N], color=ECOL[eps], ls=':', lw=1.0)
    ax.set_xlabel(r'$\varepsilon^{%d}\,t$' % (N + 2))
    ax.set_xlim(1e-6, 1e3); ax.set_ylim(1e-6, 3)
    ax.grid(True, which='major', axis='y')
    ax.set_title('(%s) $N=%d$' % ('abc'[N//2], N))
axs[0].set_ylabel(r'relative error in $\overline{u}$')
axs[0].legend(fontsize=7, loc='upper left')
fig.tight_layout()
common.savefig(fig, 'fig_longtime')

# ------------------------------------------------------------- E6: unprepared
med = media.smooth()
ex, mo = LT.Exact(med), LT.Model(med)
gal = bloch.Galerkin(med, 24)
K = gal.K
tu = np.logspace(-1, 5, 61)
print('\nUnprepared data (smooth medium): the heterogeneous solution starts from u = g, sigma = 0 exactly')
floor = {}
fig, ax6 = plt.subplots(figsize=(3.6, 2.7))
for eps in EPS:
    J = int(2*np.sqrt(np.log(1e17))*D/(2*np.pi))
    xi = 2*np.pi*np.arange(1, J + 1)/D
    gh = LT.gaussian_hat(xi, D)
    g0 = LT.gaussian_hat(0.0, D)
    ubar = np.zeros((len(tu), J), complex)
    om_ex = np.zeros(J)
    for j, x in enumerate(xi):
        w0 = np.zeros(2*(2*K + 1), complex)
        w0[2*K + 1 + K] = gh[j]
        ubar[:, j] = gal.evolve(eps*x, w0, tu, eps)[:, 2*K + 1 + K]
        om_ex[j] = gal.acoustic(eps*x)[0]/eps
    uprep = gh[None, :]*np.cos(np.outer(tu, om_ex))
    nrm = np.sqrt(g0**2 + 2*np.sum(np.abs(uprep)**2, axis=1))
    floor[eps] = np.sqrt(2*np.sum(np.abs(ubar - uprep)**2, axis=1))/nrm
    for N in [0, 4]:
        FN = np.abs(np.polynomial.polynomial.polyval(1j*eps*xi, mo.F[N]))
        uN = gh[None, :]*np.cos(np.outer(tu, med.c0*xi/FN))
        e = np.sqrt(2*np.sum(np.abs(ubar - uN)**2, axis=1))/nrm
        ax6.loglog(tu, e, color=ECOL[eps], ls='-' if N == 4 else (0, (4, 2)), lw=1.2,
                   label=r'$\varepsilon=%g$' % eps if N == 4 else None)
        print('  eps=%-6g N=%d  error at t=1, 10, 1e2, 1e3, 1e4, 1e5:' % (eps, N),
              ' '.join('%.2e' % e[np.argmin(abs(tu - T))] for T in [1, 10, 1e2, 1e3, 1e4, 1e5]))
    w4 = med.c0*xi/np.abs(np.polynomial.polynomial.polyval(1j*eps*xi, mo.F[4]))
    e4 = np.sqrt(2*np.sum(np.abs(ubar - gh[None, :]*np.cos(np.outer(tu, w4)))**2, axis=1))/nrm
    print('  eps=%-6g  N=4 error: median %.2e over t, range [%.2e, %.2e] on 1 <= t <= 1e5' % (eps, np.median(e4), e4[tu >= 1].min(), e4[tu >= 1].max()))
    print('  eps=%-6g  unprepared vs prepared cell average: min %.2e, median %.2e, max %.2e over t'
          % (eps, floor[eps].min(), np.median(floor[eps]), floor[eps].max()))
ax6.set_xlabel('$t$'); ax6.set_ylabel(r'relative error in $\overline{u}$'); ax6.set_ylim(1e-3, 3)
ax6.grid(True, which='major', axis='y'); ax6.legend(fontsize=7, loc='upper left')
ax6.set_title('(b) Unprepared initial data')
fig.tight_layout()
common.savefig(fig, 'fig_unprepared')
med_floor = [np.median(floor[e]) for e in EPS]
print('  slope of median difference vs eps: %.2f' % np.polyfit(np.log(EPS), np.log(med_floor), 1)[0])

# ------------------------------------------------------------- E4: snapshot
eps, T = 0.1, 1e4
Ds = 2*med.c0*T + 200.0
J = int(2*np.sqrt(np.log(1e17))*Ds/(2*np.pi))
xi = 2*np.pi*np.arange(1, J + 1)/Ds
gh = LT.gaussian_hat(xi, Ds)
k = eps*xi
br = ex.br
R = np.where(k <= br.k1, br.eval('R', np.minimum(k, br.k1)**2), np.nan)
hi = k > br.k1
R[hi] = [gal.acoustic(kk)[0]**2/(med.c0*kk)**2 for kk in k[hi]]
om = {'ex': med.c0*xi*np.sqrt(R)}
for N in NS:
    om[N] = med.c0*xi/np.abs(np.polynomial.polynomial.polyval(1j*k, mo.F[N]))
x = np.linspace(med.c0*T - 45, med.c0*T + 5, 2500)
g0 = LT.gaussian_hat(0.0, Ds)
prof = {key: np.full(len(x), g0) for key in om}
for c in range(0, J, 2000):          # chunks of modes, to bound memory
    ph = np.exp(1j*np.outer(x, xi[c:c + 2000]))
    for key, o in om.items():
        prof[key] += 2*np.real(ph @ (gh[c:c + 2000]*np.cos(o[c:c + 2000]*T)))
print('\nSnapshot: eps=%g, t=%g, domain length %.1f, %d modes' % (eps, T, Ds, J))
for N in NS:
    print('  N=%d: max |u~ - u_bar| in window = %.2e (max |u_bar| = %.2e)'
          % (N, np.max(np.abs(prof[N] - prof['ex'])), np.max(np.abs(prof['ex']))))
fig, ax = plt.subplots(figsize=(7.2, 2.6))
ax.plot(x, prof['ex'], color=common.INK, lw=3, alpha=0.3, label='heterogeneous (cell average)')
for N in NS:
    ax.plot(x, prof[N], color=common.NCOL[N], ls=common.NLS[N], lw=1.2, label='stable, $N=%d$' % N)
ax.set_xlabel('$x$'); ax.set_ylabel(r'$\overline{u}$'); ax.grid(True, axis='y')
ax.set_xlim(x[0], x[-1]); ax.set_ylim(-0.2, 0.62); ax.legend(fontsize=7, loc='upper left')
axin = inset_axes(ax, width='30%', height='42%', loc='upper center', borderpad=0.6)
zw = (med.c0*T - 30, med.c0*T - 20)
m = (x > zw[0]) & (x < zw[1])
axin.plot(x[m], prof['ex'][m], color=common.INK, lw=3, alpha=0.3)
for N in NS:
    axin.plot(x[m], prof[N][m], color=common.NCOL[N], ls=common.NLS[N], lw=1.0)
lo, hi_ = prof['ex'][m].min(), prof['ex'][m].max()
axin.set_xlim(*zw); axin.set_ylim(lo - 0.15*(hi_ - lo), hi_ + 0.15*(hi_ - lo))
axin.tick_params(labelsize=6)
mark_inset(ax, axin, loc1=3, loc2=4, fc='none', ec='#b0afaa', lw=0.6)
fig.tight_layout()
common.savefig(fig, 'fig_snapshot')
