"""E1: dispersion coefficients r_1..r_4 from the explicit formula of Theorem
thm:homogenized (via the normal form) and from the exact Bloch branch, and the
signs of g_1..g_4 (whether the safeguard of Theorem thm:stableform is needed
for N <= 9).  Output: output/E1_coefficients.log, output/E1_table.tex."""
import numpy as np

import common, media, homogenized as H, reference

common.Tee('E1_coefficients')
NMAX = 4
rows = []
for name in ['smooth', 'layers', 'ap']:
    med = media.ALL[name]()
    h = H.Homogenized(med, 2*NMAX)
    rf, odd = h.dispersion_ratio(NMAX)
    br = reference.AcousticBranch(med).load()
    rb = np.array([float(c) for c in br.taylor('R', NMAX)[1:]])
    P, _, _ = h.normal_form(2)
    g = H.G_coeffs(rf)
    print('medium %-7s Lbar=%.6f rhobar=%.6f c0=%.6f p1=%.3e' % (name, med.Lbar, med.rbar, med.c0, P[1]))
    for n in range(NMAX):
        print('   r_%d  formula % .15e   Bloch % .15e   rel.diff %.1e' %
              (n + 1, rf[n], rb[n], abs(rf[n] - rb[n])/abs(rb[n])))
    print('   g_1..g_4 =', ' '.join('% .3e' % x for x in g[1:]), ' (all >= 0: %s)' % bool(np.all(g[1:] >= 0)))
    rows.append((name, med, rf, rb))

names = {'smooth': 'smooth', 'layers': 'two layers', 'ap': 'Abdulle--Pouchon'}


def tex(x):
    e = int(np.floor(np.log10(abs(x))))
    return '$%.4f\\cdot10^{%d}$' % (x/10**e, e)


with open(common.OUT + '/E1_table.tex', 'w') as f:
    f.write('\\begin{tabular}{l' + 'r'*NMAX + 'c}\n\\hline\n medium & ' +
            ' & '.join('$r_%d$' % (n + 1) for n in range(NMAX)) + ' & rel.\\ difference\\\\\n\\hline\n')
    for name, med, rf, rb in rows:
        d = np.max(np.abs(rf - rb)/np.abs(rb))
        e = int(np.ceil(np.log10(d)))
        f.write(' %s & ' % names[name] + ' & '.join(tex(x) for x in rf) + ' & $<10^{%d}$\\\\\n' % e)
    f.write('\\hline\n\\end{tabular}\n')
print('max relative difference formula vs Bloch over all media and n<=%d: %.1e' %
      (NMAX, max(np.max(np.abs(rf - rb)/np.abs(rb)) for _, _, rf, rb in rows)))
