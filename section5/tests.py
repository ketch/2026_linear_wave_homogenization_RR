"""Checks of the Section 5 code.  Run: python tests.py  (about 10 s; the
branch checks need output/branch_*.json, built by build_branches.py)."""
import os
import numpy as np
import mpmath as mp

import media, homogenized as H, bloch as B, reference

ok = True


def check(name, cond, info=''):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + ('  ' + info if info else ''))


# 1. r_1 from the explicit formula agrees with def:r1coeff
m = media.smooth()
h = H.Homogenized(m, 8)
L, rho = H.cell_functions(m)
Lb, rb = m.Lbar, m.rbar
alp = (rho.db()*L).mean()                   # <<rho>> L
bet = (rho.db().db()*L).mean()                                # <<<<rho>>>> L
gam = ((L.db()*rho).db()*L).mean()                            # <<<<L>>rho>> L
gamt = ((rho.db()*L).db()*rho).mean()                         # <<<<rho>>L>> rho
r1f = (Lb*gamt + rb*gam + alp**2)/(Lb**2*rb**2) - 2*bet/(Lb*rb)
r, odd = h.dispersion_ratio(4)
check('r1 = def:r1coeff', abs(r[0] - r1f) < 1e-14, '%.16e %.16e' % (r[0], r1f))
check('odd coefficients of 1/(PQ) vanish', odd < 1e-14, '%.1e' % odd)

# 2. normal form: p_1 and p_2 of Example ex:normalform-N2
P, Q, _ = h.normal_form(4)
bett = (L.db().db()*rho).mean()
p1 = alp/(Lb*rb)
p2 = (rb*gam - Lb*rb*bet)/(Lb**2*rb**2) + p1**2
q2 = (Lb*gamt - Lb*rb*bett)/(Lb**2*rb**2) + p1**2
check('p1, p2, q2 of ex:normalform-N2', max(abs(P[1] - p1), abs(P[2] - p2), abs(Q[1] + p1), abs(Q[2] - q2)) < 1e-14)

# 3. constant impedance: R = 1 to every computed order
r0, _ = H.Homogenized(media.constant_impedance(), 8).dispersion_ratio(4)
check('constant impedance gives r_n = 0', np.max(np.abs(r0)) < 1e-14, str(r0))

# 4. symmetric cell: P has no odd terms (Remark rem:mirrorgauge)
Ps, _, _ = H.Homogenized(media.symmetric(), 6).normal_form(6)
check('symmetric cell: odd p_n vanish', np.max(np.abs(Ps[1::2])) < 1e-14, str(Ps))

# 5. two layers: Proposition prop:twolayer
ml = media.two_layer()
rl, _ = H.Homogenized(ml, 4).dispersion_ratio(2)
tau = [w*np.sqrt(Lj*rj) for w, Lj, rj in zip(ml.widths, ml.Ls, ml.rhos)]
Z = [np.sqrt(rj/Lj) for Lj, rj in zip(ml.Ls, ml.rhos)]
mu = (Z[0]/Z[1] + Z[1]/Z[0])/2
x = tau[1]/tau[0]
r1t = -tau[0]**2*tau[1]**2*(mu**2 - 1)/(3*(tau[0]**2 + tau[1]**2 + 2*mu*tau[0]*tau[1])**2)
r2t = r1t**2*(0.4 - (x**4 + 10*x**2 + 1 + 6*mu*x*(1 + x**2))/(5*x**2*(mu**2 - 1)))
check('two-layer r1, r2 (prop:twolayer)', abs(rl[0] - r1t) < 1e-15 and abs(rl[1] - r2t) < 1e-15,
      '%.3e %.3e' % (rl[0] - r1t, rl[1] - r2t))

# 6. spectral factor and reconstruction polynomial
F2 = H.F_poly(r, 2)
check('F_2 = 1 + r1/2 z^2', np.allclose(F2, [1, 0, r[0]/2], rtol=0, atol=1e-16))
P8, Q8, _ = H.Homogenized(m, 8).normal_form(8)
PQ = np.polynomial.polynomial.polymul(P8, Q8)          # = 1/R(-z^2)
for N in range(0, 7):
    F = H.F_poly(r, N)
    lhs = np.polynomial.polynomial.polymul(F, F*(-1.0)**np.arange(len(F)))
    lhs = np.concatenate([lhs, np.zeros(N + 1)])
    check('F_N(z)F_N(-z) = 1/R(-z^2) + O(z^{N+1}), N=%d' % N, np.max(np.abs(lhs[:N + 1] - PQ[:N + 1])) < 1e-14, str(np.abs(lhs[:N + 1] - PQ[:N + 1])))
T2 = H.T_poly(F2, P, 2)
t2 = (Lb*gamt - rb*gam + alp**2)/(2*Lb**2*rb**2)
check('T_2 of ex:reconstruction-N2', abs(T2[1] + p1) < 1e-15 and abs(T2[2] - t2) < 1e-15)

# 7. Bloch solvers: transfer matrix vs Galerkin (layers), Galerkin K-convergence
Wt = B.Layers(ml).acoustic(0.5)[0]
Wg = B.Galerkin(ml, 256).acoustic(0.5)[0]
check('layers: Galerkin(K=256) -> transfer matrix', abs(Wg - Wt) < 1e-9, '%.1e' % (Wg - Wt))
mp.mp.dps = 40
W16 = B.GalerkinMP(m, 16).acoustic(1.0)[0]
W20 = B.GalerkinMP(m, 20).acoustic(1.0)[0]
check('smooth: GalerkinMP K=16 vs 20 at k=1', abs(W16 - W20) < mp.mpf(10)**-33, mp.nstr(W16 - W20, 3))

# 8. branch interpolants: against direct solves, and Taylor coefficients vs formula
for name in ['smooth', 'layers', 'ap']:
    br = reference.AcousticBranch(media.ALL[name]())
    if not os.path.exists(br.path):
        print('skip branch checks for', name)
        continue
    br.load()
    med = br.med
    hp = B.solver(med, precise=True, K=br.K)
    errs = []
    for k in ['0.0123', '0.37', '0.9']:
        kk = mp.mpf(k)
        if med.kind == 'layers':
            W, s0, u0 = hp.acoustic(kk, B.Layers(med).acoustic(float(kk))[0])
        else:
            W, s0, u0 = hp.acoustic(kk)
        Rd = W**2*med.Lbar*med.rbar/kk**2
        Pd = -kk*u0/(W*med.Lbar*s0)
        errs.append(max(abs(br.eval_mp('R', kk**2) - Rd), abs(br.P_mp(kk) - Pd)))
    # 'ap': the branch is less smooth in s on [0, 1] and the 48-point interpolant
    # reaches only ~1e-16 (enough: this medium is used only in double precision)
    tol = mp.mpf(10)**(-15 if name == 'ap' else -25)
    check('%s: interpolant vs direct solve' % name, max(errs) < tol, mp.nstr(max(errs), 3))
    hh = H.Homogenized(med, 8)
    rf, _ = hh.dispersion_ratio(4)
    rb_ = [float(c) for c in br.taylor('R', 4)[1:]]
    rel = np.abs(np.array(rb_) - rf)/np.abs(rf)
    check('%s: r_1..r_4 formula vs Bloch' % name, np.max(rel) < 1e-8, str(rel))
    Pf = hh.normal_form(6)[0]
    Pe = [float(c) for c in br.taylor('Pe', 3)]
    Po = [float(c) for c in br.taylor('Po', 2)]
    # P(ik) = sum p_n (ik)^n:  Pe(s) = sum p_{2j} (-s)^j,  Po(s) = sum p_{2j+1} (-s)^j
    pb = np.zeros(7)
    for j in range(4):
        pb[2*j] = Pe[j]*(-1)**j
    for j in range(3):
        pb[2*j + 1] = Po[j]*(-1)**j
    check('%s: p_0..p_6 formula vs Bloch' % name, np.max(np.abs(pb - Pf)) < 1e-9,
          str(np.abs(pb - Pf)))

print('ALL PASS' if ok else 'SOME CHECKS FAILED')
