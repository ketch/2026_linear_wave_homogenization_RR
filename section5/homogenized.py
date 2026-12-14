"""Homogenized equations of Theorem thm:homogenized and the quantities derived
from them: the first-order normal form (P, Q) of Proposition prop:normalform,
the dispersion ratio R, the spectral factor F_N of Lemma lem:spectralfactor,
and the reconstruction polynomial T_N of Proposition prop:reconstruction.

Power series in z = eps*d/dx are stored as numpy arrays of coefficients
[a_0, a_1, ...].  Nothing here uses Bloch waves; bloch.py is the independent
check.
"""
import itertools
import numpy as np
from numpy.polynomial import polynomial as npoly


# ---------------------------------------------------------------- cell functions
class FourierCell:
    """1-periodic function sampled on a uniform grid (smooth media)."""
    NY = 2048

    def __init__(self, v):
        self.v = np.asarray(v, float)

    @classmethod
    def of(cls, f):
        return cls(f(np.arange(cls.NY)/cls.NY))

    def mean(self):
        return self.v.mean()

    def __mul__(self, o):
        return FourierCell(self.v*o.v)

    def db(self):
        """Double bracket: zero-mean antiderivative of f - mean(f)."""
        F = np.fft.rfft(self.v)
        m = np.arange(len(F))
        F[0] = 0.0
        F[1:] /= 2j*np.pi*m[1:]
        return FourierCell(np.fft.irfft(F, n=len(self.v)))


class PiecewisePoly:
    """1-periodic piecewise polynomial (layered media); exact up to rounding."""

    def __init__(self, edges, polys):
        self.edges, self.p = np.asarray(edges, float), [np.asarray(q, float) for q in polys]

    @classmethod
    def const(cls, edges, vals):
        return cls(edges, [[v] for v in vals])

    def mean(self):
        s = 0.0
        for q, a, b in zip(self.p, self.edges[:-1], self.edges[1:]):
            Q = npoly.polyint(q)
            s += npoly.polyval(b, Q) - npoly.polyval(a, Q)
        return s

    def __mul__(self, o):
        return PiecewisePoly(self.edges, [npoly.polymul(a, b) for a, b in zip(self.p, o.p)])

    def db(self):
        mu = self.mean()
        out, val = [], 0.0       # continuous antiderivative of f - mu, zero at y = 0
        for q, a, b in zip(self.p, self.edges[:-1], self.edges[1:]):
            Q = npoly.polyint(npoly.polysub(q, [mu]))
            Q = npoly.polysub(Q, [npoly.polyval(a, Q) - val])
            out.append(Q)
            val = npoly.polyval(b, Q)
        F = PiecewisePoly(self.edges, out)
        m2 = F.mean()
        return PiecewisePoly(self.edges, [npoly.polysub(Q, [m2]) for Q in out])


def cell_functions(medium):
    if medium.kind == 'fourier':
        return FourierCell.of(medium.fL), FourierCell.of(medium.frho)
    return (PiecewisePoly.const(medium.edges, medium.Ls),
            PiecewisePoly.const(medium.edges, medium.rhos))


# ---------------------------------------------------------------- coefficients
def compositions(n, parts):
    for cuts in itertools.combinations(range(1, n), parts - 1):
        b = (0,) + cuts + (n,)
        yield tuple(b[i+1] - b[i] for i in range(parts))


def frakI(f, g, kappa):
    """Average of f, then alternately (kappa_j double brackets, multiply by g or f)."""
    seq, h = (f, g), f
    for j, k in enumerate(kappa):
        for _ in range(k):
            h = h.db()
        h = h*seq[(j+1) % 2]
    return h.mean()


def frakC(f, g, n, m):
    """Coefficient frakC^{f,g}_{n,m}: sum over compositions of n into m parts."""
    return sum(frakI(f, g, kap) for kap in compositions(n, m))


class Homogenized:
    """Operator matrix [[A, B], [C, D]] of Theorem thm:homogenized up to
    order eps^Nmax.  Each entry is a dict {(n, mx, mt): coefficient} for the
    term eps^n dx^mx dt^mt."""

    def __init__(self, medium, Nmax):
        L, rho = cell_functions(medium)
        self.Lbar, self.rbar, self.Nmax = medium.Lbar, medium.rbar, Nmax
        A = {(0, 0, 1): self.Lbar}
        D = {(0, 0, 1): self.rbar}
        B = {(0, 1, 0): -1.0}
        C = {(0, 1, 0): -1.0}
        for n in range(1, Nmax + 1):
            if n % 2 == 0:
                for l in range(1, n//2 + 1):
                    A[(n, n - 2*l, 2*l + 1)] = frakC(L, rho, n, 2*l)
                    D[(n, n - 2*l, 2*l + 1)] = frakC(rho, L, n, 2*l)
            for l in range(1, (n + 1)//2 + 1):
                B[(n, n + 1 - 2*l, 2*l)] = -(-1)**n*frakC(rho, L, n, 2*l - 1)
                C[(n, n + 1 - 2*l, 2*l)] = -(-1)**n*frakC(L, rho, n, 2*l - 1)
        self.M = [[A, B], [C, D]]

    def truncated(self, N):
        return [[{k: v for k, v in e.items() if k[0] <= N} for e in row] for row in self.M]

    # ------------------------------------------------------------ normal form
    def normal_form(self, N=None):
        """Series P, Q (length N+1) of Proposition prop:normalform, from the
        identity sum_j M^(j) X^j = 0.  With X = dx * Xi(z), Xi = [[0, a], [b, 0]],
        a term eps^n dx^mx dt^j becomes dx * z^n Xi^j.  Also returns the largest
        diagonal residual, which must vanish (X is off-diagonal)."""
        N = self.Nmax if N is None else N
        M = self.truncated(N)
        a = np.zeros(N + 1); b = np.zeros(N + 1)
        a[0], b[0] = 1/self.Lbar, 1/self.rbar

        def trunc(p):
            q = np.zeros(N + 1); q[:min(len(p), N + 1)] = p[:N + 1]; return q

        def residual():
            ab = trunc(npoly.polymul(a, b))
            S = np.zeros((2, 2, N + 1))
            for r in range(2):
                for c in range(2):
                    for (n, mx, j), coef in M[r][c].items():
                        # (M Xi^j)_{r, col}: Xi^j = (ab)^{j//2} * (I or Xi)
                        base = np.zeros(N + 1); base[n] = coef
                        for _ in range(j//2):
                            base = trunc(npoly.polymul(base, ab))
                        if j % 2 == 0:
                            S[r, c] += base
                        else:   # times Xi: column c of row r of M goes to column 1-c
                            S[r, 1 - c] += trunc(npoly.polymul(base, a if c == 0 else b))
            return S

        for n in range(1, N + 1):
            S = residual()
            a[n] = -S[0, 1, n]/self.Lbar
            b[n] = -S[1, 0, n]/self.rbar
        S = residual()
        assert np.max(np.abs(S[0, 1])) < 1e-10 and np.max(np.abs(S[1, 0])) < 1e-10, S
        diag_res = max(np.max(np.abs(S[0, 0])), np.max(np.abs(S[1, 1])))
        P = series_inv(self.Lbar*a, N)
        Q = series_inv(self.rbar*b, N)
        return P, Q, diag_res

    def dispersion_ratio(self, nmax):
        """r_1..r_nmax from 1/(P(z)Q(z)) = R(-z^2); needs Nmax >= 2 nmax.
        Also returns the largest odd coefficient, which must vanish."""
        P, Q, _ = self.normal_form(2*nmax)
        S = series_inv(npoly.polymul(P, Q)[:2*nmax + 1], 2*nmax)
        r = np.array([(-1)**n*S[2*n] for n in range(1, nmax + 1)])
        return r, np.max(np.abs(S[1::2]))

    # ------------------------------------------------- truncated plane waves
    def plane_wave_W(self, N, k):
        """All roots W = eps*omega of det M_N on the plane wave with eps*xi = k
        (eps dx -> i k, eps dt -> -i W)."""
        M = self.truncated(N)
        ent = [[np.zeros(1, complex) for _ in range(2)] for _ in range(2)]
        for r in range(2):
            for c in range(2):
                p = np.zeros(N + 3, complex)
                for (n, mx, j), coef in M[r][c].items():
                    p[j] += coef*(1j*k)**mx*(-1j)**j
                ent[r][c] = p
        det = npoly.polysub(npoly.polymul(ent[0][0], ent[1][1]), npoly.polymul(ent[0][1], ent[1][0]))
        det = np.trim_zeros(det, 'b')
        return npoly.polyroots(det)


# ---------------------------------------------------------------- series tools
def series_inv(p, N):
    p = np.asarray(p, float)
    q = np.zeros(N + 1); q[0] = 1/p[0]
    for n in range(1, N + 1):
        q[n] = -sum(p[i]*q[n - i] for i in range(1, min(n, len(p) - 1) + 1))/p[0]
    return q


def series_pow(p, alpha, N):
    """(p)^alpha for a series with p[0] = 1 (J.C.P. Miller recurrence)."""
    p = np.zeros(N + 1) if p is None else np.concatenate([p, np.zeros(max(0, N + 1 - len(p)))])[:N + 1]
    q = np.zeros(N + 1); q[0] = 1.0
    for n in range(1, N + 1):
        q[n] = sum(((alpha + 1)*k - n)*p[k]*q[n - k] for k in range(1, n + 1))/n
    return q


def R_series(r):
    """[1, r_1, r_2, ...] as a series in s."""
    return np.concatenate([[1.0], r])


def G_coeffs(r):
    """G(s) = R(s)^(-1/2): [1, g_1, g_2, ...]."""
    return series_pow(R_series(r), -0.5, len(r))


def F_poly(r, N, delta=0.0):
    """Spectral factor F_N(z) = G_N(-z^2) + delta z^{N'} as coefficients in z."""
    g = G_coeffs(r)
    nh = N//2
    assert len(g) > nh, 'need more r_n'
    Np = N + 1 if N % 2 == 0 else N + 2
    F = np.zeros(Np + 1)
    for n in range(nh + 1):
        F[2*n] = g[n]*(-1)**n
    F[Np] = delta
    return np.trim_zeros(F, 'b')


def T_poly(F, P, N):
    """T_N: Taylor polynomial of degree N of F_N(z)/P(z)."""
    return npoly.polymul(F, series_inv(P, N))[:N + 1]
