"""Exhaustive pure-NE search in value-bounded (VB) single-block strategies, pro-rata rationing.
Two outside bidders, M=2, kappa=1, Delta=1, L > v1 (price cap above all values), ties favor inferior."""
import numpy as np, sys
L = int(sys.argv[1]); v = [float(x) for x in sys.argv[2].split(",")]; M = len(v)
def blocks_for(m): return [(0, 0)] + [(q, b) for q in range(1, L+1) for b in range(0, int(np.floor(v[m]))+1)]
BL = [blocks_for(m) for m in range(M)]
def table(bl):
    n = len(bl); X = np.zeros((n, n)); A1 = np.zeros((n, n)); A2 = np.zeros((n, n))
    for i, (q1, b1) in enumerate(bl):
        for j, (q2, b2) in enumerate(bl):
            x = 0
            for xx in range(1, L+1):
                if q1*(b1 >= xx) + q2*(b2 >= xx) >= xx: x = xx
            if x:
                e1 = q1 if b1 >= x else 0; e2 = q2 if b2 >= x else 0
                A1[i, j] = x*e1/(e1+e2); A2[i, j] = x*e2/(e1+e2)
            X[i, j] = x
    return X, A1, A2
T = [table(bl) for bl in BL]
S = np.array(np.meshgrid(*[np.arange(len(bl)) for bl in BL], indexing="ij")).reshape(M, -1).T
nS = len(S); tie = list(range(M-1, -1, -1))
P = np.zeros((M, nS, nS)); U1 = np.zeros_like(P); U2 = np.zeros_like(P)
for m in range(M):
    a, b = np.ix_(S[:, m], S[:, m]); X, A1, A2 = T[m]
    P[m] = X[a, b]; U1[m] = A1[a, b]*(v[m]-P[m]); U2[m] = A2[a, b]*(v[m]-P[m])
top = P.max(0); win = np.full((nS, nS), -1)
for m in tie[::-1]: win = np.where((P[m] == top) & (top > 0), m, win)
idx = np.clip(win, 0, None)[None]
pay1 = np.where(win >= 0, np.take_along_axis(U1, idx, 0)[0], 0.)
pay2 = np.where(win >= 0, np.take_along_axis(U2, idx, 0)[0], 0.)
price = np.where(win >= 0, np.take_along_axis(P, idx, 0)[0], 0.)
NE = (pay1 >= pay1.max(0, keepdims=True)-1e-9) & (pay2 >= pay2.max(1, keepdims=True)-1e-9)
r, c = np.nonzero(NE)
gap = v[0]-max(v[1:])
out = {}
for m in sorted(set(win[r, c].tolist())):
    k = win[r, c] == m; out[m+1] = (int(k.sum()), price[r, c][k].min(), price[r, c][k].max())
print(f"L={L} v={v} gap={gap} VB strategies/bidder={nS}: pure NE by winner (count, min price, max price): {out if out else 'NONE'}")
