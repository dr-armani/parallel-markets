"""Checks for Theorem 1(iii): prices close to value under pro-rata rationing."""
import random, itertools, math, subprocess, sys
import numpy as np
import vb_check as V

def margin_bound(x, L, n, D=1, tau=1):
    num = n*L*(x+D); den = num - x*(x+L)
    return tau*num/den

# (a) proof step: random VB multi-block profiles, pro rata, cap L per bidder-market
def proof_step(trials=60000, seed=9):
    rng = random.Random(seed); tested = fails = 0
    for _ in range(trials):
        M = rng.randint(1, 3); L = rng.randint(6, 30)
        v = [rng.uniform(1.5, min(L-0.01, 14)) for _ in range(M)]
        tie = list(range(M)); rng.shuffle(tie); n = rng.randint(2, 4)
        prof = {}
        for h in range(n):
            bl = []; used = [0]*M
            for _ in range(rng.randint(1, 4)):
                a = rng.randrange(M); q = rng.randint(1, L)
                if used[a] + q > L: continue
                used[a] += q; bl.append((a, q, float(rng.randint(0, int(math.floor(v[a]))))))
            prof[h] = bl
        w, P, u = V.outcome(prof, v, L, tie, "prorata")
        if w is None: continue
        x = int(round(P)); m = v[w] - P
        if m <= margin_bound(x, L, n): continue
        tested += 1
        gains = []
        for h in prof:
            dev = dict(prof); dev[h] = [(w, L, P+1)]
            w2, P2, u2 = V.outcome(dev, v, L, tie, "prorata")
            assert w2 == w and P2 == P+1
            gains.append(u2[h]-u[h])
        if max(gains) <= 1e-12: fails += 1
    return tested, fails
t, f = proof_step()
print(f"(a) random VB profiles with margin above the bound: {t}; profiles with no profitable deviation: {f}")

# (b) exhaustive single-alternative searches, single block per bidder
def exhaustive(n, v, L):
    bl = [(0, 0)] + [(q, b) for q in range(1, L+1) for b in range(0, int(math.floor(v))+1)]
    B = len(bl); res = []
    # payoff for profile via clearing
    def pay(prof):
        D = lambda p: sum(q for q, b in prof if b >= p)
        x = 0
        for xx in range(1, L+1):
            if D(xx) >= xx: x = xx
        if x == 0: return [0.0]*n, 0
        E = sum(q for q, b in prof if b >= x)
        return [(q if b >= x else 0)*x/E*(v-x) for q, b in prof], x
    cache = {}
    def P(idx):
        if idx not in cache: cache[idx] = pay([bl[i] for i in idx])
        return cache[idx]
    prices = []
    for idx in itertools.combinations_with_replacement(range(B), n):
        for perm in {tuple(sorted(idx))}:
            u, x = P(perm); ok = True
            for h in range(n):
                for s in range(B):
                    alt = list(perm); alt[h] = s
                    if P(tuple(alt))[0][h] > u[h] + 1e-9: ok = False; break
                if not ok: break
            if ok: prices.append(x)
    return prices
for n, v, L in [(2, 6.0, 7), (2, 6.0, 14), (2, 6.0, 28), (3, 6.0, 14)]:
    pr = exhaustive(n, v, L)
    xs = int(min(pr)) if pr else None
    print(f"(b) n={n} v={v} L={L}: symmetric-sorted pure NE prices {sorted(set(pr))}; "
          f"bound on margin at lowest price: {margin_bound(xs, L, n):.2f}; sup bound n/(n-1-v/L) = {n/(n-1-v/L):.2f}")
