"""Clearing rule and Lemma 1 for the auction with limit-price bids (VB = value-bounded).
Allocation rule: 'prorata' = all bids with limit >= clearing price are rationed pro rata;
'priority' = highest limits first, pro rata within a limit level."""
import numpy as np, random, itertools, sys

def clear(blocks, L, kappa=1.0, rule="prorata"):
    """blocks: list of (owner, q, b) in one market. Returns x, price, alloc dict owner->qty."""
    x = 0
    for xx in range(1, L+1):
        if sum(q for _, q, b in blocks if b >= kappa*xx) >= xx: x = xx
    P = kappa*x; alloc = {}
    if x == 0: return 0, 0.0, alloc
    elig = [(o, q, b) for o, q, b in blocks if b >= P]
    if rule == "prorata":
        D = sum(q for _, q, _ in elig)
        for o, q, _ in elig: alloc[o] = alloc.get(o, 0) + q*x/D
    else:
        rem = x
        for lvl in sorted({b for _, _, b in elig}, reverse=True):
            grp = [(o, q) for o, q, b in elig if b == lvl]; gq = sum(q for _, q in grp)
            take = min(gq, rem)
            for o, q in grp: alloc[o] = alloc.get(o, 0) + take*q/gq
            rem -= take
            if rem <= 0: break
    return x, P, alloc

def outcome(profile, v, L, tie, rule):
    """profile: dict owner -> list of (alt, q, b). Returns winner, price, payoffs."""
    M = len(v); res = []
    for m in range(M):
        res.append(clear([(o, q, b) for o, bl in profile.items() for a, q, b in bl if a == m], L, 1.0, rule))
    top = max(r[1] for r in res)
    if top <= 0: return None, 0.0, {o: 0.0 for o in profile}
    w = next(m for m in tie if res[m][1] == top)
    x, P, al = res[w]
    return w, P, {o: al.get(o, 0)*(v[w]-P) for o in profile}

def truncate(bl, v):
    return [(a, q, min(b, float(np.floor(v[a])))) for a, q, b in bl]

def lemma_check(rule, trials=20000, seed=1):
    rng = random.Random(seed); worst = 0.0; ex = None
    for _ in range(trials):
        M = rng.randint(2, 4); L = rng.randint(3, 9); v = [float(rng.randint(1, L-1)) for _ in range(M)]
        tie = list(range(M)); rng.shuffle(tie)
        prof = {o: [(rng.randrange(M), rng.randint(1, L), float(rng.randint(0, L))) for _ in range(rng.randint(0, 3))] for o in range(rng.randint(2, 4))}
        _, _, u = outcome(prof, v, L, tie, rule)
        p2 = dict(prof); p2[0] = truncate(prof[0], v)
        _, _, u2 = outcome(p2, v, L, tie, rule)
        if u2[0] - u[0] < worst: worst, ex = u2[0]-u[0], (v, L, tie, prof)
    return worst, ex

if __name__ == "__main__":
    for rule in ("prorata", "priority"):
        w, ex = lemma_check(rule)
        print(f"[lemma] rule={rule}: min gain from truncating to value over 20,000 random profiles = {w:.4f}")
        if ex: print("   counterexample:", ex)
