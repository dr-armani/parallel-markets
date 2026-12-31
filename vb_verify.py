import random, itertools, math
import vb_check as V

def bbar(x): return float(math.floor(x))           # kappa = Delta = 1: highest grid price <= x

# (A) Proof step of Theorem 1(ii): for random value-bounded (VB) multi-block profiles in which an
#     inferior alternative wins and gap > 1 tick, the constructed deviations d_h have positive summed gain,
#     so at least one bidder strictly gains.
def proof_step(rule, trials=40000, seed=5):
    rng = random.Random(seed); tested = 0; fails = 0
    for _ in range(trials):
        M = rng.randint(2, 4); L = rng.randint(4, 12)
        vstar = rng.uniform(2.5, L - 0.01)              # kappa*L > v_max
        others = [rng.uniform(0.5, vstar - 1.0001) for _ in range(M-1)]   # gap > one tick
        best = rng.randrange(M); v = others[:best] + [vstar] + others[best:]
        tie = list(range(M)); rng.shuffle(tie)
        n = rng.randint(2, 4)
        prof = {h: [(a, rng.randint(1, L), float(rng.randint(0, int(bbar(v[a]))))) for _ in range(rng.randint(1, 4))
                    for a in [rng.randrange(M)]] for h in range(n)}
        w, Pw, u = V.outcome(prof, v, L, tie, rule)
        if w is None or w == best: continue
        tested += 1
        Dbest = lambda P, excl: sum(q for h, bl in prof.items() if h != excl for a, q, b in bl if a == best and b >= P)
        gains = []
        for h in prof:
            Pp = Pw + 1; y = (Pw + 1) - Dbest(Pp, h)
            assert y >= 1
            dev = dict(prof); dev[h] = [(best, y, Pp)]
            w2, P2, u2 = V.outcome(dev, v, L, tie, rule)
            assert w2 == best and P2 == Pp, (w2, P2, Pp)
            gains.append(u2[h] - u[h])
        if not max(gains) > 1e-12: fails += 1
    return tested, fails

# (B) Theorem 1(i): the competitive profile (each bidder bids L at bbar(v*) in the best alternative) is a NE
#     against all deviations with up to two blocks per alternative, including bids above value.
def competitive_is_ne(v, L, n, tie, rule):
    M = len(v); best = max(range(M), key=lambda i: v[i])
    prof = {h: [(best, L, bbar(v[best]))] for h in range(n)}
    _, P, u = V.outcome(prof, v, L, tie, rule)
    blocks = [(q, float(b)) for q in range(1, L+1) for b in range(0, L+1)]
    per_alt = [[]] + [[blk] for blk in blocks] + [list(c) for c in itertools.combinations(blocks[::3], 2)]
    for combo in itertools.product(range(len(per_alt)), repeat=M):
        d = [(a, q, b) for a in range(M) for q, b in per_alt[combo[a]]]
        dev = dict(prof); dev[0] = d
        if V.outcome(dev, v, L, tie, rule)[2][0] > u[0] + 1e-9: return False, P, d
    return True, P, None

if __name__ == "__main__":
    for rule in ("prorata", "priority"):
        t, f = proof_step(rule)
        print(f"(A) rule={rule}: {t} random VB profiles with an inferior winner; profiles where no bidder gains from d_h: {f}")
    for v, L, n in [([6.0, 5.0], 7, 2), ([6.0, 4.5], 7, 2), ([6.5, 5.2, 3.0], 7, 2), ([6.0, 4.9], 7, 3)]:
        ok, P, d = competitive_is_ne(v, L, n, list(range(len(v)))[::-1], "prorata")
        print(f"(B) v={v} L={L} n={n}: competitive profile price {P} is NE vs 1-2 block deviations: {ok}" + ("" if ok else f" dev={d}"))
