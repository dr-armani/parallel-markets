"""Sequential trading on a common bonding curve (Theorem 3 of the paper).
Solves the finite game by backward induction on a grid. Traders move once each, in a fixed order, and may trade in
every market. Where a trader is indifferent, one of the best trades is chosen at random, so that repeated runs
sample different subgame-perfect equilibria. Curve f(s) = s + b; equilibrium supplies are grid points."""
import sys
import numpy as np

def solve(sstar, S0, h, b, cap, rng, order=None):
    """sstar: equilibrium supplies, sstar[0] = S0 (status quo); h: holdings of the traders in order of moves;
    order: priority order for ties (default: status quo first)."""
    A = len(sstar); F = lambda s: s*s/2 + b*s
    Y = [x*x/2 for x in sstar]                              # Phi(s) = s^2/2 for f(s) = s + b
    grid = np.arange(cap + 1); shape = (cap + 1,)*A
    st = np.stack(np.meshgrid(*[grid]*A, indexing="ij"), -1).reshape(-1, A)      # all states
    order = np.arange(A) if order is None else np.asarray(order)
    win = order[st[:, order].argmax(1)]                     # ties: first in the priority order
    fin = st[np.arange(len(st)), win]                       # final supply of the winner, if nobody else trades
    val = lambda j, s: (F(s) + np.asarray(Y)[j])/s
    P0 = S0 - sum(h); path = {}
    best = {}
    for m in range(len(h) - 1, -1, -1):
        low = P0 + sum(h[m:])                               # supply never falls below the shares of the others
        nw, nf = win.copy(), fin.copy(); pay = np.full(len(st), np.nan); mv = np.full(len(st), -1)
        ok_to = (st >= P0 + sum(h[m+1:])).all(1)
        for i in np.flatnonzero((st >= low).all(1)) if m else [int(np.ravel_multi_index((S0,)*A, shape))]:
            s = st[i]; t = np.flatnonzero(ok_to & (st >= s - h[m]).all(1)); w = win[t]
            u = (h[m] + st[t, w] - s[w])*val(w, fin[t]) - (F(st[t, w]) - F(s[w]))
            top = np.flatnonzero(u >= u.max() - 1e-9); c = t[rng.choice(top)]
            nw[i], nf[i], pay[i], mv[i] = win[c], fin[c], u.max(), c
        if m and (order[0] == 0 or np.argmax(sstar)):       # step 2 of the proof: value secured in EVERY subgame
            k = int(np.argmax(sstar)); assert np.nanmin(pay) >= h[m]*(sstar[k] + b) - 1e-9
        win, fin = nw, nf; best[m] = (pay, mv)
    i = int(np.ravel_multi_index((S0,)*A, shape)); out = (win[i], fin[i]); W = []
    for m in range(len(h)):
        pay, mv = best[m]; W.append(pay[i]); i = mv[i]
    return out, W

if __name__ == "__main__":
    rng = np.random.default_rng(4); games = 0; kinds = {}
    for trial in range(int(sys.argv[1]) if len(sys.argv) > 1 else 400):
        M = int(rng.integers(1, 3)); n = int(rng.integers(1, 4)); S0 = int(rng.integers(3, 6)); b = float(rng.integers(0, 4))
        cap = 9 if M == 2 else 12
        others = rng.permutation([x for x in range(1, cap) if x != S0])[:M]
        ss = [S0] + [int(x) for x in others]
        while True:
            h = [int(x) for x in rng.integers(0, 3, n)]
            if sum(h) < S0: break
        k = int(np.argmax(ss)); (w, sf), W = solve(ss, S0, h, b, cap, rng)
        p = ss[k] + b; rent = (ss[k] - S0)**2/2
        assert w == k and sf == ss[k], (ss, S0, h, b, w, sf)
        assert abs(W[0] - h[0]*p - rent) < 1e-6 and all(abs(x - y*p) < 1e-6 for x, y in zip(W[1:], h[1:])), (ss, h, W)
        games += 1; kinds[n] = kinds.get(n, 0) + 1
    print(f"Theorem 3: {games} random games solved by backward induction (traders: games = {dict(sorted(kinds.items()))}); "
          "the best alternative is adopted at its equilibrium price, the first trader earns the rent, others their share value, in every game")
    # any priority order works if the best alternative is not the status quo
    done = 0
    while done < 300:
        M = int(rng.integers(1, 3)); n = int(rng.integers(1, 4)); S0 = int(rng.integers(3, 6)); b = float(rng.integers(0, 4)); cap = 9 if M == 2 else 12
        ss = [S0] + [int(x) for x in rng.permutation([x for x in range(1, cap) if x != S0])[:M]]; h = [int(x) for x in rng.integers(0, 3, n)]
        k = int(np.argmax(ss))
        if k == 0 or sum(h) >= S0: continue
        (w, sf), W = solve(ss, S0, h, b, cap, rng, rng.permutation(M + 1)); p = ss[k] + b
        assert w == k and sf == ss[k] and abs(W[0] - h[0]*p - (ss[k] - S0)**2/2) < 1e-6 and all(abs(x - y*p) < 1e-6 for x, y in zip(W[1:], h[1:]))
        done += 1
    (w, sf), W = solve([4, 2], 4, [0], 1., 9, rng, [1, 0])
    print(f"Theorem 3, order of ties: {done} random games with k != 0 and a random priority order, same outcome in every game; "
          f"with k = 0 and the status quo last, one outsider: alternative {w} is adopted")
