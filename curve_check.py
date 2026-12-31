"""Checks of the results on Parallel Primary Markets (reserve kept liquid) and of the numerical example.
Curve f(s) = a s^d + b, F(s) = a s^(d+1)/(d+1) + b s, L(s) = s f(s) - F(s), v_j(s) = (F(s) + Y_j)/s.
Covers Theorem 2, Theorem 4 (limit of small orders; finite orders are in curve_trading_check.py), Corollary 2, Lemma 4, Proposition 4(iii), Theorem 5, Corollary 3, Proposition 5 and Section 9."""
import numpy as np
g = np.random.default_rng(3)

def curve(a, b, d):
    f = lambda s: a*s**d + b
    F = lambda s: a*s**(d+1)/(d+1) + b*s
    return f, F, lambda s: s*f(s) - F(s)

# ---------- Theorem 2: stable states
trades = states = weak = hijack = 0
for _ in range(4000):
    M = g.integers(2, 5); f, F, L = curve(g.uniform(.3, 2), g.uniform(0, 2), g.uniform(.4, 3))
    ss = g.uniform(.6, 2, M); Y = L(ss); k = int(np.argmax(Y)); v = lambda j, s: (F(s) + Y[j])/s
    def pay(s, t, h):                                       # final wealth of a trader with h shares after trade t
        z = s + t; w = int(np.argmax(np.round(z, 12)))
        return (h + t[w])*v(w, z[w]) - (F(z[w]) - F(s[w])), w
    # (i) equilibrium supplies: no trade is profitable, whatever the size of the trader
    h = g.uniform(0, .999)*ss.min()*g.integers(0, 2); base, w0 = pay(ss, np.zeros(M), h); assert w0 == k
    for _ in range(40):
        t = np.maximum(g.normal(0, .6, M)*g.integers(0, 2, M), -h); assert pay(ss, t, h)[0] <= base + 1e-9; trades += 1
    # losing alternatives anywhere between s_j* and s_k*: still stable
    s = ss + g.uniform(0, .999, M)*(ss[k] - ss); s[k] = ss[k]; h = g.uniform(0, .999)*s.min()*g.integers(0, 2); base = pay(s, np.zeros(M), h)[0]
    for _ in range(20):
        t = np.maximum(g.normal(0, .6, M)*g.integers(0, 2, M), -h); assert pay(s, t, h)[0] <= base + 1e-9; weak += 1
    # a losing alternative priced so low that v_j(s_j) > v_j(s_k*): an outsider gains by overtaking k
    j = (k + 1) % M; s = ss.copy(); s[j] = ss[j]*g.uniform(.3, 1)
    if v(j, s[j]) > v(j, ss[k])*(1 + 1e-6):
        t = np.zeros(M); t[j] = ss[k]*(1 + 1e-9) - s[j]; q, w = pay(s, t, 0)
        if w == j: assert q > 0; hijack += 1
    # (ii) any other winner or winning supply: the trade used in the proof is profitable
    s = g.uniform(.5, 2.2, M)
    if g.random() < .4: i, j = g.choice(M, 2, replace=False); s[i] = s[j] = s.max()
    if g.random() < .2: i = (k + 1) % M; s[i] = s[k] = ss[k]; s = np.minimum(s, ss[k])
    h = .01; w = int(np.argmax(s)); z = np.zeros(M)
    if w == k and abs(s[k] - ss[k]) < 1e-9: continue
    b0, bh = pay(s, z, 0)[0], pay(s, z, h)[0]; t = z.copy()
    if s[w] < ss[w] - 1e-12: t[w] = ss[w] - s[w]; assert pay(s, t, 0)[0] > b0
    elif w != k and s[w] < ss[k] - 1e-12: t[k] = ss[k] - s[k]; q, x = pay(s, t, 0); assert x == k and q > b0
    else:
        T = [j for j in range(M) if s[j] == s[w]]; gaps = [s[w] - s[j] for j in range(M) if j not in T]
        if k in T and abs(s[w] - ss[k]) < 1e-12:
            for j in T:
                if j != k: t[j] = -1e-4
            q, x = pay(s, t, h); assert x == k and q > bh
        else:
            e = min([1e-4] + [r/2 for r in gaps] + [(s[w] - ss[w])/2])
            for j in T: t[j] = -e
            assert pay(s, t, h)[0] > bh
    states += 1
print(f"Theorem 2: {trades} random trades at the equilibrium supplies and {weak} trades with losers between s_j* and s_k*, none profitable; "
      f"{states} other states, a profitable trade in each; {hijack} underpriced losers, each profitable to overtake with")

# ---------- Theorem 4 and Corollary 2 in the limit of small orders, in which the others receive the closing price
for _ in range(20000):
    f, F, L = curve(g.uniform(.2, 3), g.uniform(0, 3), g.uniform(.3, 4)); si = g.uniform(.3, 3); sk = si*g.uniform(1.01, 2)
    Yi, D, dp = L(si), L(sk) - L(si), f(sk) - f(si); h, lam = g.uniform(0, 1)*si, g.uniform(); vi = lambda s: (F(s) + Yi)/s
    x = lam*(si - h); W = lambda s: (h + s - si + x)*vi(s) - (F(s) - F(si)) - x*f(s)
    C = si*dp - (1 - lam)*(si - h)*D/sk
    assert abs(h*f(sk) - W(sk) - C) < 1e-9*(1 + C) and C > 0 and all(W(sk*m) <= W(sk) + 1e-9 for m in (1.05, 1.5))
    R = F(si) + L(sk) - si*f(sk); assert abs(si*dp - (D - R)) < 1e-8*(1 + D)
    z = g.uniform(-1, 1)*si                                 # derivative position, in shares
    assert abs((h + z)*f(sk) - (W(sk) + z*vi(sk)) - (C + z*D/sk)) < 1e-8*(1 + D)
    assert C - h*D/sk >= si*dp - si*D/sk - 1e-9 > 0         # fully hedged agent
print("Theorem 4 and Corollary 2, limit of small orders: cost of capture confirmed in 20000 draws, with and without a derivative position")

# ---------- Lemma 4, Proposition 4(iii), Theorem 5: linear curve above S0
for _ in range(5000):
    S0, kap, G = g.uniform(.5, 3), g.uniform(.1, 5), g.uniform(.1, 5); sk = np.sqrt(S0**2 + 2*G/kap); R = kap*(sk - S0)**2/2; rho = R/G
    assert abs(rho - (sk - S0)/(sk + S0)) < 1e-9 and abs(kap - (1 - rho)**2*G/(2*rho*S0**2)) < 1e-7*(1 + kap)
    assert abs(kap - (G - R)**2/(2*R*S0**2)) < 1e-6*(1 + kap)
    om, lam = g.uniform(), g.uniform(); q = (1 - lam)*(1 - om); C = S0*kap*(sk - S0) - q*S0*G/sk
    assert abs(C/G - (1 - rho)*(1 - q/(1 + rho))) < 1e-9
    r = np.linspace(0, 1, 20001); top = ((1 - r)*(1 - q/(1 + r))).max()
    assert abs(top - ((np.sqrt(2) - np.sqrt(q))**2 if q >= .5 else 1 - q)) < 1e-6 and top >= om - 1e-9
print("Lemma 4, Proposition 4(iii) and Theorem 5: confirmed in 5000 draws")

# boundary q = 1/2 of Theorem 5: both formulas give 1/2, and the cost falls in rho
r = np.linspace(0, 1, 100001); C = (1 - r)*(1 - .5/(1 + r)); assert abs(C[0] - .5) < 1e-12 and abs((np.sqrt(2) - np.sqrt(.5))**2 - .5) < 1e-12 and (np.diff(C) < 0).all()
# a steeper curve lowers the payment for the correction and the rent (Section 10)
for _ in range(1000):
    S0, p0, G = g.uniform(.5, 3), g.uniform(.5, 3), g.uniform(.1, 5); kap = np.sort(g.uniform(.05, 20, 2)); x = np.sqrt(S0**2 + 2*G/kap) - S0
    pay_, rent = p0*x + kap*x*x/2, kap*x*x/2; assert pay_[1] < pay_[0] and rent[1] < rent[0]
print("Theorem 5 at q = 1/2, and payment and rent falling in the slope: confirmed")

# ---------- Corollary 3: power curves, with the knife edge r = d
for _ in range(1000):
    a, d = g.uniform(.2, 3), g.uniform(.3, 3); f, F, L = curve(a, 0., d); s = g.uniform(.1, 5, 50); r = g.uniform(0, 2*d); Y = g.uniform(.1, 3)
    v = lambda s, r, Y: ((1 + r)*F(s) + Y)/s
    assert np.allclose(v(s, d, 0), f(s)) and (v(s, d, Y) > f(s)).all()                     # r = d
    if abs(r - d) > 1e-3:
        assert (np.sign(v(s, r, 0) - f(s)) == np.sign(r - d)).all()                          # Y = 0: no equilibrium
        if r < d: z = (Y*(d + 1)/(a*(d - r)))**(1/(d + 1)); assert abs(v(z, r, Y) - f(z)) < 1e-9*(1 + f(z))
        else: assert (v(s, r, Y) > f(s)).all()
print("Corollary 3: confirmed in 1000 draws, including r = d")

# ---------- Proposition 5: neutral updates leave all equilibrium supplies unchanged
for _ in range(3000):
    a, b, d, s0 = g.uniform(.2, 3), g.uniform(.2, 3), g.uniform(.4, 3), g.uniform(.5, 2); f, F, L = curve(a, b, d); P = g.uniform(-.1, .5)*F(s0)
    f1, F1, L1 = curve(a, b + P/s0, d); s = g.uniform(.1, 5, 5); assert np.allclose(L1(s), L(s)) and abs(F1(s0) - F(s0) - P) < 1e-9*(1 + F(s0))
    m = 1 + P/F(s0); f2, F2, _ = curve(m*a, m*b, d); assert np.allclose(s*f2(s)/F2(s), s*f(s)/F(s)) and abs(F2(s0) - F(s0) - P) < 1e-9*(1 + F(s0))
    lo, hi = -s0*f(0), -F(s0); eps = 1e-9*(1 + F(s0))                # smallest feasible profit: f(0) = 0, and F = 0
    assert abs(f(0) + lo/s0) < 1e-12 and f(0) + (lo - eps)/s0 < 0 and 1 + (hi + eps)/F(s0) > 0 >= 1 + hi/F(s0) - 1e-12
print("Proposition 5: both neutral updates and the bounds on the profit confirmed in 3000 draws")

# ---------- Section 9: numerical example (f(s) = s^2/10^9 + 50)
f, F, L = curve(1e-9, 50., 2); S0 = 1e6; m = 1e6
print("Section 9, Table 2 (Y in $m, shares, price, reserve in $m):")
for n, s in (("Diana", 1.2e6), ("Allen", 1.1e6), ("Cody", 1.05e6), ("Status quo", 1e6), ("Bernard", 850**.5*1e9**.5)):
    print(f"  {n}: {L(s)/m:.1f}, {s:.0f}, {f(s):.1f}, {F(s)/m:.1f}")
si, sk, h = 1.1e6, 1.2e6, 2e5; D = L(sk) - L(si); C = lambda lam: si*(f(sk) - f(si)) - (1 - lam)*(si - h)*D/sk
print(f"  loss {D/m:.1f}; voting cost {.2*D/m:.1f}; market cost for vigilance 0, 0.5, 1: {C(0)/m:.2f}, {C(.5)/m:.2f}, {C(1)/m:.2f}")
print(f"  paid {(F(sk)-F(S0))/m:.1f}, value {2e5*f(sk)/m:.1f}, rent {(2e5*f(sk)-F(sk)+F(S0))/m:.1f}, incumbents gain {S0*(f(sk)-f(S0))/m:.1f}")
vD, vA = (F(S0) + L(sk))/S0, (F(S0) + L(si))/S0; sig, dl, fl, n = .02, 100, 1e5, 5
tau = sig*dl; th = vD/(sig*fl); K = n/(n - 1 - th); P = np.floor(vD/tau)*tau; x = P/sig
print(f"  auction: values {vD:.2f} and {vA:.2f}; K = {K:.2f}, bound {K*tau:.2f}; price {P:.0f}, shares sold {x:.0f}; "
      f"capture needs {.2*D/m:.1f} + {x*(P-vA)/m:.1f} to {(x+dl)*(P+tau-vA)/m:.1f}")
