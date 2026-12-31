"""Checks of trade on the bonding curve when every order is paid at the integral of the curve, equation (1).
Covers Lemma 3 with the no-short-selling constraint, Theorem 2(iii), Theorem 4 with orders of finite size, Corollary 2,
the cost of blocking with orders of finite size (Section 7.2), and the capture figures of Section 9."""
import numpy as np
g = np.random.default_rng(11)

def curve(a, b, d):
    f = lambda s: a*s**d + b
    F = lambda s: a*s**(d + 1)/(d + 1) + b*s
    return f, F, lambda s: s*f(s) - F(s)
draw = lambda: curve(g.uniform(.2, 3), g.uniform(0, 3), g.uniform(.3, 4))

# ---------- Lemma 3: the best feasible supply is max(s_j*, s - h)
bind = 0
for _ in range(5000):
    f, F, L = draw(); st = g.uniform(.4, 3); Y = L(st); s = g.uniform(.3, 2.5)*st; h = g.uniform(0, .98)*s; v = lambda x: (F(x) + Y)/x
    W = lambda x: (h + x - s)*v(x) - (F(x) - F(s))                      # shares held times value, less the payment (1)
    x = np.linspace(s - h, max(s, st)*2, 2001); best = max(st, s - h); bind += best > st
    assert (W(x) <= W(best) + 1e-9*(1 + abs(W(best)))).all() and np.allclose(W(x), F(s) + Y - (s - h)*v(x))
print(f"Lemma 3: best feasible supply max(s_j*, s - h) confirmed in 5000 draws; the constraint binds in {bind}")

# ---------- Theorem 2(iii): with k at s_k*, stable if and only if v_j(s_j) <= v_j(s_k*) for all j
stable = unstable = tried = 0
for _ in range(6000):
    M = int(g.integers(2, 5)); f, F, L = curve(g.uniform(.3, 2), g.uniform(0, 2), g.uniform(.4, 3)); ss = g.uniform(.6, 2, M); Y = L(ss); k = int(np.argmax(Y)); v = lambda j, s: (F(s) + Y[j])/s
    s = ss.copy()
    for j in range(M):
        if j != k: s[j] = g.uniform(.15, 1)*ss[k]
    def pay(t, h):
        z = s + t; w = int(np.argmax(np.round(z, 12))); return (h + t[w])*v(w, z[w]) - (F(z[w]) - F(s[w]))
    losers = [j for j in range(M) if j != k]
    if all(v(j, s[j]) <= v(j, ss[k]) for j in losers):
        stable += 1
        for _ in range(60):
            h = g.uniform(0, .999)*s.min()*g.integers(0, 2)
            if g.random() < .5: t = np.maximum(g.normal(0, .8, M)*g.integers(0, 2, M), -h)
            else:                                                       # targeted: sell some of k and make j win at its best supply
                j = losers[int(g.integers(M - 1))]; t = np.zeros(M); t[k] = -h*g.uniform(); t[j] = max(np.delete(s + t, j).max()*(1 + 1e-9), ss[j], s[j] - h) - s[j]
            tried += 1; assert pay(t, h) <= h*f(ss[k]) + 1e-7
    else:
        unstable += 1; j = max(losers, key=lambda j: v(j, s[j]) - v(j, ss[k])); t = np.zeros(M); t[j] = ss[k]*(1 + 1e-9) - s[j]; assert pay(t, 0) > 0
print(f"Theorem 2(iii): {stable} states that satisfy the condition, none of {tried} trades profitable; {unstable} states that violate it, an outsider gains in each")

# ---------- Theorem 4 and Corollary 2: capture executed order by order along the curve
n = fail = 0
while n < 4000:
    f, F, L = draw(); si = g.uniform(.3, 3); sk = si*g.uniform(1.01, 2); Yi = L(si); D = L(sk) - Yi; dp = f(sk) - f(si); h = g.uniform()*si; lam = g.uniform(); K = int(g.integers(1, 60)); b = lam*(si - h)/K
    if b >= sk: continue
    vi = (F(sk) + Yi)/sk; mu = f(sk) - (F(sk) - F(sk - b))/b
    s, cash, hold, T = si, 0., h, 0.
    cash -= F(sk) - F(s); hold += sk - s; s = sk                        # the manipulator raises i to s_k*
    for _ in range(K):
        T += F(s) - F(s - b); s -= b                                    # a holder sells b shares to the organization
        cash -= F(sk) - F(s); hold += sk - s; s = sk                    # the manipulator restores the supply
    cost = h*f(sk) - (cash + hold*vi); C0 = si*dp - (si - h)*D/sk; C1 = si*dp - (1 - lam)*(si - h)*D/sk
    assert abs(cost - (C1 - lam*(si - h)*mu)) < 1e-9*(1 + abs(cost))    # the formula of Theorem 4
    if mu > D/sk: fail += 1; continue                                   # selling does not pay
    n += 1; assert 0 < C0 <= cost + 1e-9 and cost <= C1 + 1e-9
    z = g.uniform(-1, 1)*si; assert abs((h + z)*f(sk) - (cash + hold*vi + z*vi) - (cost + z*D/sk)) < 1e-9*(1 + abs(cost) + D)
    assert cost - h*D/sk >= si*dp - si*D/sk - 1e-9 > 0                  # fully hedged agent
print(f"Theorem 4 and Corollary 2: cost confirmed order by order in {n} draws in which selling pays and in {fail} in which it does not")
for _ in range(4000):                                                   # sales of any size at any time, partial restorations
    f, F, L = draw(); si = g.uniform(.3, 3); sk = si*g.uniform(1.01, 2); Yi = L(si); D = L(sk) - Yi; dp = f(sk) - f(si); h = g.uniform()*si; vi = (F(sk) + Yi)/sk; s, cash, hold, rest = si, 0., h, si - h
    for _ in range(30):
        t = g.uniform(s, sk); cash -= F(t) - F(s); hold += t - s; s = t; b = g.uniform(0, .3)*rest
        if 0 < b < s and (F(s) - F(s - b))/b >= vi: s -= b; rest -= b
    cash -= F(sk) - F(s); hold += sk - s; cost = h*f(sk) - cash - hold*vi; lam = 1 - rest/(si - h)
    assert si*dp - (si - h)*D/sk - 1e-9 <= cost <= si*dp - (1 - lam)*(si - h)*D/sk + 1e-9
print("Theorem 4: bounds C_i(0) and C_i(lambda) hold for 4000 random sequences of orders")

# ---------- Section 7.2: orders of finite size on the linear curve
for _ in range(5000):
    S0, G = g.uniform(.5, 3), g.uniform(.1, 5); om, lam = g.uniform(), g.uniform(); q = (1 - lam)*(1 - om); beta = g.uniform(1e-6, .3)
    cost = lambda r: (1 - r)*(1 - q/(1 + r)) - lam*(1 - om)*beta*(1 - r)**2/(4*r)
    kap = g.uniform(.1, 20); sk = np.sqrt(S0**2 + 2*G/kap); r = (sk - S0)/(sk + S0); b = min(beta*S0, sk - S0); mu = b*kap/2
    C = S0*kap*(sk - S0) - q*S0*G/sk - lam*(1 - om)*S0*mu; assert abs(C/G - ((1 - r)*(1 - q/(1 + r)) - lam*(1 - om)*b/S0*(1 - r)**2/(4*r))) < 1e-9
    r = np.sqrt(beta); assert beta*(1 - r*r) <= 4*r and cost(r) >= (1 - q)*(1 - 1.25*r) - 1e-12
    x = np.linspace(1e-4, 1, 4001); assert (np.diff(cost(x), 2) < 1e-9).all()                       # concave in the rent share
print("Section 7.2: cost of blocking with orders of finite size and its lower bound confirmed in 5000 draws")

# ---------- Section 9
f, F, L = curve(1e-9, 50., 2); m = 1e6; sk, si, h = 1.2e6, 1.1e6, 2e5; D = L(sk) - L(si); vA = lambda s: (F(s) + L(si))/s
lo, hi = 5e5, si
for _ in range(100): mid = (lo + hi)/2; lo, hi = (mid, hi) if vA(mid) > vA(sk) else (lo, mid)
print(f"Section 9: lower limit of the stable range for Allen {lo:.0f} shares; gain of an outsider at 1,000,000 shares {1e6*(vA(1e6) - vA(sk))/m:.2f}; raising Allen to 1,200,000 costs {(F(sk) - F(si))/m:.1f}")
mu = lambda b: f(sk) - (F(sk) - F(sk - b))/b
for b in (100, 1000, 10000): print(f"  orders of {b}: slippage {mu(b):.2f}, cost with full vigilance {(si*(f(sk) - f(si)) - (si - h)*mu(b))/m:.1f}")
lo, hi = 1., 1.1e6
for _ in range(100): mid = (lo + hi)/2; lo, hi = (mid, hi) if mu(mid) <= D/sk else (lo, mid)
print(f"  largest order for which selling pays: {lo:.0f} shares")
