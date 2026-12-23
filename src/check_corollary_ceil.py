"""Exact rational check of the ceil(K/2) construction (odd K = 2m-1) for the off-diagonal corollary."""
from fractions import Fraction as F

def check(m):
    K = 2 * m - 1
    groups = [[0]] + [[1 + 2 * k, 2 + 2 * k] for k in range(m - 1)]
    q = (1 - F(1, 2 * (m + 1))) / m**2
    dists = []
    for t in range(m):
        a = [F(0)] * K
        for g, G in enumerate(groups):
            mass = 1 - (m - 1) * q if g == t else q
            for i in G:
                a[i] = mass / len(G)
        dists.append(a)
    n = F(m)
    mu = [sum(d[i] for d in dists) / n for i in range(K)]
    def bounds(A, B):
        lo = sum(max(F(0), sum(d[i] for i in A) + sum(d[j] for j in B) - 1) for d in dists) / n
        hi = sum(min(sum(d[i] for i in A), sum(d[j] for j in B)) for d in dists) / n
        return lo, hi
    def guar(A, B):
        base = sum(mu[i] for i in A) * sum(mu[j] for j in B)
        lo, hi = bounds(A, B)
        return lo > base or hi < base
    ok_group = all(guar(G, H) for G in groups for H in groups)
    no_off = not any(guar([i], [j]) for i in range(K) for j in range(K) if i != j)
    return ok_group and no_off

bad = [m for m in range(3, 52) if not check(m)]
print("odd K checked:", 5, "to", 2 * 51 - 1, "failures:", bad)
