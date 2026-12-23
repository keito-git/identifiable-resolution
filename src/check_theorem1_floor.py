"""Exact rational check of the floor(K/2) construction of Theorem 1 for K = 4..101."""
from fractions import Fraction as F

def check(K):
    m = K // 2
    sizes = [2] * m
    if K % 2: sizes[-1] = 3
    groups, c = [], 0
    for r in sizes:
        groups.append(list(range(c, c + r))); c += r
    delta = F(3 * (m - 1), 4 * m * m)
    dists = []
    for t in range(m):
        a = [F(0)] * K
        for g, G in enumerate(groups):
            mass = 1 - delta if g == t else delta / (m - 1)
            for i in G: a[i] = mass / len(G)
        dists.append(a)
    n = F(m); mu = [sum(d[i] for d in dists) / n for i in range(K)]
    def guar(A, B):
        base = sum(mu[i] for i in A) * sum(mu[j] for j in B)
        lo = sum(max(F(0), sum(d[i] for i in A) + sum(d[j] for j in B) - 1) for d in dists) / n
        hi = sum(min(sum(d[i] for i in A), sum(d[j] for j in B)) for d in dists) / n
        return lo > base or hi < base
    return all(guar(G, H) for G in groups for H in groups) and not any(guar([i], [j]) for i in range(K) for j in range(K))

print("failures:", [K for K in range(4, 102) if not check(K)])
