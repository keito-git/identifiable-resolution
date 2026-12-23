"""Exact (fractional) checks of the worked examples in Paper E (revision 1).
Example A (external review 4.2): local non-identifiability with global
identifiability; Example B (4.3): non-monotonicity with ambiguous labels,
positive-width merged interval, baseline strictly inside, and a nonzero
independence deviation. Run: python3 check_E_theory_examples.py"""
from fractions import Fraction as F


def table(pairs, groups):
    n = len(pairs)
    ag = [[sum(a[k] for k in g) for g in groups] for a, b in pairs]
    bg = [[sum(b[k] for k in g) for g in groups] for a, b in pairs]
    m = len(groups)
    mu = [sum(x[i] for x in ag) / n for i in range(m)]; nu = [sum(x[j] for x in bg) / n for j in range(m)]
    out = {}
    for i in range(m):
        for j in range(m):
            lo = sum(max(F(0), x[i] + y[j] - 1) for x, y in zip(ag, bg)) / n
            hi = sum(min(x[i], y[j]) for x, y in zip(ag, bg)) / n
            ind = sum(x[i] * y[j] for x, y in zip(ag, bg)) / n
            base = mu[i] * nu[j]
            out[(i, j)] = (lo, hi, base, ind, "pos" if lo > base else "neg" if hi < base else "not")
    return out


def show(name, t):
    g = sum(v[4] != "not" for v in t.values())
    print(f"{name}: guaranteed {g}/{len(t)}")
    for k, v in t.items():
        print("  ", k, "lo", v[0], "hi", v[1], "base", v[2], "ind", v[3], v[4])


E = lambda i: [F(int(k == i)) for k in range(4)]
# Example A
a1 = [F(2, 5), F(2, 5), F(1, 10), F(1, 10)]; a2 = [F(1, 10), F(1, 10), F(2, 5), F(2, 5)]
pA = [(a1, a1), (a2, a2)]
show("A fine", table(pA, [[0], [1], [2], [3]]))
show("A merged {1,2},{3,4}", table(pA, [[0, 1], [2, 3]]))
show("A merged {1,3},{2,4}", table(pA, [[0, 2], [1, 3]]))
# Example B
C = [[3, 0, 2, 0], [0, 2, 0, 3], [2, 0, 3, 1], [1, 2, 1, 3]]
pB = [(E(i), E(j)) for i in range(4) for j in range(4) for _ in range(C[i][j])]
pB.append(([F(1, 2), F(0), F(0), F(1, 2)], [F(0), F(0), F(1, 2), F(1, 2)]))
show("B fine", table(pB, [[0], [1], [2], [3]]))
show("B merged {1,2},{3},{4}", table(pB, [[0, 1], [2], [3]]))
