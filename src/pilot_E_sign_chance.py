"""External review 2, 7-2: chance level of lift-sign agreement between a random
vertex and the independence coupling, preserving sign frequencies.
For each vertex: agreement observed vs. expected under independent signs with
the same marginal frequencies, q_v q_ind + (1 - q_v)(1 - q_ind), and a
permutation null (shuffle the vertex's 42 signs over cells, 200 draws).
Same vertex generator and seed as pilot_E_vertex_sampling.py (NV vertices)."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_E_vertex_sampling as vs

NV = 500
for name in sys.argv[1:]:
    a, b = vs.pairs(name)
    base = np.outer(a.mean(0), b.mean(0))
    ind = np.sign(vs.structures((a[:, :, None] * b[:, None, :]).mean(0), base)["lift"][vs.OFF])
    rng = np.random.default_rng(vs.SEED)
    obs, exp_m, perm = [], [], []
    for _ in range(NV):
        s = np.sign(vs.structures(vs.greedy_vertex(a, b, rng.permutation(vs.K * vs.K)), base)["lift"][vs.OFF])
        obs.append((s == ind).mean())
        qv, qi = (s > 0).mean(), (ind > 0).mean()
        exp_m.append(qv * qi + (1 - qv) * (1 - qi))
        perm.append(np.mean([(rng.permutation(s) == ind).mean() for _ in range(200)]))
    obs, exp_m, perm = map(np.array, (obs, exp_m, perm))
    print(f"== {name}: share positive under independence={np.mean(ind>0):.2f}; vertices: mean share positive={np.mean([0]) if False else ''}")
    print(f"   sign agreement observed={obs.mean():.3f}  chance (sign frequencies)={exp_m.mean():.3f}  permutation null={perm.mean():.3f}  excess={np.mean(obs-perm):+.3f} [{np.percentile(obs-perm,2.5):+.3f},{np.percentile(obs-perm,97.5):+.3f}]")
    Path(__file__).resolve().parent.parent.joinpath("results", f"pilot_E_sign_chance_{name}.json").write_text(json.dumps(dict(obs=obs.mean(), chance=exp_m.mean(), perm=perm.mean()), default=float))
