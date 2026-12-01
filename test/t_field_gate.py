"""P2's go/no-go from a golden run with --log --field-check: how much the CPU guidance field cuts
A*'s work, and whether the paths it finds cost the same.
    python test/t_field_gate.py test/out/gf-search.json
"""
import json, sys
import numpy as np

S = [s for s in json.load(open(sys.argv[1])) if "pops_f" in s]
P = np.array([s["pops"] for s in S], float); PF = np.array([s["pops_f"] for s in S], float)
FP = np.array([s["fpops"] for s in S], float); T = np.array([s["t"] for s in S]); TF = np.array([s["t_f"] for s in S])
ns = T.sum() / P.sum()
print("%d searches; A* pops %.0f M -> %.1f M (x%.1f); search time %.1f s -> about %.1f s (x%.1f); CPU field %.0f s, %.2f G nodes"
      % (len(S), P.sum() / 1e6, PF.sum() / 1e6, P.sum() / PF.sum(), T.sum(), PF.sum() * ns, T.sum() / (PF.sum() * ns),
         (TF - PF * ns).sum(), FP.sum() / 1e9))
for g, name in enumerate(["near", "4near", "board"]):
    m = np.array([s["g"] == g for s in S])
    if m.any():
        print("  %-6s %5d: pops x%5.1f, field %.0f nodes per search" % (name, m.sum(), P[m].sum() / max(PF[m].sum(), 1), FP[m].mean()))
ok = [s for s in S if s["ok"] and s.get("ok_f")]
rel = np.array([(s["cost_f"] - s["cost"]) / max(s["cost"], 1e-9) for s in ok])
print("found: both %d, normal only %d, field only %d; cost mean %+.4f%%, within 0.1%%: %.1f%%, max %+.2f%%"
      % (len(ok), sum(s["ok"] and not s.get("ok_f") for s in S), sum((not s["ok"]) and s.get("ok_f", False) for s in S),
         100 * rel.mean(), 100 * np.mean(np.abs(rel) < 1e-3), 100 * rel.max()))
gate = P.sum() / PF.sum() >= 5 and T.sum() / (PF.sum() * ns) >= 4
print("GATE (pops >= 5x, time >= 4x):", "PASS" if gate else "FAIL")
sys.exit(0 if gate else 1)
