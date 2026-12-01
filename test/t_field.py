"""The GPU guidance field against the CPU's (g_field_ref) on real searches: every search of the
first ROUNDS rounds of a board, the same marks and occupancy, compared cell for cell.
    python test/t_field.py v3 [ROUNDS] [exact|early]
exact: the GPU runs to the end and must equal the CPU's bit for bit. early: it stops once the
sources' values are final; min(gpu, clamp) must never exceed the CPU's and must equal it below
the clamp.
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np


def main():
    from trouting.board import Board
    from trouting.router import Options, Router
    from trouting import metal
    ok, why = metal.available()
    if not ok:
        sys.exit("no Metal: " + why)
    name = sys.argv[1] if len(sys.argv) > 1 else "v3"
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    mode = sys.argv[3] if len(sys.argv) > 3 else "exact"
    o = Options()
    o.via_cost, o.plane_layer_cost = 13.0, 2.5
    o.log = lambda *m: None
    o.search_log, o.field_compare, o.engine, o.max_rounds = [], mode, metal.engine(), rounds
    b = Board(json.load(open(os.path.join(ROOT, "test", "boards", name + ".json"))))
    Router(b, o).run()
    S = [s for s in o.search_log if "bitwise" in s]
    bit = sum(s["bitwise"] for s in S)
    fm = sum(s["finite_mismatch"] > 0 for s in S)
    mr = max(s["max_rel"] for s in S)
    tg, tc = sum(s["t_gpu"] for s in S), sum(s["t_cpu"] for s in S)
    if mode == "early":
        print("%s, %d rounds (early stop): %d searches; correct %d; over the exact field in %d; wrong below the clamp in %d; stopped early %d"
              % (name, rounds, len(S), bit, fm, sum(s["max_rel"] > 0 for s in S), sum(s.get("stopped", 0) for s in S)))
        mr = 0 if all(s["bitwise"] for s in S) else 1
    else:
        print("%s, %d rounds: %d searches; bitwise equal %d; finite/infinite mismatches in %d; max relative diff %.3g"
              % (name, rounds, len(S), bit, fm, mr))
    print("time: GPU %.2f s, CPU %.2f s (x%.1f)" % (tg, tc, tc / max(tg, 1e-9)))
    for g, gname in enumerate(["near", "4near", "board"]):
        sel = [s for s in S if s["g"] == g]
        if sel:
            print("  %-6s %4d searches: GPU %.2f ms/field (%.0f passes), CPU %.2f ms/field, %.0f k nodes"
                  % (gname, len(sel), 1000 * np.mean([s["t_gpu"] for s in sel]), np.mean([s["passes"] for s in sel]),
                     1000 * np.mean([s["t_cpu"] for s in sel]), np.mean([s["nodes"] for s in sel]) / 1000))
    bad = [s for s in S if not s["bitwise"]][:5]
    for s in bad:
        print("  differs: round %d net %d growth %d: finite mismatch %d, max rel %.3g" % (s["r"], s["n"], s["g"], s["finite_mismatch"], s["max_rel"]))
    sys.exit(0 if fm == 0 and mr < 1e-6 else 1)


if __name__ == "__main__":
    main()
