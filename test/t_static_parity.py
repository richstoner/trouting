"""The C static build (board.static_c) against shapely's (TROUTING_STATIC=py): D1, D2, N1 and NT
must be bit-identical, and the C build faster.
    python test/t_static_parity.py v3 [demo ...]      (test/boards/<name>.json; or examples/demo)
"""
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np


def board_json(name):
    for p in (os.path.join(ROOT, "test", "boards", name + ".json"),
              os.path.join(ROOT, "examples", name, name + ".json")):
        if os.path.exists(p):
            return json.load(open(p))
    sys.exit("no board json for " + name)


def main():
    from trouting.board import Board
    ok = True
    for name in sys.argv[1:] or ["v3"]:
        d = board_json(name)
        os.environ["TROUTING_STATIC"] = "py"
        t = time.time(); bp = Board(json.loads(json.dumps(d))); tp = time.time() - t
        os.environ.pop("TROUTING_STATIC")
        t = time.time(); bc = Board(json.loads(json.dumps(d))); tc = time.time() - t
        bad = []
        for k in ("D1", "D2", "N1", "NT"):
            a, b = getattr(bp, k), getattr(bc, k)
            if a is None and b is None:
                continue
            if a is None or b is None or a.tobytes() != b.tobytes():
                bad.append(k)
        print("%-8s shapely %.1fs  C %.1fs  %s" % (name, tp, tc, "bit-identical" if not bad else "DIFFER: " + ", ".join(bad)))
        ok &= not bad
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
