"""Golden runs for the Metal work: one setup, in-process, timed, with an optional search log.

    python test/t_golden.py v3                         # routes test/boards/v3.json with setup 13.0/2.5
    python test/t_golden.py v3 --setup 8,2.5 --tag a   # another setup, output tag
    python test/t_golden.py v3 --log                   # also writes the search and net logs
    python test/t_golden.py --compare test/out/a.json test/out/b.json   # bit-identical routes?

Writes test/out/<tag>.json: the routes (tracks, vias, unrouted), a summary (times, rounds, vias,
length, unrouted) and a hash of the routes, so two runs compare in one line.
"""
import argparse, hashlib, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def routes_hash(out):
    canon = json.dumps({k: out[k] for k in ("tracks", "vias", "unrouted")}, sort_keys=True)
    return hashlib.sha1(canon.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("board", nargs="?")
    ap.add_argument("--setup", default="13.0,2.5", help="via cost, plane layer cost")
    ap.add_argument("--tag")
    ap.add_argument("--log", action="store_true", help="write the search and net logs")
    ap.add_argument("--field-check", action="store_true",
                    help="with --log: also run each search guided by the CPU field and log both")
    ap.add_argument("--field-compare", action="store_true",
                    help="with --log: compute each search's field on the CPU and the GPU, log how they compare")
    ap.add_argument("--gpu", action="store_true", help="route with the GPU's guidance field")
    ap.add_argument("--gpu-min", type=int, help="the smallest box (cells) that gets the GPU's field")
    ap.add_argument("--compare", nargs=2, metavar="JSON")
    a = ap.parse_args()
    if a.compare:
        x, y = (json.load(open(f)) for f in a.compare)
        same = x["hash"] == y["hash"]
        print("identical" if same else "DIFFERENT", x["hash"], y["hash"])
        for k in ("t_board", "t_run", "rounds", "vias", "length", "unrouted"):
            print("  %-8s %10s %10s" % (k, x["summary"][k], y["summary"][k]))
        sys.exit(0 if same else 1)
    from trouting.board import Board
    from trouting.router import Options, Router
    via, plane = (float(v) for v in a.setup.split(","))
    tag = a.tag or "%s-%g-%g" % (a.board, via, plane)
    o = Options()
    o.via_cost, o.plane_layer_cost = via, plane
    o.log = lambda *m: None
    if a.log:
        o.search_log, o.net_log = [], []
        o.field_check = a.field_check
        o.field_compare = a.field_compare
    if a.gpu or a.field_compare:
        from trouting import metal
        ok, why = metal.available()
        if not ok:
            sys.exit("no Metal: " + why)
        o.engine = metal.engine()
        o.gpu_field = a.gpu
        if a.gpu_min is not None:
            o.gpu_min_cells = a.gpu_min
    t0 = time.time()
    b = Board(json.load(open(os.path.join(ROOT, "test", "boards", a.board + ".json"))))
    t1 = time.time()
    r = Router(b, o).run()
    t2 = time.time()
    out = r.result()
    length = sum(((t["a"][0] - t["b"][0]) ** 2 + (t["a"][1] - t["b"][1]) ** 2) ** 0.5 for t in out["tracks"])
    summary = {"t_board": round(t1 - t0, 2), "t_run": round(t2 - t1, 2), "rounds": len(r.history),
               "vias": len(out["vias"]), "length": round(length, 1), "unrouted": len(out["unrouted"])}
    res = {"board": a.board, "setup": [via, plane], "summary": summary, "hash": routes_hash(out),
           "tracks": out["tracks"], "vias": out["vias"], "unrouted": out["unrouted"]}
    os.makedirs(os.path.join(ROOT, "test", "out"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "test", "out", tag + ".json"), "w"))
    if a.log:
        json.dump(o.search_log, open(os.path.join(ROOT, "test", "out", tag + "-search.json"), "w"))
        json.dump(o.net_log, open(os.path.join(ROOT, "test", "out", tag + "-nets.json"), "w"))
    print(tag, res["hash"], summary)


if __name__ == "__main__":
    main()
