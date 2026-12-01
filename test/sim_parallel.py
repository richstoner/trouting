"""Predict what running nets in parallel would gain, from a golden run's search and net logs.

Model (the plan's scheduler): within a round, nets run in the logged order; a net may start once
every earlier net whose region interacts with it has finished. Region = the bbox of its old and new
copper and terminals, grown by `near` (the first search box's margin); two regions interact when
their gap is at most 2 x the largest clearance band. A net with any whole-board search (or, with
--level2-serial, any 12 mm search) is a barrier: it runs alone. Plane nets are barriers too.
Times are the logged net times, optionally with searches sped up by --field-speedup (applied to the
C search time of each net, by growth step).
    python test/sim_parallel.py test/out/g1 --threads 1 2 4 8 16
"""
import argparse, collections, heapq, json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--near", type=int, default=60, help="cells (3 mm at 0.05)")
    ap.add_argument("--band", type=int, default=13, help="largest clearance band, cells")
    ap.add_argument("--field-speedup", type=float, nargs=3, default=[1, 1, 1], metavar=("NEAR", "4NEAR", "BOARD"))
    a = ap.parse_args()
    S = json.load(open(a.prefix + "-search.json"))
    N = json.load(open(a.prefix + "-nets.json"))
    big = set()
    csearch = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for s in S:
        if s["ph"] != "round":
            continue
        if s["g"] == 2:
            big.add((s["r"], s["n"]))
        csearch[(s["r"], s["n"])][max(s["g"], 0)] += s["t"]
    rounds = collections.defaultdict(list)
    for e in N:
        c = csearch[(e["r"], e["n"])]
        py = max(0.0, e["t"] - sum(c))                       # Python and stamping
        t = py + sum(ci / f for ci, f in zip(c, a.field_speedup))
        bb = e["bbox"]
        reg = None if bb is None else (bb[0] - a.near, bb[1] - a.near, bb[2] + a.near, bb[3] + a.near)
        rounds[e["r"]].append((t, reg, e["plane"] or (e["r"], e["n"]) in big))
    serial_total = sum(t for r in rounds.values() for t, _, _ in r)
    print("serial: %.1f s (field speed-up near/4near/board = %s)" % (serial_total, a.field_speedup))
    gap = 2 * a.band

    def touch(p, q):
        return not (p[2] + gap < q[0] or q[2] + gap < p[0] or p[3] + gap < q[1] or q[3] + gap < p[1])
    for T in a.threads:
        total = 0.0
        for r in sorted(rounds):
            nets = rounds[r]
            done_at = [None] * len(nets)
            free = [0.0] * T                     # when each thread is free
            t_barrier = 0.0                      # a barrier net: everything before it must finish
            for i, (t, reg, barrier) in enumerate(nets):
                dep = t_barrier
                if barrier:
                    dep = max([dep] + [d for d in done_at[:i] if d is not None])
                else:
                    for j in range(i):
                        tj, rj, bj = nets[j]
                        if bj or rj is None or reg is None or touch(reg, rj):
                            dep = max(dep, done_at[j])
                k = min(range(T), key=lambda k: free[k])
                start = max(dep, free[k])
                done_at[i] = start + t
                free[k] = done_at[i]
                if barrier:
                    t_barrier = done_at[i]
            total += max(done_at) if done_at else 0.0
        print("  %2d threads: %6.1f s  (x%.1f)" % (T, total, serial_total / total))


if __name__ == "__main__":
    main()
