/* Trouting's guidance field on the GPU: the cost-to-go to a search's targets over its box, with
 * the C search's own costs and rules (turn costs left out), the same function core.c's
 * g_field_ref computes on the CPU. Three steps:
 *   field_prep   per box cell: what a step into each (state, layer) costs (TM_INF where a track may
 *                not go), whether a path may stand there, land there by via, or ends there; what a
 *                via costs at that xy; what a width change into each state costs.
 *   field_init   h = 0 at the targets, TM_INF elsewhere; tiles with a target (or a via onto a
 *                no-track target) start active.
 *   field_relax  pull-style Bellman-Ford on TM_TILE x TM_TILE tiles: an active tile loads its h
 *                and step costs with a one-cell halo into threadgroup memory, sweeps until nothing
 *                changes, writes back, and queues its neighbours if anything changed. field_args
 *                turns the queue into the next pass's dispatch. The fixed point is the least one
 *                of a monotone min-plus system, whatever order the tiles run in.
 * Cost arithmetic follows g_field_ref's float operations in the same order. */
#include <metal_stdlib>
using namespace metal;
#include "field.h"

/* no fused multiply-adds: the costs round as g_field_ref's do */
#pragma METAL fp contract(off)


constant float SQ2 = 1.41421356f;
constant int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1};
constant int DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};

/* flags per (state, layer, cell) */
#define F_CANBE 1                /* a path may stand here (step or via off it) */
#define F_LAND 2                 /* a via may land here */
#define F_TGT 4                  /* a target */
#define F_VIATGT 8               /* a via from here reaches a target on a no-track layer */
#define F_SRC 16                 /* a source of the search (where its A* starts) */

struct tm_state {                /* the worklist's state */
    uint cur;                    /* which list the next pass reads */
    uint count[2];
    uint pass;
    uint args[3];                /* the next relax dispatch's threadgroups */
    uint done_tiles;             /* tiles processed so far (statistics) */
    uint finished;               /* (unused) */
    uint sweeps;                 /* in-tile sweeps so far (statistics) */
    float tau;                   /* this pass runs the queued tiles whose key is at most tau */
    uint next_min;               /* the least key queued for the next pass (float bits) */
    uint src_min;                /* the least value a source has (float bits) */
    uint stopped;                /* 1: stopped once the best source's value was final */
    float clamp;                 /* then every value above clamp may be too high: read min(h, clamp) */
};

static inline uint bidx(constant tm_params &P, int s, int l, int bxy)
{
    return (uint)(((s * P.L) + l) * (P.bw * P.bh) + bxy);
}

static inline bool static_ok(constant tm_params &P, device const float *D1, device const float *D2,
                             device const int *N1, uint v, float thr)
{
    uint o = P.cc_off + v;
    float d = N1[o] == P.net ? D2[o] : D1[o];
    return d >= thr;
}

kernel void field_prep(constant tm_params &P [[buffer(0)]],
                       device const float *D1 [[buffer(1)]], device const float *D2 [[buffer(2)]],
                       device const int *N1 [[buffer(3)]], device const float *NT [[buffer(4)]],
                       device const uchar *VB [[buffer(5)]], device const ushort *OCC [[buffer(6)]],
                       device const float *HIST [[buffer(7)]], device const uchar *MARK [[buffer(8)]],
                       device const uint *MGEN [[buffer(9)]],
                       device float *COST [[buffer(10)]], device float *NSW [[buffer(11)]],
                       device uchar *FLAG [[buffer(12)]], device float *CV [[buffer(13)]],
                       uint2 gid [[thread_position_in_grid]])
{
    if ((int)gid.x >= P.bw || (int)gid.y >= P.bh) return;
    const int x = P.x0 + (int)gid.x, y = P.y0 + (int)gid.y;
    const int bxy = (int)gid.y * P.bw + (int)gid.x;
    const uint WH = (uint)(P.W * P.H), xy = (uint)(y * P.W + x);
    const float thrs[2] = {P.thr, P.thr2};
    /* the via at this xy: core.c's via_ok, then its cost */
    bool vok = true;
    int o = 0;
    float hs = 0.0f;
    for (int l = 0; l < P.L; l++) {
        uint v = (uint)l * WH + xy;
        uchar m = MGEN[v] == P.gen ? MARK[v] : 0;
        if (VB[v] || (m & TM_NOVIA) || !static_ok(P, D1, D2, N1, v, P.vthr)) vok = false;
        int ov = OCC[P.kv_off + v];
        if (ov > o) o = ov;
        hs += HIST[v];
    }
    float cv = TM_INF;
    if (vok && !(P.hard && o))
        cv = P.via_cost * (1.0f + hs / (float)P.L) * (1.0f + P.pres * (float)o);
    CV[bxy] = cv;
    for (int s = 0; s < P.S; s++) {
        bool viatgt = false;
        for (int l = 0; l < P.L; l++) {
            uint v = (uint)l * WH + xy;
            uchar m = MGEN[v] == P.gen ? MARK[v] : 0;
            float thr = thrs[s];
            bool sok = static_ok(P, D1, D2, N1, v, thr);
            bool copper = s ? ((m & TM_OWN2) || ((!P.neck_region || (m & TM_NECK)) && sok))
                            : (sok || (m & TM_OWN));
            bool ntok = !P.has_nt || NT[v] >= thr;
            bool track = ntok && copper;
            ushort os = OCC[(s ? P.kt2_off : P.kt_off) + v];
            bool valid = track && !(P.hard && os);
            bool canbe = copper && (ntok || (m & TM_TGT));
            bool land = track || ((m & TM_TGT) && copper);
            uint i = bidx(P, s, l, bxy);
            COST[i] = valid ? P.mult[s] * P.lc[l] * (1.0f + HIST[v]) * (1.0f + P.pres * (float)os) : TM_INF;
            if (P.S == 2)
                NSW[i] = valid ? P.neck_switch * (1.0f + P.pres * (float)os) : TM_INF;
            FLAG[i] = (uchar)((canbe ? F_CANBE : 0) | (land ? F_LAND : 0) | ((m & TM_TGT) ? F_TGT : 0) |
                              ((m & TM_SRC) ? F_SRC : 0));
            bool active = false;
            for (int a = 0; a < P.nact; a++) active = active || (P.act[a] == l);
            if (!active && land && (m & TM_TGT)) viatgt = true;
        }
        if (viatgt && cv < TM_INF)
            for (int a = 0; a < P.nact; a++) FLAG[bidx(P, s, P.act[a], bxy)] |= F_VIATGT;
    }
}

kernel void field_init(constant tm_params &P [[buffer(0)]], device const uchar *FLAG [[buffer(12)]],
                       device float *H [[buffer(14)]], device uint *LIST [[buffer(15)]],
                       device atomic_uint *STAMP [[buffer(16)]], device tm_state *ST [[buffer(17)]],
                       device atomic_uint *KEY [[buffer(18)]], uint2 gid [[thread_position_in_grid]])
{
    if ((int)gid.x >= P.bw || (int)gid.y >= P.bh) return;
    const int bxy = (int)gid.y * P.bw + (int)gid.x;
    bool seed = false;
    for (int s = 0; s < P.S; s++)
        for (int l = 0; l < P.L; l++) {
            uint i = bidx(P, s, l, bxy);
            uchar f = FLAG[i];
            H[i] = (f & F_TGT) ? 0.0f : TM_INF;
            if (f & (F_TGT | F_VIATGT)) {
                for (int a = 0; a < P.nact; a++) seed = seed || (P.act[a] == l) || (f & F_VIATGT);
            }
        }
    if (seed) {
        /* its tile, and the neighbours whose halo holds this cell: a tile runs whenever anything it
           reads changes (a target on a tile's edge may change nothing inside that tile) */
        const int T = P.tile;
        const int tx = (int)gid.x / T, ty = (int)gid.y / T, lx = (int)gid.x % T, ly = (int)gid.y % T;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                if ((dx == -1 && lx != 0) || (dx == 1 && lx != T - 1) || (dy == -1 && ly != 0) || (dy == 1 && ly != T - 1))
                    continue;
                int nx = tx + dx, ny = ty + dy;
                if (nx < 0 || ny < 0 || nx >= P.ntx || ny >= P.nty) continue;
                uint t = (uint)(ny * P.ntx + nx);
                /* a target: value 0, in the keys pass 1 reads (keys alternate by pass parity) */
                atomic_fetch_min_explicit(&KEY[(uint)(P.ntx * P.nty) + t], 0u, memory_order_relaxed);
                if (atomic_exchange_explicit(&STAMP[t], 1u, memory_order_relaxed) != 1u) {
                    uint k = atomic_fetch_add_explicit((device atomic_uint *)&ST->count[0], 1u, memory_order_relaxed);
                    LIST[k] = t;
                }
            }
    }
}

/* the next pass's dispatch from the queue; first call (pass 0) reads list 0 as it is */
kernel void field_args(constant tm_params &P [[buffer(0)]], device tm_state *ST [[buffer(17)]],
                       uint tid [[thread_position_in_grid]])
{
    if (tid) return;
    if (ST->stopped) { ST->args[0] = 0; return; }
    if (ST->pass > 0) {
        ST->count[ST->cur] = 0;          /* the list just processed */
        ST->cur ^= 1u;
    }
    const uint n = ST->count[ST->cur];
    const float m = as_type<float>(ST->next_min);     /* the least key queued */
    ST->next_min = as_type<uint>(TM_INF);
    if (ST->pass == 0) {
        ST->tau = P.delta;                            /* the targets' keys are 0 */
    } else if (n) {
        /* every value below m is final: past the best source's, the search has what it needs */
        if (P.early && m > as_type<float>(ST->src_min)) {
            /* the clamp is the best source's value: below m, so exact, the same whatever order the
               tiles ran in (m itself could depend on it), and still a lower bound for every value
               above it */
            ST->stopped = 1;
            ST->clamp = as_type<float>(ST->src_min);
            ST->args[0] = 0;
            return;
        }
        ST->tau = m + P.delta;
    }
    ST->args[0] = n;
    ST->args[1] = 1;
    ST->args[2] = 1;
    ST->pass += 1;
}

template <int T, int SLA_MAX>
static void relax(constant tm_params &P, device const float *COST, device const float *NSW,
                  device const uchar *FLAG, device const float *CV, device atomic_uint *H, device uint *LIST,
                  device atomic_uint *STAMP, device tm_state *ST, device atomic_uint *KEY, uint tg, uint2 lid,
                  threadgroup float *h_tg, threadgroup atomic_uint *flags)
{
    constexpr int TT = T + 2;
    const uint tix = lid.y * T + lid.x;
    /* flags[0..2]: "sweep k lowered something", sweep k using flags[k % 3]: each sweep clears the
       flag two sweeps ahead, which no thread still reads (they all passed the barrier after the
       sweep that last read it) and none writes yet: one barrier per sweep, no thread leaving the
       loop early. flags[3]: which neighbours' halos changed (a bit per direction). */
    threadgroup atomic_uint &edges = flags[3];
    const uint cur = ST->cur, nxt = cur ^ 1u;
    const uint t = LIST[cur * (uint)(P.ntx * P.nty) + tg];
    const int tx = (int)(t % (uint)P.ntx), ty = (int)(t / (uint)P.ntx);
    const uint stamp = ST->pass + 1;
    /* Keys alternate by pass: this pass reads the keys set during the last one (KC: the writes they
       stand for are visible across the dispatch boundary) and wakes tiles into the next pass's
       (KN). A tile woken while it runs keeps that key and runs again: no wake-up is lost, so a
       pending key always bounds what is left to spread. */
    const uint NT = (uint)(P.ntx * P.nty);
    device atomic_uint *KC = KEY + (ST->pass & 1u) * NT, *KN = KEY + ((ST->pass + 1u) & 1u) * NT;
    /* near-far: a tile whose key is past this pass's threshold waits (its key carried over) */
    {
        threadgroup uint &defer = *(threadgroup uint *)&flags[4];
        if (tix == 0) {
            uint k = atomic_exchange_explicit(&KC[t], as_type<uint>(TM_INF), memory_order_relaxed);
            defer = as_type<float>(k) > ST->tau;
            if (defer) {
                atomic_fetch_min_explicit(&KN[t], k, memory_order_relaxed);
                if (atomic_exchange_explicit(&STAMP[t], stamp, memory_order_relaxed) != stamp) {
                    uint q = atomic_fetch_add_explicit((device atomic_uint *)&ST->count[nxt], 1u, memory_order_relaxed);
                    LIST[nxt * NT + q] = t;
                }
                atomic_fetch_min_explicit((device atomic_uint *)&ST->next_min, k, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (defer) return;
    }
    const int ox = tx * T - 1, oy = ty * T - 1;           /* box coords of the halo's corner */
    const int SLA = P.S * P.nact;
    /* load h, tile and halo (the step costs are read where they're needed: they stay in cache) */
    for (int k = (int)tix; k < SLA * TT * TT; k += T * T) {
        int sa = k / (TT * TT), c = k % (TT * TT);
        int cx = ox + c % TT, cy = oy + c / TT;
        int s = sa / P.nact, l = P.act[sa % P.nact];
        float hv = TM_INF;
        /* plain loads (cached): only a cell's own tile writes it, and a stale halo value only means
           another pass, which the tile that lowered it queues */
        if (cx >= 0 && cx < P.bw && cy >= 0 && cy < P.bh)
            hv = ((device const float *)H)[bidx(P, s, l, cy * P.bw + cx)];
        h_tg[k] = hv;
    }
    /* flags[5..13]: the least changed value on each side (3x3 index), as float bits */
    if (tix == 0) {
        for (int i = 0; i < 4; i++) atomic_store_explicit(&flags[i], 0u, memory_order_relaxed);
        for (int i = 5; i < 14; i++) atomic_store_explicit(&flags[i], as_type<uint>(TM_INF), memory_order_relaxed);
    }
    const int bx = tx * T + (int)lid.x, by = ty * T + (int)lid.y;
    const bool inbox = bx < P.bw && by < P.bh;
    const int bxy = inbox ? by * P.bw + bx : 0;
    const int me = ((int)lid.y + 1) * TT + (int)lid.x + 1;
    /* this cell's constants, once: its flags per (state, layer), the width change's cost into the
       other state, the via's cost */
    uchar fl[SLA_MAX];
    float nsw2[SLA_MAX];
    float h0[SLA_MAX];
    /* the neighbours' step costs (the costs of entering them), per (state, layer) */
    float cn[SLA_MAX][8];
    const float cvia = inbox ? CV[bxy] : TM_INF;
    #pragma unroll
    for (int sa = 0; sa < SLA_MAX; sa++) {
        if (sa >= SLA) { fl[sa] = 0; nsw2[sa] = TM_INF; for (int d = 0; d < 8; d++) cn[sa][d] = TM_INF; continue; }
        int s = sa / P.nact, l = P.act[sa % P.nact];
        fl[sa] = inbox ? FLAG[bidx(P, s, l, bxy)] : 0;
        nsw2[sa] = (inbox && P.S == 2) ? NSW[bidx(P, 1 - s, l, bxy)] : TM_INF;
        for (int d = 0; d < 8; d++) {
            int nx = bx + DX[d], ny = by + DY[d];
            cn[sa][d] = (inbox && nx >= 0 && nx < P.bw && ny >= 0 && ny < P.bh) ? COST[bidx(P, s, l, ny * P.bw + nx)] : TM_INF;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int sa = 0; sa < SLA_MAX; sa++) h0[sa] = sa < SLA ? h_tg[sa * TT * TT + me] : TM_INF;
    int sweeps = 0;
    bool capped = false;
    for (;;) {
        if (tix == 0) atomic_store_explicit(&flags[(sweeps + 1) % 3], 0u, memory_order_relaxed);
        bool any = false;
        if (inbox) {
            #pragma unroll
            for (int sa = 0; sa < SLA_MAX; sa++) {
                const uchar f = fl[sa];      /* 0 past SLA: skipped below */
                if ((f & F_TGT) || !(f & F_CANBE)) continue;
                const int a = sa % P.nact, s = sa / P.nact;
                threadgroup float *hrow = h_tg + sa * TT * TT;
                const float old = hrow[me];
                float best = old;
                #pragma unroll
                for (int d = 0; d < 8; d++) {
                    int nb = me + DY[d] * TT + DX[d];
                    float c = cn[sa][d];
                    if (c >= TM_INF) continue;
                    float hn = hrow[nb];
                    if (hn >= TM_INF) continue;
                    float nd = hn + (d < 4 ? c : SQ2 * c);
                    if (nd < best) best = nd;
                }
                if (cvia < TM_INF) {
                    if ((f & F_VIATGT) && cvia < best) best = cvia;
                    for (int a2 = 0; a2 < P.nact; a2++) {
                        if (a2 == a) continue;
                        if (!(fl[s * P.nact + a2] & F_LAND)) continue;
                        float hn = h_tg[(s * P.nact + a2) * TT * TT + me];
                        if (hn >= TM_INF) continue;
                        float nd = hn + cvia;
                        if (nd < best) best = nd;
                    }
                }
                if (P.S == 2 && nsw2[sa] < TM_INF) {
                    float hn = h_tg[((1 - s) * P.nact + a) * TT * TT + me];
                    if (hn < TM_INF) {
                        float nd = hn + nsw2[sa];
                        if (nd < best) best = nd;
                    }
                }
                if (best < old) {
                    hrow[me] = best;
                    any = true;
                }
            }
        }
        if (any) atomic_store_explicit(&flags[sweeps % 3], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool ch = atomic_load_explicit(&flags[sweeps % 3], memory_order_relaxed) != 0;
        sweeps++;
        if (!ch) break;
        if (sweeps >= 2 * T) { capped = true; break; }     /* the rest next pass: a pass lasts as long as its slowest tile */
    }
    /* write back what changed; note which neighbours read a cell that changed (the tile's edges),
       with the least such value (their key), and the sources' least value */
    if (inbox) {
        bool mine = false;
        float vmin = TM_INF;
        #pragma unroll
        for (int sa = 0; sa < SLA_MAX; sa++) {
            if (sa >= SLA) continue;
            float hv = h_tg[sa * TT * TT + me];
            if (hv < h0[sa]) {
                int s = sa / P.nact, l = P.act[sa % P.nact];
                ((device float *)H)[bidx(P, s, l, bxy)] = hv;    /* its own cell: no other writer */
                mine = true;
                if (hv < vmin) vmin = hv;
                if (fl[sa] & F_SRC)
                    atomic_fetch_min_explicit((device atomic_uint *)&ST->src_min, as_type<uint>(hv), memory_order_relaxed);
            }
        }
        if (mine) {
            const int lx = (int)lid.x, ly = (int)lid.y;
            uint e = 0;
            /* bits: 3x3 neighbourhood index (dy+1)*3 + (dx+1) */
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) continue;
                    if ((dx == -1 && lx != 0) || (dx == 1 && lx != T - 1) || (dy == -1 && ly != 0) || (dy == 1 && ly != T - 1))
                        continue;
                    e |= 1u << ((dy + 1) * 3 + (dx + 1));
                    atomic_fetch_min_explicit(&flags[5 + (dy + 1) * 3 + (dx + 1)], as_type<uint>(vmin), memory_order_relaxed);
                }
            if (e) atomic_fetch_or_explicit(&edges, e, memory_order_relaxed);
            /* the tile itself (if its sweeps ran out, it carries on from its least changed value) */
            atomic_fetch_min_explicit(&flags[5 + 4], as_type<uint>(vmin), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* queue the neighbours that read a changed cell (and the tile itself if its sweeps ran out): a
       thread per direction, so their atomics go out side by side, not one after another */
    uint e = atomic_load_explicit(&edges, memory_order_relaxed);
    if (capped) e |= 1u << 4;
    if (tix < 9 && (e & (1u << tix))) {
        const int di = (int)tix, dx = di % 3 - 1, dy = di / 3 - 1;
        const int nx = tx + dx, ny = ty + dy;
        if (nx >= 0 && ny >= 0 && nx < P.ntx && ny < P.nty) {
            uint n = (uint)(ny * P.ntx + nx);
            uint kv = atomic_load_explicit(&flags[5 + di], memory_order_relaxed);
            atomic_fetch_min_explicit(&KN[n], kv, memory_order_relaxed);
            atomic_fetch_min_explicit((device atomic_uint *)&ST->next_min, kv, memory_order_relaxed);
            if (atomic_exchange_explicit(&STAMP[n], stamp, memory_order_relaxed) != stamp) {
                uint k = atomic_fetch_add_explicit((device atomic_uint *)&ST->count[nxt], 1u, memory_order_relaxed);
                LIST[nxt * NT + k] = n;
            }
        }
    }
    if (tix == 9) atomic_fetch_add_explicit((device atomic_uint *)&ST->done_tiles, 1u, memory_order_relaxed);
    if (tix == 10) atomic_fetch_add_explicit((device atomic_uint *)&ST->sweeps, (uint)sweeps, memory_order_relaxed);
}

#define RELAX_KERNEL(NAME, TILE, SLA)                                                                     \
kernel void NAME(constant tm_params &P [[buffer(0)]],                                                      \
                 device const float *COST [[buffer(10)]], device const float *NSW [[buffer(11)]],          \
                 device const uchar *FLAG [[buffer(12)]], device const float *CV [[buffer(13)]],           \
                 device atomic_uint *H [[buffer(14)]], device uint *LIST [[buffer(15)]],                   \
                 device atomic_uint *STAMP [[buffer(16)]], device tm_state *ST [[buffer(17)]],             \
                 device atomic_uint *KEY [[buffer(18)]],                                                   \
                 uint2 tg2 [[threadgroup_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]]) \
{                                                                                                          \
    threadgroup float h_tg[SLA * (TILE + 2) * (TILE + 2)];                                                 \
    threadgroup atomic_uint flags[14];                                                                     \
    relax<TILE, SLA>(P, COST, NSW, FLAG, CV, H, LIST, STAMP, ST, KEY, tg2.x, lid, h_tg, flags);            \
}

/* threadgroup memory sized to the states x active layers, so more tiles fit on a core */
RELAX_KERNEL(field_relax16_1, 16, 1)
RELAX_KERNEL(field_relax16_2, 16, 2)
RELAX_KERNEL(field_relax16_3, 16, 3)
RELAX_KERNEL(field_relax16_4, 16, 4)
RELAX_KERNEL(field_relax16_6, 16, 6)
RELAX_KERNEL(field_relax16_8, 16, 8)
RELAX_KERNEL(field_relax16_12, 16, 12)
RELAX_KERNEL(field_relax8_32, 8, 32)
