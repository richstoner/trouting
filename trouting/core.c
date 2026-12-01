/* Trouting's hot loop: grid A* with negotiated congestion (PathFinder) costs,
 * and the occupancy bookkeeping that makes nets "see" each other.
 *
 * The grid: L copper layers of W x H cells, node = l*W*H + y*W + x.
 *
 * Static copper (pads, board edge, keepouts, holes, locked tracks) is a hard
 * block. A rule area that forbids tracks but allows vias is not copper: nt =
 * distance (mm) to it, per node; a track centreline needs nt >= its threshold,
 * a via passes through, and lands on such a node only to reach a target (a
 * plane). Otherwise static copper is precomputed in Python as, per node: d1 = distance (mm, minus the
 * clearance) to the nearest copper, n1 = its net, d2 = the same for the
 * nearest copper of any other net. There is a set for each clearance class
 * (the larger of the item's and the net's clearance is taken off); g_begin
 * picks the one for the net being routed. A net may put a track centreline
 * on a node when (n1 == net ? d2 : d1) >= its threshold (half width + margin).
 *
 * Other nets' routed copper is soft: each routed net stamps, into occ[k], a
 * band around its copper as wide as the spacing a shape of class k must keep
 * from it (class = a track width or a via diameter). So "may a track of
 * class k go here" is a single lookup: occ[k][node] counts the other nets in
 * the way. Overlap is allowed but costs more each iteration, plus a history
 * cost that remembers where the fights were: nets that have alternatives
 * move away, the one that needs the spot keeps it.
 *
 * Neck-down: a net may have a second, narrower track width. The search then
 * runs over two states per node (wide, narrow); narrow steps cost neck_cost
 * times more, so a track narrows only where the full width doesn't fit or
 * costs more than going thin (between fine-pitch pins, say). Search node
 * u = s*N + v, s = 1 for narrow.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int W, H, L, K;
    int64_t N;                 /* nodes = L*W*H */
    const float *D1, *D2;   /* C sets of L*W*H */
    const int32_t *N1;
    const float *d1, *d2;   /* the set in use */
    const int32_t *n1;
    int C;
    const uint8_t *via_block;
    const float *nt;        /* L*W*H: distance to a no-track rule area, or NULL */
    uint16_t *occ;          /* K*N */
    float *hist;            /* N */
    float layer_cost[32];
    /* search scratch, 2*N: (state, node) */
    float *g;
    int32_t *parent;
    uint32_t *seen;         /* generation when g/parent were set */
    uint32_t *mark_gen;
    uint8_t *mark;          /* 1 source, 2 target, 4 own copper (always allowed), 8 no via,
                               16 own copper for a narrow track, 32 a narrow track may go here */
    uint32_t *stamp_gen;
    uint32_t gen, sgen;
    int64_t pops;           /* heap pops since the last g_pops() (instrumentation) */
    /* guidance field: the cost-to-go to the search's targets over its box, with the search's
       own costs and rules except turn costs (so it never overestimates); with field_on, A*
       ranks by g + field_w * h instead of the octile estimate. Index: ((s*L + l)*hbh + y-hy0)*hbw
       + x-hx0. hext: filled by someone else (the GPU), not by g_field_ref. */
    float *hfield; int64_t hfcap;
    int hx0, hy0, hbw, hbh, hS;
    int field_on;
    float field_w;
    float *fhf; int32_t *fhn; int64_t fhcap, fhlen;   /* g_field_ref's own heap */
    uint8_t *fdone; int64_t fdcap;
    int64_t fpops;          /* g_field_ref's pops since the last g_field_pops() */
    float last_cost;        /* g_route's last path cost (g of the target it reached) */
    float field_clamp;      /* the field is read as min(h, clamp): a field stopped early is exact only
                               below clamp, and clamp bounds the rest from below (FIELD_INF: exact) */
    int ext;                /* which of occ (1), hist (2), mark (4), mark_gen (8) the caller owns */
    int hfield_ext;         /* hfield is the caller's (the GPU's) */
    int neck_region;        /* narrow tracks only where marked M_NECK (else anywhere) */
    /* heap */
    float *hf;
    int32_t *hn;
    int64_t hcap, hlen;
} grid_t;

enum { M_SRC = 1, M_TGT = 2, M_OWN = 4, M_NOVIA = 8, M_OWN2 = 16, M_NECK = 32 };

grid_t *g_new_ext(int W, int H, int L, int K, int C, const float *d1, const float *d2, const int32_t *n1,
                  const uint8_t *via_block, const float *nt, const float *layer_cost,
                  uint16_t *occ, float *hist, uint8_t *mark, uint32_t *mark_gen);

grid_t *g_new(int W, int H, int L, int K, int C, const float *d1, const float *d2, const int32_t *n1,
              const uint8_t *via_block, const float *nt, const float *layer_cost)
{
    return g_new_ext(W, H, L, K, C, d1, d2, n1, via_block, nt, layer_cost, NULL, NULL, NULL, NULL);
}

/* g_new, with the occupancy, history and marks in memory the caller owns (zeroed; the Metal
 * engine's shared buffers, which the GPU reads too); NULL: allocated here. */
grid_t *g_new_ext(int W, int H, int L, int K, int C, const float *d1, const float *d2, const int32_t *n1,
                  const uint8_t *via_block, const float *nt, const float *layer_cost,
                  uint16_t *occ, float *hist, uint8_t *mark, uint32_t *mark_gen)
{
    grid_t *G = calloc(1, sizeof *G);
    G->W = W; G->H = H; G->L = L; G->K = K; G->C = C;
    G->N = (int64_t)L * W * H;
    G->D1 = d1; G->D2 = d2; G->N1 = n1; G->via_block = via_block; G->nt = nt;
    G->d1 = d1; G->d2 = d2; G->n1 = n1;
    for (int l = 0; l < L && l < 32; l++) G->layer_cost[l] = layer_cost[l];
    G->ext = (occ ? 1 : 0) | (hist ? 2 : 0) | (mark ? 4 : 0) | (mark_gen ? 8 : 0);
    G->occ = occ ? occ : calloc((size_t)K * G->N, sizeof *G->occ);
    G->hist = hist ? hist : calloc(G->N, sizeof *G->hist);
    G->g = malloc(2 * G->N * sizeof *G->g);
    G->parent = malloc(2 * G->N * sizeof *G->parent);
    G->seen = calloc(2 * G->N, sizeof *G->seen);
    G->mark_gen = mark_gen ? mark_gen : calloc(G->N, sizeof *G->mark_gen);
    G->mark = mark ? mark : calloc(G->N, 1);
    G->stamp_gen = calloc(G->N, sizeof *G->stamp_gen);
    G->hcap = 1 << 20;
    G->hf = malloc(G->hcap * sizeof *G->hf);
    G->hn = malloc(G->hcap * sizeof *G->hn);
    return G;
}

void g_free(grid_t *G)
{
    if (!(G->ext & 1)) free(G->occ);
    if (!(G->ext & 2)) free(G->hist);
    if (!(G->ext & 4)) free(G->mark);
    if (!(G->ext & 8)) free(G->mark_gen);
    free(G->g); free(G->parent); free(G->seen); free(G->stamp_gen); free(G->hf); free(G->hn);
    if (!G->hfield_ext) free(G->hfield);
    free(G->fhf); free(G->fhn); free(G->fdone);
    free(G);
}

uint16_t *g_occ(grid_t *G) { return G->occ; }
float *g_hist(grid_t *G) { return G->hist; }
/* Heap pops since the last call (the searches' work, for the search log). */
int64_t g_pops(grid_t *G) { int64_t p = G->pops; G->pops = 0; return p; }

/* ---- heap ---- */
static void hpush(grid_t *G, float f, int32_t n)
{
    if (G->hlen == G->hcap) {
        G->hcap *= 2;
        G->hf = realloc(G->hf, G->hcap * sizeof *G->hf);
        G->hn = realloc(G->hn, G->hcap * sizeof *G->hn);
    }
    int64_t i = G->hlen++;
    while (i > 0) {
        int64_t p = (i - 1) / 2;
        if (G->hf[p] <= f) break;
        G->hf[i] = G->hf[p]; G->hn[i] = G->hn[p]; i = p;
    }
    G->hf[i] = f; G->hn[i] = n;
}

static int32_t hpop(grid_t *G, float *f)
{
    int32_t top = G->hn[0];
    *f = G->hf[0];
    float lf = G->hf[--G->hlen];
    int32_t ln = G->hn[G->hlen];
    int64_t i = 0, n = G->hlen;
    for (;;) {
        int64_t c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && G->hf[c + 1] < G->hf[c]) c++;
        if (G->hf[c] >= lf) break;
        G->hf[i] = G->hf[c]; G->hn[i] = G->hn[c]; i = c;
    }
    if (n) { G->hf[i] = lf; G->hn[i] = ln; }
    return top;
}

static inline uint8_t mk(const grid_t *G, int64_t v) { return G->mark_gen[v] == G->gen ? G->mark[v] : 0; }

static inline int static_ok(const grid_t *G, int64_t v, int net, float thr)
{
    float d = G->n1[v] == net ? G->d2[v] : G->d1[v];
    return d >= thr;
}

static inline int track_ok_copper(const grid_t *G, int64_t v, int net, float thr, int narrow)
{
    if (narrow)
        return (mk(G, v) & M_OWN2) || ((!G->neck_region || (mk(G, v) & M_NECK)) && static_ok(G, v, net, thr));
    return static_ok(G, v, net, thr) || (mk(G, v) & M_OWN);
}

/* ... and clear of the no-track rule areas. */
static inline int track_ok(const grid_t *G, int64_t v, int net, float thr, int narrow)
{
    if (G->nt && G->nt[v] < thr) return 0;
    return track_ok_copper(G, v, net, thr, narrow);
}

/* Narrow tracks only on cells marked M_NECK (on), or wherever they fit (off). */
void g_neck_region(grid_t *G, int on) { G->neck_region = on; }

#define FIELD_INF 1e30f
#define FIDX(G, s, l, x, y) ((((int64_t)(s) * (G)->L + (l)) * (G)->hbh + ((y) - (G)->hy0)) * (G)->hbw + ((x) - (G)->hx0))

static int via_ok(const grid_t *G, int64_t xy, int net, float vthr)
{
    int64_t WH = (int64_t)G->W * G->H;
    for (int l = 0; l < G->L; l++) {
        int64_t v = l * WH + xy;
        if (G->via_block[v] || (mk(G, v) & M_NOVIA)) return 0;
        if (!static_ok(G, v, net, vthr)) return 0;
    }
    return 1;
}

/* ---- the guidance field, computed on the CPU (the reference for the GPU's) ----
 * After g_begin and g_mark (it reads the search's marks), before g_seed. Backward Dijkstra from
 * the targets over the box, mirroring g_route's moves: a step on a layer costs what entering its
 * cell costs (length, width state, layer cost, history, the others' copper; walls in hard mode),
 * a via costs what g_route charges and obeys its rules (via_ok, landing in a no-track area only
 * on a target), a width change costs neck_switch. Turn costs are left out, so the field never
 * overestimates and A* stays exact. Nodes no target can be reached from are FIELD_INF.
 * Returns how many nodes got a finite cost. */
static void fpush(grid_t *G, float f, int32_t n)
{
    if (G->fhlen == G->fhcap) {
        G->fhcap = G->fhcap ? 2 * G->fhcap : 1 << 20;
        G->fhf = realloc(G->fhf, G->fhcap * sizeof *G->fhf);
        G->fhn = realloc(G->fhn, G->fhcap * sizeof *G->fhn);
    }
    int64_t i = G->fhlen++;
    while (i > 0) {
        int64_t p = (i - 1) / 2;
        if (G->fhf[p] <= f) break;
        G->fhf[i] = G->fhf[p]; G->fhn[i] = G->fhn[p]; i = p;
    }
    G->fhf[i] = f; G->fhn[i] = n;
}

static int32_t fpop(grid_t *G, float *f)
{
    int32_t top = G->fhn[0];
    *f = G->fhf[0];
    float lf = G->fhf[--G->fhlen];
    int32_t ln = G->fhn[G->fhlen];
    int64_t i = 0, n = G->fhlen;
    for (;;) {
        int64_t c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && G->fhf[c + 1] < G->fhf[c]) c++;
        if (G->fhf[c] >= lf) break;
        G->fhf[i] = G->fhf[c]; G->fhn[i] = G->fhn[c]; i = c;
    }
    if (n) { G->fhf[i] = lf; G->fhn[i] = ln; }
    return top;
}

/* Use a field someone else computed (the GPU, into its shared memory) over this box: the
 * layout g_field_box sets up (box clipped to the grid the same way). */
void g_field_ext(grid_t *G, float *h, int x0, int y0, int x1, int y1, int S, float clamp)
{
    G->field_clamp = clamp;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= G->W) x1 = G->W - 1;
    if (y1 >= G->H) y1 = G->H - 1;
    if (!G->hfield_ext) { free(G->hfield); G->hfcap = 0; }
    G->hfield = h; G->hfield_ext = 1;
    G->hx0 = x0; G->hy0 = y0; G->hbw = x1 - x0 + 1; G->hbh = y1 - y0 + 1; G->hS = S;
}

uint32_t g_gen(grid_t *G) { return G->gen; }

/* Make room for a field over this box and these states; set its geometry. */
float *g_field_box(grid_t *G, int x0, int y0, int x1, int y1, int S)
{
    if (G->hfield_ext) { G->hfield = NULL; G->hfcap = 0; G->hfield_ext = 0; }
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= G->W) x1 = G->W - 1;
    if (y1 >= G->H) y1 = G->H - 1;
    G->hx0 = x0; G->hy0 = y0; G->hbw = x1 - x0 + 1; G->hbh = y1 - y0 + 1; G->hS = S;
    G->field_clamp = FIELD_INF;
    int64_t n = (int64_t)S * G->L * G->hbw * G->hbh;
    if (n > G->hfcap) {
        G->hfcap = n;
        G->hfield = realloc(G->hfield, n * sizeof *G->hfield);
    }
    return G->hfield;
}

int64_t g_field_ref(grid_t *G, int net, int kt, int kv, float thr, float vthr, int kt2, float thr2,
                    float neck_cost, float neck_switch, float via_cost, float pres, int hard,
                    int x0, int y0, int x1, int y1)
{
#pragma clang fp contract(off)
    const int W = G->W, L = G->L;
    const int64_t WH = (int64_t)W * G->H, N = G->N;
    const int S = neck_cost > 0 ? 2 : 1;
    const uint16_t *occv = G->occ + (int64_t)kv * N;
    const uint16_t *occs[2] = {G->occ + (int64_t)kt * N, G->occ + (int64_t)kt2 * N};
    const float thrs[2] = {thr, thr2}, mult[2] = {1.0f, neck_cost};
    const float SQ2 = 1.41421356f;
    static const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1}, DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    float *h = g_field_box(G, x0, y0, x1, y1, S);
    x0 = G->hx0; y0 = G->hy0; x1 = x0 + G->hbw - 1; y1 = y0 + G->hbh - 1;
    const int64_t n = (int64_t)S * L * G->hbw * G->hbh;
    if (n > G->fdcap) { G->fdcap = n; G->fdone = realloc(G->fdone, n); }
    for (int64_t i = 0; i < n; i++) h[i] = FIELD_INF;
    memset(G->fdone, 0, n);
    G->fhlen = 0;
    /* entering a node by a step or a width change: g_route's test for it */
#define VALID(s_, v_) (track_ok(G, (v_), net, thrs[s_], (s_)) && !(hard && occs[s_][v_]))
    /* being on a node, to step or via off it: anything g_route may push, a via landing included
       (which skips the walls-up occupancy test and lands on no-track targets): a superset, so the
       field never shuts a way the search has */
#define CANBE(s_, v_) (track_ok_copper(G, (v_), net, thrs[s_], (s_)) && \
                       (!G->nt || G->nt[v_] >= thrs[s_] || (mk(G, (v_)) & M_TGT)))
    for (int l = 0; l < L; l++)
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                int64_t v = l * WH + (int64_t)y * W + x;
                if (!(mk(G, v) & M_TGT)) continue;
                for (int s = 0; s < S; s++) {
                    int64_t i = FIDX(G, s, l, x, y);
                    h[i] = 0.0f;
                    fpush(G, 0.0f, (int32_t)i);
                }
            }
    int64_t settled = 0;
    float dv;
    while (G->fhlen) {
        int32_t i = fpop(G, &dv);
        if (G->fdone[i]) continue;
        G->fdone[i] = 1;
        G->fpops++;
        settled++;
        int64_t r = i;
        const int x = x0 + (int)(r % G->hbw); r /= G->hbw;
        const int y = y0 + (int)(r % G->hbh); r /= G->hbh;
        const int l = (int)(r % L), s = (int)(r / L);
        const int64_t xy = (int64_t)y * W + x, v = l * WH + xy;
        /* steps on the layer into v: from each neighbour u that can be on a path */
        if (VALID(s, v)) {
            const float c = mult[s] * G->layer_cost[l] * (1.0f + G->hist[v]) * (1.0f + pres * occs[s][v]);
            for (int d = 0; d < 8; d++) {
                int ux = x - DX[d], uy = y - DY[d];
                if (ux < x0 || ux > x1 || uy < y0 || uy > y1) continue;
                int64_t u = l * WH + (int64_t)uy * W + ux;
                if (!CANBE(s, u)) continue;
                int64_t j = FIDX(G, s, l, ux, uy);
                float nd = dv + (d < 4 ? 1.0f : SQ2) * c;
                if (nd < h[j]) { h[j] = nd; fpush(G, nd, (int32_t)j); }
            }
        }
        /* a via landing on v (layer l), from the other layers at this xy */
        if (L > 1 && (track_ok(G, v, net, thrs[s], s) ||
                      ((mk(G, v) & M_TGT) && track_ok_copper(G, v, net, thrs[s], s))) &&
            via_ok(G, xy, net, vthr)) {
            int o = 0;
            float hs = 0;
            for (int l2 = 0; l2 < L; l2++) {
                int64_t w = l2 * WH + xy;
                if (occv[w] > o) o = occv[w];
                hs += G->hist[w];
            }
            if (!(hard && o)) {
                const float c = via_cost * (1.0f + hs / L) * (1.0f + pres * o);
                for (int l2 = 0; l2 < L; l2++) {
                    if (l2 == l) continue;
                    int64_t u = l2 * WH + xy;
                    if (!CANBE(s, u)) continue;
                    int64_t j = FIDX(G, s, l2, x, y);
                    float nd = dv + c;
                    if (nd < h[j]) { h[j] = nd; fpush(G, nd, (int32_t)j); }
                }
            }
        }
        /* a width change into state s at v, from the other state */
        if (S == 2 && VALID(s, v)) {
            int s0 = 1 - s;
            if (CANBE(s0, v)) {
                int64_t j = FIDX(G, s0, l, x, y);
                float nd = dv + neck_switch * (1.0f + pres * occs[s][v]);
                if (nd < h[j]) { h[j] = nd; fpush(G, nd, (int32_t)j); }
            }
        }
    }
#undef VALID
#undef CANBE
    return settled;
}

/* Use the field as A*'s estimate (on), weighted by w (just under 1: it breaks ties toward the
 * node that has come further, and covers float rounding between the two directions' sums). */
void g_field_use(grid_t *G, int on, float w) { G->field_on = on; G->field_w = w; }
int64_t g_field_pops(grid_t *G) { int64_t p = G->fpops; G->fpops = 0; return p; }
float g_last_cost(grid_t *G) { return G->last_cost; }

/* Start a search for a net of clearance class cc; then g_mark the srcs (M_SRC),
 * tgts (M_TGT), own (M_OWN), novia (M_NOVIA). */
void g_begin(grid_t *G, int cc)
{
    if (cc < 0 || cc >= G->C) cc = 0;
    G->d1 = G->D1 + cc * G->N; G->d2 = G->D2 + cc * G->N; G->n1 = G->N1 + cc * G->N;
    G->gen++;
    if (G->gen == 0) { memset(G->mark_gen, 0, G->N * sizeof *G->mark_gen); memset(G->seen, 0, 2 * G->N * sizeof *G->seen); G->gen = 1; }
}

void g_mark(grid_t *G, const int32_t *nodes, int64_t n, int bit)
{
    for (int64_t i = 0; i < n; i++) {
        int64_t v = nodes[i];
        if (G->mark_gen[v] != G->gen) { G->mark_gen[v] = G->gen; G->mark[v] = 0; }
        G->mark[v] |= bit;
    }
}

/* A* from every source node to the nearest target node.
 * kt / kv: occupancy class of this net's tracks / vias; kt2, thr2: its narrow
 * track's class and threshold, neck_cost: what a narrow step costs more
 * (0: the net has no narrow width), neck_switch: what a change of width costs.
 * turn_cost: a step in another direction than the step before it costs this
 * much more (against zig-zags that are as short as the straight way).
 * thr / vthr: static thresholds (mm) for a track / a via.
 * bbox: x0,y0,x1,y1 (inclusive) the search stays inside; tb: the targets' bbox for the heuristic.
 * Costs, in cells: a step costs its length * layer cost * (1 + hist) * (1 + pres * others),
 * a via via_cost * (1 + hist) * (1 + pres * others).
 * hard: other nets' copper is a wall, not a cost.
 * Writes the path target -> source into out (search nodes s*N + v, at most maxout);
 * returns its length, -1 if no path, -2 if the path didn't fit in out. */
int64_t g_route(grid_t *G, int net, int kt, int kv, float thr, float vthr,
             int kt2, float thr2, float neck_cost, float neck_switch, float turn_cost,
             float via_cost, float pres, float hmul, int hard,
             int x0, int y0, int x1, int y1, int tx0, int ty0, int tx1, int ty1,
             int32_t *out, int64_t maxout)
{
    const int W = G->W, H = G->H, L = G->L;
    const int64_t WH = (int64_t)W * H, N = G->N;
    const uint16_t *occv = G->occ + (int64_t)kv * N;
    const uint16_t *occs[2] = {G->occ + (int64_t)kt * N, G->occ + (int64_t)kt2 * N};
    const float thrs[2] = {thr, thr2}, mult[2] = {1.0f, neck_cost};
    const int S = neck_cost > 0 ? 2 : 1;
    const float SQ2 = 1.41421356f;
    static const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1}, DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    float minlc = 1e9f;
    for (int l = 0; l < L; l++) if (G->layer_cost[l] < minlc) minlc = G->layer_cost[l];
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= W) x1 = W - 1;
    if (y1 >= H) y1 = H - 1;
    uint32_t gen = G->gen;              /* the queue holds the seeds from g_seed */

#define HEUR(x, y) ({ int ddx = (x) < tx0 ? tx0 - (x) : (x) > tx1 ? (x) - tx1 : 0; \
                      int ddy = (y) < ty0 ? ty0 - (y) : (y) > ty1 ? (y) - ty1 : 0; \
                      int mn = ddx < ddy ? ddx : ddy, mx = ddx < ddy ? ddy : ddx; \
                      hmul * minlc * (mx - mn + SQ2 * mn); })
/* the estimate for search node (state s_, layer l_, x_, y_): the field's, or the octile one */
#define HN(s_, l_, x_, y_) (G->field_on ? G->field_w * fminf(G->hfield[FIDX(G, (s_), (l_), (x_), (y_))], G->field_clamp) \
                                          : HEUR((x_), (y_)))
#define DEAD(h_) ((h_) >= 0.5f * FIELD_INF)      /* no target reachable from there */

    int64_t found = -1;
    float f;
    while (G->hlen) {
        int64_t u = hpop(G, &f);
        G->pops++;
        if (G->seen[u] != gen) continue;
        float gu = G->g[u];
        int s = u >= N;
        int64_t n0 = u - s * N;                             /* the grid node */
        int l = n0 / WH, xy = n0 % WH, x = xy % W, y = xy / W;
        if (f > gu + HN(s, l, x, y) + 1e-3f) continue;    /* stale */
        if (mk(G, n0) & M_TGT) { found = u; break; }
        const uint16_t *occt = occs[s];
        /* the direction we came in (none after a via, a width change, or at a source) */
        int pdx = 0, pdy = 0;
        if (G->parent[u] >= 0) {
            int64_t pn = G->parent[u] % N;
            if (pn / WH == l) { int pxy = pn % WH; pdx = x - pxy % W; pdy = y - pxy / W; }
        }
        for (int d = 0; d < 8; d++) {
            int nx = x + DX[d], ny = y + DY[d];
            if (nx < x0 || nx > x1 || ny < y0 || ny > y1) continue;
            int64_t v = l * WH + (int64_t)ny * W + nx;
            if (!track_ok(G, v, net, thrs[s], s)) continue;
            if (hard && occt[v]) continue;
            float c = (d < 4 ? 1.0f : SQ2) * mult[s] * G->layer_cost[l] * (1.0f + G->hist[v]) * (1.0f + pres * occt[v]);
            if ((pdx || pdy) && (DX[d] != pdx || DY[d] != pdy)) c += turn_cost;
            float gv = gu + c;
            int64_t sv = s * N + v;
            if (G->seen[sv] != gen || gv < G->g[sv]) {
                float h = HN(s, l, nx, ny);
                if (DEAD(h)) continue;
                G->seen[sv] = gen; G->g[sv] = gv; G->parent[sv] = u;
                hpush(G, gv + h, sv);
            }
        }
        if (S == 2) {                                    /* change width here */
            int s2 = 1 - s;
            if (track_ok(G, n0, net, thrs[s2], s2) && !(hard && occs[s2][n0])) {
                float gv = gu + neck_switch * (1.0f + pres * occs[s2][n0]);
                int64_t sv = s2 * N + n0;
                float h = HN(s2, l, x, y);
                if ((G->seen[sv] != gen || gv < G->g[sv]) && !DEAD(h)) {
                    G->seen[sv] = gen; G->g[sv] = gv; G->parent[sv] = u;
                    hpush(G, gv + h, sv);
                }
            }
        }
        if (L > 1 && via_ok(G, xy, net, vthr)) {
            int o = 0;
            float hs = 0;
            for (int l2 = 0; l2 < L; l2++) {
                int64_t v = l2 * WH + xy;
                if (occv[v] > o) o = occv[v];
                hs += G->hist[v];
            }
            float c = via_cost * (1.0f + hs / L) * (1.0f + pres * o);
            if (hard && o) goto novia;
            for (int l2 = 0; l2 < L; l2++) {
                if (l2 == l) continue;
                int64_t v = l2 * WH + xy;
                /* in a no-track area a via lands only on a target (a plane): no track leaves it */
                if (!track_ok(G, v, net, thrs[s], s) &&
                    !((mk(G, v) & M_TGT) && track_ok_copper(G, v, net, thrs[s], s))) continue;
                float gv = gu + c;
                int64_t sv = s * N + v;
                float h = HN(s, l2, x, y);
                if ((G->seen[sv] != gen || gv < G->g[sv]) && !DEAD(h)) {
                    G->seen[sv] = gen; G->g[sv] = gv; G->parent[sv] = u;
                    hpush(G, gv + h, sv);
                }
            }
        }
    novia:;
    }
    if (found < 0) return -1;
    G->last_cost = G->g[found];
    int64_t n = 0;
    for (int64_t v = found; v >= 0; v = G->parent[v]) {
        if (n >= maxout) return -2;
        out[n++] = v;
    }
    return n;
#undef HEUR
#undef HN
#undef DEAD
}

/* Seed the search with the source nodes (call after g_begin/g_mark, before g_route).
 * Sources that are not allowed for a track are skipped; a source in another net's
 * way costs what stepping onto it would (hard: it's skipped). Returns how many
 * were seeded. */
int64_t g_seed(grid_t *G, const int32_t *src, int64_t n, int net, float thr, float thr2, int narrow,
            int kt, int kt2, float pres, int hard,
            int tx0, int ty0, int tx1, int ty1, float hmul)
{
    const uint16_t *occs[2] = {G->occ + (int64_t)kt * G->N, G->occ + (int64_t)kt2 * G->N};
    const int64_t WH = (int64_t)G->W * G->H;
    float minlc = 1e9f;
    for (int l = 0; l < G->L; l++) if (G->layer_cost[l] < minlc) minlc = G->layer_cost[l];
    G->hlen = 0;
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++)
        for (int s = 0; s <= narrow; s++) {
            int64_t v = src[i];
            if (!track_ok(G, v, net, s ? thr2 : thr, s)) continue;
            int o = occs[s][v];
            if (hard && o) continue;
            int xy = v % WH, x = xy % G->W, y = xy / G->W;
            int ddx = x < tx0 ? tx0 - x : x > tx1 ? x - tx1 : 0;
            int ddy = y < ty0 ? ty0 - y : y > ty1 ? y - ty1 : 0;
            int mn = ddx < ddy ? ddx : ddy, mx = ddx < ddy ? ddy : ddx;
            int64_t sv = s * G->N + v;
            float g0 = G->hist[v] + pres * o;
            float h;
            if (G->field_on) {
                int l = v / WH;
                if (x < G->hx0 || x >= G->hx0 + G->hbw || y < G->hy0 || y >= G->hy0 + G->hbh) continue;
                h = G->hfield[FIDX(G, s, l, x, y)];
                if (h > G->field_clamp) h = G->field_clamp;
                if (h >= 0.5f * FIELD_INF) continue;    /* can't reach a target from here */
                h *= G->field_w;
            } else
                h = hmul * minlc * (mx - mn + 1.41421356f * mn);
            G->seen[sv] = G->gen; G->g[sv] = g0; G->parent[sv] = -1;
            hpush(G, g0 + h, sv);
            k++;
        }
    return k;
}

/* Add (sign=+1) or remove (sign=-1) one net's band to every class's occupancy.
 * nodes: the net's track nodes, thin[i]: node i is narrow (NULL: none are);
 * vias: the (layer 0) xy of its vias.
 * rt[k] / rt2[k] / rv[k]: band radius in cells around a track node / a narrow
 * track node / a via, for class k.
 * Each net counts once per cell (the bands of its own nodes are unioned). */
void g_stamp(grid_t *G, const int32_t *nodes, int64_t n, const uint8_t *thin, const int32_t *vias, int64_t nv,
             const float *rt, const float *rt2, const float *rv, int sign)
{
    const int W = G->W, H = G->H, L = G->L;
    const int64_t WH = (int64_t)W * H;
    for (int k = 0; k < G->K; k++) {
        uint16_t *occ = G->occ + (int64_t)k * G->N;
        G->sgen++;
        if (G->sgen == 0) { memset(G->stamp_gen, 0, G->N * sizeof *G->stamp_gen); G->sgen = 1; }
        for (int pass = 0; pass < 2; pass++) {
            int64_t cnt = pass ? nv : n;
            for (int64_t i = 0; i < cnt; i++) {
                float r = pass ? rv[k] : (thin && thin[i]) ? rt2[k] : rt[k];
                int R = (int)ceilf(r);
                float r2 = r * r;
                int64_t c = pass ? vias[i] : nodes[i];
                int l0 = c / WH, xy = c % WH, cx = xy % W, cy = xy / W;
                int la = pass ? 0 : l0, lb = pass ? L - 1 : l0;
                for (int l = la; l <= lb; l++)
                    for (int dy = -R; dy <= R; dy++) {
                        int y = cy + dy;
                        if (y < 0 || y >= H) continue;
                        for (int dx = -R; dx <= R; dx++) {
                            int x = cx + dx;
                            if (x < 0 || x >= W || dx * dx + dy * dy >= r2) continue;
                            int64_t v = l * WH + (int64_t)y * W + x;
                            if (G->stamp_gen[v] == G->sgen) continue;
                            G->stamp_gen[v] = G->sgen;
                            occ[v] = (uint16_t)(occ[v] + sign);
                        }
                    }
            }
        }
    }
}

/* Nodes of a routed (and stamped) net that another net's band covers.
 * Writes them to out; returns how many. Adds hadd to their history if hadd > 0. */
int64_t g_conflicts(grid_t *G, const int32_t *nodes, int64_t n, const uint8_t *thin, const int32_t *vias, int64_t nv,
                 int kt, int kt2, int kv, float hadd, int32_t *out)
{
    const int64_t WH = (int64_t)G->W * G->H;
    const uint16_t *occt = G->occ + (int64_t)kt * G->N, *occt2 = G->occ + (int64_t)kt2 * G->N,
                   *occv = G->occ + (int64_t)kv * G->N;
    int64_t m = 0;
    for (int64_t i = 0; i < n; i++)
        if (((thin && thin[i]) ? occt2 : occt)[nodes[i]] >= 2) {
            out[m++] = nodes[i];
            if (hadd > 0) G->hist[nodes[i]] += hadd;
        }
    for (int64_t i = 0; i < nv; i++)
        for (int l = 0; l < G->L; l++) {
            int64_t v = l * WH + vias[i];
            if (occv[v] >= 2) {
                out[m++] = v;
                if (hadd > 0) G->hist[v] += hadd;
            }
        }
    return m;
}

/* ---- static copper, built on the CPU in double and threaded (Board.build_static's item loop) ----
 * For every item (a polygon or multipolygon on one layer, its net, its clearance, fixed or not)
 * and every cell in its patch (box: xa..xb, ya..yb, as Board.patch), the cell centre's distance
 * to the item (0 inside, else GEOS's point-to-segment over every ring, in double, as shapely),
 * minus the clearance (the item's if fixed, else the larger of it and the class's), as float32,
 * merged into each class's D1/D2/N1 as Board.merge does. Each cell takes its items in item order,
 * so ties come out as in Python. Rows (layer, y) are shared out between threads. */
#ifndef _WIN32
#include <pthread.h>
#include <unistd.h>
#endif

typedef struct {
    int W, H, L, C;
    double ox, oy, res;
    const double *cls;
    const int32_t *layer, *net, *box;
    const double *clr;
    const uint8_t *fixed;
    const int64_t *part_off, *ring_off, *pt_off;
    const double *pts;
    const int64_t *row_off;    /* rows (l*H + y) -> their items, CSR */
    const int32_t *row_items;
    float *D1, *D2;
    int32_t *N1;
    int64_t next_row;          /* the next row a thread takes (atomic) */
} sbuild_t;

/* A cell centre's coordinate as numpy computes Board.patch's: the multiply and the add rounded
 * apart (a fused multiply-add rounds once and lands an ulp away) */
static double cell_c(double o, int i, double res)
{
#pragma clang fp contract(off)
    double t = ((double)i + 0.5) * res;
    return o + t;
}

static double geos_pt_seg(double px, double py, double ax, double ay, double bx, double by)
{
    if (ax == bx && ay == by) { double dx = px - ax, dy = py - ay; return sqrt(dx * dx + dy * dy); }
    double len2 = (bx - ax) * (bx - ax) + (by - ay) * (by - ay);
    double r = ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / len2;
    if (r <= 0.0) { double dx = px - ax, dy = py - ay; return sqrt(dx * dx + dy * dy); }
    if (r >= 1.0) { double dx = px - bx, dy = py - by; return sqrt(dx * dx + dy * dy); }
    double s = ((ay - py) * (bx - ax) - (ax - px) * (by - ay)) / len2;
    return fabs(s) * sqrt(len2);
}

/* The sign of the orientation of (a, b, c), exactly: GEOS's filter (CGAlgorithmsDD), and where it
 * can't decide, the determinant in exact expansion arithmetic (each difference as two doubles, each
 * product exact by fma), as GEOS's double-double gets it on these inputs. */
static inline void two_sum(double a, double b, double *s, double *e)
{
    double x = a + b, bv = x - a, av = x - bv;
    *s = x; *e = (a - av) + (b - bv);
}

static int expansion_sign(double *e, int n)
{
    /* sum the components exactly (grow-expansion), then the sign of the largest nonzero term */
    double h[64];
    int m = 0;
    for (int i = 0; i < n; i++) {
        double q = e[i];
        int k = 0;
        for (int j = 0; j < m; j++) {
            double s, err;
            two_sum(q, h[j], &s, &err);
            if (err != 0.0) h[k++] = err;
            q = s;
        }
        if (q != 0.0) h[k++] = q;
        m = k;
    }
    for (int i = m - 1; i >= 0; i--)
        if (h[i] != 0.0) return h[i] > 0 ? 1 : -1;
    return 0;
}

static int orient_exact(double ax, double ay, double bx, double by, double cx, double cy)
{
    /* det = (ax - cx) * (by - cy) - (ay - cy) * (bx - cx) */
    double a1, a0, b1, b0, c1, c0, d1, d0;
    two_sum(ax, -cx, &a1, &a0); two_sum(by, -cy, &b1, &b0);
    two_sum(ay, -cy, &c1, &c0); two_sum(bx, -cx, &d1, &d0);
    double t[16];
    int n = 0;
    double xs[2] = {a1, a0}, ys[2] = {b1, b0}, us[2] = {c1, c0}, vs[2] = {d1, d0};
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            double p = xs[i] * ys[j]; t[n++] = p; t[n++] = fma(xs[i], ys[j], -p);
            double q = us[i] * vs[j]; t[n++] = -q; t[n++] = -fma(us[i], vs[j], -q);
        }
    return expansion_sign(t, n);
}

static int orientation_index(double ax, double ay, double bx, double by, double cx, double cy)
{
    double detleft = (ax - cx) * (by - cy), detright = (ay - cy) * (bx - cx), det = detleft - detright, detsum;
    if (detleft > 0.0) {
        if (detright <= 0.0) return (det > 0) - (det < 0);
        detsum = detleft + detright;
    } else if (detleft < 0.0) {
        if (detright >= 0.0) return (det > 0) - (det < 0);
        detsum = -detleft - detright;
    } else
        return (det > 0) - (det < 0);
    double errbound = 1e-15 * detsum;
    if (det >= errbound || -det >= errbound) return (det > 0) - (det < 0);
    return orient_exact(ax, ay, bx, by, cx, cy);
}

/* GEOS's RayCrossingCounter over one ring: 0 outside, 1 inside, 2 on the boundary. */
static int ring_locate(double px, double py, const double *q, int64_t n)
{
    int crossings = 0;
    for (int64_t i = 1; i < n; i++) {
        double x1 = q[2 * i - 2], y1 = q[2 * i - 1], x2 = q[2 * i], y2 = q[2 * i + 1];
        if (x1 < px && x2 < px) continue;
        if (px == x2 && py == y2) return 2;
        if (y1 == py && y2 == py) {
            double mn = x1 < x2 ? x1 : x2, mx = x1 < x2 ? x2 : x1;
            if (px >= mn && px <= mx) return 2;
            continue;
        }
        if ((y1 > py && y2 <= py) || (y2 > py && y1 <= py)) {
            int o = orientation_index(x1, y1, x2, y2, px, py);
            if (o == 0) return 2;
            if (y2 < y1) o = -o;
            if (o > 0) crossings++;
        }
    }
    return crossings & 1;
}

static double item_dist(const sbuild_t *B, int it, double px, double py)
{
    double best = INFINITY;
    /* GEOS's containment first: in a part or on its boundary (not inside one of its holes) is 0 */
    for (int64_t p = B->part_off[it]; p < B->part_off[it + 1]; p++) {
        int loc = 0;
        for (int64_t r = B->ring_off[p]; r < B->ring_off[p + 1]; r++) {
            const double *q = B->pts + 2 * B->pt_off[r];
            int64_t n = B->pt_off[r + 1] - B->pt_off[r];
            int k = ring_locate(px, py, q, n);
            if (r == B->ring_off[p]) {
                loc = k;
                if (loc == 0) break;              /* outside the part */
                if (loc == 2) break;              /* on its outline */
            } else if (k == 2) { loc = 2; break; }  /* on a hole's outline */
            else if (k == 1) { loc = 0; break; }   /* inside a hole */
        }
        if (loc != 0) return 0.0;
    }
    for (int64_t p = B->part_off[it]; p < B->part_off[it + 1]; p++)
        for (int64_t r = B->ring_off[p]; r < B->ring_off[p + 1]; r++) {
            const double *q = B->pts + 2 * B->pt_off[r];
            int64_t n = B->pt_off[r + 1] - B->pt_off[r];
            for (int64_t i = 0; i + 1 < n; i++) {
                double d = geos_pt_seg(px, py, q[2 * i], q[2 * i + 1], q[2 * i + 2], q[2 * i + 3]);
                if (d < best) best = d;
            }
        }
    return best;
}

static void sbuild_row(sbuild_t *B, int64_t row)
{
    const int l = (int)(row / B->H), y = (int)(row % B->H);
    const int64_t WH = (int64_t)B->W * B->H, N = (int64_t)B->L * WH;
    const double py = cell_c(B->oy, y, B->res);
    for (int64_t k = B->row_off[row]; k < B->row_off[row + 1]; k++) {
        int it = B->row_items[k];
        const int32_t *bx = B->box + 4 * it;
        int n = B->net[it];
        for (int x = bx[0]; x <= bx[1]; x++) {
            double px = cell_c(B->ox, x, B->res);
            double dist = item_dist(B, it, px, py);
            int64_t v = l * WH + (int64_t)y * B->W + x;
            for (int ci = 0; ci < B->C; ci++) {
                double c = B->fixed[it] ? B->clr[it] : (B->clr[it] > B->cls[ci] ? B->clr[it] : B->cls[ci]);
                float dn = (float)(dist - c);
                int64_t o = ci * N + v;
                float d1 = B->D1[o], d2 = B->D2[o];
                int32_t n1 = B->N1[o];
                if (n1 == n) { if (dn < d1) B->D1[o] = dn; }
                else if (dn < d1) { B->D2[o] = d1; B->N1[o] = n; B->D1[o] = dn; }
                else if (dn < d2) B->D2[o] = dn;
            }
        }
    }
}

#ifndef _WIN32
static void *sbuild_worker(void *arg)
{
    sbuild_t *B = arg;
    const int64_t rows = (int64_t)B->L * B->H;
    for (;;) {
        int64_t row = __atomic_fetch_add(&B->next_row, 1, __ATOMIC_RELAXED);
        if (row >= rows) break;
        sbuild_row(B, row);
    }
    return NULL;
}
#endif

void s_build(int W, int H, int L, double ox, double oy, double res, int C, const double *cls,
             int n_items, const int32_t *layer, const int32_t *net, const double *clr, const uint8_t *fixed,
             const int32_t *box, const int64_t *part_off, const int64_t *ring_off, const int64_t *pt_off,
             const double *pts, float *D1, float *D2, int32_t *N1, int threads)
{
    sbuild_t B = {W, H, L, C, ox, oy, res, cls, layer, net, box, clr, fixed, part_off, ring_off, pt_off, pts,
                  NULL, NULL, D1, D2, N1, 0};
    const int64_t rows = (int64_t)L * H;
    int64_t *row_off = calloc(rows + 1, sizeof *row_off);
    for (int i = 0; i < n_items; i++)
        for (int y = box[4 * i + 2]; y <= box[4 * i + 3]; y++) row_off[(int64_t)layer[i] * H + y + 1]++;
    for (int64_t r = 0; r < rows; r++) row_off[r + 1] += row_off[r];
    int32_t *row_items = malloc((row_off[rows] + 1) * sizeof *row_items);
    int64_t *fill = malloc(rows * sizeof *fill);
    memcpy(fill, row_off, rows * sizeof *fill);
    for (int i = 0; i < n_items; i++)                 /* in item order within each row */
        for (int y = box[4 * i + 2]; y <= box[4 * i + 3]; y++) row_items[fill[(int64_t)layer[i] * H + y]++] = i;
    B.row_off = row_off; B.row_items = row_items;
#ifndef _WIN32
    if (threads <= 0) threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (threads > 64) threads = 64;
    pthread_t th[64];
    for (int t = 0; t < threads; t++) pthread_create(&th[t], NULL, sbuild_worker, &B);
    for (int t = 0; t < threads; t++) pthread_join(th[t], NULL);
#else
    for (int64_t r = 0; r < rows; r++) sbuild_row(&B, r);
#endif
    free(row_off); free(row_items); free(fill);
}

/* Distance (float32 of the double) to a shape, min-merged into out over its patch: the no-track
 * rule areas (Board.NT), one item at a time. */
void s_min_dist(int W, int H, double ox, double oy, double res, int layer, const int32_t *box,
                const int64_t *part_off, const int64_t *ring_off, const int64_t *pt_off, const double *pts,
                float *out)
{
    sbuild_t B = {0};
    B.W = W; B.H = H; B.part_off = part_off; B.ring_off = ring_off; B.pt_off = pt_off; B.pts = pts;
    const int64_t WH = (int64_t)W * H;
    for (int y = box[2]; y <= box[3]; y++) {
        double py = cell_c(oy, y, res);
        for (int x = box[0]; x <= box[1]; x++) {
            double px = cell_c(ox, x, res);
            float d = (float)item_dist(&B, 0, px, py);
            int64_t v = layer * WH + (int64_t)y * W + x;
            if (d < out[v]) out[v] = d;
        }
    }
}
