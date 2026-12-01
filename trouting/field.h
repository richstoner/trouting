/* The guidance field's parameters, shared by core.c, the Metal host and the kernels. */
#ifndef TROUTING_FIELD_H
#define TROUTING_FIELD_H
#ifdef __METAL_VERSION__
typedef uint uint32_t;
typedef int int32_t;
#else
#include <stdint.h>
#endif

#define TM_MAXL 16
#define TM_TILE 16             /* field tiles are TM_TILE x TM_TILE cells (8 when the layers x states
                                  don't fit a 16-tile's threadgroup memory) */
#define TM_SLA16 12            /* states x active layers a 16 tile holds */
#define TM_INF 1e30f

/* the search's marks (as core.c's) */
#define TM_SRC 1
#define TM_TGT 2
#define TM_OWN 4
#define TM_NOVIA 8
#define TM_OWN2 16
#define TM_NECK 32

typedef struct {
    int32_t W, H, L, S;            /* grid width, height, layers; width states (1, or 2 with a narrow width) */
    int32_t x0, y0, bw, bh;        /* the box (cells) */
    int32_t tile, ntx, nty;        /* tile size (cells), the box's tiles */
    int32_t net, hard, neck_region, has_nt;
    uint32_t gen;                  /* this search's marks: mark_gen[v] == gen */
    uint32_t N;                    /* L * W * H */
    uint32_t cc_off;               /* the net's clearance class in D1/D2/N1: cc * N */
    uint32_t kt_off, kt2_off, kv_off;   /* occupancy classes of its track, narrow track, via: k * N */
    int32_t nact;                  /* layers a track may use (the rest are no-track areas: only via targets) */
    int32_t act[TM_MAXL];
    float thr, thr2, vthr;         /* static thresholds: track, narrow track, via */
    float mult[2];                 /* step cost factor per state (1, neck cost) */
    float neck_switch, via_cost, pres;
    float lc[TM_MAXL];             /* layer costs */
    float delta;                   /* near-far band: tiles whose key is within delta of the frontier run */
    int32_t early;                 /* stop once the best source's value is final (else run to the end) */
} tm_params;

#endif
