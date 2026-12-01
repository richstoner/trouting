/* Trouting's Metal engine: shared buffers (the C core and the GPU read the same memory) and the
 * guidance field (kernels.metal). C ABI for ctypes; core.c never links Metal. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <mach/mach_time.h>

static double now_us(void)
{
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1000.0;
}
#include "../field.h"

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> p_prep, p_init, p_args, p_relax8_32;
static id<MTLComputePipelineState> p_relax16[13];   /* by states x active layers (the smallest that fits) */
static const int sla16[] = {1, 2, 3, 4, 6, 8, 12};
static char dev_name[256];

typedef struct {                 /* kernels.metal's tm_state */
    uint32_t cur, count[2], pass, args[3], done_tiles, finished, sweeps;
    float tau;
    uint32_t next_min, src_min, stopped;
    float clamp;
} tm_state_t;

/* scratch the engine owns, grown as boxes need */
static id<MTLBuffer> b_cost, b_nsw, b_flag, b_cv, b_h, b_list, b_stamp, b_key, b_state, b_params;
static int64_t cap_cost, cap_flag, cap_cv, cap_h, cap_list;

static id<MTLComputePipelineState> make_pipe(id<MTLLibrary> lib, NSString *name, char *err, int errlen)
{
    NSError *e = nil;
    id<MTLFunction> f = [lib newFunctionWithName:name];
    if (!f) { snprintf(err, errlen, "no kernel %s", name.UTF8String); return nil; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) snprintf(err, errlen, "pipeline %s: %s", name.UTF8String, e.localizedDescription.UTF8String);
    return p;
}

int tm_open(const char *metallib, char *err, int errlen)
{
    @autoreleasepool {
        if (dev) return 0;
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { snprintf(err, errlen, "no Metal device"); return -1; }
        snprintf(dev_name, sizeof dev_name, "%s", dev.name.UTF8String);
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(metallib)] error:&e];
        if (!lib) { snprintf(err, errlen, "metallib: %s", e.localizedDescription.UTF8String); dev = nil; return -1; }
        if (!(p_prep = make_pipe(lib, @"field_prep", err, errlen)) || !(p_init = make_pipe(lib, @"field_init", err, errlen)) ||
            !(p_args = make_pipe(lib, @"field_args", err, errlen)) ||
            !(p_relax8_32 = make_pipe(lib, @"field_relax8_32", err, errlen))) {
            dev = nil;
            return -1;
        }
        for (int i = 0; i < 7; i++) {
            NSString *name = [NSString stringWithFormat:@"field_relax16_%d", sla16[i]];
            if (!(p_relax16[sla16[i]] = make_pipe(lib, name, err, errlen))) { dev = nil; return -1; }
        }
        queue = [dev newCommandQueue];
        b_state = [dev newBufferWithLength:sizeof(tm_state_t) options:MTLResourceStorageModeShared];
        b_params = [dev newBufferWithLength:sizeof(tm_params) options:MTLResourceStorageModeShared];
        return 0;
    }
}

const char *tm_name(void) { return dev_name; }

/* The last field's scratch, for tests: 0 step costs, 1 flags, 2 via costs, 3 width-change costs. */
void *tm_scratch(int which)
{
    id<MTLBuffer> b = which == 0 ? b_cost : which == 1 ? b_flag : which == 2 ? b_cv : b_nsw;
    return b ? b.contents : NULL;
}

/* A shared buffer of `bytes` (zeroed): an opaque handle; tm_contents gives its memory. */
void *tm_alloc(int64_t bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:(NSUInteger)(bytes > 0 ? bytes : 16) options:MTLResourceStorageModeShared];
    if (!b) return NULL;
    memset(b.contents, 0, b.length);
    return (void *)CFBridgingRetain(b);
}

void *tm_contents(void *h) { return ((__bridge id<MTLBuffer>)h).contents; }
void tm_free(void *h) { if (h) CFBridgingRelease(h); }

static id<MTLBuffer> grow(id<MTLBuffer> b, int64_t *cap, int64_t need)
{
    if (b && *cap >= need) return b;
    *cap = need > 2 * *cap ? need : 2 * *cap;
    return [dev newBufferWithLength:(NSUInteger)*cap options:MTLResourceStorageModeShared];
}

/* The grid's buffers, by handle (nt may be NULL). */
typedef struct { void *d1, *d2, *n1, *nt, *vb, *occ, *hist, *mark, *mgen; } tm_grid;

#define B(h) ((__bridge id<MTLBuffer>)(h))

/* One field, synchronously: returns its memory (box-local, ((s*L + l)*bh + y)*bw + x, the layout
 * core.c's FIDX reads) or NULL; stats: [passes, tiles processed, command buffers]. */
float *tm_field(const tm_params *P, const tm_grid *g, int64_t *stats)
{
    @autoreleasepool {
        const int64_t BWH = (int64_t)P->bw * P->bh, SL = (int64_t)P->S * P->L;
        const int64_t ntiles = (int64_t)P->ntx * P->nty;
        b_cost = grow(b_cost, &cap_cost, SL * BWH * 4);
        b_nsw = P->S == 2 ? grow(b_nsw, &cap_cost, SL * BWH * 4) : (b_nsw ? b_nsw : b_cost);
        if (P->S == 2 && b_nsw.length < (NSUInteger)(SL * BWH * 4))
            b_nsw = [dev newBufferWithLength:(NSUInteger)(SL * BWH * 4) options:MTLResourceStorageModeShared];
        b_flag = grow(b_flag, &cap_flag, SL * BWH);
        b_cv = grow(b_cv, &cap_cv, BWH * 4);
        b_h = grow(b_h, &cap_h, SL * BWH * 4);
        b_list = grow(b_list, &cap_list, 2 * ntiles * 4);
        if (!b_stamp || b_stamp.length < (NSUInteger)(ntiles * 4))
            b_stamp = [dev newBufferWithLength:(NSUInteger)(ntiles * 4) options:MTLResourceStorageModeShared];
        memset(b_stamp.contents, 0, (size_t)(ntiles * 4));
        if (!b_key || b_key.length < (NSUInteger)(2 * ntiles * 4))     /* two sets: by pass parity */
            b_key = [dev newBufferWithLength:(NSUInteger)(2 * ntiles * 4) options:MTLResourceStorageModeShared];
        {
            float inf = TM_INF;
            uint32_t ib;
            memcpy(&ib, &inf, 4);
            uint32_t *k = (uint32_t *)b_key.contents;
            for (int64_t i = 0; i < 2 * ntiles; i++) k[i] = ib;
            memset(b_state.contents, 0, sizeof(tm_state_t));
            tm_state_t *st0 = (tm_state_t *)b_state.contents;
            st0->next_min = ib;
            st0->src_min = ib;
            st0->clamp = TM_INF;
        }
        memcpy(b_params.contents, P, sizeof *P);
        id<MTLBuffer> nt = g->nt ? B(g->nt) : B(g->d1);
        const int sla = P->S * P->nact;
        id<MTLComputePipelineState> p_relax = p_relax8_32;
        if (P->tile == 16)
            for (int i = 0; i < 7; i++)
                if (sla <= sla16[i]) { p_relax = p_relax16[sla16[i]]; break; }
        /* passes per command buffer: about what crossing the box takes, then more as needed (a
           pass with nothing queued is an empty dispatch) */
        const int first_passes = P->ntx + P->nty > 16 ? P->ntx + P->nty : 16, more_passes = 32;
        int64_t passes = 0, cbs = 0;
        double t0 = now_us(), gpu_us = 0, wait_us = 0, enc_us = 0;
        for (int first = 1;; first = 0) {
            double te = now_us();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setBuffer:b_params offset:0 atIndex:0];
            [enc setBuffer:B(g->d1) offset:0 atIndex:1];
            [enc setBuffer:B(g->d2) offset:0 atIndex:2];
            [enc setBuffer:B(g->n1) offset:0 atIndex:3];
            [enc setBuffer:nt offset:0 atIndex:4];
            [enc setBuffer:B(g->vb) offset:0 atIndex:5];
            [enc setBuffer:B(g->occ) offset:0 atIndex:6];
            [enc setBuffer:B(g->hist) offset:0 atIndex:7];
            [enc setBuffer:B(g->mark) offset:0 atIndex:8];
            [enc setBuffer:B(g->mgen) offset:0 atIndex:9];
            [enc setBuffer:b_cost offset:0 atIndex:10];
            [enc setBuffer:b_nsw offset:0 atIndex:11];
            [enc setBuffer:b_flag offset:0 atIndex:12];
            [enc setBuffer:b_cv offset:0 atIndex:13];
            [enc setBuffer:b_h offset:0 atIndex:14];
            [enc setBuffer:b_list offset:0 atIndex:15];
            [enc setBuffer:b_stamp offset:0 atIndex:16];
            [enc setBuffer:b_state offset:0 atIndex:17];
            [enc setBuffer:b_key offset:0 atIndex:18];
            if (first) {
                MTLSize grid = MTLSizeMake((NSUInteger)P->bw, (NSUInteger)P->bh, 1), tg = MTLSizeMake(16, 16, 1);
                [enc setComputePipelineState:p_prep];
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                [enc setComputePipelineState:p_init];
                [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                [enc setComputePipelineState:p_args];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
            const int npass = first ? first_passes : more_passes;
            /* each pass: the relax over the queued tiles, then field_args turns the next queue into
               the next dispatch (a dispatch boundary between them, so no fences: about 2 us) */
            for (int k = 0; k < npass; k++) {
                [enc setComputePipelineState:p_relax];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_state
                                       indirectBufferOffset:offsetof(tm_state_t, args)
                                      threadsPerThreadgroup:MTLSizeMake((NSUInteger)P->tile, (NSUInteger)P->tile, 1)];
                [enc setComputePipelineState:p_args];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
            [enc endEncoding];
            double tc = now_us();
            enc_us += tc - te;
            [cb commit];
            [cb waitUntilCompleted];
            wait_us += now_us() - tc;
            gpu_us += (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
            cbs++;
            passes += npass;
            if (cb.status != MTLCommandBufferStatusCompleted) return NULL;
            tm_state_t *st = (tm_state_t *)b_state.contents;
            if (st->args[0] == 0 || st->stopped) break;   /* converged, or the sources are final */
            if (passes > 200000) return NULL;
        }
        tm_state_t *st = (tm_state_t *)b_state.contents;
        if (stats) {
            stats[0] = st->pass; stats[1] = st->done_tiles; stats[2] = cbs;
            stats[3] = (int64_t)gpu_us; stats[4] = (int64_t)wait_us; stats[5] = (int64_t)enc_us;
            stats[6] = (int64_t)(now_us() - t0);
            stats[7] = st->sweeps;
            stats[8] = st->stopped;
            memcpy(&stats[9], &st->clamp, sizeof(float));
        }
        return (float *)b_h.contents;
    }
}
