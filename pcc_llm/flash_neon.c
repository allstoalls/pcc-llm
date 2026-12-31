// CPU half of a disjoint MoE wave. All addresses refer to shared Metal
// storage. No uncompressed matrix or second expert cache is allocated.
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <string.h>

static const float grid[] = {TQ25_GRID};
enum { SLOT = 9953280, DOWN = 6082560, ROWS = 5120, COLS = 2304, CHUNK = 64 };

typedef struct {
    int64_t tag, count, mid, down;
    uint32_t jobs[24];
} Plan;
_Static_assert(sizeof(Plan) == 128, "Flash command size");

typedef struct {
    const Plan *plan;
    const uint8_t *slots;
    float *arena;
} Context;

static inline float half_at(const uint8_t *p) {
    __fp16 v;
    memcpy(&v, p, 2);
    return v;
}

// Deinterleave four dot products (the two halves of two adjacent lanes).
// Match Metal's left-to-right multiply-add chain inside each dot.
static inline float32x4_t dots(const float *w, const float *x) {
    float32x4x4_t a = vld4q_f32(w), b = vld4q_f32(x);
    float32x4_t v = vmulq_f32(a.val[0], b.val[0]);
    v = vfmaq_f32(v, a.val[1], b.val[1]);
    v = vfmaq_f32(v, a.val[2], b.val[2]);
    return vfmaq_f32(v, a.val[3], b.val[3]);
}

static inline void trellis(const uint8_t *q, unsigned odd, float *out) {
    uint32_t code = q[0] | (q[1] << 8) | (q[2] << 16);
    uint32_t b = odd ? code >> 1 : code << 3;
    float32x4_t l = {grid[odd ? 36+(b&31) : code&3], grid[4+((b>>3)&31)],
                     grid[36+((b>>5)&31)], grid[4+((b>>8)&31)]};
    float32x4_t h = {grid[36+((b>>10)&31)], grid[4+((b>>13)&31)],
                     grid[36+((b>>15)&31)], grid[4+((b>>18)&31)]};
    vst1q_f32(out, l);
    vst1q_f32(out+4, h);
}

static inline float32x4_t unpack(uint16x4_t v, float d, float m) {
    return vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(v)), d), vdupq_n_f32(m));
}

static inline float project(const uint8_t *w, const float *x) {
    float32x4_t s[8] = {0};
    for (unsigned block = 0; block < 9; ++block, w += 84, x += 256) {
        float d = half_at(w+80), m = half_at(w+82);
        for (unsigned j = 0; j < 8; ++j) {
            float v[32];
            if (d < 0) {
                for (unsigned i = 0; i < 4; ++i)
                    trellis(w + 10*j + 5*(i/2) + 2*(i&1), i&1, v+8*i);
            } else {
                const uint8_t *q = w + 16 + 32*(j/4);
                for (unsigned i = 0; i < 4; ++i) {
                    uint8x8_t bits = vshl_u8(vld1_u8(q+8*i), vdup_n_s8(-2*(int)(j%4)));
                    uint16x8_t codes = vmovl_u8(vand_u8(bits, vdup_n_u8(3)));
                    unsigned scale = w[2*j+i/2];
                    float a = d * (scale&15), b = m * (scale>>4);
                    vst1q_f32(v+8*i, unpack(vget_low_u16(codes), a, b));
                    vst1q_f32(v+8*i+4, unpack(vget_high_u16(codes), a, b));
                }
            }
            float32x4_t a = dots(v, x+32*j), b = dots(v+16, x+32*j+16);
            float scale = d < 0 ? -(j < 4 ? d : m) : 1.f;
            // product() rounds after scaling, before the loop addition.
            s[j] = vaddq_f32(s[j], vmulq_n_f32(vpaddq_f32(a, b), scale));
        }
    }
    // The 32-lane sum pairs nearest neighbours first.
    for (unsigned width = 8; width > 1; width >>= 1)
        for (unsigned i = 0; i < width/2; ++i)
            s[i] = vpaddq_f32(s[2*i], s[2*i+1]);
    return vaddvq_f32(s[0]);
}

static void rows(void *opaque, size_t index) {
    const Context *ctx = opaque;
    const Plan *p = ctx->plan;
    uint32_t job = p->jobs[index / (ROWS/CHUNK)];
    size_t start = (index % (ROWS/CHUNK))*CHUNK;
    const uint8_t *base = ctx->slots + (size_t)(job >> 16)*SLOT + DOWN;
    const float *x = ctx->arena + p->mid + (job & 65535)*COLS;
    float *out = ctx->arena + p->down + (job & 65535)*ROWS;
    for (size_t i = start; i < start+CHUNK; ++i)
        out[i] = project(base+756*i, x);
}

int64_t flash_neon_down(const Plan *p, const uint8_t *slots, int64_t bytes,
                        float *arena, int64_t size) {
    if (p->count < 1 || p->count > 24 || p->mid < 0 || p->down < 0 ||
        p->mid > p->down || p->down > size/4) return 28;
    for (int i = 0; i < p->count; ++i) {
        unsigned route = p->jobs[i] & 65535;
        if ((p->jobs[i] >> 16) >= bytes/SLOT || route >= (p->down-p->mid)/COLS ||
            route >= (size/4-p->down)/ROWS) return 28;
        for (int j = 0; j < i; ++j)
            if ((p->jobs[j] & 65535) == route) return 28;
    }
    Context ctx = {p, slots, arena};
    dispatch_apply_f(p->count*(ROWS/CHUNK), DISPATCH_APPLY_AUTO, &ctx, rows);
    return 0;
}
