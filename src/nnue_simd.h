#ifndef NNUE_SIMD_H
#define NNUE_SIMD_H

#include <stdint.h>
#include <stddef.h>

/* Backend selection. -DNNUE_FORCE_SCALAR disables all SIMD paths (parity testing). */
#if !defined(NNUE_FORCE_SCALAR)
#  if defined(USE_AVX512) || (defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__))
#    define NNUE_USE_AVX512 1
#  elif defined(USE_AVX2) || defined(__AVX2__)
#    define NNUE_USE_AVX2 1
#  elif defined(USE_SSE4) || defined(__SSE4_1__)
#    define NNUE_USE_SSE4 1
#  elif defined(USE_NEON) || defined(__ARM_NEON)
#    define NNUE_USE_NEON 1
#  endif
#endif

#if defined(NNUE_USE_AVX512) || defined(NNUE_USE_AVX2) || defined(NNUE_USE_SSE4)
#include <immintrin.h>
#elif defined(NNUE_USE_NEON)
#include <arm_neon.h>
#endif

static inline int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline void simd_acc_add_i16(int16_t *dst, const int16_t *src, int len) {
#if defined(NNUE_USE_AVX512)
    for (int i = 0; i < len; i += 32) {
        __m512i a = _mm512_load_si512((const void *)(dst + i));
        __m512i b = _mm512_load_si512((const void *)(src + i));
        _mm512_store_si512((void *)(dst + i), _mm512_add_epi16(a, b));
    }
#elif defined(NNUE_USE_AVX2)
    for (int i = 0; i < len; i += 16) {
        __m256i a = _mm256_load_si256((const void *)(dst + i));
        __m256i b = _mm256_load_si256((const void *)(src + i));
        _mm256_store_si256((void *)(dst + i), _mm256_add_epi16(a, b));
    }
#elif defined(NNUE_USE_SSE4)
    for (int i = 0; i < len; i += 8) {
        __m128i a = _mm_load_si128((const void *)(dst + i));
        __m128i b = _mm_load_si128((const void *)(src + i));
        _mm_store_si128((void *)(dst + i), _mm_add_epi16(a, b));
    }
#elif defined(NNUE_USE_NEON)
    for (int i = 0; i < len; i += 8) {
        int16x8_t a = vld1q_s16(dst + i);
        int16x8_t b = vld1q_s16(src + i);
        vst1q_s16(dst + i, vaddq_s16(a, b));
    }
#else
    for (int i = 0; i < len; i++) {
        dst[i] = (int16_t)(dst[i] + src[i]);
    }
#endif
}

static inline void simd_acc_sub_i16(int16_t *dst, const int16_t *src, int len) {
#if defined(NNUE_USE_AVX512)
    for (int i = 0; i < len; i += 32) {
        __m512i a = _mm512_load_si512((const void *)(dst + i));
        __m512i b = _mm512_load_si512((const void *)(src + i));
        _mm512_store_si512((void *)(dst + i), _mm512_sub_epi16(a, b));
    }
#elif defined(NNUE_USE_AVX2)
    for (int i = 0; i < len; i += 16) {
        __m256i a = _mm256_load_si256((const void *)(dst + i));
        __m256i b = _mm256_load_si256((const void *)(src + i));
        _mm256_store_si256((void *)(dst + i), _mm256_sub_epi16(a, b));
    }
#elif defined(NNUE_USE_SSE4)
    for (int i = 0; i < len; i += 8) {
        __m128i a = _mm_load_si128((const void *)(dst + i));
        __m128i b = _mm_load_si128((const void *)(src + i));
        _mm_store_si128((void *)(dst + i), _mm_sub_epi16(a, b));
    }
#elif defined(NNUE_USE_NEON)
    for (int i = 0; i < len; i += 8) {
        int16x8_t a = vld1q_s16(dst + i);
        int16x8_t b = vld1q_s16(src + i);
        vst1q_s16(dst + i, vsubq_s16(a, b));
    }
#else
    for (int i = 0; i < len; i++) {
        dst[i] = (int16_t)(dst[i] - src[i]);
    }
#endif
}

static inline void simd_acc_add_i8_to_i16(int16_t *dst, const int8_t *src, int len) {
#if defined(NNUE_USE_NEON)
    for (int i = 0; i < len; i += 16) {
        int8x16_t s = vld1q_s8(src + i);
        int16x8_t lo = vmovl_s8(vget_low_s8(s));
        int16x8_t hi = vmovl_s8(vget_high_s8(s));
        vst1q_s16(dst + i,     vaddq_s16(vld1q_s16(dst + i),     lo));
        vst1q_s16(dst + i + 8, vaddq_s16(vld1q_s16(dst + i + 8), hi));
    }
#else
    for (int i = 0; i < len; i++) {
        dst[i] = (int16_t)(dst[i] + src[i]);
    }
#endif
}

static inline void simd_acc_sub_i8_from_i16(int16_t *dst, const int8_t *src, int len) {
#if defined(NNUE_USE_NEON)
    for (int i = 0; i < len; i += 16) {
        int8x16_t s = vld1q_s8(src + i);
        int16x8_t lo = vmovl_s8(vget_low_s8(s));
        int16x8_t hi = vmovl_s8(vget_high_s8(s));
        vst1q_s16(dst + i,     vsubq_s16(vld1q_s16(dst + i),     lo));
        vst1q_s16(dst + i + 8, vsubq_s16(vld1q_s16(dst + i + 8), hi));
    }
#else
    for (int i = 0; i < len; i++) {
        dst[i] = (int16_t)(dst[i] - src[i]);
    }
#endif
}

/* Pairwise activation:
 * Combines piece_acc[i] + threat_acc[i], clips to [0, 255],
 * multiplies first half [0..383] by second half [384..767],
 * and shifts right by 9 to yield uint8_t in [0, 127].
 */
static inline void simd_pairwise_activate(const int16_t *piece_acc,
                                          const int16_t *threat_acc,
                                          uint8_t       *out,
                                          int            half_len) {
#if defined(NNUE_USE_NEON)
    int16x8_t zero = vdupq_n_s16(0);
    int16x8_t maxv = vdupq_n_s16(255);
    for (int i = 0; i < half_len; i += 8) {
        int16x8_t a = vaddq_s16(vld1q_s16(piece_acc + i), vld1q_s16(threat_acc + i));
        int16x8_t b = vaddq_s16(vld1q_s16(piece_acc + i + half_len), vld1q_s16(threat_acc + i + half_len));
        a = vminq_s16(vmaxq_s16(a, zero), maxv);
        b = vminq_s16(vmaxq_s16(b, zero), maxv);
        int32x4_t p_lo = vshrq_n_s32(vmull_s16(vget_low_s16(a), vget_low_s16(b)), 9);
        int32x4_t p_hi = vshrq_n_s32(vmull_s16(vget_high_s16(a), vget_high_s16(b)), 9);
        uint16x8_t p16 = vreinterpretq_u16_s16(vcombine_s16(vqmovn_s32(p_lo), vqmovn_s32(p_hi)));
        vst1_u8(out + i, vqmovn_u16(p16));
    }
#else
    for (int i = 0; i < half_len; i++) {
        int32_t a = clamp_i32(piece_acc[i] + threat_acc[i], 0, 255);
        int32_t b = clamp_i32(piece_acc[i + half_len] + threat_acc[i + half_len], 0, 255);
        out[i] = (uint8_t)((a * b) >> 9);
    }
#endif
}

/* Sparse L1 -> L2 linear layer: skips all-zero 4-byte input groups */
static inline void simd_linear_l1_sparse(const uint8_t *in,
                                         const int8_t  *weights,
                                         const int32_t *biases,
                                         int32_t       *out,
                                         int            in_len,
                                         int            out_len) {
    for (int o = 0; o < out_len; o++) {
        out[o] = biases[o];
    }

    const uint32_t *in32 = (const uint32_t *)in;
    int chunks = in_len / 4;
    for (int c = 0; c < chunks; c++) {
        if (in32[c] == 0) continue;
#if defined(NNUE_USE_NEON) && defined(__ARM_FEATURE_DOTPROD)
        uint8x16_t v = vreinterpretq_u8_u32(vdupq_n_u32(in32[c]));
        for (int o = 0; o < out_len; o += 4) {
            int32x4_t acc0 = vld1q_s32(out + o);
            const int8_t *w = weights + c * (out_len * 4) + o * 4;
            int8x16_t w0 = vld1q_s8(w);
            acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(v), w0);
            vst1q_s32(out + o, acc0);
        }
#elif defined(NNUE_USE_NEON)
        /* in[] values are in [0, 127], so reinterpreting as int8_t is exact */
        int8x8_t v = vreinterpret_s8_u32(vdup_n_u32(in32[c]));
        const int8_t *wb = weights + c * (out_len * 4);
        for (int o = 0; o < out_len; o += 4) {
            int16x8_t p0 = vmull_s8(v, vld1_s8(wb + o * 4));
            int16x8_t p1 = vmull_s8(v, vld1_s8(wb + o * 4 + 8));
            int32x4_t s0 = vpaddlq_s16(p0);
            int32x4_t s1 = vpaddlq_s16(p1);
            int32x4_t sum = vpaddq_s32(s0, s1);
            vst1q_s32(out + o, vaddq_s32(vld1q_s32(out + o), sum));
        }
#else
        int base = c * 4;
        for (int o = 0; o < out_len; o++) {
            const int8_t *w = weights + c * (out_len * 4) + o * 4;
            out[o] += (int32_t)in[base + 0] * (int32_t)w[0]
                    + (int32_t)in[base + 1] * (int32_t)w[1]
                    + (int32_t)in[base + 2] * (int32_t)w[2]
                    + (int32_t)in[base + 3] * (int32_t)w[3];
        }
#endif
    }
}

#endif /* NNUE_SIMD_H */
