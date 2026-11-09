/* Packed int4 / int8 GEMV.
 *
 * x is reused across every row and stays in L1. The packed matrix is read
 * once. The dequantized weight is never written out.
 */

#include <stddef.h>
#include <stdint.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

/* Four packed bytes hold eight int4 values, low nibble first. */
static inline __m256 unpack8(const uint8_t* bytes) {
    int raw;
    __builtin_memcpy(&raw, bytes, 4);
    __m128i b = _mm_cvtsi32_si128(raw);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m128i lo = _mm_and_si128(b, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), mask);
    __m128i nib = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), _mm_set1_epi8(8));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(nib));
}

static float dot_int4_avx(const float* x, const uint8_t* bytes, int K) {
    __m256 acc = _mm256_setzero_ps();
    const int groups = K >> 3; /* 8 values, 4 bytes */
    int i = 0;
    for (; i < groups; ++i) {
        __m256 w = unpack8(bytes + (i << 2));
        __m256 xv = _mm256_loadu_ps(x + (i << 3));
        acc = _mm256_fmadd_ps(w, xv, acc);
    }
    float sum = hsum256(acc);
    int col = groups << 3;
    const int pairs = K >> 1;
    for (int p = col >> 1; p < pairs; ++p) {
        const unsigned v = bytes[p];
        sum += ((float)(v & 15u) - 8.f) * x[col];
        sum += ((float)(v >> 4) - 8.f) * x[col + 1];
        col += 2;
    }
    if (K & 1) {
        sum += ((float)(bytes[pairs] & 15u) - 8.f) * x[col];
    }
    return sum;
}

static float dot_int8_avx(const float* x, const int8_t* w, int K) {
    __m256 acc = _mm256_setzero_ps();
    int col = 0;
    for (; col + 8 <= K; col += 8) {
        __m128i b = _mm_loadl_epi64((const __m128i*)(w + col));
        __m256 wv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
        acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + col), acc);
    }
    float sum = hsum256(acc);
    for (; col < K; ++col) {
        sum += (float)w[col] * x[col];
    }
    return sum;
}
#endif

void int4_gemv(const float* x, const uint8_t* packed, const float* scale,
               float* y, int B, int N, int K, int packed_cols) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < N; ++row) {
        const uint8_t* bytes = packed + (size_t)row * (size_t)packed_cols;
        const float s = scale[row];
        if ((row + 8) < N) {
            __builtin_prefetch(packed + (size_t)(row + 8) * (size_t)packed_cols, 0, 1);
        }
#if defined(__AVX2__) && defined(__FMA__)
        if (B == 1) {
            y[row] = dot_int4_avx(x, bytes, K) * s;
            continue;
        }
        /* Unpack each row once and dot it with every token in the batch. */
        __m256 acc[64];
        const int batch = B < 64 ? B : 64;
        for (int b = 0; b < batch; ++b) acc[b] = _mm256_setzero_ps();
        const int groups = K >> 3;
        for (int i = 0; i < groups; ++i) {
            const __m256 w = unpack8(bytes + (i << 2));
            for (int b = 0; b < batch; ++b) {
                const float* xb = x + (size_t)b * (size_t)K + (i << 3);
                acc[b] = _mm256_fmadd_ps(w, _mm256_loadu_ps(xb), acc[b]);
            }
        }
        for (int b = 0; b < batch; ++b) {
            float sum = hsum256(acc[b]);
            int col = groups << 3;
            const int pairs = K >> 1;
            const float* xb = x + (size_t)b * (size_t)K;
            for (int p = col >> 1; p < pairs; ++p) {
                const unsigned v = bytes[p];
                sum += ((float)(v & 15u) - 8.f) * xb[col];
                sum += ((float)(v >> 4) - 8.f) * xb[col + 1];
                col += 2;
            }
            if (K & 1) sum += ((float)(bytes[pairs] & 15u) - 8.f) * xb[col];
            y[(size_t)b * (size_t)N + (size_t)row] = sum * s;
        }
#else
        for (int b = 0; b < B; ++b) {
            const float* xb = x + (size_t)b * (size_t)K;
            const int pairs = K >> 1;
            float acc = 0.f;
            int col = 0;
            for (int p = 0; p < pairs; ++p) {
                const unsigned v = bytes[p];
                acc += ((float)(v & 15u) - 8.f) * xb[col];
                acc += ((float)(v >> 4) - 8.f) * xb[col + 1];
                col += 2;
            }
            if (K & 1) acc += ((float)(bytes[pairs] & 15u) - 8.f) * xb[col];
            y[(size_t)b * (size_t)N + (size_t)row] = acc * s;
        }
#endif
    }
}

void int8_gemv(const float* x, const int8_t* packed, const float* scale,
               float* y, int B, int N, int K) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < N; ++row) {
        const int8_t* w = packed + (size_t)row * (size_t)K;
        const float s = scale[row];
        for (int b = 0; b < B; ++b) {
            const float* xb = x + (size_t)b * (size_t)K;
            float acc;
#if defined(__AVX2__) && defined(__FMA__)
            acc = dot_int8_avx(xb, w, K);
#else
            acc = 0.f;
            for (int col = 0; col < K; ++col) {
                acc += (float)w[col] * xb[col];
            }
#endif
            y[(size_t)b * (size_t)N + (size_t)row] = acc * s;
        }
    }
}
