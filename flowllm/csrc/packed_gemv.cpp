// Packed int4 / int8 GEMV.
//
// Grouped int4 stores unsigned nibbles. A group restores as
//     code * scale + minimum
// so the dot product is scale * dot(code, x) + minimum * sum(x).
// group == 0 is the older per-row signed format: (nibble - 8) * scale.
//
// The hot loops are AVX2, AVX-512, and NEON. A scalar loop is always
// available and is what the unit tests treat as the reference arithmetic.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>
#define FLOW_X86 1
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define FLOW_NEON 1
#endif

static void int4_row_scalar(const float* x, const uint8_t* bytes, const float* scale,
                            const float* zero, float* y, int B, int N, int K,
                            int packed_cols, int group, int row) {
    const int n_groups = group > 0 ? (K + group - 1) / group : 1;
    for (int b = 0; b < B; ++b) {
        const float* xb = x + static_cast<size_t>(b) * K;
        float acc = 0.f;
        if (group <= 0) {
            const int pairs = K >> 1;
            int col = 0;
            for (int p = 0; p < pairs; ++p) {
                const unsigned v = bytes[p];
                acc += (static_cast<float>(v & 15u) - 8.f) * xb[col];
                acc += (static_cast<float>(v >> 4) - 8.f) * xb[col + 1];
                col += 2;
            }
            if (K & 1) acc += (static_cast<float>(bytes[pairs] & 15u) - 8.f) * xb[col];
            y[static_cast<size_t>(b) * N + row] = acc * scale[row];
            continue;
        }
        for (int g = 0; g < n_groups; ++g) {
            const int begin = g * group;
            int end = begin + group;
            if (end > K) end = K;
            float dot = 0.f;
            float sum = 0.f;
            for (int col = begin; col < end; ++col) {
                const unsigned v = bytes[col >> 1];
                const float code = (col & 1) ? static_cast<float>(v >> 4) : static_cast<float>(v & 15u);
                const float xv = xb[col];
                dot += code * xv;
                sum += xv;
            }
            const size_t slot = static_cast<size_t>(row) * n_groups + g;
            acc += scale[slot] * dot + zero[slot] * sum;
        }
        y[static_cast<size_t>(b) * N + row] = acc;
    }
}

static void int8_row_scalar(const float* x, const int8_t* w, const float* scale,
                            float* y, int B, int N, int K, int row) {
    for (int b = 0; b < B; ++b) {
        const float* xb = x + static_cast<size_t>(b) * K;
        float acc = 0.f;
        for (int col = 0; col < K; ++col) acc += static_cast<float>(w[col]) * xb[col];
        y[static_cast<size_t>(b) * N + row] = acc * scale[row];
    }
}

#if defined(FLOW_X86)
static inline __attribute__((target("avx2,fma"))) float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline __attribute__((target("avx2,fma"))) __m256 unpack8_unsigned(const uint8_t* bytes) {
    int raw = 0;
    std::memcpy(&raw, bytes, 4);
    __m128i b = _mm_cvtsi32_si128(raw);
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m128i lo = _mm_and_si128(b, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), mask);
    __m128i nib = _mm_unpacklo_epi8(lo, hi);
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(nib));
}

static inline __attribute__((target("avx2,fma"))) __m256 unpack8_signed(const uint8_t* bytes) {
    return _mm256_sub_ps(unpack8_unsigned(bytes), _mm256_set1_ps(8.f));
}

static __attribute__((target("avx2,fma"), noinline)) float dot_int4_avx2(const float* x, const uint8_t* bytes, const float* scale,
                           const float* zero, int K, int group, int n_groups) {
    if (group <= 0) {
        __m256 acc = _mm256_setzero_ps();
        const int blocks = K >> 3;
        for (int i = 0; i < blocks; ++i) {
            __m256 w = unpack8_signed(bytes + (i << 2));
            acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + (i << 3)), acc);
        }
        float sum = hsum256(acc);
        for (int col = blocks << 3; col < K; ++col) {
            const unsigned v = bytes[col >> 1];
            const float code = (col & 1) ? static_cast<float>(v >> 4) - 8.f
                                         : static_cast<float>(v & 15u) - 8.f;
            sum += code * x[col];
        }
        return sum * scale[0];
    }
    float acc = 0.f;
    for (int g = 0; g < n_groups; ++g) {
        const int begin = g * group;
        int end = begin + group;
        if (end > K) end = K;
        __m256 dot = _mm256_setzero_ps();
        __m256 sum = _mm256_setzero_ps();
        int col = begin;
        for (; col + 8 <= end; col += 8) {
            __m256 w = unpack8_unsigned(bytes + (col >> 1));
            __m256 xv = _mm256_loadu_ps(x + col);
            dot = _mm256_fmadd_ps(w, xv, dot);
            sum = _mm256_add_ps(sum, xv);
        }
        float d = hsum256(dot);
        float s = hsum256(sum);
        for (; col < end; ++col) {
            const unsigned v = bytes[col >> 1];
            const float code = (col & 1) ? static_cast<float>(v >> 4) : static_cast<float>(v & 15u);
            d += code * x[col];
            s += x[col];
        }
        acc += scale[g] * d + zero[g] * s;
    }
    return acc;
}

static __attribute__((target("avx2,fma"), noinline)) float dot_int8_avx2(const float* x, const int8_t* w, int K) {
    __m256 acc = _mm256_setzero_ps();
    int col = 0;
    for (; col + 8 <= K; col += 8) {
        __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + col));
        __m256 wv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
        acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x + col), acc);
    }
    float sum = hsum256(acc);
    for (; col < K; ++col) sum += static_cast<float>(w[col]) * x[col];
    return sum;
}

static inline __attribute__((target("avx512f,avx512bw,fma"))) __m512 unpack16_unsigned(const uint8_t* bytes) {
    // Eight bytes hold sixteen unsigned nibbles, low nibble first.
    alignas(16) uint8_t raw[16] = {};
    std::memcpy(raw, bytes, 8);
    __m128i b = _mm_load_si128(reinterpret_cast<const __m128i*>(raw));
    const __m128i mask = _mm_set1_epi8(0x0f);
    __m128i lo = _mm_and_si128(b, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), mask);
    __m128i nib = _mm_unpacklo_epi8(lo, hi);
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(nib));
}

static __attribute__((target("avx512f,avx512bw,fma"), noinline)) float dot_int4_avx512(const float* x, const uint8_t* bytes, const float* scale,
                             const float* zero, int K, int group, int n_groups) {
    if (group <= 0) {
        __m512 acc = _mm512_setzero_ps();
        const int blocks = K >> 4;
        for (int i = 0; i < blocks; ++i) {
            __m512 w = _mm512_sub_ps(unpack16_unsigned(bytes + (i << 3)), _mm512_set1_ps(8.f));
            acc = _mm512_fmadd_ps(w, _mm512_loadu_ps(x + (i << 4)), acc);
        }
        float sum = _mm512_reduce_add_ps(acc);
        for (int col = blocks << 4; col < K; ++col) {
            const unsigned v = bytes[col >> 1];
            const float code = (col & 1) ? static_cast<float>(v >> 4) - 8.f
                                         : static_cast<float>(v & 15u) - 8.f;
            sum += code * x[col];
        }
        return sum * scale[0];
    }
    float acc = 0.f;
    for (int g = 0; g < n_groups; ++g) {
        const int begin = g * group;
        int end = begin + group;
        if (end > K) end = K;
        __m512 dot = _mm512_setzero_ps();
        __m512 sumv = _mm512_setzero_ps();
        int col = begin;
        for (; col + 16 <= end; col += 16) {
            __m512 w = unpack16_unsigned(bytes + (col >> 1));
            __m512 xv = _mm512_loadu_ps(x + col);
            dot = _mm512_fmadd_ps(w, xv, dot);
            sumv = _mm512_add_ps(sumv, xv);
        }
        float d = _mm512_reduce_add_ps(dot);
        float s = _mm512_reduce_add_ps(sumv);
        for (; col < end; ++col) {
            const unsigned v = bytes[col >> 1];
            const float code = (col & 1) ? static_cast<float>(v >> 4) : static_cast<float>(v & 15u);
            d += code * x[col];
            s += x[col];
        }
        acc += scale[g] * d + zero[g] * s;
    }
    return acc;
}

static unsigned long long xcr0() {
    unsigned int eax, edx;
    asm volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<unsigned long long>(edx) << 32) | eax;
}

static bool os_avx() {
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    if ((ecx & (1u << 27)) == 0 || (ecx & (1u << 28)) == 0) return false;
    return (xcr0() & 0x6) == 0x6;
}

static bool has_avx2() {
    if (!os_avx()) return false;
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
    return (ebx & (1u << 5)) != 0;
}

static bool has_avx512() {
    if (!os_avx()) return false;
    if ((xcr0() & 0xe6) != 0xe6) return false;
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
    return (ebx & (1u << 16)) != 0 && (ebx & (1u << 30)) != 0;
}
#endif

#if defined(FLOW_NEON)
// Eight bytes hold sixteen nibbles, low nibble first. The scalar tail
// covers whatever is left, including a short last group.
static inline float32x4_t neon_low_nibbles(uint8x8_t v) {
    const uint16x8_t wide = vmovl_u8(v);
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(wide)));
}

static inline float32x4_t neon_high_nibbles(uint8x8_t v) {
    const uint16x8_t wide = vmovl_u8(v);
    return vcvtq_f32_u32(vmovl_u16(vget_high_u16(wide)));
}

static inline void neon_nibbles16(float32x4_t& d0, float32x4_t& d1, float32x4_t& d2, float32x4_t& d3,
                                  float32x4_t& s0, float32x4_t& s1, float32x4_t& s2, float32x4_t& s3,
                                  const uint8_t* bytes, const float* x, bool signed_codes) {
    const uint8x8_t raw = vld1_u8(bytes);
    const uint8x8_t lo = vand_u8(raw, vdup_n_u8(0x0f));
    const uint8x8_t hi = vand_u8(vshr_n_u8(raw, 4), vdup_n_u8(0x0f));
    const uint8x8x2_t nib = vzip_u8(lo, hi);
    float32x4_t n0 = neon_low_nibbles(nib.val[0]);
    float32x4_t n1 = neon_high_nibbles(nib.val[0]);
    float32x4_t n2 = neon_low_nibbles(nib.val[1]);
    float32x4_t n3 = neon_high_nibbles(nib.val[1]);
    if (signed_codes) {
        const float32x4_t eight = vdupq_n_f32(8.f);
        n0 = vsubq_f32(n0, eight);
        n1 = vsubq_f32(n1, eight);
        n2 = vsubq_f32(n2, eight);
        n3 = vsubq_f32(n3, eight);
    }
    const float32x4_t x0 = vld1q_f32(x);
    const float32x4_t x1 = vld1q_f32(x + 4);
    const float32x4_t x2 = vld1q_f32(x + 8);
    const float32x4_t x3 = vld1q_f32(x + 12);
    d0 = vmlaq_f32(d0, n0, x0);
    d1 = vmlaq_f32(d1, n1, x1);
    d2 = vmlaq_f32(d2, n2, x2);
    d3 = vmlaq_f32(d3, n3, x3);
    s0 = vaddq_f32(s0, x0);
    s1 = vaddq_f32(s1, x1);
    s2 = vaddq_f32(s2, x2);
    s3 = vaddq_f32(s3, x3);
}

static float dot_int4_neon(const float* x, const uint8_t* bytes, const float* scale,
                           const float* zero, int K, int group, int n_groups) {
    if (group <= 0) {
        float32x4_t d0 = vdupq_n_f32(0.f), d1 = vdupq_n_f32(0.f), d2 = vdupq_n_f32(0.f), d3 = vdupq_n_f32(0.f);
        float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f), s2 = vdupq_n_f32(0.f), s3 = vdupq_n_f32(0.f);
        int col = 0;
        for (; col + 16 <= K; col += 16) {
            neon_nibbles16(d0, d1, d2, d3, s0, s1, s2, s3, bytes + (col >> 1), x + col, true);
        }
        float sum = vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
        for (; col < K; ++col) {
            const unsigned v = bytes[col >> 1];
            const float code = (col & 1) ? static_cast<float>(v >> 4) - 8.f
                                         : static_cast<float>(v & 15u) - 8.f;
            sum += code * x[col];
        }
        return sum * scale[0];
    }
    float acc = 0.f;
    for (int g = 0; g < n_groups; ++g) {
        const int begin = g * group;
        int end = begin + group;
        if (end > K) end = K;
        float32x4_t d0 = vdupq_n_f32(0.f), d1 = vdupq_n_f32(0.f), d2 = vdupq_n_f32(0.f), d3 = vdupq_n_f32(0.f);
        float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f), s2 = vdupq_n_f32(0.f), s3 = vdupq_n_f32(0.f);
        int col = begin;
        for (; col + 16 <= end; col += 16) {
            neon_nibbles16(d0, d1, d2, d3, s0, s1, s2, s3, bytes + (col >> 1), x + col, false);
        }
        float d = vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
        float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; col < end; ++col) {
            const unsigned v = bytes[col >> 1];
            const float code = (col & 1) ? static_cast<float>(v >> 4) : static_cast<float>(v & 15u);
            d += code * x[col];
            s += x[col];
        }
        acc += scale[g] * d + zero[g] * s;
    }
    return acc;
}

static float dot_int8_neon(const float* x, const int8_t* w, int K) {
    float32x4_t a0 = vdupq_n_f32(0.f);
    float32x4_t a1 = vdupq_n_f32(0.f);
    float32x4_t a2 = vdupq_n_f32(0.f);
    float32x4_t a3 = vdupq_n_f32(0.f);
    int col = 0;
    for (; col + 16 <= K; col += 16) {
        const int8x16_t b = vld1q_s8(w + col);
        const int16x8_t lo = vmovl_s8(vget_low_s8(b));
        const int16x8_t hi = vmovl_s8(vget_high_s8(b));
        a0 = vmlaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(x + col));
        a1 = vmlaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(x + col + 4));
        a2 = vmlaq_f32(a2, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(x + col + 8));
        a3 = vmlaq_f32(a3, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(x + col + 12));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; col < K; ++col) sum += static_cast<float>(w[col]) * x[col];
    return sum;
}
#endif

enum class Isa { Scalar, Avx2, Avx512, Neon };

static Isa choose_isa() {
#if defined(FLOW_X86)
    // AVX-512 lost to AVX2 on the Xeon this was timed on (the 128-bit
    // preference in the guest made the wider kernel slower). Callers can
    // force a path. The default stays with the kernel that won.
    if (has_avx512()) {
        const char* force = std::getenv("FLOWLLM_ISA");
        if (force && std::strcmp(force, "avx512") == 0) return Isa::Avx512;
    }
    if (has_avx2()) return Isa::Avx2;
#endif
#if defined(FLOW_NEON)
    return Isa::Neon;
#endif
    return Isa::Scalar;
}

static Isa isa() {
    static Isa chosen = choose_isa();
    return chosen;
}

extern "C" {

void packed_int4_gemv(const float* x, const uint8_t* packed, const float* scale,
                      const float* zero, float* y, int B, int N, int K,
                      int packed_cols, int group) {
    const int n_groups = group > 0 ? (K + group - 1) / group : 1;
    const Isa which = isa();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < N; ++row) {
        const uint8_t* bytes = packed + static_cast<size_t>(row) * packed_cols;
        const float* row_scale = group > 0 ? scale + static_cast<size_t>(row) * n_groups : scale + row;
        const float* row_zero = group > 0 && zero ? zero + static_cast<size_t>(row) * n_groups : nullptr;
        if ((row + 8) < N) {
            __builtin_prefetch(packed + static_cast<size_t>(row + 8) * packed_cols, 0, 1);
        }
#if defined(FLOW_X86)
        if (which == Isa::Avx2 || which == Isa::Avx512) {
            for (int b = 0; b < B; ++b) {
                const float* xb = x + static_cast<size_t>(b) * K;
                float acc = (which == Isa::Avx512)
                                ? dot_int4_avx512(xb, bytes, row_scale, row_zero, K, group, n_groups)
                                : dot_int4_avx2(xb, bytes, row_scale, row_zero, K, group, n_groups);
                y[static_cast<size_t>(b) * N + row] = acc;
            }
            continue;
        }
#endif
#if defined(FLOW_NEON)
        if (which == Isa::Neon) {
            for (int b = 0; b < B; ++b) {
                const float* xb = x + static_cast<size_t>(b) * K;
                y[static_cast<size_t>(b) * N + row] =
                    dot_int4_neon(xb, bytes, row_scale, row_zero, K, group, n_groups);
            }
            continue;
        }
#endif
        int4_row_scalar(x, bytes, scale, zero, y, B, N, K, packed_cols, group, row);
    }
}

void packed_int8_gemv(const float* x, const int8_t* packed, const float* scale,
                      float* y, int B, int N, int K) {
    const Isa which = isa();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < N; ++row) {
        const int8_t* w = packed + static_cast<size_t>(row) * K;
#if defined(FLOW_X86)
        if (which == Isa::Avx2 || which == Isa::Avx512) {
            for (int b = 0; b < B; ++b) {
                const float* xb = x + static_cast<size_t>(b) * K;
                y[static_cast<size_t>(b) * N + row] = dot_int8_avx2(xb, w, K) * scale[row];
            }
            continue;
        }
#endif
#if defined(FLOW_NEON)
        if (which == Isa::Neon) {
            for (int b = 0; b < B; ++b) {
                const float* xb = x + static_cast<size_t>(b) * K;
                y[static_cast<size_t>(b) * N + row] = dot_int8_neon(xb, w, K) * scale[row];
            }
            continue;
        }
#endif
        int8_row_scalar(x, w, scale, y, B, N, K, row);
    }
}

const char* packed_isa_name() {
    switch (isa()) {
        case Isa::Avx512: return "avx512";
        case Isa::Avx2: return "avx2";
        case Isa::Neon: return "neon";
        default: return "scalar";
    }
}

}  // extern "C"

#ifdef FLOWLLM_PYBIND
#include <torch/extension.h>

static torch::Tensor int4_forward(torch::Tensor x, torch::Tensor packed, torch::Tensor scale,
                                  torch::Tensor zero, int64_t group) {
    x = x.contiguous().to(torch::kFloat);
    auto blob = packed.contiguous();
    auto sc = scale.contiguous().to(torch::kFloat);
    torch::Tensor z;
    const float* zp = nullptr;
    if (zero.defined() && zero.numel() > 0) {
        z = zero.contiguous().to(torch::kFloat);
        zp = z.data_ptr<float>();
    }
    const int B = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(blob.size(0));
    const int packed_cols = static_cast<int>(blob.size(1));
    auto y = torch::empty({B, N}, x.options());
    packed_int4_gemv(
        x.data_ptr<float>(),
        static_cast<const uint8_t*>(blob.data_ptr()),
        sc.data_ptr<float>(),
        zp,
        y.data_ptr<float>(),
        B, N, K, packed_cols, static_cast<int>(group));
    return y;
}

static torch::Tensor int8_forward(torch::Tensor x, torch::Tensor packed, torch::Tensor scale) {
    x = x.contiguous().to(torch::kFloat);
    auto blob = packed.contiguous();
    auto sc = scale.contiguous().to(torch::kFloat).reshape({-1});
    const int B = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(blob.size(0));
    auto y = torch::empty({B, N}, x.options());
    packed_int8_gemv(
        x.data_ptr<float>(),
        static_cast<const int8_t*>(blob.data_ptr()),
        sc.data_ptr<float>(),
        y.data_ptr<float>(),
        B, N, K);
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int4", &int4_forward, "packed int4 gemv");
    m.def("int8", &int8_forward, "packed int8 gemv");
    m.def("isa", []() { return std::string(packed_isa_name()); });
}
#endif
