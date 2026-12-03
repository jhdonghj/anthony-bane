#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace sts2 {

// Cross-platform UTF-8 file opener (supports non-ASCII Windows paths such as Chinese usernames!)
inline FILE* fopen_utf8(const char* path, const char* mode) noexcept {
    if (!path || !mode) return nullptr;
#ifdef _WIN32
    try {
        int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0);
        int mlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, mode, -1, nullptr, 0);
        if (wlen > 0 && mlen > 0) {
            std::vector<wchar_t> wpath(static_cast<size_t>(wlen));
            std::vector<wchar_t> wmode(static_cast<size_t>(mlen));
            MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wpath.data(), wlen);
            MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, mode, -1, wmode.data(), mlen);
            FILE* fp = _wfopen(wpath.data(), wmode.data());
            if (fp) return fp;
        }
    } catch (...) {
        // Fall through to std::fopen on allocation failure
    }
    return std::fopen(path, mode);
#else
    return std::fopen(path, mode);
#endif
}

static inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// 64-byte aligned buffer helper for AVX2 / AVX-VNNI aligned loads/stores
template <typename T>
struct AlignedBuf {
    T* ptr = nullptr;
    size_t cap = 0;

    AlignedBuf() = default;
    ~AlignedBuf() { release(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), cap(o.cap) { o.ptr = nullptr; o.cap = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) { release(); ptr = o.ptr; cap = o.cap; o.ptr = nullptr; o.cap = 0; }
        return *this;
    }

    void release() noexcept {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap = 0;
        }
    }

    void resize(size_t n) {
        if (n <= cap) return;
        release();
        size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
#if defined(_WIN32)
        ptr = static_cast<T*>(_aligned_malloc(bytes, 64));
#else
        ptr = static_cast<T*>(std::aligned_alloc(64, bytes));
#endif
        cap = bytes / sizeof(T);
    }

    T* data() noexcept { return ptr; }
    const T* data() const noexcept { return ptr; }
};

using AlignedFloatBuf = AlignedBuf<float>;
using AlignedI8Buf = AlignedBuf<int8_t>;
using AlignedU8Buf = AlignedBuf<uint8_t>;

// Exact FP32 packed linear (for small projection & policy/value heads — zero quantization loss!)
struct PackedLinearF32 {
    int32_t in_dim = 0;
    int32_t out_dim = 0;
    int32_t n_blocks = 0;
    AlignedFloatBuf w_pack; // [n_blocks, in_dim, 8]
    AlignedFloatBuf bias;   // [n_blocks * 8]

    void build(const float* w_nk, const float* b_n, int32_t k_in, int32_t n_out) {
        in_dim = k_in;
        out_dim = n_out;
        n_blocks = (n_out + 7) / 8;
        w_pack.resize(static_cast<size_t>(n_blocks) * k_in * 8);
        bias.resize(static_cast<size_t>(n_blocks) * 8);
        std::memset(w_pack.data(), 0, static_cast<size_t>(n_blocks) * k_in * 8 * sizeof(float));
        std::memset(bias.data(), 0, static_cast<size_t>(n_blocks) * 8 * sizeof(float));
        if (b_n) {
            for (int32_t o = 0; o < n_out; ++o) bias.data()[o] = b_n[o];
        }
        for (int32_t nb = 0; nb < n_blocks; ++nb) {
            float* dst_blk = w_pack.data() + static_cast<size_t>(nb) * k_in * 8;
            for (int32_t r = 0; r < 8; ++r) {
                int32_t o = nb * 8 + r;
                if (o >= n_out) continue;
                const float* src_row = w_nk + static_cast<size_t>(o) * k_in;
                for (int32_t k = 0; k < k_in; ++k) dst_blk[k * 8 + r] = src_row[k];
            }
        }
    }
};

// Hardware AVX-VNNI / AVX2 Per-Channel INT8 Quantized Linear (4x smaller weights: 13.3MB -> 3.3MB, fits 100% in L2!)
// Uses _mm256_dpbusd_epi32 (32 INT8xUINT8 MACs per instruction = 4x FP32 FMA throughput!).
struct PackedLinearI8 {
    int32_t in_dim = 0;      // Must be multiple of 32 (true for all Transformer layers: 256, 768, 1024!)
    int32_t out_dim = 0;     // Must be multiple of 4
    AlignedI8Buf w_i8;       // [out_dim, in_dim] 64-byte aligned rows
    AlignedFloatBuf w_scale; // [out_dim] per-channel scale
    AlignedFloatBuf w_sum_sc;// [out_dim] precomputed w_scale[o] * sum_k(w_i8[o, k]) for exact FP32 zero-point!
    AlignedFloatBuf bias;    // [out_dim]

    void build(const float* w_nk, const float* b_n, int32_t k_in, int32_t n_out) {
        in_dim = k_in;
        out_dim = n_out;
        w_i8.resize(static_cast<size_t>(n_out) * k_in);
        w_scale.resize(n_out + 8);
        w_sum_sc.resize(n_out + 8);
        bias.resize(n_out + 8);
        std::memset(w_scale.data(), 0, (n_out + 8) * sizeof(float));
        std::memset(w_sum_sc.data(), 0, (n_out + 8) * sizeof(float));
        std::memset(bias.data(), 0, (n_out + 8) * sizeof(float));

        for (int32_t o = 0; o < n_out; ++o) {
            bias.data()[o] = b_n[o];
            const float* src = w_nk + static_cast<size_t>(o) * k_in;
            float max_abs = 1e-8f;
            for (int32_t k = 0; k < k_in; ++k) {
                float a = std::fabs(src[k]);
                if (a > max_abs) max_abs = a;
            }
            float sc = max_abs / 127.0f;
            float inv_sc = 127.0f / max_abs;
            w_scale.data()[o] = sc;
            int8_t* dst = w_i8.data() + static_cast<size_t>(o) * k_in;
            int32_t s = 0;
            for (int32_t k = 0; k < k_in; ++k) {
                int32_t q = static_cast<int32_t>(std::lrintf(src[k] * inv_sc));
                q = std::clamp(q, -127, 127);
                dst[k] = static_cast<int8_t>(q);
                s += q;
            }
            w_sum_sc.data()[o] = sc * static_cast<float>(s);
        }
    }
};

// Race-free, lock-free, zero-allocation spin-wait pool tuned to 8 P-cores on i9-14900KF
class FastGemmPool {
public:
    explicit FastGemmPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
        if (n_threads_ > 1) {
            workers_.reserve(n_threads_ - 1);
            for (int t = 1; t < n_threads_; ++t) {
                workers_.emplace_back([this, t]() { worker_loop(t); });
            }
        }
    }

    ~FastGemmPool() {
        stop_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_acq_rel);
        for (auto& w : workers_) if (w.joinable()) w.detach();
    }

    template <typename Fn>
    void run(int total_tasks, Fn&& fn) {
        if (n_threads_ <= 1 || total_tasks <= 1) {
            for (int i = 0; i < total_tasks; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> lock(run_mu_);
        using FnT = std::remove_reference_t<Fn>;
        struct JobCtx {
            const FnT* fn_ptr;
            int total;
            int active;
        };
        JobCtx ctx{&fn, total_tasks, std::min(n_threads_, total_tasks)};
        auto trampoline = [](void* raw, int tid) {
            auto* c = static_cast<JobCtx*>(raw);
            if (tid >= c->active) return;
            int chunk = (c->total + c->active - 1) / c->active;
            int s = tid * chunk;
            int e = std::min(c->total, s + chunk);
            for (int i = s; i < e; ++i) (*c->fn_ptr)(i);
        };
        cur_trampoline_ = trampoline;
        cur_ctx_ = &ctx;
        done_count_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);

        trampoline(&ctx, 0);

        const int target = n_threads_ - 1;
        while (done_count_.load(std::memory_order_acquire) < target) {
            cpu_pause();
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t last_gen = 0;
        while (true) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == last_gen) {
                int spins = 0;
                while ((g = gen_.load(std::memory_order_acquire)) == last_gen) {
                    if (++spins < 2500) {
                        cpu_pause();
                    } else if (spins < 5000) {
                        std::this_thread::yield();
                    } else {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            last_gen = g;
            cur_trampoline_(cur_ctx_, tid);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    std::mutex run_mu_;
    std::vector<std::thread> workers_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_count_{0};
    std::atomic<bool> stop_{false};
    void (*cur_trampoline_)(void*, int) = nullptr;
    void* cur_ctx_ = nullptr;
};

inline FastGemmPool& get_gemm_pool() {
    // Strictly 8 P-core threads on i9-14900KF avoids E-core barrier stragglers!
    static FastGemmPool pool(std::min<int>(8, std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency()))));
    return pool;
}

static inline float fast_gelu_scalar(float x) noexcept {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
}

#if defined(__AVX2__)
static inline __m256 fast_exp_avx2(__m256 x) noexcept {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.3f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.7f));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm, 23));
    return _mm256_mul_ps(p, pow2n);
}

static inline __m256 fast_gelu_avx2(__m256 x) noexcept {
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.7071067811865475f);
    __m256 z = _mm256_mul_ps(x, inv_sqrt2);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 sign = _mm256_and_ps(z, sign_mask);
    __m256 az = _mm256_andnot_ps(sign_mask, z);
    __m256 t = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), az, _mm256_set1_ps(1.0f)));
    __m256 poly = _mm256_set1_ps(1.061405429f);
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-1.453152027f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(1.421413741f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-0.284496736f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(0.254829592f));
    __m256 e = fast_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(az, az)));
    __m256 erf_abs = _mm256_fnmadd_ps(_mm256_mul_ps(poly, t), e, _mm256_set1_ps(1.0f));
    __m256 erf_v = _mm256_or_ps(erf_abs, sign);
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), _mm256_add_ps(_mm256_set1_ps(1.0f), erf_v));
}

static inline float hsum256(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Fast horizontal sum of 4 __m256i (int32x8) accumulators -> __m128i (int32x4)
static inline __m128i hsum_4x_epi32(__m256i v0, __m256i v1, __m256i v2, __m256i v3) noexcept {
    __m256i s01 = _mm256_hadd_epi32(v0, v1); // [a0+a1, a2+a3, b0+b1, b2+b3 | a4+a5, a6+a7, b4+b5, b6+b7]
    __m256i s23 = _mm256_hadd_epi32(v2, v3); // [c0+c1, c2+c3, d0+d1, d2+d3 | c4+c5, c6+c7, d4+d5, d6+d7]
    __m256i s = _mm256_hadd_epi32(s01, s23); // [a0..3, b0..3, c0..3, d0..3 | a4..7, b4..7, c4..7, d4..7]
    return _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
}

static inline __m256i dpbusd_avx2(__m256i acc, __m256i u8, __m256i i8) noexcept {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_epi32(acc, u8, i8);
#else
    __m256i prod = _mm256_maddubs_epi16(u8, i8);
    __m256i ones = _mm256_set1_epi16(1);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(prod, ones));
#endif
}
#endif // defined(__AVX2__)

// Dynamic per-token FP32 -> UINT8 quantization (asymmetric [a_min, a_max] -> [0, 255])
static inline void quantize_rows_u8_avx2(
    const float* A, int32_t M, int32_t K,
    uint8_t* out_u8, float* out_scale, float* out_min) noexcept
{
#if defined(__AVX2__)
#if defined(__AVXVNNI__)
    static constexpr float kActQMax = 255.0f;
#else
    static constexpr float kActQMax = 127.0f; // Prevents int16 saturation in _mm256_maddubs_epi16 on non-VNNI CPUs
#endif
    for (int32_t m = 0; m < M; ++m) {
        const float* a = A + static_cast<size_t>(m) * K;
        __m256 vmin = _mm256_set1_ps(1e30f);
        __m256 vmax = _mm256_set1_ps(-1e30f);
        for (int32_t k = 0; k < K; k += 8) {
            __m256 v = _mm256_loadu_ps(a + k);
            vmin = _mm256_min_ps(vmin, v);
            vmax = _mm256_max_ps(vmax, v);
        }
        alignas(32) float tmin[8], tmax[8];
        _mm256_store_ps(tmin, vmin);
        _mm256_store_ps(tmax, vmax);
        float amin = tmin[0], amax = tmax[0];
        for (int i = 1; i < 8; ++i) {
            if (tmin[i] < amin) amin = tmin[i];
            if (tmax[i] > amax) amax = tmax[i];
        }
        float range = std::max(1e-7f, amax - amin);
        float sc = range / kActQMax;
        float inv_sc = kActQMax / range;
        out_min[m] = amin;
        out_scale[m] = sc;

        __m256 vamin = _mm256_set1_ps(amin);
        __m256 vinv = _mm256_set1_ps(inv_sc);
        __m256 vzero = _mm256_setzero_ps();
        __m256 v255 = _mm256_set1_ps(kActQMax);
        uint8_t* dst = out_u8 + static_cast<size_t>(m) * K;
        // Pack 32 floats -> 32 uint8s per iteration!
        for (int32_t k = 0; k < K; k += 32) {
            auto q8 = [&](int off) -> __m256i {
                __m256 v = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(a + k + off), vamin), vinv);
                v = _mm256_min_ps(_mm256_max_ps(v, vzero), v255);
                return _mm256_cvtps_epi32(v);
            };
            __m256i i0 = q8(0), i1 = q8(8), i2 = q8(16), i3 = q8(24);
            // packus_epi32 operates in-lane (128-bit lanes), so permute to restore sequential order!
            __m256i p01 = _mm256_packus_epi32(i0, i1); // [0..3, 8..11 | 4..7, 12..15]
            __m256i p23 = _mm256_packus_epi32(i2, i3); // [16..19, 24..27 | 20..23, 28..31]
            __m256i b = _mm256_packus_epi16(p01, p23); // [0..3,8..11,16..19,24..27 | 4..7,12..15,20..23,28..31]
            // Reorder 32-bit chunks across lanes: [0, 4, 1, 5, 2, 6, 3, 7] -> [0..3, 4..7, 8..11, 12..15, 16..19, 20..23, 24..27, 28..31]
            const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            b = _mm256_permutevar8x32_epi32(b, perm);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k), b);
        }
    }
#else
    for (int32_t m = 0; m < M; ++m) {
        const float* a = A + static_cast<size_t>(m) * K;
        float amin = 1e30f, amax = -1e30f;
        for (int32_t k = 0; k < K; ++k) {
            if (a[k] < amin) amin = a[k];
            if (a[k] > amax) amax = a[k];
        }
        float range = std::max(1e-7f, amax - amin);
        out_min[m] = amin;
        out_scale[m] = range / 255.0f;
        float inv_sc = 255.0f / range;
        uint8_t* dst = out_u8 + static_cast<size_t>(m) * K;
        for (int32_t k = 0; k < K; ++k) {
            float v = std::min(255.0f, std::max(0.0f, (a[k] - amin) * inv_sc));
            dst[k] = static_cast<uint8_t>(std::lrintf(v));
        }
    }
#endif
}

// 3x4 Register-Blocked AVX-VNNI INT8 GEMM (384 INT8 MACs per k-step! 12 YMM accumulators!)
template <bool AddResidual, bool ApplyGelu>
static inline void gemm_vnni_block(
    const uint8_t* Au8, const float* Ascale, const float* Amin,
    int32_t M, int32_t K,
    const PackedLinearI8& lin,
    float* Y, int32_t ldY,
    int32_t o_start, int32_t o_end) noexcept
{
    const int8_t* W = lin.w_i8.data();
    const float* Wsc = lin.w_scale.data();
    const float* Wsum = lin.w_sum_sc.data();
    const float* B = lin.bias.data();
#if defined(__AVX2__)

    for (int32_t o = o_start; o < o_end; o += 4) {
        const int8_t* w0 = W + static_cast<size_t>(o + 0) * K;
        const int8_t* w1 = W + static_cast<size_t>(o + 1) * K;
        const int8_t* w2 = W + static_cast<size_t>(o + 2) * K;
        const int8_t* w3 = W + static_cast<size_t>(o + 3) * K;

        const __m128 vwsc = _mm_loadu_ps(Wsc + o);
        const __m128 vwsum = _mm_loadu_ps(Wsum + o);
        const __m128 vb = _mm_loadu_ps(B + o);

        auto finish_row = [&](int32_t r, __m128i d4) {
            __m128 df = _mm_cvtepi32_ps(d4);
            __m128 vasc = _mm_set1_ps(Ascale[r]);
            __m128 vamin = _mm_set1_ps(Amin[r]);
            __m128 y = _mm_fmadd_ps(df, _mm_mul_ps(vasc, vwsc), _mm_fmadd_ps(vamin, vwsum, vb));
            if constexpr (ApplyGelu) {
                __m256 y8 = _mm256_castps128_ps256(y);
                y = _mm256_castps256_ps128(fast_gelu_avx2(y8));
            }
            float* yr = Y + static_cast<size_t>(r) * ldY + o;
            if constexpr (AddResidual) {
                y = _mm_add_ps(y, _mm_loadu_ps(yr));
            }
            _mm_storeu_ps(yr, y);
        };

        int32_t m = 0;
        for (; m + 2 < M; m += 3) {
            const uint8_t* a0 = Au8 + static_cast<size_t>(m + 0) * K;
            const uint8_t* a1 = Au8 + static_cast<size_t>(m + 1) * K;
            const uint8_t* a2 = Au8 + static_cast<size_t>(m + 2) * K;

            __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256(), c02 = _mm256_setzero_si256(), c03 = _mm256_setzero_si256();
            __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256(), c12 = _mm256_setzero_si256(), c13 = _mm256_setzero_si256();
            __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256(), c22 = _mm256_setzero_si256(), c23 = _mm256_setzero_si256();

            for (int32_t k = 0; k < K; k += 32) {
                __m256i va0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a0 + k));
                __m256i va1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a1 + k));
                __m256i va2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a2 + k));

                __m256i vw;
                vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + k));
                c00 = dpbusd_avx2(c00, va0, vw); c10 = dpbusd_avx2(c10, va1, vw); c20 = dpbusd_avx2(c20, va2, vw);
                vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + k));
                c01 = dpbusd_avx2(c01, va0, vw); c11 = dpbusd_avx2(c11, va1, vw); c21 = dpbusd_avx2(c21, va2, vw);
                vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(w2 + k));
                c02 = dpbusd_avx2(c02, va0, vw); c12 = dpbusd_avx2(c12, va1, vw); c22 = dpbusd_avx2(c22, va2, vw);
                vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + k));
                c03 = dpbusd_avx2(c03, va0, vw); c13 = dpbusd_avx2(c13, va1, vw); c23 = dpbusd_avx2(c23, va2, vw);
            }

            finish_row(m + 0, hsum_4x_epi32(c00, c01, c02, c03));
            finish_row(m + 1, hsum_4x_epi32(c10, c11, c12, c13));
            finish_row(m + 2, hsum_4x_epi32(c20, c21, c22, c23));
        }

        for (; m < M; ++m) {
            const uint8_t* am = Au8 + static_cast<size_t>(m) * K;
            __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256(), c2 = _mm256_setzero_si256(), c3 = _mm256_setzero_si256();
            for (int32_t k = 0; k < K; k += 32) {
                __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(am + k));
                c0 = dpbusd_avx2(c0, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + k)));
                c1 = dpbusd_avx2(c1, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + k)));
                c2 = dpbusd_avx2(c2, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w2 + k)));
                c3 = dpbusd_avx2(c3, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3 + k)));
            }
            finish_row(m, hsum_4x_epi32(c0, c1, c2, c3));
        }
    }
#else
    for (int32_t o = o_start; o < o_end; ++o) {
        const int8_t* wo = W + static_cast<size_t>(o) * K;
        const float wsc = Wsc[o], wsum = Wsum[o], b = B[o];
        for (int32_t m = 0; m < M; ++m) {
            const uint8_t* am = Au8 + static_cast<size_t>(m) * K;
            int32_t acc = 0;
            for (int32_t k = 0; k < K; ++k) acc += static_cast<int32_t>(am[k]) * static_cast<int32_t>(wo[k]);
            float y = static_cast<float>(acc) * (Ascale[m] * wsc) + Amin[m] * wsum + b;
            if constexpr (ApplyGelu) y = fast_gelu_scalar(y);
            float* yr = Y + static_cast<size_t>(m) * ldY + o;
            if constexpr (AddResidual) *yr += y;
            else *yr = y;
        }
    }
#endif
}

template <bool AddResidual = false, bool ApplyGelu = false>
static inline void run_linear_i8_mt(
    const uint8_t* Au8, const float* Ascale, const float* Amin,
    int32_t M, const PackedLinearI8& lin,
    float* Y, int32_t ldY, bool use_mt = true)
{
    if (M <= 0) return;
    int32_t K = lin.in_dim;
    int32_t N = lin.out_dim;
    if (!use_mt || static_cast<int64_t>(M) * K * N < 600000 || N < 64) {
        gemm_vnni_block<AddResidual, ApplyGelu>(Au8, Ascale, Amin, M, K, lin, Y, ldY, 0, N);
        return;
    }
    int32_t n_chunks = (N + 31) / 32; // 32 output cols per task
    get_gemm_pool().run(n_chunks, [&](int c) {
        int32_t o0 = c * 32;
        int32_t o1 = std::min(N, o0 + 32);
        gemm_vnni_block<AddResidual, ApplyGelu>(Au8, Ascale, Amin, M, K, lin, Y, ldY, o0, o1);
    });
}

// Exact FP32 6x16 register-blocked GEMM (for small projection & policy/value heads)
template <bool AddResidual = false, bool ApplyGelu = false>
static inline void gemm_f32_block(
    const float* A, int32_t M, int32_t K,
    const PackedLinearF32& lin,
    float* Y, int32_t ldY,
    int32_t nb0, int32_t nb_end) noexcept
{
    const int32_t N = lin.out_dim;
    const float* Wp = lin.w_pack.data();
    const float* B = lin.bias.data();

#if defined(__AVX2__)
    int32_t nb = nb0;
    for (; nb + 1 < nb_end; nb += 2) {
        const float* wp0 = Wp + static_cast<size_t>(nb) * K * 8;
        const float* wp1 = wp0 + static_cast<size_t>(K) * 8;
        const __m256 b0 = _mm256_load_ps(B + nb * 8);
        const __m256 b1 = _mm256_load_ps(B + (nb + 1) * 8);
        const int32_t col0 = nb * 8;
        const int32_t col1 = (nb + 1) * 8;
        const bool full1 = (col1 + 8 <= N);

        auto store_row = [&](int32_t r, __m256 v0, __m256 v1) {
            float* yr = Y + static_cast<size_t>(r) * ldY;
            if constexpr (AddResidual) v0 = _mm256_add_ps(v0, _mm256_loadu_ps(yr + col0));
            _mm256_storeu_ps(yr + col0, v0);
            if (full1) {
                if constexpr (AddResidual) v1 = _mm256_add_ps(v1, _mm256_loadu_ps(yr + col1));
                _mm256_storeu_ps(yr + col1, v1);
            } else {
                alignas(32) float tmp[8];
                _mm256_store_ps(tmp, v1);
                for (int32_t j = 0; col1 + j < N; ++j) {
                    if constexpr (AddResidual) yr[col1 + j] += tmp[j];
                    else yr[col1 + j] = tmp[j];
                }
            }
        };

        int32_t m = 0;
        for (; m + 5 < M; m += 6) {
            const float* a0 = A + static_cast<size_t>(m + 0) * K;
            const float* a1 = A + static_cast<size_t>(m + 1) * K;
            const float* a2 = A + static_cast<size_t>(m + 2) * K;
            const float* a3 = A + static_cast<size_t>(m + 3) * K;
            const float* a4 = A + static_cast<size_t>(m + 4) * K;
            const float* a5 = A + static_cast<size_t>(m + 5) * K;
            __m256 c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1;
            __m256 c30 = b0, c31 = b1, c40 = b0, c41 = b1, c50 = b0, c51 = b1;
            for (int32_t k = 0; k < K; ++k) {
                __m256 w0 = _mm256_load_ps(wp0 + k * 8);
                __m256 w1 = _mm256_load_ps(wp1 + k * 8);
                __m256 va;
                va = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(va, w0, c00); c01 = _mm256_fmadd_ps(va, w1, c01);
                va = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(va, w0, c10); c11 = _mm256_fmadd_ps(va, w1, c11);
                va = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(va, w0, c20); c21 = _mm256_fmadd_ps(va, w1, c21);
                va = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(va, w0, c30); c31 = _mm256_fmadd_ps(va, w1, c31);
                va = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(va, w0, c40); c41 = _mm256_fmadd_ps(va, w1, c41);
                va = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(va, w0, c50); c51 = _mm256_fmadd_ps(va, w1, c51);
            }
            if constexpr (ApplyGelu) {
                c00 = fast_gelu_avx2(c00); c01 = fast_gelu_avx2(c01);
                c10 = fast_gelu_avx2(c10); c11 = fast_gelu_avx2(c11);
                c20 = fast_gelu_avx2(c20); c21 = fast_gelu_avx2(c21);
                c30 = fast_gelu_avx2(c30); c31 = fast_gelu_avx2(c31);
                c40 = fast_gelu_avx2(c40); c41 = fast_gelu_avx2(c41);
                c50 = fast_gelu_avx2(c50); c51 = fast_gelu_avx2(c51);
            }
            store_row(m + 0, c00, c01); store_row(m + 1, c10, c11); store_row(m + 2, c20, c21);
            store_row(m + 3, c30, c31); store_row(m + 4, c40, c41); store_row(m + 5, c50, c51);
        }
        for (; m < M; ++m) {
            const float* am = A + static_cast<size_t>(m) * K;
            __m256 c0 = b0, c1 = b1;
            for (int32_t k = 0; k < K; ++k) {
                __m256 va = _mm256_broadcast_ss(am + k);
                c0 = _mm256_fmadd_ps(va, _mm256_load_ps(wp0 + k * 8), c0);
                c1 = _mm256_fmadd_ps(va, _mm256_load_ps(wp1 + k * 8), c1);
            }
            if constexpr (ApplyGelu) { c0 = fast_gelu_avx2(c0); c1 = fast_gelu_avx2(c1); }
            store_row(m, c0, c1);
        }
    }
    for (; nb < nb_end; ++nb) {
        const float* wp0 = Wp + static_cast<size_t>(nb) * K * 8;
        const __m256 b0 = _mm256_load_ps(B + nb * 8);
        const int32_t col0 = nb * 8;
        const bool full0 = (col0 + 8 <= N);
        for (int32_t m = 0; m < M; ++m) {
            const float* am = A + static_cast<size_t>(m) * K;
            __m256 c0 = b0;
            for (int32_t k = 0; k < K; ++k) c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(am + k), _mm256_load_ps(wp0 + k * 8), c0);
            if constexpr (ApplyGelu) c0 = fast_gelu_avx2(c0);
            float* ym = Y + static_cast<size_t>(m) * ldY;
            if (full0) {
                if constexpr (AddResidual) c0 = _mm256_add_ps(c0, _mm256_loadu_ps(ym + col0));
                _mm256_storeu_ps(ym + col0, c0);
            } else {
                alignas(32) float tmp[8];
                _mm256_store_ps(tmp, c0);
                for (int32_t j = 0; col0 + j < N; ++j) {
                    if constexpr (AddResidual) ym[col0 + j] += tmp[j];
                    else ym[col0 + j] = tmp[j];
                }
            }
        }
    }
#else
    for (int32_t nb = nb0; nb < nb_end; ++nb) {
        const float* wp0 = Wp + static_cast<size_t>(nb) * K * 8;
        const int32_t col0 = nb * 8;
        const int32_t jlim = std::min<int32_t>(8, N - col0);
        for (int32_t m = 0; m < M; ++m) {
            const float* am = A + static_cast<size_t>(m) * K;
            float acc[8];
            for (int32_t j = 0; j < jlim; ++j) acc[j] = B[col0 + j];
            for (int32_t k = 0; k < K; ++k) {
                float a = am[k];
                const float* wk = wp0 + k * 8;
                for (int32_t j = 0; j < jlim; ++j) acc[j] += a * wk[j];
            }
            float* ym = Y + static_cast<size_t>(m) * ldY + col0;
            for (int32_t j = 0; j < jlim; ++j) {
                float v = acc[j];
                if constexpr (ApplyGelu) v = fast_gelu_scalar(v);
                if constexpr (AddResidual) ym[j] += v;
                else ym[j] = v;
            }
        }
    }
#endif
}

template <bool AddResidual = false, bool ApplyGelu = false>
static inline void run_linear_f32_mt(
    const float* A, int32_t M, const PackedLinearF32& lin,
    float* Y, int32_t ldY, bool use_mt = true)
{
    if (M <= 0) return;
    int32_t K = lin.in_dim;
    int32_t n_blocks = lin.n_blocks;
    if (!use_mt || static_cast<int64_t>(M) * K * lin.out_dim < 500000 || n_blocks < 8) {
        gemm_f32_block<AddResidual, ApplyGelu>(A, M, K, lin, Y, ldY, 0, n_blocks);
        return;
    }
    int32_t n_chunks = (n_blocks + 3) / 4;
    get_gemm_pool().run(n_chunks, [&](int c) {
        int32_t nb0 = c * 4;
        int32_t nb1 = std::min(n_blocks, nb0 + 4);
        gemm_f32_block<AddResidual, ApplyGelu>(A, M, K, lin, Y, ldY, nb0, nb1);
    });
}

static inline void layernorm_batch_avx2(
    const float* X, int32_t M, int32_t D,
    const float* W, const float* B,
    float* Y) noexcept
{
    const float inv_d = 1.0f / static_cast<float>(D);
    for (int32_t m = 0; m < M; ++m) {
        const float* x = X + static_cast<size_t>(m) * D;
        float* y = Y + static_cast<size_t>(m) * D;
#if defined(__AVX2__)
        __m256 vsum = _mm256_setzero_ps();
        int32_t i = 0;
        for (; i + 7 < D; i += 8) vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
        float mean = hsum256(vsum);
        for (; i < D; ++i) mean += x[i];
        mean *= inv_d;

        __m256 vmean = _mm256_set1_ps(mean);
        __m256 vvar = _mm256_setzero_ps();
        for (i = 0; i + 7 < D; i += 8) {
            __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
            vvar = _mm256_fmadd_ps(d, d, vvar);
        }
        float var = hsum256(vvar);
        for (; i < D; ++i) { float d = x[i] - mean; var += d * d; }
        float inv_std = 1.0f / std::sqrt(var * inv_d + 1e-5f);
        __m256 vis = _mm256_set1_ps(inv_std);
        for (i = 0; i + 7 < D; i += 8) {
            __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vis);
            __m256 r = _mm256_fmadd_ps(d, _mm256_loadu_ps(W + i), _mm256_loadu_ps(B + i));
            _mm256_storeu_ps(y + i, r);
        }
        for (; i < D; ++i) y[i] = (x[i] - mean) * inv_std * W[i] + B[i];
#else
        float mean = 0.0f;
        for (int32_t i = 0; i < D; ++i) mean += x[i];
        mean *= inv_d;
        float var = 0.0f;
        for (int32_t i = 0; i < D; ++i) { float d = x[i] - mean; var += d * d; }
        float inv_std = 1.0f / std::sqrt(var * inv_d + 1e-5f);
        for (int32_t i = 0; i < D; ++i) y[i] = (x[i] - mean) * inv_std * W[i] + B[i];
#endif
    }
}

static inline float dot_avx2(const float* a, const float* b, int32_t n) noexcept {
#if defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 15 < n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    for (; i + 7 < n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float res = hsum256(s0);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
#else
    float res = 0.0f;
    for (int32_t i = 0; i < n; ++i) res += a[i] * b[i];
    return res;
#endif
}

struct CombatNetLayer {
    std::vector<float> norm1_w, norm1_b;
    PackedLinearI8 in_proj;
    PackedLinearI8 out_proj;
    std::vector<float> norm2_w, norm2_b;
    PackedLinearI8 lin1;
    PackedLinearI8 lin2;
};

struct CombatNetScratch {
    int32_t max_batch = 0;
    AlignedFloatBuf hand_in, enemy_in;
    AlignedFloatBuf global_out, hand_out, enemy_out;
    AlignedFloatBuf seq, norm_buf, qkv, attn_out, ff_mid;
    AlignedU8Buf q_u8;        // [B*17, 4*D] dynamically quantized uint8 activations
    AlignedFloatBuf q_scale;  // [B*17]
    AlignedFloatBuf q_min;    // [B*17]

    AlignedFloatBuf cls_buf, active_h, active_e;
    AlignedFloatBuf hq, hunary, ek, k_self, end_out, extra_out, val_mid;

    // v2.2 scratch buffers (relic gate, pile bag encoder, post-encoder cross-attn, hand choice head)
    AlignedFloatBuf relic_in, relic_mid, relic_out;
    AlignedFloatBuf draw_pool, disc_pool, draw_tok, disc_tok;
    AlignedFloatBuf pile_kv_in, pile_k, pile_v;
    AlignedFloatBuf pile_q_in, pile_q, pile_ao, pile_xout;
    AlignedFloatBuf choice_in, choice_mid, choice_out;

    std::vector<int32_t> leaf_tok_off, leaf_tok_cnt, leaf_h_cnt, leaf_e_cnt, h_slot_idx, e_slot_idx;
    std::vector<int32_t> relic_batch_idx;
    std::vector<uint8_t> has_draw, has_disc;
    std::vector<int32_t> draw_row, disc_row, draw_kv_idx, disc_kv_idx;
    std::vector<int32_t> leaf_q_off, leaf_xattn_off;
    std::vector<int32_t> ch_batch_idx, ch_slot_idx;

    void ensure(int32_t B, int32_t D) {
        if (B <= max_batch) return;
        max_batch = B;
        int32_t max_toks = B * 17;
        hand_in.resize(static_cast<size_t>(B) * 10 * 80);
        enemy_in.resize(static_cast<size_t>(B) * 6 * 80);
        global_out.resize(static_cast<size_t>(B) * D);
        hand_out.resize(static_cast<size_t>(B) * 10 * D);
        enemy_out.resize(static_cast<size_t>(B) * 6 * D);

        seq.resize(static_cast<size_t>(max_toks) * D);
        norm_buf.resize(static_cast<size_t>(max_toks) * D);
        qkv.resize(static_cast<size_t>(max_toks) * 3 * D);
        attn_out.resize(static_cast<size_t>(max_toks) * D);
        ff_mid.resize(static_cast<size_t>(max_toks) * 4 * D);
        q_u8.resize(static_cast<size_t>(max_toks) * 4 * D);
        q_scale.resize(max_toks);
        q_min.resize(max_toks);

        cls_buf.resize(static_cast<size_t>(B) * D);
        active_h.resize(static_cast<size_t>(B) * 10 * D);
        active_e.resize(static_cast<size_t>(B) * 6 * D);
        hq.resize(static_cast<size_t>(B) * 10 * D);
        hunary.resize(static_cast<size_t>(B) * 10);
        ek.resize(static_cast<size_t>(B) * 6 * D);
        k_self.resize(static_cast<size_t>(B) * D);
        end_out.resize(B);
        extra_out.resize(static_cast<size_t>(B) * 39);
        val_mid.resize(static_cast<size_t>(B) * D);

        relic_in.resize(static_cast<size_t>(B) * 32);
        relic_mid.resize(static_cast<size_t>(B) * 128);
        relic_out.resize(static_cast<size_t>(B) * D);
        draw_pool.resize(static_cast<size_t>(B) * 256);
        disc_pool.resize(static_cast<size_t>(B) * 256);
        draw_tok.resize(static_cast<size_t>(B) * D);
        disc_tok.resize(static_cast<size_t>(B) * D);
        pile_kv_in.resize(static_cast<size_t>(B) * 2 * D);
        pile_k.resize(static_cast<size_t>(B) * 2 * D);
        pile_v.resize(static_cast<size_t>(B) * 2 * D);
        pile_q_in.resize(static_cast<size_t>(max_toks) * D);
        pile_q.resize(static_cast<size_t>(max_toks) * D);
        pile_ao.resize(static_cast<size_t>(max_toks) * D);
        pile_xout.resize(static_cast<size_t>(max_toks) * D);
        choice_in.resize(static_cast<size_t>(B) * 10 * 2 * D);
        choice_mid.resize(static_cast<size_t>(B) * 10 * D);
        choice_out.resize(static_cast<size_t>(B) * 10 * 2);

        leaf_tok_off.resize(B + 1);
        leaf_tok_cnt.resize(B);
        leaf_h_cnt.resize(B);
        leaf_e_cnt.resize(B);
        h_slot_idx.resize(static_cast<size_t>(B) * 10);
        e_slot_idx.resize(static_cast<size_t>(B) * 6);
        relic_batch_idx.resize(B);
        has_draw.resize(B);
        has_disc.resize(B);
        draw_row.resize(B);
        disc_row.resize(B);
        draw_kv_idx.resize(B);
        disc_kv_idx.resize(B);
        leaf_q_off.resize(B);
        leaf_xattn_off.resize(B);
        ch_batch_idx.resize(static_cast<size_t>(B) * 10);
        ch_slot_idx.resize(static_cast<size_t>(B) * 10);
    }
};

struct CombatNet {
    int32_t version = 1;
    int32_t d_model = 256;
    int32_t nhead = 8;
    int32_t head_dim = 32;
    int32_t ff_dim = 1024;
    int32_t num_layers = 4;
    int32_t num_cards = 0;
    int32_t num_monsters = 0;

    std::vector<float> card_emb, mon_emb, type_emb;
    PackedLinearF32 hand_proj, enemy_proj, global_proj;

    std::vector<CombatNetLayer> layers;
    std::vector<float> norm_w, norm_b;
    PackedLinearF32 end_head, hand_q, enemy_k, hand_unary, extra_head, val0, val2;

    // v2.2 extensions (version == 22)
    int32_t static_card_f = 14;
    int32_t relic_obs_dim = 32;
    int32_t pile_emb_dim = 32;
    PackedLinearF32 relic_proj0, relic_proj2;
    float relic_gate_tanh = 0.0f;

    // Precomputed exact FP32 LUT: pile_card_lut[(cid * 2 + upg) * 128 + j] = GELU(pile_card_proj([emb, upg, meta]))
    AlignedFloatBuf pile_card_lut;
    PackedLinearF32 draw_tok_proj, disc_tok_proj;
    std::vector<float> draw_tok_ln_w, draw_tok_ln_b;
    std::vector<float> disc_tok_ln_w, disc_tok_ln_b;
    std::vector<float> pile_type_emb;

    std::vector<float> pile_q_norm_w, pile_q_norm_b;
    PackedLinearI8  pile_xattn_q;
    PackedLinearF32 pile_xattn_k, pile_xattn_v;
    PackedLinearI8  pile_xattn_out;
    float pile_gate_tanh[3] = {0.0f, 0.0f, 0.0f};

    PackedLinearF32 choice_hand_0, choice_hand_2;

    bool loaded = false;

    static bool read_tensor(FILE* fp, std::vector<float>& out) {
        uint32_t n = 0;
        if (std::fread(&n, 4, 1, fp) != 1) return false;
        out.resize(n);
        if (n > 0 && std::fread(out.data(), 4, n, fp) != n) return false;
        return true;
    }

    static inline float exact_gelu_scalar(float x) noexcept {
        return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
    }

    bool load_bin(const char* path) {
        FILE* fp = fopen_utf8(path, "rb");
        if (!fp) return false;
        char magic[4] = {};
        uint32_t hdr[6] = {};
        bool magic_ok = (std::fread(magic, 1, 4, fp) == 4) &&
                        magic[0] == 'S' && magic[1] == 'T' && magic[2] == 'S' &&
                        (magic[3] == '2' || magic[3] == 'N');
        bool ok = magic_ok && (std::fread(hdr, 4, 6, fp) == 6) && (hdr[0] == 1 || hdr[0] == 22);
        if (!ok) { std::fclose(fp); return false; }

        version = static_cast<int32_t>(hdr[0]);
        d_model = static_cast<int32_t>(hdr[1]);
        nhead = static_cast<int32_t>(hdr[2]);
        num_layers = static_cast<int32_t>(hdr[3]);
        num_cards = static_cast<int32_t>(hdr[4]);
        num_monsters = static_cast<int32_t>(hdr[5]);
        head_dim = d_model / nhead;
        ff_dim = d_model * 4;

        std::vector<float> w, b;
        auto load_f32 = [&](PackedLinearF32& dst, int32_t k_in, int32_t n_out) -> bool {
            if (!read_tensor(fp, w) || !read_tensor(fp, b)) return false;
            dst.build(w.data(), b.data(), k_in, n_out);
            return true;
        };
        auto load_f32_nobias = [&](PackedLinearF32& dst, int32_t k_in, int32_t n_out) -> bool {
            if (!read_tensor(fp, w)) return false;
            dst.build(w.data(), nullptr, k_in, n_out);
            return true;
        };
        auto load_i8 = [&](PackedLinearI8& dst, int32_t k_in, int32_t n_out) -> bool {
            if (!read_tensor(fp, w) || !read_tensor(fp, b)) return false;
            dst.build(w.data(), b.data(), k_in, n_out);
            return true;
        };

        ok = read_tensor(fp, card_emb) && read_tensor(fp, mon_emb) &&
             load_f32(hand_proj, 80, d_model) &&
             load_f32(enemy_proj, 80, d_model) &&
             load_f32(global_proj, 64, d_model) &&
             read_tensor(fp, type_emb);
        if (!ok) { std::fclose(fp); return false; }

        layers.resize(num_layers);
        for (int i = 0; i < num_layers; ++i) {
            auto& L = layers[i];
            ok = read_tensor(fp, L.norm1_w) && read_tensor(fp, L.norm1_b) &&
                 load_i8(L.in_proj, d_model, 3 * d_model) &&
                 load_i8(L.out_proj, d_model, d_model) &&
                 read_tensor(fp, L.norm2_w) && read_tensor(fp, L.norm2_b) &&
                 load_i8(L.lin1, d_model, ff_dim) &&
                 load_i8(L.lin2, ff_dim, d_model);
            if (!ok) { std::fclose(fp); return false; }
        }

        ok = read_tensor(fp, norm_w) && read_tensor(fp, norm_b) &&
             load_f32(end_head, d_model, 1) &&
             load_f32(hand_q, d_model, d_model) &&
             load_f32(enemy_k, d_model, d_model) &&
             load_f32(hand_unary, d_model, 1) &&
             load_f32(extra_head, d_model, 39) &&
             load_f32(val0, d_model, d_model) &&
             load_f32(val2, d_model, 1);
        if (!ok) { std::fclose(fp); return false; }

        if (version == 22) {
            uint32_t v22_hdr[3] = {};
            if (std::fread(v22_hdr, 4, 3, fp) != 3) { std::fclose(fp); return false; }
            static_card_f = static_cast<int32_t>(v22_hdr[0]);
            relic_obs_dim = static_cast<int32_t>(v22_hdr[1]);
            pile_emb_dim  = static_cast<int32_t>(v22_hdr[2]);
            if (static_card_f != 14 || relic_obs_dim != 32 || pile_emb_dim != 32) {
                std::fclose(fp);
                return false;
            }

            std::vector<float> rg, sc_meta, pc_emb, pc_w, pc_b, xw, xb, pg;
            ok = load_f32_nobias(relic_proj0, relic_obs_dim, 128) &&
                 load_f32_nobias(relic_proj2, 128, d_model) &&
                 read_tensor(fp, rg) && rg.size() == 1 &&
                 read_tensor(fp, sc_meta) &&
                 read_tensor(fp, pc_emb) &&
                 read_tensor(fp, pc_w) && read_tensor(fp, pc_b) &&
                 load_f32(draw_tok_proj, 256, d_model) &&
                 read_tensor(fp, draw_tok_ln_w) && read_tensor(fp, draw_tok_ln_b) &&
                 load_f32(disc_tok_proj, 256, d_model) &&
                 read_tensor(fp, disc_tok_ln_w) && read_tensor(fp, disc_tok_ln_b) &&
                 read_tensor(fp, pile_type_emb) &&
                 read_tensor(fp, pile_q_norm_w) && read_tensor(fp, pile_q_norm_b) &&
                 read_tensor(fp, xw) && read_tensor(fp, xb) &&
                 load_i8(pile_xattn_out, d_model, d_model) &&
                 read_tensor(fp, pg) && pg.size() == 3 &&
                 load_f32(choice_hand_0, 2 * d_model, d_model) &&
                 load_f32(choice_hand_2, d_model, 2);
            if (!ok) { std::fclose(fp); return false; }

            relic_gate_tanh = std::tanh(rg[0]);
            for (int k = 0; k < 3; ++k) pile_gate_tanh[k] = std::tanh(pg[k]);

            // Split pile_xattn in_proj [3*D, D] -> Q (INT8), K (FP32), V (FP32)
            const size_t dd = static_cast<size_t>(d_model) * d_model;
            pile_xattn_q.build(xw.data(),          xb.data(),              d_model, d_model);
            pile_xattn_k.build(xw.data() + dd,     xb.data() + d_model,    d_model, d_model);
            pile_xattn_v.build(xw.data() + 2 * dd, xb.data() + 2 * d_model, d_model, d_model);

            // Precompute exact FP32 LUT for pile_card_proj(cat([pile_card_emb, upg, static_card_meta])) -> GELU (128-dim)
            // Completely eliminates per-card GEMMs during pile bag encoding with ZERO approximation error!
            const int32_t in_dim_p = pile_emb_dim + 1 + static_card_f; // 47
            pile_card_lut.resize(static_cast<size_t>(num_cards) * 2 * 128);
            float in47[47];
            for (int32_t cid = 0; cid < num_cards; ++cid) {
                std::memcpy(in47, pc_emb.data() + static_cast<size_t>(cid) * pile_emb_dim, pile_emb_dim * sizeof(float));
                std::memcpy(in47 + pile_emb_dim + 1, sc_meta.data() + static_cast<size_t>(cid) * static_card_f, static_card_f * sizeof(float));
                for (int32_t upg = 0; upg < 2; ++upg) {
                    in47[pile_emb_dim] = static_cast<float>(upg);
                    float* dst = pile_card_lut.data() + static_cast<size_t>(cid * 2 + upg) * 128;
                    for (int32_t o = 0; o < 128; ++o) {
                        const float* row = pc_w.data() + static_cast<size_t>(o) * in_dim_p;
                        float s = pc_b[o];
                        for (int32_t k = 0; k < in_dim_p; ++k) s += row[k] * in47[k];
                        dst[o] = exact_gelu_scalar(s);
                    }
                }
            }
        }

        std::fclose(fp);
        loaded = ok;
        return ok;
    }

    void forward_batch(
        int32_t B,
        const int32_t* hand_ids, const float* hand_feats,
        const int32_t* enemy_ids, const float* enemy_feats,
        const float* globals,
        float* out_logits, float* out_values,
        CombatNetScratch& sc,
        bool use_mt = true,
        const int32_t* draw_ids = nullptr, const uint8_t* draw_upg = nullptr,
        const int32_t* disc_ids = nullptr, const uint8_t* disc_upg = nullptr,
        const float* relic_obs = nullptr,
        int32_t max_pile_obs = 32) const
    {
        if (B <= 0 || !loaded) return;
        const int32_t D = d_model;
        sc.ensure(B, D);

        // 1. Compact active tokens across all B leaves
        int32_t n_act_h = 0, n_act_e = 0, total_toks = 0;
        for (int32_t b = 0; b < B; ++b) {
            sc.leaf_tok_off[b] = total_toks;
            int32_t cnt = 1;
            int32_t hc = 0, ec = 0;
            const int32_t* hid = hand_ids + b * 10;
            const float* hf = hand_feats + b * 160;
            for (int32_t i = 0; i < 10; ++i) {
                if (hf[i * 16] >= 0.5f) {
                    int32_t cid = std::clamp<int32_t>(hid[i], 0, num_cards - 1);
                    float* dst = sc.hand_in.data() + static_cast<size_t>(n_act_h) * 80;
                    std::memcpy(dst, card_emb.data() + static_cast<size_t>(cid) * 64, 64 * sizeof(float));
                    std::memcpy(dst + 64, hf + i * 16, 16 * sizeof(float));
                    sc.h_slot_idx[b * 10 + i] = n_act_h++;
                    hc++;
                    cnt++;
                } else {
                    sc.h_slot_idx[b * 10 + i] = -1;
                }
            }
            const int32_t* eid = enemy_ids + b * 6;
            const float* ef = enemy_feats + b * 96;
            for (int32_t t = 0; t < 6; ++t) {
                if (ef[t * 16] >= 0.5f) {
                    int32_t mid = std::clamp<int32_t>(eid[t], 0, num_monsters - 1);
                    float* dst = sc.enemy_in.data() + static_cast<size_t>(n_act_e) * 80;
                    std::memcpy(dst, mon_emb.data() + static_cast<size_t>(mid) * 64, 64 * sizeof(float));
                    std::memcpy(dst + 64, ef + t * 16, 16 * sizeof(float));
                    sc.e_slot_idx[b * 6 + t] = n_act_e++;
                    ec++;
                    cnt++;
                } else {
                    sc.e_slot_idx[b * 6 + t] = -1;
                }
            }
            sc.leaf_h_cnt[b] = hc;
            sc.leaf_e_cnt[b] = ec;
            sc.leaf_tok_cnt[b] = cnt;
            total_toks += cnt;
        }
        sc.leaf_tok_off[B] = total_toks;

        // 2. Exact FP32 token projections
        run_linear_f32_mt<false, false>(globals, B, global_proj, sc.global_out.data(), D, false);
        if (n_act_h > 0) run_linear_f32_mt<false, false>(sc.hand_in.data(), n_act_h, hand_proj, sc.hand_out.data(), D, use_mt);
        if (n_act_e > 0) run_linear_f32_mt<false, false>(sc.enemy_in.data(), n_act_e, enemy_proj, sc.enemy_out.data(), D, false);

        // 2b. v2.2 Zero-Init Bias-Free Relic Residual Gate on g_tok (skipped identically when relic_obs == 0!)
        if (version >= 22 && relic_obs != nullptr && std::fabs(relic_gate_tanh) > 1e-8f) {
            int32_t n_rel = 0;
            for (int32_t b = 0; b < B; ++b) {
                const float* ro = relic_obs + static_cast<size_t>(b) * 32;
                bool any_nz = false;
                for (int32_t k = 0; k < 32; ++k) {
                    if (ro[k] != 0.0f) { any_nz = true; break; }
                }
                if (any_nz) {
                    std::memcpy(sc.relic_in.data() + static_cast<size_t>(n_rel) * 32, ro, 32 * sizeof(float));
                    sc.relic_batch_idx[n_rel++] = b;
                }
            }
            if (n_rel > 0) {
                run_linear_f32_mt<false, true>(sc.relic_in.data(), n_rel, relic_proj0, sc.relic_mid.data(), 128, false);
                run_linear_f32_mt<false, false>(sc.relic_mid.data(), n_rel, relic_proj2, sc.relic_out.data(), D, false);
#if defined(__AVX2__)
                const __m256 vrg = _mm256_set1_ps(relic_gate_tanh);
                for (int32_t r = 0; r < n_rel; ++r) {
                    float* dst = sc.global_out.data() + static_cast<size_t>(sc.relic_batch_idx[r]) * D;
                    const float* src = sc.relic_out.data() + static_cast<size_t>(r) * D;
                    for (int32_t k = 0; k < D; k += 8) {
                        _mm256_storeu_ps(dst + k, _mm256_fmadd_ps(vrg, _mm256_loadu_ps(src + k), _mm256_loadu_ps(dst + k)));
                    }
                }
#else
                for (int32_t r = 0; r < n_rel; ++r) {
                    float* dst = sc.global_out.data() + static_cast<size_t>(sc.relic_batch_idx[r]) * D;
                    const float* src = sc.relic_out.data() + static_cast<size_t>(r) * D;
                    for (int32_t k = 0; k < D; ++k) dst[k] += relic_gate_tanh * src[k];
                }
#endif
            }
        }

        const float* te_h = type_emb.data();
        const float* te_e = type_emb.data() + D;
        const float* te_g = type_emb.data() + 2 * D;
        for (int32_t b = 0; b < B; ++b) {
            int32_t pos = sc.leaf_tok_off[b];
            auto copy_add = [&](float* dst, const float* src, const float* te) {
#if defined(__AVX2__)
                for (int32_t k = 0; k < D; k += 8) {
                    _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(src + k), _mm256_loadu_ps(te + k)));
                }
#else
                for (int32_t k = 0; k < D; ++k) dst[k] = src[k] + te[k];
#endif
            };
            copy_add(sc.seq.data() + static_cast<size_t>(pos++) * D, sc.global_out.data() + static_cast<size_t>(b) * D, te_g);
            for (int32_t i = 0; i < 10; ++i) {
                int32_t hi = sc.h_slot_idx[b * 10 + i];
                if (hi >= 0) copy_add(sc.seq.data() + static_cast<size_t>(pos++) * D, sc.hand_out.data() + static_cast<size_t>(hi) * D, te_h);
            }
            for (int32_t t = 0; t < 6; ++t) {
                int32_t ei = sc.e_slot_idx[b * 6 + t];
                if (ei >= 0) copy_add(sc.seq.data() + static_cast<size_t>(pos++) * D, sc.enemy_out.data() + static_cast<size_t>(ei) * D, te_e);
            }
        }

        // 3. Hardware AVX-VNNI INT8 Transformer Layers (96% of FLOPs at 4x throughput, 3.3MB fits in L2!)
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (int32_t li = 0; li < num_layers; ++li) {
            const auto& L = layers[li];

            layernorm_batch_avx2(sc.seq.data(), total_toks, D, L.norm1_w.data(), L.norm1_b.data(), sc.norm_buf.data());
            quantize_rows_u8_avx2(sc.norm_buf.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
            run_linear_i8_mt<false, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, L.in_proj, sc.qkv.data(), 3 * D, use_mt);

            auto run_attn_leaf = [&](int32_t b) {
                const int32_t off = sc.leaf_tok_off[b];
                const int32_t S = sc.leaf_tok_cnt[b];
                const float* qkv_b = sc.qkv.data() + static_cast<size_t>(off) * 3 * D;
                float* ao_b = sc.attn_out.data() + static_cast<size_t>(off) * D;
                float scores[17];

                for (int32_t h = 0; h < nhead; ++h) {
                    const int32_t ho = h * head_dim;
                    for (int32_t qi = 0; qi < S; ++qi) {
                        const float* q = qkv_b + static_cast<size_t>(qi) * 3 * D + ho;
                        float max_s = -1e30f;
                        for (int32_t ki = 0; ki < S; ++ki) {
                            const float* k = qkv_b + static_cast<size_t>(ki) * 3 * D + D + ho;
                            float s = dot_avx2(q, k, head_dim) * attn_scale;
                            scores[ki] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_e = 0.0f;
                        for (int32_t ki = 0; ki < S; ++ki) {
                            float e = std::exp(scores[ki] - max_s);
                            scores[ki] = e;
                            sum_e += e;
                        }
                        const float inv_s = 1.0f / sum_e;
                        float* dst = ao_b + static_cast<size_t>(qi) * D + ho;
#if defined(__AVX2__)
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        for (int32_t ki = 0; ki < S; ++ki) {
                            __m256 w = _mm256_set1_ps(scores[ki] * inv_s);
                            const float* v = qkv_b + static_cast<size_t>(ki) * 3 * D + 2 * D + ho;
                            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 0), a0);
                            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 8), a1);
                            a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 16), a2);
                            a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(v + 24), a3);
                        }
                        _mm256_storeu_ps(dst + 0, a0);
                        _mm256_storeu_ps(dst + 8, a1);
                        _mm256_storeu_ps(dst + 16, a2);
                        _mm256_storeu_ps(dst + 24, a3);
#else
                        for (int32_t j = 0; j < head_dim; ++j) dst[j] = 0.0f;
                        for (int32_t ki = 0; ki < S; ++ki) {
                            float w = scores[ki] * inv_s;
                            const float* v = qkv_b + static_cast<size_t>(ki) * 3 * D + 2 * D + ho;
                            for (int32_t j = 0; j < head_dim; ++j) dst[j] += w * v[j];
                        }
#endif
                    }
                }
            };
            if (use_mt && B >= 4) get_gemm_pool().run(B, run_attn_leaf);
            else for (int32_t b = 0; b < B; ++b) run_attn_leaf(b);

            quantize_rows_u8_avx2(sc.attn_out.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
            run_linear_i8_mt<true, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, L.out_proj, sc.seq.data(), D, use_mt);

            layernorm_batch_avx2(sc.seq.data(), total_toks, D, L.norm2_w.data(), L.norm2_b.data(), sc.norm_buf.data());
            quantize_rows_u8_avx2(sc.norm_buf.data(), total_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
            run_linear_i8_mt<false, true>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, L.lin1, sc.ff_mid.data(), ff_dim, use_mt);

            quantize_rows_u8_avx2(sc.ff_mid.data(), total_toks, ff_dim, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
            run_linear_i8_mt<true, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), total_toks, L.lin2, sc.seq.data(), D, use_mt);
        }

        // 3b. v2.2 Decoupled Pile Bag Encoder + Post-Encoder Residual Gated Cross-Attention
        if (version >= 22 && (draw_ids != nullptr || disc_ids != nullptr) && max_pile_obs > 0) {
            const float* lut = pile_card_lut.data();
            auto pool_pile_bag = [&](const int32_t* ids, const uint8_t* upgs, float* dst256) -> bool {
                int32_t cnt = 0;
                float* mean_dst = dst256;
                float* max_dst = dst256 + 128;
#if defined(__AVX2__)
                const __m256 vzero = _mm256_setzero_ps();
                const __m256 vneg = _mm256_set1_ps(-1e4f);
                for (int32_t j = 0; j < 128; j += 8) {
                    _mm256_storeu_ps(mean_dst + j, vzero);
                    _mm256_storeu_ps(max_dst + j, vneg);
                }
                for (int32_t p = 0; p < max_pile_obs; ++p) {
                    int32_t cid = ids[p];
                    if (cid <= 0) continue;
                    if (cid >= num_cards) cid = num_cards - 1;
                    int32_t u = (upgs && upgs[p] != 0) ? 1 : 0;
                    const float* x = lut + static_cast<size_t>(cid * 2 + u) * 128;
                    for (int32_t j = 0; j < 128; j += 8) {
                        __m256 vx = _mm256_load_ps(x + j);
                        _mm256_storeu_ps(mean_dst + j, _mm256_add_ps(_mm256_loadu_ps(mean_dst + j), vx));
                        _mm256_storeu_ps(max_dst + j, _mm256_max_ps(_mm256_loadu_ps(max_dst + j), vx));
                    }
                    cnt++;
                }
                if (cnt == 0) return false;
                const __m256 vinv = _mm256_set1_ps(1.0f / static_cast<float>(cnt));
                for (int32_t j = 0; j < 128; j += 8) {
                    _mm256_storeu_ps(mean_dst + j, _mm256_mul_ps(_mm256_loadu_ps(mean_dst + j), vinv));
                }
#else
                for (int32_t j = 0; j < 128; ++j) { mean_dst[j] = 0.0f; max_dst[j] = -1e4f; }
                for (int32_t p = 0; p < max_pile_obs; ++p) {
                    int32_t cid = ids[p];
                    if (cid <= 0) continue;
                    if (cid >= num_cards) cid = num_cards - 1;
                    int32_t u = (upgs && upgs[p] != 0) ? 1 : 0;
                    const float* x = lut + static_cast<size_t>(cid * 2 + u) * 128;
                    for (int32_t j = 0; j < 128; ++j) {
                        mean_dst[j] += x[j];
                        if (x[j] > max_dst[j]) max_dst[j] = x[j];
                    }
                    cnt++;
                }
                if (cnt == 0) return false;
                float inv = 1.0f / static_cast<float>(cnt);
                for (int32_t j = 0; j < 128; ++j) mean_dst[j] *= inv;
#endif
                return true;
            };

            int32_t n_draw = 0, n_disc = 0;
            for (int32_t b = 0; b < B; ++b) {
                sc.has_draw[b] = 0;
                sc.draw_row[b] = -1;
                if (draw_ids) {
                    if (pool_pile_bag(draw_ids + static_cast<size_t>(b) * max_pile_obs,
                                      draw_upg ? (draw_upg + static_cast<size_t>(b) * max_pile_obs) : nullptr,
                                      sc.draw_pool.data() + static_cast<size_t>(n_draw) * 256)) {
                        sc.has_draw[b] = 1;
                        sc.draw_row[b] = n_draw++;
                    }
                }
                sc.has_disc[b] = 0;
                sc.disc_row[b] = -1;
                if (disc_ids) {
                    if (pool_pile_bag(disc_ids + static_cast<size_t>(b) * max_pile_obs,
                                      disc_upg ? (disc_upg + static_cast<size_t>(b) * max_pile_obs) : nullptr,
                                      sc.disc_pool.data() + static_cast<size_t>(n_disc) * 256)) {
                        sc.has_disc[b] = 1;
                        sc.disc_row[b] = n_disc++;
                    }
                }
            }

            if (n_draw + n_disc > 0) {
                if (n_draw > 0) {
                    run_linear_f32_mt<false, false>(sc.draw_pool.data(), n_draw, draw_tok_proj, sc.draw_tok.data(), D, false);
                    layernorm_batch_avx2(sc.draw_tok.data(), n_draw, D, draw_tok_ln_w.data(), draw_tok_ln_b.data(), sc.draw_tok.data());
                    const float* pte0 = pile_type_emb.data();
                    for (int32_t r = 0; r < n_draw; ++r) {
                        float* dst = sc.draw_tok.data() + static_cast<size_t>(r) * D;
#if defined(__AVX2__)
                        for (int32_t k = 0; k < D; k += 8)
                            _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_loadu_ps(pte0 + k)));
#else
                        for (int32_t k = 0; k < D; ++k) dst[k] += pte0[k];
#endif
                    }
                }
                if (n_disc > 0) {
                    run_linear_f32_mt<false, false>(sc.disc_pool.data(), n_disc, disc_tok_proj, sc.disc_tok.data(), D, false);
                    layernorm_batch_avx2(sc.disc_tok.data(), n_disc, D, disc_tok_ln_w.data(), disc_tok_ln_b.data(), sc.disc_tok.data());
                    const float* pte1 = pile_type_emb.data() + D;
                    for (int32_t r = 0; r < n_disc; ++r) {
                        float* dst = sc.disc_tok.data() + static_cast<size_t>(r) * D;
#if defined(__AVX2__)
                        for (int32_t k = 0; k < D; k += 8)
                            _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_loadu_ps(pte1 + k)));
#else
                        for (int32_t k = 0; k < D; ++k) dst[k] += pte1[k];
#endif
                    }
                }

                // Pack all active KV tokens into pile_kv_in -> project K, V in exact FP32
                int32_t n_kv_tot = 0;
                for (int32_t b = 0; b < B; ++b) {
                    if (sc.has_draw[b]) {
                        sc.draw_kv_idx[b] = n_kv_tot;
                        std::memcpy(sc.pile_kv_in.data() + static_cast<size_t>(n_kv_tot++) * D,
                                    sc.draw_tok.data() + static_cast<size_t>(sc.draw_row[b]) * D,
                                    D * sizeof(float));
                    } else {
                        sc.draw_kv_idx[b] = -1;
                    }
                    if (sc.has_disc[b]) {
                        sc.disc_kv_idx[b] = n_kv_tot;
                        std::memcpy(sc.pile_kv_in.data() + static_cast<size_t>(n_kv_tot++) * D,
                                    sc.disc_tok.data() + static_cast<size_t>(sc.disc_row[b]) * D,
                                    D * sizeof(float));
                    } else {
                        sc.disc_kv_idx[b] = -1;
                    }
                }
                run_linear_f32_mt<false, false>(sc.pile_kv_in.data(), n_kv_tot, pile_xattn_k, sc.pile_k.data(), D, false);
                run_linear_f32_mt<false, false>(sc.pile_kv_in.data(), n_kv_tot, pile_xattn_v, sc.pile_v.data(), D, false);

                // Separate 2-KV leaves (need Q & 2-way softmax) from 1-KV leaves (exact shortcut: softmax=[1.0] -> ao=V[0]!)
                int32_t n_q2_toks = 0;
                int32_t n_ao_toks = 0;
                for (int32_t b = 0; b < B; ++b) {
                    if (sc.has_draw[b] && sc.has_disc[b]) {
                        const int32_t off = sc.leaf_tok_off[b];
                        const int32_t S = sc.leaf_tok_cnt[b];
                        sc.leaf_q_off[b] = n_q2_toks;
                        sc.leaf_xattn_off[b] = n_ao_toks;
                        layernorm_batch_avx2(
                            sc.seq.data() + static_cast<size_t>(off) * D, S, D,
                            pile_q_norm_w.data(), pile_q_norm_b.data(),
                            sc.pile_q_in.data() + static_cast<size_t>(n_q2_toks) * D);
                        n_q2_toks += S;
                        n_ao_toks += S;
                    } else if (sc.has_draw[b] || sc.has_disc[b]) {
                        sc.leaf_q_off[b] = -1;
                        sc.leaf_xattn_off[b] = n_ao_toks;
                        int32_t kvi = sc.has_draw[b] ? sc.draw_kv_idx[b] : sc.disc_kv_idx[b];
                        std::memcpy(sc.pile_ao.data() + static_cast<size_t>(n_ao_toks) * D,
                                    sc.pile_v.data() + static_cast<size_t>(kvi) * D,
                                    D * sizeof(float));
                        n_ao_toks += 1;
                    } else {
                        sc.leaf_q_off[b] = -1;
                        sc.leaf_xattn_off[b] = -1;
                    }
                }

                if (n_q2_toks > 0) {
                    quantize_rows_u8_avx2(sc.pile_q_in.data(), n_q2_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
                    run_linear_i8_mt<false, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), n_q2_toks, pile_xattn_q, sc.pile_q.data(), D, use_mt);

                    for (int32_t b = 0; b < B; ++b) {
                        const int32_t qoff = sc.leaf_q_off[b];
                        if (qoff < 0) continue;
                        const int32_t aoff = sc.leaf_xattn_off[b];
                        const int32_t S = sc.leaf_tok_cnt[b];
                        const float* k0 = sc.pile_k.data() + static_cast<size_t>(sc.draw_kv_idx[b]) * D;
                        const float* k1 = sc.pile_k.data() + static_cast<size_t>(sc.disc_kv_idx[b]) * D;
                        const float* v0 = sc.pile_v.data() + static_cast<size_t>(sc.draw_kv_idx[b]) * D;
                        const float* v1 = sc.pile_v.data() + static_cast<size_t>(sc.disc_kv_idx[b]) * D;

                        for (int32_t h = 0; h < nhead; ++h) {
                            const int32_t ho = h * head_dim;
#if defined(__AVX2__)
                            const __m256 v0_0 = _mm256_loadu_ps(v0 + ho + 0);
                            const __m256 v0_1 = _mm256_loadu_ps(v0 + ho + 8);
                            const __m256 v0_2 = _mm256_loadu_ps(v0 + ho + 16);
                            const __m256 v0_3 = _mm256_loadu_ps(v0 + ho + 24);
                            const __m256 v1_0 = _mm256_loadu_ps(v1 + ho + 0);
                            const __m256 v1_1 = _mm256_loadu_ps(v1 + ho + 8);
                            const __m256 v1_2 = _mm256_loadu_ps(v1 + ho + 16);
                            const __m256 v1_3 = _mm256_loadu_ps(v1 + ho + 24);
                            for (int32_t qi = 0; qi < S; ++qi) {
                                const float* q = sc.pile_q.data() + static_cast<size_t>(qoff + qi) * D + ho;
                                float s0 = dot_avx2(q, k0 + ho, head_dim) * attn_scale;
                                float s1 = dot_avx2(q, k1 + ho, head_dim) * attn_scale;
                                float ms = std::max(s0, s1);
                                float e0 = std::exp(s0 - ms);
                                float e1 = std::exp(s1 - ms);
                                float inv = 1.0f / (e0 + e1);
                                __m256 w0 = _mm256_set1_ps(e0 * inv);
                                __m256 w1 = _mm256_set1_ps(e1 * inv);
                                float* dst = sc.pile_ao.data() + static_cast<size_t>(aoff + qi) * D + ho;
                                _mm256_storeu_ps(dst + 0,  _mm256_fmadd_ps(w0, v0_0, _mm256_mul_ps(w1, v1_0)));
                                _mm256_storeu_ps(dst + 8,  _mm256_fmadd_ps(w0, v0_1, _mm256_mul_ps(w1, v1_1)));
                                _mm256_storeu_ps(dst + 16, _mm256_fmadd_ps(w0, v0_2, _mm256_mul_ps(w1, v1_2)));
                                _mm256_storeu_ps(dst + 24, _mm256_fmadd_ps(w0, v0_3, _mm256_mul_ps(w1, v1_3)));
                            }
#else
                            for (int32_t qi = 0; qi < S; ++qi) {
                                const float* q = sc.pile_q.data() + static_cast<size_t>(qoff + qi) * D + ho;
                                float s0 = dot_avx2(q, k0 + ho, head_dim) * attn_scale;
                                float s1 = dot_avx2(q, k1 + ho, head_dim) * attn_scale;
                                float ms = std::max(s0, s1);
                                float e0 = std::exp(s0 - ms);
                                float e1 = std::exp(s1 - ms);
                                float inv = 1.0f / (e0 + e1);
                                float w0 = e0 * inv, w1 = e1 * inv;
                                float* dst = sc.pile_ao.data() + static_cast<size_t>(aoff + qi) * D + ho;
                                for (int32_t j = 0; j < head_dim; ++j) dst[j] = w0 * v0[ho + j] + w1 * v1[ho + j];
                            }
#endif
                        }
                    }
                }

                if (n_ao_toks > 0) {
                    quantize_rows_u8_avx2(sc.pile_ao.data(), n_ao_toks, D, sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data());
                    run_linear_i8_mt<false, false>(sc.q_u8.data(), sc.q_scale.data(), sc.q_min.data(), n_ao_toks, pile_xattn_out, sc.pile_xout.data(), D, use_mt);

#if defined(__AVX2__)
                    const __m256 vg0 = _mm256_set1_ps(pile_gate_tanh[0]);
                    const __m256 vg1 = _mm256_set1_ps(pile_gate_tanh[1]);
                    const __m256 vg2 = _mm256_set1_ps(pile_gate_tanh[2]);
                    for (int32_t b = 0; b < B; ++b) {
                        const int32_t aoff = sc.leaf_xattn_off[b];
                        if (aoff < 0) continue;
                        const bool per_tok = (sc.leaf_q_off[b] >= 0);
                        const int32_t off = sc.leaf_tok_off[b];
                        const int32_t hc = sc.leaf_h_cnt[b];
                        const int32_t S = sc.leaf_tok_cnt[b];
                        for (int32_t ti = 0; ti < S; ++ti) {
                            const __m256 vg = (ti == 0) ? vg0 : ((ti <= hc) ? vg1 : vg2);
                            float* dst = sc.seq.data() + static_cast<size_t>(off + ti) * D;
                            const float* src = sc.pile_xout.data() + static_cast<size_t>(aoff + (per_tok ? ti : 0)) * D;
                            for (int32_t k = 0; k < D; k += 8) {
                                _mm256_storeu_ps(dst + k, _mm256_fmadd_ps(vg, _mm256_loadu_ps(src + k), _mm256_loadu_ps(dst + k)));
                            }
                        }
                    }
#else
                    for (int32_t b = 0; b < B; ++b) {
                        const int32_t aoff = sc.leaf_xattn_off[b];
                        if (aoff < 0) continue;
                        const bool per_tok = (sc.leaf_q_off[b] >= 0);
                        const int32_t off = sc.leaf_tok_off[b];
                        const int32_t hc = sc.leaf_h_cnt[b];
                        const int32_t S = sc.leaf_tok_cnt[b];
                        for (int32_t ti = 0; ti < S; ++ti) {
                            const float vg = (ti == 0) ? pile_gate_tanh[0] : ((ti <= hc) ? pile_gate_tanh[1] : pile_gate_tanh[2]);
                            float* dst = sc.seq.data() + static_cast<size_t>(off + ti) * D;
                            const float* src = sc.pile_xout.data() + static_cast<size_t>(aoff + (per_tok ? ti : 0)) * D;
                            for (int32_t k = 0; k < D; ++k) dst[k] += vg * src[k];
                        }
                    }
#endif
                }
            }
        }

        // 4. Final LayerNorm + Exact FP32 Policy & Value Heads
        layernorm_batch_avx2(sc.seq.data(), total_toks, D, norm_w.data(), norm_b.data(), sc.norm_buf.data());

        for (int32_t b = 0; b < B; ++b) {
            int32_t pos = sc.leaf_tok_off[b];
            std::memcpy(sc.cls_buf.data() + static_cast<size_t>(b) * D, sc.norm_buf.data() + static_cast<size_t>(pos++) * D, D * sizeof(float));
            for (int32_t i = 0; i < 10; ++i) {
                int32_t hi = sc.h_slot_idx[b * 10 + i];
                if (hi >= 0) std::memcpy(sc.active_h.data() + static_cast<size_t>(hi) * D, sc.norm_buf.data() + static_cast<size_t>(pos++) * D, D * sizeof(float));
            }
            for (int32_t t = 0; t < 6; ++t) {
                int32_t ei = sc.e_slot_idx[b * 6 + t];
                if (ei >= 0) std::memcpy(sc.active_e.data() + static_cast<size_t>(ei) * D, sc.norm_buf.data() + static_cast<size_t>(pos++) * D, D * sizeof(float));
            }
        }

        run_linear_f32_mt<false, false>(sc.cls_buf.data(), B, end_head, sc.end_out.data(), 1, false);
        run_linear_f32_mt<false, false>(sc.cls_buf.data(), B, extra_head, sc.extra_out.data(), 39, false);
        run_linear_f32_mt<false, false>(sc.cls_buf.data(), B, enemy_k, sc.k_self.data(), D, false);
        if (n_act_h > 0) {
            run_linear_f32_mt<false, false>(sc.active_h.data(), n_act_h, hand_q, sc.hq.data(), D, use_mt);
            run_linear_f32_mt<false, false>(sc.active_h.data(), n_act_h, hand_unary, sc.hunary.data(), 1, false);
        }
        if (n_act_e > 0) {
            run_linear_f32_mt<false, false>(sc.active_e.data(), n_act_e, enemy_k, sc.ek.data(), D, false);
        }

        run_linear_f32_mt<false, false>(sc.cls_buf.data(), B, val0, sc.val_mid.data(), D, false);
        int32_t vtot = B * D;
        float* vm = sc.val_mid.data();
        for (int32_t i = 0; i < vtot; ++i) vm[i] = vm[i] / (1.0f + std::exp(-vm[i]));
        run_linear_f32_mt<false, false>(sc.val_mid.data(), B, val2, out_values, 1, false);

        const float pair_scale = 1.0f / std::sqrt(static_cast<float>(D));
        for (int32_t b = 0; b < B; ++b) {
            float* lg = out_logits + static_cast<size_t>(b) * 100;
            lg[0] = sc.end_out.data()[b];
            const float* ks = sc.k_self.data() + static_cast<size_t>(b) * D;
            const float* hf = hand_feats + b * 160;
            for (int32_t i = 0; i < 10; ++i) {
                int32_t hi = sc.h_slot_idx[b * 10 + i];
                if (hi < 0) {
                    for (int32_t t = 0; t < 6; ++t) lg[1 + i * 6 + t] = -1e9f;
                    continue;
                }
                const float* qi = sc.hq.data() + static_cast<size_t>(hi) * D;
                const float hu = sc.hunary.data()[hi];
                const bool is_single = (hf[i * 16 + 10] > 0.5f);
                for (int32_t t = 0; t < 6; ++t) {
                    if (t == 0 && !is_single) {
                        lg[1 + i * 6 + t] = dot_avx2(qi, ks, D) * pair_scale + hu;
                    } else {
                        int32_t ei = sc.e_slot_idx[b * 6 + t];
                        if (ei >= 0) {
                            const float* kt = sc.ek.data() + static_cast<size_t>(ei) * D;
                            lg[1 + i * 6 + t] = dot_avx2(qi, kt, D) * pair_scale + hu;
                        } else {
                            lg[1 + i * 6 + t] = -1e9f;
                        }
                    }
                }
            }
            std::memcpy(lg + 61, sc.extra_out.data() + static_cast<size_t>(b) * 39, 39 * sizeof(float));
        }

        // 4b. v2.2 2-Channel Equivariant Hand-Token Choice Head (actions 79..88 when globals[62] is +/-1)
        if (version >= 22) {
            int32_t n_ch = 0;
            for (int32_t b = 0; b < B; ++b) {
                float cm = globals[b * 64 + 62];
                if (cm <= 0.5f && cm >= -0.5f) continue;
                float* lg = out_logits + static_cast<size_t>(b) * 100;
                const float* cls_b = sc.cls_buf.data() + static_cast<size_t>(b) * D;
                for (int32_t i = 0; i < 10; ++i) {
                    int32_t hi = sc.h_slot_idx[b * 10 + i];
                    if (hi >= 0) {
                        float* dst = sc.choice_in.data() + static_cast<size_t>(n_ch) * 2 * D;
                        std::memcpy(dst, sc.active_h.data() + static_cast<size_t>(hi) * D, D * sizeof(float));
                        std::memcpy(dst + D, cls_b, D * sizeof(float));
                        sc.ch_batch_idx[n_ch] = b;
                        sc.ch_slot_idx[n_ch] = i;
                        n_ch++;
                    } else {
                        lg[79 + i] = -1e9f;
                    }
                }
            }
            if (n_ch > 0) {
                run_linear_f32_mt<false, true>(sc.choice_in.data(), n_ch, choice_hand_0, sc.choice_mid.data(), D, false);
                run_linear_f32_mt<false, false>(sc.choice_mid.data(), n_ch, choice_hand_2, sc.choice_out.data(), 2, false);
                for (int32_t c = 0; c < n_ch; ++c) {
                    int32_t b = sc.ch_batch_idx[c];
                    int32_t i = sc.ch_slot_idx[c];
                    bool is_exhaust = (globals[b * 64 + 62] > 0.5f);
                    out_logits[static_cast<size_t>(b) * 100 + 79 + i] =
                        sc.choice_out.data()[static_cast<size_t>(c) * 2 + (is_exhaust ? 0 : 1)];
                }
            }
        }
    }
};

} // namespace sts2
