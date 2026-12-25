/*
 * Scalar-C baseline for NYISO Wholesale Electricity LMP Analytics.
 * Compiled with: clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -std=c11 -Wall -Wextra -Werror
 * Implements the exact same algorithm, binary contract (LMP1 -> LMPO), exit codes (0..11),
 * private read() copy, fd-based aliasing guard, deferred ftruncate, output finiteness guard,
 * pre-touched buffers, and timer boundaries as dist/lmpstats_arm64 and lmpstats_c_simd.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAGIC_IN  0x31504D4CU /* "LMP1" */
#define MAGIC_OUT 0x4F504D4CU /* "LMPO" */

#define FLAG_ZERO_LOAD          (1ULL << 0)
#define FLAG_NEAR_ZERO_MEAN     (1ULL << 1)
#define FLAG_ZERO_SOLAR         (1ULL << 2)
#define FLAG_ZERO_WIND          (1ULL << 3)
#define FLAG_UNSTABLE_SOLAR     (1ULL << 4)
#define FLAG_UNSTABLE_WIND      (1ULL << 5)
#define FLAG_ZERO_VARIANCE      (1ULL << 6)
#define FLAG_PARTIAL_BOOT_SOLAR (1ULL << 7)
#define FLAG_PARTIAL_BOOT_WIND  (1ULL << 8)

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_zones;
    uint32_t n_hours;
    uint32_t n_boot;
    uint32_t block_len;
    uint64_t seed;
    double scarcity_t1;
    double scarcity_t2;
    double cap_eps;
    uint64_t flags;
} InHeader;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_zones;
    uint32_t n_hours;
    uint32_t n_pairs;
    uint32_t n_boot;
    uint32_t roll168_len;
    uint32_t roll720_len;
    uint64_t cntfrq_el0;
    uint64_t compute_ticks;
    uint64_t total_ticks;
    uint64_t kernel_flags;
} OutHeader;

typedef struct {
    double tw_mean, lw_mean, lw_premium;
    double energy_mean, cong_mean, loss_mean;
    double energy_share, cong_share, loss_share;
    double std_dev, skewness, excess_kurtosis;
    double min_price, max_price;
    double p01, p05, p50, p95, p99;
    double solar_cap_price, solar_cap_rate, solar_cr_ci_lo, solar_cr_ci_hi;
    double wind_cap_price, wind_cap_rate, wind_cr_ci_lo, wind_cr_ci_hi;
    uint64_t neg_hours, scarcity1_hours, scarcity2_hours, zone_flags;
    double total_load_mwh;
} ZoneStats;

typedef struct {
    uint64_t zone_a, zone_b;
    double mean_spread, spread_std, min_spread, max_spread;
    double p05_spread, p50_spread, p95_spread, p99_spread;
    double pos_frac, reversal_freq;
    double mean_ci_lo, mean_ci_hi;
    double roll168_mean, roll168_max, roll168_p95;
    double roll720_mean, roll720_max, roll720_p95;
} PairStats;

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static int validate_finite_scalar(const double *restrict a, uint64_t n, int require_nonneg) {
    for (uint64_t i = 0; i < n; i++) {
        if (!is_finite_f64(a[i])) return 0;
        if (require_nonneg && a[i] < 0.0) return 0;
    }
    return 1;
}

static int validate_outputs_scalar(
    const ZoneStats *zstats, uint64_t Z,
    const PairStats *pstats, uint64_t P,
    const double *roll168_all, uint64_t r168_cnt,
    const double *roll720_all, uint64_t r720_cnt
) {
    for (uint64_t z = 0; z < Z; z++) {
        if (!validate_finite_scalar(&zstats[z].tw_mean, 27, 0)) return 0;
        if (!is_finite_f64(zstats[z].total_load_mwh)) return 0;
    }
    for (uint64_t p = 0; p < P; p++) {
        if (!validate_finite_scalar(&pstats[p].mean_spread, 18, 0)) return 0;
    }
    if (!validate_finite_scalar(roll168_all, r168_cnt, 0)) return 0;
    if (!validate_finite_scalar(roll720_all, r720_cnt, 0)) return 0;
    return 1;
}

/* Returns 1 if exact n bytes read, 0 on premature EOF, -1 on I/O error. */
static int read_exact(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return 0;
        got += (size_t)r;
    }
    return 1;
}

static void pretouch_pages(void *buf, size_t bytes) {
    volatile uint8_t *p = (volatile uint8_t *)buf;
    for (size_t off = 0; off < bytes; off += 16384) {
        p[off] = 0;
    }
}

static void heapsort_f64(double *restrict a, uint64_t n) {
    if (n < 2) return;
    for (uint64_t start = n / 2; start > 0; ) {
        start--;
        uint64_t root = start;
        double val = a[root];
        for (;;) {
            uint64_t child = root * 2 + 1;
            if (child >= n) break;
            double cval = a[child];
            if (child + 1 < n) {
                double rval = a[child + 1];
                if (cval < rval) { child++; cval = rval; }
            }
            if (val < cval) {
                a[root] = cval;
                root = child;
            } else {
                break;
            }
        }
        a[root] = val;
    }
    for (uint64_t end = n - 1; end > 0; end--) {
        double val = a[end];
        a[end] = a[0];
        uint64_t root = 0;
        for (;;) {
            uint64_t child = root * 2 + 1;
            if (child >= end) break;
            double cval = a[child];
            if (child + 1 < end) {
                double rval = a[child + 1];
                if (cval < rval) { child++; cval = rval; }
            }
            if (val < cval) {
                a[root] = cval;
                root = child;
            } else {
                break;
            }
        }
        a[root] = val;
    }
}

static inline double quantile_sorted(const double *restrict s, uint64_t n, double q) {
    if (n == 0) return 0.0;
    double idx = q * (double)(n - 1);
    uint64_t lo = (uint64_t)idx;
    uint64_t hi = (lo + 1 < n) ? (lo + 1) : lo;
    double frac = idx - (double)lo;
    return s[lo] + frac * (s[hi] - s[lo]);
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void compute_rolling_std_scalar(
    const double *restrict d, const double *restrict pref, uint64_t n_win, uint64_t W,
    double *restrict out_traj, double *restrict sort_buf,
    double *restrict out_mean, double *restrict out_max, double *restrict out_p95
) {
    if (n_win == 0) {
        *out_mean = 0.0;
        *out_max = 0.0;
        *out_p95 = 0.0;
        return;
    }
    double inv_w = 1.0 / (double)W;
    double inv_wm1 = 1.0 / (double)(W - 1);
    double sum_v = 0.0;
    double max_v = 0.0;
    for (uint64_t i = 0; i < n_win; i++) {
        double mu = (pref[i + W] - pref[i]) * inv_w;
        const double *p = d + i;
        double acc = 0.0;
        for (uint64_t j = 0; j < W; j++) {
            double diff = p[j] - mu;
            acc += diff * diff;
        }
        double sd = sqrt(acc * inv_wm1);
        out_traj[i] = sd;
        sort_buf[i] = sd;
        sum_v += sd;
        if (sd > max_v) max_v = sd;
    }
    heapsort_f64(sort_buf, n_win);
    *out_mean = sum_v / (double)n_win;
    *out_max = max_v;
    *out_p95 = quantile_sorted(sort_buf, n_win, 0.95);
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;

    uint64_t freq = read_cntfrq();
    uint64_t t_total_start = read_cntvct();

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return 2;

    struct stat in_st;
    if (fstat(in_fd, &in_st) != 0) {
        (void)close(in_fd);
        return 3;
    }
    if (!S_ISREG(in_st.st_mode)) {
        (void)close(in_fd);
        return 6;
    }
    if (in_st.st_size < (off_t)sizeof(InHeader)) {
        (void)close(in_fd);
        return 3;
    }

    InHeader hdr;
    int r_hdr = read_exact(in_fd, &hdr, sizeof(hdr));
    if (r_hdr <= 0) {
        (void)close(in_fd);
        return (r_hdr < 0) ? 6 : 3;
    }

    if (hdr.magic != MAGIC_IN || hdr.version != 1 || hdr.flags != 0 ||
        hdr.n_zones < 2 || hdr.n_zones > 64 ||
        hdr.n_hours < 24 || hdr.n_hours > 100000 ||
        hdr.n_boot > 10000 ||
        hdr.block_len < 1 || hdr.block_len > hdr.n_hours ||
        !is_finite_f64(hdr.scarcity_t1) || !is_finite_f64(hdr.scarcity_t2) ||
        !is_finite_f64(hdr.cap_eps) || hdr.cap_eps <= 0.0 ||
        hdr.scarcity_t1 > hdr.scarcity_t2) {
        (void)close(in_fd);
        return 4;
    }

    uint64_t Z = hdr.n_zones;
    uint64_t T = hdr.n_hours;
    uint64_t B = hdr.n_boot;
    uint64_t L = hdr.block_len;
    uint64_t ZT = Z * T;
    uint64_t expected_in = 64ULL + (5ULL * ZT + T) * 8ULL;
    if ((uint64_t)in_st.st_size != expected_in) {
        (void)close(in_fd);
        return 5;
    }

    /* Private anonymous copy via read() loop: eliminates TOCTOU mutation & SIGBUS */
    size_t in_alloc = (size_t)((expected_in + 16383ULL) & ~16383ULL);
    void *in_buf = mmap(NULL, in_alloc, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_buf == MAP_FAILED) {
        (void)close(in_fd);
        return 6;
    }
    memcpy(in_buf, &hdr, sizeof(hdr));
    int r_pay = read_exact(in_fd, (uint8_t *)in_buf + 64, (size_t)(expected_in - 64));
    if (r_pay <= 0) {
        (void)munmap(in_buf, in_alloc);
        (void)close(in_fd);
        return (r_pay < 0) ? 6 : 5;
    }
    /* Probe 1 extra byte to catch concurrent file growth */
    uint8_t extra_b = 0;
    ssize_t r_extra;
    do {
        r_extra = read(in_fd, &extra_b, 1);
    } while (r_extra < 0 && errno == EINTR);
    if (r_extra != 0) {
        (void)munmap(in_buf, in_alloc);
        (void)close(in_fd);
        return (r_extra > 0) ? 5 : 6;
    }

    const double *payload = (const double *)((const uint8_t *)in_buf + 64);
    const double *lbmp = payload;
    const double *mcl = payload + ZT;
    const double *cong = payload + 2 * ZT;
    const double *load_mw = payload + 3 * ZT;
    const double *solar_mw = payload + 4 * ZT;
    const double *wind_mw = payload + 5 * ZT;

    /* Strict finiteness (NaN + Inf) and non-negativity guard */
    if (!validate_finite_scalar(payload, 3 * ZT, 0) ||
        !validate_finite_scalar(payload + 3 * ZT, 2 * ZT + T, 1)) {
        (void)munmap(in_buf, in_alloc);
        (void)close(in_fd);
        return 7;
    }

    /* Open output WITHOUT O_TRUNC; check (st_dev, st_ino) aliasing BEFORE any ftruncate */
    int out_fd = open(argv[2], O_RDWR | O_CREAT, 0644);
    if (out_fd < 0) {
        (void)munmap(in_buf, in_alloc);
        (void)close(in_fd);
        return 8;
    }
    struct stat out_st;
    if (fstat(out_fd, &out_st) != 0 ||
        (in_st.st_dev == out_st.st_dev && in_st.st_ino == out_st.st_ino)) {
        (void)close(out_fd);
        (void)munmap(in_buf, in_alloc);
        (void)close(in_fd);
        return 9;
    }
    if (close(in_fd) != 0) {
        (void)close(out_fd);
        (void)munmap(in_buf, in_alloc);
        return 10;
    }
    if (!S_ISREG(out_st.st_mode)) {
        (void)close(out_fd);
        (void)munmap(in_buf, in_alloc);
        return 10;
    }

    uint64_t P = Z * (Z - 1) / 2;
    uint64_t r168_len = (T >= 168) ? (T - 168 + 1) : 0;
    uint64_t r720_len = (T >= 720) ? (T - 720 + 1) : 0;
    uint64_t out_bytes = sizeof(OutHeader) + Z * sizeof(ZoneStats) + P * sizeof(PairStats)
                         + P * (r168_len + r720_len) * sizeof(double);
    size_t out_alloc = (size_t)((out_bytes + 16383ULL) & ~16383ULL);

    /* Stage outputs in anonymous memory until post-compute finiteness passes */
    void *out_stage = mmap(NULL, out_alloc, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_stage == MAP_FAILED) {
        (void)close(out_fd);
        (void)munmap(in_buf, in_alloc);
        return 10;
    }

    uint64_t M = T - L + 1;
    uint64_t K = T / L;
    uint64_t sort_cap = T;
    if (B > sort_cap) sort_cap = B;
    if (sort_cap < 16) sort_cap = 16;

    uint64_t scratch_elems = sort_cap + T + (T + 1) + 4 * Z * M + M + K + 3 * Z * B + 2 * Z + 64;
    size_t scratch_bytes = (size_t)((scratch_elems * 8ULL + 16383ULL) & ~16383ULL);
    void *scratch = mmap(NULL, scratch_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) {
        (void)munmap(out_stage, out_alloc);
        (void)close(out_fd);
        (void)munmap(in_buf, in_alloc);
        return 10;
    }

    /* Pre-touch scratch & staging pages identically before compute timer */
    pretouch_pages(out_stage, out_alloc);
    pretouch_pages(scratch, scratch_bytes);

    double *ptr = (double *)scratch;
    double *sort_buf = ptr; ptr += sort_cap;
    double *spread_buf = ptr; ptr += T;
    double *pref_buf = ptr; ptr += (T + 1);
    double *blk_P = ptr; ptr += Z * M;
    double *blk_S = ptr; ptr += Z * M;
    double *blk_SP = ptr; ptr += Z * M;
    double *blk_WP = ptr; ptr += Z * M;
    double *blk_W = ptr; ptr += M;
    uint64_t *boot_idx = (uint64_t *)ptr; ptr += K;
    double *boot_mean_P = ptr; ptr += Z * B;
    double *boot_solar_cr = ptr; ptr += Z * B;
    double *boot_wind_cr = ptr; ptr += Z * B;
    uint64_t *valid_s_cnt = (uint64_t *)ptr; ptr += Z;
    uint64_t *valid_w_cnt = (uint64_t *)ptr; ptr += Z;

    OutHeader *oh = (OutHeader *)out_stage;
    ZoneStats *zstats = (ZoneStats *)((uint8_t *)out_stage + sizeof(OutHeader));
    PairStats *pstats = (PairStats *)((uint8_t *)zstats + Z * sizeof(ZoneStats));
    double *roll168_all = (double *)((uint8_t *)pstats + P * sizeof(PairStats));
    double *roll720_all = roll168_all + P * r168_len;

    /* Precompute reciprocals identically before compute timer in all 3 binaries */
    double inv_T = 1.0 / (double)T;
    double inv_Tm1 = 1.0 / (double)(T - 1);

    uint64_t t_comp_start = read_cntvct();

    /* Precompute sum_W */
    double sum_W = 0.0;
    for (uint64_t t = 0; t < T; t++) sum_W += wind_mw[t];

    /* 1. Zonal LMP Decomposition, Regime Engine, Quantiles & Capture Prices */
    for (uint64_t z = 0; z < Z; z++) {
        const double *p = lbmp + z * T;
        const double *l = mcl + z * T;
        const double *c = cong + z * T;
        const double *q = load_mw + z * T;
        const double *s = solar_mw + z * T;

        double sum_P = 0.0, sum_L = 0.0, sum_C = 0.0;
        double sum_Q = 0.0, sum_QP = 0.0;
        double sum_S = 0.0, sum_SP = 0.0, sum_WP = 0.0;
        double min_p = p[0], max_p = p[0];
        uint64_t neg_h = 0, sc1_h = 0, sc2_h = 0;

        for (uint64_t t = 0; t < T; t++) {
            double pv = p[t];
            double qv = q[t];
            double sv = s[t];
            sum_P += pv;
            sum_L += l[t];
            sum_C += c[t];
            sum_Q += qv;
            sum_QP += qv * pv;
            sum_S += sv;
            sum_SP += sv * pv;
            sum_WP += wind_mw[t] * pv;
            if (pv < min_p) min_p = pv;
            if (pv > max_p) max_p = pv;
            if (pv < 0.0) neg_h++;
            if (pv > hdr.scarcity_t1) sc1_h++;
            if (pv > hdr.scarcity_t2) sc2_h++;
            sort_buf[t] = pv;
        }

        double tw_mean = sum_P / (double)T;
        uint64_t zflags = 0;
        double lw_mean = 0.0;
        if (sum_Q > 0.0) {
            lw_mean = sum_QP / sum_Q;
        } else {
            zflags |= FLAG_ZERO_LOAD;
        }
        double energy_mean = (sum_P - sum_L - sum_C) * inv_T;
        double cong_mean = sum_C * inv_T;
        double loss_mean = sum_L * inv_T;
        double energy_share = 0.0, cong_share = 0.0, loss_share = 0.0;
        if (fabs(tw_mean) >= hdr.cap_eps) {
            energy_share = energy_mean / tw_mean;
            cong_share = cong_mean / tw_mean;
            loss_share = loss_mean / tw_mean;
        } else {
            zflags |= FLAG_NEAR_ZERO_MEAN;
        }

        double sum_d2 = 0.0, sum_d3 = 0.0, sum_d4 = 0.0;
        for (uint64_t t = 0; t < T; t++) {
            double d = p[t] - tw_mean;
            double d2 = d * d;
            sum_d2 += d2;
            sum_d3 += d2 * d;
            sum_d4 += d2 * d2;
        }
        double m2 = sum_d2 * inv_T;
        double std_dev = sqrt(sum_d2 * inv_Tm1);
        double skew = 0.0, kurt = 0.0;
        if (m2 > 0.0) {
            double m3 = sum_d3 * inv_T;
            double m4 = sum_d4 * inv_T;
            skew = m3 / (m2 * sqrt(m2));
            kurt = m4 / (m2 * m2) - 3.0;
        } else {
            zflags |= FLAG_ZERO_VARIANCE;
        }

        heapsort_f64(sort_buf, T);

        double solar_cp = 0.0, solar_cr = 0.0;
        if (sum_S > 0.0) {
            solar_cp = sum_SP / sum_S;
        } else {
            zflags |= FLAG_ZERO_SOLAR;
        }
        if (sum_S > 0.0 && fabs(tw_mean) >= hdr.cap_eps) {
            solar_cr = solar_cp / tw_mean;
        } else {
            zflags |= FLAG_UNSTABLE_SOLAR;
        }

        double wind_cp = 0.0, wind_cr = 0.0;
        if (sum_W > 0.0) {
            wind_cp = sum_WP / sum_W;
        } else {
            zflags |= FLAG_ZERO_WIND;
        }
        if (sum_W > 0.0 && fabs(tw_mean) >= hdr.cap_eps) {
            wind_cr = wind_cp / tw_mean;
        } else {
            zflags |= FLAG_UNSTABLE_WIND;
        }

        ZoneStats *zs = &zstats[z];
        zs->tw_mean = tw_mean;
        zs->lw_mean = lw_mean;
        zs->lw_premium = lw_mean - tw_mean;
        zs->energy_mean = energy_mean;
        zs->cong_mean = cong_mean;
        zs->loss_mean = loss_mean;
        zs->energy_share = energy_share;
        zs->cong_share = cong_share;
        zs->loss_share = loss_share;
        zs->std_dev = std_dev;
        zs->skewness = skew;
        zs->excess_kurtosis = kurt;
        zs->min_price = min_p;
        zs->max_price = max_p;
        zs->p01 = quantile_sorted(sort_buf, T, 0.01);
        zs->p05 = quantile_sorted(sort_buf, T, 0.05);
        zs->p50 = quantile_sorted(sort_buf, T, 0.50);
        zs->p95 = quantile_sorted(sort_buf, T, 0.95);
        zs->p99 = quantile_sorted(sort_buf, T, 0.99);
        zs->solar_cap_price = solar_cp;
        zs->solar_cap_rate = solar_cr;
        zs->solar_cr_ci_lo = solar_cr;
        zs->solar_cr_ci_hi = solar_cr;
        zs->wind_cap_price = wind_cp;
        zs->wind_cap_rate = wind_cr;
        zs->wind_cr_ci_lo = wind_cr;
        zs->wind_cr_ci_hi = wind_cr;
        zs->neg_hours = neg_h;
        zs->scarcity1_hours = sc1_h;
        zs->scarcity2_hours = sc2_h;
        zs->zone_flags = zflags;
        zs->total_load_mwh = sum_Q;
    }

    /* 2. Block-Bootstrap (SplitMix64, shared moving-block resample across zones & pairs) */
    if (B > 0) {
        for (uint64_t z = 0; z < Z; z++) {
            valid_s_cnt[z] = 0;
            valid_w_cnt[z] = 0;
        }
        pref_buf[0] = 0.0;
        for (uint64_t t = 0; t < T; t++) pref_buf[t + 1] = pref_buf[t] + wind_mw[t];
        for (uint64_t h = 0; h < M; h++) blk_W[h] = pref_buf[h + L] - pref_buf[h];

        for (uint64_t z = 0; z < Z; z++) {
            const double *p = lbmp + z * T;
            const double *s = solar_mw + z * T;

            pref_buf[0] = 0.0;
            for (uint64_t t = 0; t < T; t++) pref_buf[t + 1] = pref_buf[t] + p[t];
            for (uint64_t h = 0; h < M; h++) blk_P[z * M + h] = pref_buf[h + L] - pref_buf[h];

            pref_buf[0] = 0.0;
            for (uint64_t t = 0; t < T; t++) pref_buf[t + 1] = pref_buf[t] + s[t];
            for (uint64_t h = 0; h < M; h++) blk_S[z * M + h] = pref_buf[h + L] - pref_buf[h];

            pref_buf[0] = 0.0;
            for (uint64_t t = 0; t < T; t++) pref_buf[t + 1] = pref_buf[t] + s[t] * p[t];
            for (uint64_t h = 0; h < M; h++) blk_SP[z * M + h] = pref_buf[h + L] - pref_buf[h];

            pref_buf[0] = 0.0;
            for (uint64_t t = 0; t < T; t++) pref_buf[t + 1] = pref_buf[t] + wind_mw[t] * p[t];
            for (uint64_t h = 0; h < M; h++) blk_WP[z * M + h] = pref_buf[h + L] - pref_buf[h];
        }

        uint64_t rng = hdr.seed;
        double inv_KL = 1.0 / (double)(K * L);
        for (uint64_t b = 0; b < B; b++) {
            double sw_b = 0.0;
            for (uint64_t k = 0; k < K; k++) {
                uint64_t h = splitmix64_next(&rng) % M;
                boot_idx[k] = h;
                sw_b += blk_W[h];
            }
            for (uint64_t z = 0; z < Z; z++) {
                const double *bp = blk_P + z * M;
                const double *bs = blk_S + z * M;
                const double *bsp = blk_SP + z * M;
                const double *bwp = blk_WP + z * M;
                double sp_b = 0.0, ss_b = 0.0, ssp_b = 0.0, swp_b = 0.0;
                for (uint64_t k = 0; k < K; k++) {
                    uint64_t h = boot_idx[k];
                    sp_b += bp[h];
                    ss_b += bs[h];
                    ssp_b += bsp[h];
                    swp_b += bwp[h];
                }
                double mp_b = sp_b * inv_KL;
                boot_mean_P[z * B + b] = mp_b;
                if (fabs(mp_b) >= hdr.cap_eps) {
                    if (ss_b > 0.0) {
                        boot_solar_cr[z * B + valid_s_cnt[z]++] = (ssp_b / ss_b) / mp_b;
                    }
                    if (sw_b > 0.0) {
                        boot_wind_cr[z * B + valid_w_cnt[z]++] = (swp_b / sw_b) / mp_b;
                    }
                }
            }
        }

        for (uint64_t z = 0; z < Z; z++) {
            uint64_t ns = valid_s_cnt[z];
            if (ns > 0) {
                memcpy(sort_buf, boot_solar_cr + z * B, ns * sizeof(double));
                heapsort_f64(sort_buf, ns);
                zstats[z].solar_cr_ci_lo = quantile_sorted(sort_buf, ns, 0.025);
                zstats[z].solar_cr_ci_hi = quantile_sorted(sort_buf, ns, 0.975);
                if (ns < B) zstats[z].zone_flags |= FLAG_PARTIAL_BOOT_SOLAR;
            } else {
                zstats[z].solar_cr_ci_lo = 0.0;
                zstats[z].solar_cr_ci_hi = 0.0;
                zstats[z].zone_flags |= FLAG_UNSTABLE_SOLAR;
            }

            uint64_t nw = valid_w_cnt[z];
            if (nw > 0) {
                memcpy(sort_buf, boot_wind_cr + z * B, nw * sizeof(double));
                heapsort_f64(sort_buf, nw);
                zstats[z].wind_cr_ci_lo = quantile_sorted(sort_buf, nw, 0.025);
                zstats[z].wind_cr_ci_hi = quantile_sorted(sort_buf, nw, 0.975);
                if (nw < B) zstats[z].zone_flags |= FLAG_PARTIAL_BOOT_WIND;
            } else {
                zstats[z].wind_cr_ci_lo = 0.0;
                zstats[z].wind_cr_ci_hi = 0.0;
                zstats[z].zone_flags |= FLAG_UNSTABLE_WIND;
            }
        }
    }

    /* 3. All-Pairs Spatial LBMP Spread Matrix & Rolling Volatility */
    uint64_t p_idx = 0;
    for (uint64_t a = 0; a < Z - 1; a++) {
        const double *pa = lbmp + a * T;
        for (uint64_t b_z = a + 1; b_z < Z; b_z++) {
            const double *pb = lbmp + b_z * T;
            double sum_d = 0.0;
            double min_d = pb[0] - pa[0];
            double max_d = min_d;
            uint64_t pos_cnt = 0;
            uint64_t rev_cnt = 0;
            pref_buf[0] = 0.0;

            for (uint64_t t = 0; t < T; t++) {
                double dv = pb[t] - pa[t];
                spread_buf[t] = dv;
                sort_buf[t] = dv;
                sum_d += dv;
                pref_buf[t + 1] = sum_d;
                if (dv < min_d) min_d = dv;
                if (dv > max_d) max_d = dv;
                if (dv > 0.0) pos_cnt++;
                if (t > 0) {
                    double prev = spread_buf[t - 1];
                    if ((dv > 0.0 && prev < 0.0) || (dv < 0.0 && prev > 0.0)) rev_cnt++;
                }
            }
            double mean_d = sum_d * inv_T;
            double sum_sq = 0.0;
            for (uint64_t t = 0; t < T; t++) {
                double diff = spread_buf[t] - mean_d;
                sum_sq += diff * diff;
            }
            double std_d = sqrt(sum_sq * inv_Tm1);

            heapsort_f64(sort_buf, T);
            double p05 = quantile_sorted(sort_buf, T, 0.05);
            double p50 = quantile_sorted(sort_buf, T, 0.50);
            double p95 = quantile_sorted(sort_buf, T, 0.95);
            double p99 = quantile_sorted(sort_buf, T, 0.99);

            double ci_lo = mean_d, ci_hi = mean_d;
            if (B > 0) {
                const double *bma = boot_mean_P + a * B;
                const double *bmb = boot_mean_P + b_z * B;
                for (uint64_t b = 0; b < B; b++) sort_buf[b] = bmb[b] - bma[b];
                heapsort_f64(sort_buf, B);
                ci_lo = quantile_sorted(sort_buf, B, 0.025);
                ci_hi = quantile_sorted(sort_buf, B, 0.975);
            }

            double r168_mean, r168_max, r168_p95;
            compute_rolling_std_scalar(
                spread_buf, pref_buf, r168_len, 168,
                roll168_all + p_idx * r168_len, sort_buf,
                &r168_mean, &r168_max, &r168_p95
            );
            double r720_mean, r720_max, r720_p95;
            compute_rolling_std_scalar(
                spread_buf, pref_buf, r720_len, 720,
                roll720_all + p_idx * r720_len, sort_buf,
                &r720_mean, &r720_max, &r720_p95
            );

            PairStats *ps = &pstats[p_idx];
            ps->zone_a = a;
            ps->zone_b = b_z;
            ps->mean_spread = mean_d;
            ps->spread_std = std_d;
            ps->min_spread = min_d;
            ps->max_spread = max_d;
            ps->p05_spread = p05;
            ps->p50_spread = p50;
            ps->p95_spread = p95;
            ps->p99_spread = p99;
            ps->pos_frac = (double)pos_cnt * inv_T;
            ps->reversal_freq = (double)rev_cnt * inv_Tm1;
            ps->mean_ci_lo = ci_lo;
            ps->mean_ci_hi = ci_hi;
            ps->roll168_mean = r168_mean;
            ps->roll168_max = r168_max;
            ps->roll168_p95 = r168_p95;
            ps->roll720_mean = r720_mean;
            ps->roll720_max = r720_max;
            ps->roll720_p95 = r720_p95;
            p_idx++;
        }
    }

    uint64_t t_comp_end = read_cntvct();

    /* Post-compute IEEE-754 0x7FF output finiteness guard BEFORE touching out_fd */
    if (!validate_outputs_scalar(zstats, Z, pstats, P, roll168_all, P * r168_len, roll720_all, P * r720_len)) {
        (void)munmap(scratch, scratch_bytes);
        (void)munmap(out_stage, out_alloc);
        (void)close(out_fd);
        (void)munmap(in_buf, in_alloc);
        return 11;
    }

    /* Defer ftruncate until AFTER all validation, allocation, compute & output finiteness succeed */
    if (ftruncate(out_fd, (off_t)out_bytes) != 0) {
        (void)munmap(scratch, scratch_bytes);
        (void)munmap(out_stage, out_alloc);
        (void)close(out_fd);
        (void)munmap(in_buf, in_alloc);
        return 10;
    }
    void *out_map = mmap(NULL, (size_t)out_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
    if (out_map == MAP_FAILED) {
        (void)munmap(scratch, scratch_bytes);
        (void)munmap(out_stage, out_alloc);
        (void)close(out_fd);
        (void)munmap(in_buf, in_alloc);
        return 10;
    }

    oh->magic = MAGIC_OUT;
    oh->version = 1;
    oh->n_zones = (uint32_t)Z;
    oh->n_hours = (uint32_t)T;
    oh->n_pairs = (uint32_t)P;
    oh->n_boot = (uint32_t)B;
    oh->roll168_len = (uint32_t)r168_len;
    oh->roll720_len = (uint32_t)r720_len;
    oh->cntfrq_el0 = freq;
    oh->compute_ticks = t_comp_end - t_comp_start;
    oh->kernel_flags = 0ULL; /* Scalar-C */

    memcpy(out_map, out_stage, (size_t)out_bytes);
    uint64_t t_total_end = read_cntvct();
    ((OutHeader *)out_map)->total_ticks = t_total_end - t_total_start;

    int rc_clean = 0;
    if (munmap(scratch, scratch_bytes) != 0) rc_clean = 10;
    if (munmap(out_stage, out_alloc) != 0) rc_clean = 10;
    if (munmap(out_map, (size_t)out_bytes) != 0) rc_clean = 10;
    if (close(out_fd) != 0) rc_clean = 10;
    if (munmap(in_buf, in_alloc) != 0) rc_clean = 10;
    return rc_clean;
}
