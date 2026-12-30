#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t f64_bits(double v) {
    uint64_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline uint32_t f32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

/* 1. dot_f64 */
#define DOT_LEN 262144
static void init_dot_f64(double *a, double *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int32_t ai = (int32_t)(i & 31) - 16;
        int32_t bi = (int32_t)((i * 7 + 3) & 31) - 16;
        a[i] = (double)ai * 0.0625;
        b[i] = (double)bi * 0.0625;
    }
}

__attribute__((noinline))
static double dot_f64(const double *a, const double *b, size_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

__attribute__((noinline))
static uint64_t run_dot_f64(double *a, const double *b, size_t n) {
    uint64_t acc = 0;
    for (size_t iter = 0; iter < 120; iter++) {
        size_t idx = (iter * 997) & (n - 1);
        a[idx] += 0.25;
        double d = dot_f64(a, b, n);
        acc += f64_bits(d);
        a[idx] -= 0.25;
    }
    return acc;
}

/* 2. saxpy_f32 */
#define SAXPY_LEN 262144
static void init_saxpy_f32(float *x, float *y, size_t n) {
    for (size_t i = 0; i < n; i++) {
        x[i] = (float)((int32_t)(i & 15) - 8) * 0.125f;
        y[i] = (float)((int32_t)((i * 5 + 1) & 15) - 8) * 0.25f;
    }
}

__attribute__((noinline))
static void saxpy_f32(float *y, const float *x, size_t n, float a) {
    for (size_t i = 0; i < n; i++) {
        y[i] = a * x[i] + y[i];
    }
}

__attribute__((noinline))
static uint64_t run_saxpy_f32(float *y, const float *x, size_t n) {
    for (size_t iter = 0; iter < 200; iter++) {
        float alpha = ((iter & 1) == 0) ? 0.5f : -0.25f;
        saxpy_f32(y, x, n, alpha);
    }
    uint64_t acc = 0;
    for (size_t i = 0; i < n; i += 64) {
        acc = (acc * 0x100000001b3ULL) ^ (uint64_t)f32_bits(y[i]);
    }
    return acc;
}

/* 3. matmul_f64 */
#define MATMUL_N 128
#define MATMUL_TOTAL (MATMUL_N * MATMUL_N)
static void init_matmul_f64(double *a, double *b, double *c, size_t total) {
    for (size_t i = 0; i < total; i++) {
        a[i] = (double)((int32_t)(i & 15) - 8) * 0.125;
        b[i] = (double)((int32_t)((i * 7 + 3) & 15) - 8) * 0.125;
        c[i] = 0.0;
    }
}

__attribute__((noinline))
static void matmul_f64(double *c, const double *a, const double *b, size_t n) {
    memset(c, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; i++) {
        double *c_row = c + i * n;
        const double *a_row = a + i * n;
        for (size_t k = 0; k < n; k++) {
            double aik = a_row[k];
            const double *b_row = b + k * n;
            for (size_t j = 0; j < n; j++) {
                c_row[j] += aik * b_row[j];
            }
        }
    }
}

__attribute__((noinline))
static uint64_t run_matmul_f64(double *c, double *a, const double *b) {
    size_t n = MATMUL_N;
    size_t total = MATMUL_TOTAL;
    uint64_t acc = 0;
    for (size_t iter = 0; iter < 30; iter++) {
        size_t idx = (iter * 131) & (total - 1);
        a[idx] += 0.5;
        matmul_f64(c, a, b, n);
        acc += f64_bits(c[0]);
        acc += f64_bits(c[total / 2 + 13]);
        acc += f64_bits(c[total - 1]);
        a[idx] -= 0.5;
    }
    return acc;
}

/* 4. mandelbrot */
__attribute__((noinline))
static uint64_t run_mandelbrot(void) {
    const size_t size = 512;
    const uint32_t max_iter = 256;
    const double inv_size = 1.0 / (double)size;
    uint64_t checksum = 0xcbf29ce484222325ULL;
    for (size_t py = 0; py < size; py++) {
        double ci = ((double)py * inv_size) * 2.5 - 1.25;
        uint64_t row_sum = 0;
        for (size_t px = 0; px < size; px++) {
            double cr = ((double)px * inv_size) * 3.0 - 2.0;
            double zr = 0.0, zi = 0.0;
            uint32_t it = 0;
            while (it < max_iter) {
                double zr2 = zr * zr;
                double zi2 = zi * zi;
                if (zr2 + zi2 > 4.0) break;
                zi = 2.0 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                it++;
            }
            row_sum += (uint64_t)it * ((uint64_t)px + 1);
        }
        checksum = (checksum ^ row_sum) * 0x100000001b3ULL;
    }
    return checksum;
}

/* 5. crc32_stream */
#define CRC32_LEN (8 * 1024 * 1024)
static uint32_t crc32_table[256];
static void init_crc32_table(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1) ? ((c >> 1) ^ 0xedb88320U) : (c >> 1);
        }
        crc32_table[i] = c;
    }
}

static void init_crc32_buf(uint8_t *buf, size_t n) {
    uint32_t s = 0x12345678U;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525U + 1013904223U;
        buf[i] = (uint8_t)(s >> 24);
    }
}

__attribute__((noinline))
static uint32_t crc32_update(uint32_t init_crc, const uint8_t *data, size_t n) {
    uint32_t crc = ~init_crc;
    for (size_t i = 0; i < n; i++) {
        uint32_t idx = (crc ^ data[i]) & 0xffU;
        crc = (crc >> 8) ^ crc32_table[idx];
    }
    return ~crc;
}

__attribute__((noinline))
static uint64_t run_crc32_stream(uint8_t *buf, size_t n) {
    uint64_t acc = 0;
    for (size_t iter = 0; iter < 2; iter++) {
        buf[iter * 4096] ^= (uint8_t)(iter + 1);
        uint32_t c = crc32_update((uint32_t)acc, buf, n);
        acc = (acc << 32) ^ (uint64_t)c;
    }
    return acc;
}

/* 6. fnv1a_json_scan */
static const char json_snippet[] =
    "{\"id\":1048576,\"service\":\"zest-ssa\",\"ok\":true,\"err\":null,\"tags\":[\"x86_64\",\"avx2\",\"bce\",\"noalias\"],\"metrics\":{\"compile_ms\":14.2,\"rss_mb\":64.5,\"spills\":0},\"note\":\"escaped \\\"quote\\\" and \\\\slash\\\\\"},";
#define JSON_REPEATS 12000
static size_t json_total_len(void) {
    return JSON_REPEATS * (sizeof(json_snippet) - 1) + 2;
}

static void init_json_payload(uint8_t *payload, size_t total) {
    size_t slen = sizeof(json_snippet) - 1;
    payload[0] = '[';
    size_t off = 1;
    for (size_t r = 0; r < JSON_REPEATS; r++) {
        memcpy(payload + off, json_snippet, slen);
        payload[off + 6] = (uint8_t)('0' + (r % 10));
        off += slen;
    }
    payload[total - 1] = ']';
}

__attribute__((noinline))
static uint64_t scan_json_fnv1a(const uint8_t *src, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    size_t pos = 0;
    uint32_t depth = 0;
    uint64_t tokens = 0;
    while (pos < len) {
        uint8_t c = src[pos];
        switch (c) {
            case ' ': case '\t': case '\n': case '\r':
                pos++;
                break;
            case '{': case '[':
                depth += 1;
                tokens += 1;
                hash = (hash ^ c ^ depth) * 0x100000001b3ULL;
                pos++;
                break;
            case '}': case ']':
                depth -= 1;
                tokens += 1;
                hash = (hash ^ c ^ depth) * 0x100000001b3ULL;
                pos++;
                break;
            case ':': case ',':
                tokens += 1;
                hash = (hash ^ c) * 0x100000001b3ULL;
                pos++;
                break;
            case '"':
                pos++;
                tokens += 1;
                while (pos < len) {
                    uint8_t ch = src[pos++];
                    if (ch == '"') break;
                    if (ch == '\\') {
                        if (pos < len) {
                            hash = (hash ^ src[pos]) * 0x100000001b3ULL;
                            pos++;
                        }
                    } else {
                        hash = (hash ^ ch) * 0x100000001b3ULL;
                    }
                }
                break;
            case '-': case '0': case '1': case '2': case '3': case '4':
            case '5': case '6': case '7': case '8': case '9': {
                tokens += 1;
                uint64_t val = 0;
                while (pos < len) {
                    uint8_t ch = src[pos];
                    if ((ch >= '0' && ch <= '9') || ch == '.' || ch == '-' || ch == '+' || ch == 'e' || ch == 'E') {
                        val = val * 31ULL + ch;
                        pos++;
                    } else break;
                }
                hash = (hash ^ val) * 0x100000001b3ULL;
                break;
            }
            case 't': case 'f': case 'n':
                tokens += 1;
                while (pos < len && src[pos] >= 'a' && src[pos] <= 'z') {
                    hash = (hash ^ src[pos]) * 0x100000001b3ULL;
                    pos++;
                }
                break;
            default:
                pos++;
                break;
        }
    }
    return hash ^ (tokens * 0x9e3779b97f4a7c15ULL);
}

__attribute__((noinline))
static uint64_t run_fnv1a_json_scan(uint8_t *payload, size_t total) {
    uint64_t acc = 0;
    for (size_t iter = 0; iter < 4; iter++) {
        payload[7 + iter * 16] = (uint8_t)('0' + ((iter + 3) % 10));
        acc ^= scan_json_fnv1a(payload, total) + (uint64_t)iter;
    }
    return acc;
}

/* 7. quicksort_u64 */
#define QSORT_N 100000
#define QSORT_ITERS 3
#define QSORT_TOTAL (QSORT_N * QSORT_ITERS)
static void init_quicksort_buf(uint64_t *buf) {
    for (size_t iter = 0; iter < QSORT_ITERS; iter++) {
        uint64_t s = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)iter * 0xbf58476d1ce4e5b9ULL);
        size_t base = iter * QSORT_N;
        for (size_t i = 0; i < QSORT_N; i++) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            buf[base + i] = s * 0x2545f4914f6cdd1dULL;
        }
    }
}

static void insertion_sort_u64(uint64_t *data, size_t lo, size_t hi) {
    for (size_t i = lo + 1; i <= hi; i++) {
        uint64_t key = data[i];
        size_t j = i;
        while (j > lo && data[j - 1] > key) {
            data[j] = data[j - 1];
            j--;
        }
        data[j] = key;
    }
}

static inline void swap_at(uint64_t *data, size_t a, size_t b) {
    uint64_t tmp = data[a];
    data[a] = data[b];
    data[b] = tmp;
}

__attribute__((noinline))
static void quicksort_u64(uint64_t *data, size_t len) {
    if (len <= 1) return;
    size_t lo_stack[64];
    size_t hi_stack[64];
    size_t sp = 1;
    lo_stack[0] = 0;
    hi_stack[0] = len - 1;
    while (sp > 0) {
        sp--;
        size_t lo = lo_stack[sp];
        size_t hi = hi_stack[sp];
        while (hi > lo) {
            if (hi - lo < 24) {
                insertion_sort_u64(data, lo, hi);
                break;
            }
            size_t mid = lo + ((hi - lo) >> 1);
            if (data[mid] < data[lo]) swap_at(data, mid, lo);
            if (data[hi] < data[lo]) swap_at(data, hi, lo);
            if (data[hi] < data[mid]) swap_at(data, hi, mid);
            uint64_t pivot = data[mid];
            size_t i = lo, j = hi;
            for (;;) {
                while (data[i] < pivot) i++;
                while (data[j] > pivot) j--;
                if (i >= j) break;
                swap_at(data, i, j);
                i++;
                j--;
            }
            size_t left_len = j - lo;
            size_t right_len = hi - (j + 1);
            if (left_len > right_len) {
                if (lo < j) { lo_stack[sp] = lo; hi_stack[sp] = j; sp++; }
                lo = j + 1;
            } else {
                if (j + 1 < hi) { lo_stack[sp] = j + 1; hi_stack[sp] = hi; sp++; }
                hi = j;
            }
        }
    }
}

__attribute__((noinline))
static uint64_t run_quicksort_u64(uint64_t *buf) {
    uint64_t acc = 0;
    for (size_t iter = 0; iter < QSORT_ITERS; iter++) {
        uint64_t *chunk = buf + iter * QSORT_N;
        quicksort_u64(chunk, QSORT_N);
        for (size_t i = 1; i < QSORT_N; i++) {
            if (chunk[i - 1] > chunk[i]) abort();
        }
        acc ^= (chunk[0] + chunk[QSORT_N / 2] + chunk[QSORT_N - 1]);
    }
    return acc;
}

/* 8. sha256_bench */
#define SHA256_LEN (4 * 1024 * 1024)
static const uint32_t sha256_k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

static void init_sha256_buf(uint8_t *buf, size_t n) {
    uint32_t s = 0xdeadbeefU;
    for (size_t i = 0; i < n; i++) {
        s = s * 1103515245U + 12345U;
        buf[i] = (uint8_t)(s >> 16);
    }
}

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << ((32 - n) & 31));
}

__attribute__((noinline))
static void sha256_compress_block(uint32_t state[8], const uint8_t *block) {
    uint32_t w[64];
    for (size_t i = 0; i < 16; i++) {
        size_t off = i * 4;
        w[i] = ((uint32_t)block[off] << 24) |
               ((uint32_t)block[off + 1] << 16) |
               ((uint32_t)block[off + 2] << 8) |
               (uint32_t)block[off + 3];
    }
    for (size_t i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (size_t r = 0; r < 64; r++) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + s1 + ch + sha256_k[r] + w[r];
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = s0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

__attribute__((noinline))
static uint64_t run_sha256(const uint8_t *buf, size_t n) {
    uint32_t state[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    for (size_t off = 0; off + 64 <= n; off += 64) {
        sha256_compress_block(state, buf + off);
    }
    return (((uint64_t)state[0] << 32) | (uint64_t)state[1]) ^
           (((uint64_t)state[2] << 32) | (uint64_t)state[3]) ^
           (((uint64_t)state[4] << 32) | (uint64_t)state[5]) ^
           (((uint64_t)state[6] << 32) | (uint64_t)state[7]);
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

int main(void) {
    init_crc32_table();
    size_t jlen = json_total_len();

    double *dot_a = malloc(DOT_LEN * sizeof(double));
    double *dot_b = malloc(DOT_LEN * sizeof(double));
    float *sax_x = malloc(SAXPY_LEN * sizeof(float));
    float *sax_y = malloc(SAXPY_LEN * sizeof(float));
    double *mm_a = malloc(MATMUL_TOTAL * sizeof(double));
    double *mm_b = malloc(MATMUL_TOTAL * sizeof(double));
    double *mm_c = malloc(MATMUL_TOTAL * sizeof(double));
    uint8_t *crc_buf = malloc(CRC32_LEN);
    uint8_t *json_buf = malloc(jlen);
    uint64_t *qsort_buf = malloc(QSORT_TOTAL * sizeof(uint64_t));
    uint8_t *sha_buf = malloc(SHA256_LEN);

    const char *names[8] = {
        "dot_f64", "saxpy_f32", "matmul_f64", "mandelbrot",
        "crc32_stream", "fnv1a_json_scan", "quicksort_u64", "sha256_bench"
    };
    uint64_t samples[8][6];
    uint64_t hashes[8] = {0};

    for (int run = 0; run < 6; run++) {
        init_dot_f64(dot_a, dot_b, DOT_LEN);
        uint64_t t0 = now_ns();
        hashes[0] = run_dot_f64(dot_a, dot_b, DOT_LEN);
        samples[0][run] = now_ns() - t0;

        init_saxpy_f32(sax_x, sax_y, SAXPY_LEN);
        t0 = now_ns();
        hashes[1] = run_saxpy_f32(sax_y, sax_x, SAXPY_LEN);
        samples[1][run] = now_ns() - t0;

        init_matmul_f64(mm_a, mm_b, mm_c, MATMUL_TOTAL);
        t0 = now_ns();
        hashes[2] = run_matmul_f64(mm_c, mm_a, mm_b);
        samples[2][run] = now_ns() - t0;

        t0 = now_ns();
        hashes[3] = run_mandelbrot();
        samples[3][run] = now_ns() - t0;

        init_crc32_buf(crc_buf, CRC32_LEN);
        t0 = now_ns();
        hashes[4] = run_crc32_stream(crc_buf, CRC32_LEN);
        samples[4][run] = now_ns() - t0;

        init_json_payload(json_buf, jlen);
        t0 = now_ns();
        hashes[5] = run_fnv1a_json_scan(json_buf, jlen);
        samples[5][run] = now_ns() - t0;

        init_quicksort_buf(qsort_buf);
        t0 = now_ns();
        hashes[6] = run_quicksort_u64(qsort_buf);
        samples[6][run] = now_ns() - t0;

        init_sha256_buf(sha_buf, SHA256_LEN);
        t0 = now_ns();
        hashes[7] = run_sha256(sha_buf, SHA256_LEN);
        samples[7][run] = now_ns() - t0;
    }

    uint64_t total_ns = 0;
    for (int k = 0; k < 8; k++) {
        qsort(&samples[k][1], 5, sizeof(uint64_t), cmp_u64);
        uint64_t med = samples[k][3]; /* index 1+2 = 3 */
        total_ns += med;
        printf("KERNEL %-16s %12llu 0x%016llx\n", names[k], (unsigned long long)med, (unsigned long long)hashes[k]);
    }
    printf("TOTAL  %llu\n", (unsigned long long)total_ns);

    free(dot_a); free(dot_b); free(sax_x); free(sax_y);
    free(mm_a); free(mm_b); free(mm_c);
    free(crc_buf); free(json_buf); free(qsort_buf); free(sha_buf);
    return 0;
}
