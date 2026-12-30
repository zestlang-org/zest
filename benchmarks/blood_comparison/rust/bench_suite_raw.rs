//! Raw (`unsafe`) Rust port of the 8-kernel Zest CPU suite.
//! Uses `unsafe` unchecked indexing / raw pointers for an apples-to-apples
//! "raw" comparison alongside Rust Safe (`bench_suite.rs`), Blood Raw, and GCC `-O3`.

use std::time::Instant;

const DOT_LEN: usize = 262_144;
fn init_dot_f64(a: &mut [f64], b: &mut [f64]) {
    for i in 0..a.len() {
        let ai = (i & 31) as i32 - 16;
        let bi = ((i.wrapping_mul(7).wrapping_add(3)) & 31) as i32 - 16;
        a[i] = (ai as f64) * 0.0625;
        b[i] = (bi as f64) * 0.0625;
    }
}

#[inline(never)]
unsafe fn dot_f64(a: *const f64, b: *const f64, n: usize) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut i = 0;
    while i + 4 <= n {
        s0 += *a.add(i) * *b.add(i);
        s1 += *a.add(i + 1) * *b.add(i + 1);
        s2 += *a.add(i + 2) * *b.add(i + 2);
        s3 += *a.add(i + 3) * *b.add(i + 3);
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += *a.add(i) * *b.add(i);
        i += 1;
    }
    sum
}

#[inline(never)]
unsafe fn run_dot_f64(a: *mut f64, b: *const f64, n: usize) -> u64 {
    let mut acc = 0u64;
    for iter in 0..120usize {
        let idx = (iter.wrapping_mul(997)) & (n - 1);
        *a.add(idx) += 0.25;
        let d = dot_f64(a, b, n);
        acc = acc.wrapping_add(d.to_bits());
        *a.add(idx) -= 0.25;
    }
    acc
}

const SAXPY_LEN: usize = 262_144;
fn init_saxpy_f32(x: &mut [f32], y: &mut [f32]) {
    for i in 0..x.len() {
        x[i] = (((i & 15) as i32 - 8) as f32) * 0.125;
        y[i] = ((((i.wrapping_mul(5).wrapping_add(1)) & 15) as i32 - 8) as f32) * 0.25;
    }
}

#[inline(never)]
unsafe fn saxpy_f32(y: *mut f32, x: *const f32, n: usize, a: f32) {
    for i in 0..n {
        *y.add(i) = a * *x.add(i) + *y.add(i);
    }
}

#[inline(never)]
unsafe fn run_saxpy_f32(y: *mut f32, x: *const f32, n: usize) -> u64 {
    for iter in 0..200usize {
        let alpha = if (iter & 1) == 0 { 0.5f32 } else { -0.25f32 };
        saxpy_f32(y, x, n, alpha);
    }
    let mut acc = 0u64;
    let mut i = 0;
    while i < n {
        acc = acc.wrapping_mul(0x100000001b3) ^ ((*y.add(i)).to_bits() as u64);
        i += 64;
    }
    acc
}

const MATMUL_N: usize = 128;
const MATMUL_TOTAL: usize = MATMUL_N * MATMUL_N;
fn init_matmul_f64(a: &mut [f64], b: &mut [f64], c: &mut [f64]) {
    for i in 0..MATMUL_TOTAL {
        a[i] = (((i & 15) as i32 - 8) as f64) * 0.125;
        b[i] = ((((i.wrapping_mul(7).wrapping_add(3)) & 15) as i32 - 8) as f64) * 0.125;
        c[i] = 0.0;
    }
}

#[inline(never)]
unsafe fn matmul_f64(c: *mut f64, a: *const f64, b: *const f64, n: usize) {
    std::ptr::write_bytes(c, 0, n * n);
    for i in 0..n {
        let c_row = c.add(i * n);
        let a_row = a.add(i * n);
        for k in 0..n {
            let aik = *a_row.add(k);
            let b_row = b.add(k * n);
            for j in 0..n {
                *c_row.add(j) += aik * *b_row.add(j);
            }
        }
    }
}

#[inline(never)]
unsafe fn run_matmul_f64(c: *mut f64, a: *mut f64, b: *const f64) -> u64 {
    let mut acc = 0u64;
    for iter in 0..30usize {
        let idx = (iter.wrapping_mul(131)) & (MATMUL_TOTAL - 1);
        *a.add(idx) += 0.5;
        matmul_f64(c, a, b, MATMUL_N);
        acc = acc.wrapping_add((*c.add(0)).to_bits());
        acc = acc.wrapping_add((*c.add(MATMUL_TOTAL / 2 + 13)).to_bits());
        acc = acc.wrapping_add((*c.add(MATMUL_TOTAL - 1)).to_bits());
        *a.add(idx) -= 0.5;
    }
    acc
}

#[inline(never)]
fn run_mandelbrot() -> u64 {
    let size = 512usize;
    let max_iter = 256u32;
    let inv_size = 1.0 / (size as f64);
    let mut checksum = 0xcbf29ce484222325u64;
    for py in 0..size {
        let ci = ((py as f64) * inv_size) * 2.5 - 1.25;
        let mut row_sum = 0u64;
        for px in 0..size {
            let cr = ((px as f64) * inv_size) * 3.0 - 2.0;
            let mut zr = 0.0f64;
            let mut zi = 0.0f64;
            let mut it = 0u32;
            while it < max_iter {
                let zr2 = zr * zr;
                let zi2 = zi * zi;
                if zr2 + zi2 > 4.0 { break; }
                zi = 2.0 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                it += 1;
            }
            row_sum = row_sum.wrapping_add((it as u64).wrapping_mul(px as u64 + 1));
        }
        checksum = (checksum ^ row_sum).wrapping_mul(0x100000001b3);
    }
    checksum
}

const CRC32_LEN: usize = 8 * 1024 * 1024;
fn make_crc32_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    for i in 0..256usize {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if (c & 1) != 0 { (c >> 1) ^ 0xedb88320 } else { c >> 1 };
        }
        t[i] = c;
    }
    t
}

fn init_crc32_buf(buf: &mut [u8]) {
    let mut s = 0x1234_5678u32;
    for b in buf.iter_mut() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *b = (s >> 24) as u8;
    }
}

#[inline(never)]
unsafe fn crc32_update(table: *const u32, init_crc: u32, data: *const u8, n: usize) -> u32 {
    let mut crc = !init_crc;
    for i in 0..n {
        let idx = ((crc ^ (*data.add(i) as u32)) & 0xff) as usize;
        crc = (crc >> 8) ^ *table.add(idx);
    }
    !crc
}

#[inline(never)]
unsafe fn run_crc32_stream(table: *const u32, buf: *mut u8, n: usize) -> u64 {
    let mut acc = 0u64;
    for iter in 0..2usize {
        *buf.add(iter * 4096) ^= (iter + 1) as u8;
        let c = crc32_update(table, acc as u32, buf, n);
        acc = (acc << 32) ^ (c as u64);
    }
    acc
}

const JSON_SNIPPET: &[u8] = br#"{"id":1048576,"service":"zest-ssa","ok":true,"err":null,"tags":["x86_64","avx2","bce","noalias"],"metrics":{"compile_ms":14.2,"rss_mb":64.5,"spills":0},"note":"escaped \"quote\" and \\slash\\"},"#;
const JSON_REPEATS: usize = 12_000;
const JSON_TOTAL_LEN: usize = JSON_REPEATS * JSON_SNIPPET.len() + 2;

fn init_json_payload(payload: &mut [u8]) {
    payload[0] = b'[';
    let mut off = 1;
    for r in 0..JSON_REPEATS {
        payload[off..off + JSON_SNIPPET.len()].copy_from_slice(JSON_SNIPPET);
        payload[off + 6] = b'0' + (r % 10) as u8;
        off += JSON_SNIPPET.len();
    }
    payload[JSON_TOTAL_LEN - 1] = b']';
}

#[inline(never)]
unsafe fn scan_json_fnv1a(src: *const u8, len: usize) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    let mut pos = 0usize;
    let mut depth = 0u32;
    let mut tokens = 0u64;
    while pos < len {
        let c = *src.add(pos);
        match c {
            b' ' | b'\t' | b'\n' | b'\r' => pos += 1,
            b'{' | b'[' => {
                depth = depth.wrapping_add(1);
                tokens += 1;
                hash = (hash ^ (c as u64) ^ (depth as u64)).wrapping_mul(0x100000001b3);
                pos += 1;
            }
            b'}' | b']' => {
                depth = depth.wrapping_sub(1);
                tokens += 1;
                hash = (hash ^ (c as u64) ^ (depth as u64)).wrapping_mul(0x100000001b3);
                pos += 1;
            }
            b':' | b',' => {
                tokens += 1;
                hash = (hash ^ (c as u64)).wrapping_mul(0x100000001b3);
                pos += 1;
            }
            b'"' => {
                pos += 1;
                tokens += 1;
                while pos < len {
                    let ch = *src.add(pos);
                    pos += 1;
                    if ch == b'"' { break; }
                    if ch == b'\\' {
                        if pos < len {
                            hash = (hash ^ (*src.add(pos) as u64)).wrapping_mul(0x100000001b3);
                            pos += 1;
                        }
                    } else {
                        hash = (hash ^ (ch as u64)).wrapping_mul(0x100000001b3);
                    }
                }
            }
            b'-' | b'0'..=b'9' => {
                tokens += 1;
                let mut val = 0u64;
                while pos < len {
                    let ch = *src.add(pos);
                    if (ch >= b'0' && ch <= b'9') || ch == b'.' || ch == b'-' || ch == b'+' || ch == b'e' || ch == b'E' {
                        val = val.wrapping_mul(31).wrapping_add(ch as u64);
                        pos += 1;
                    } else { break; }
                }
                hash = (hash ^ val).wrapping_mul(0x100000001b3);
            }
            b't' | b'f' | b'n' => {
                tokens += 1;
                while pos < len && *src.add(pos) >= b'a' && *src.add(pos) <= b'z' {
                    hash = (hash ^ (*src.add(pos) as u64)).wrapping_mul(0x100000001b3);
                    pos += 1;
                }
            }
            _ => pos += 1,
        }
    }
    hash ^ tokens.wrapping_mul(0x9e3779b97f4a7c15)
}

#[inline(never)]
unsafe fn run_fnv1a_json_scan(payload: *mut u8, len: usize) -> u64 {
    let mut acc = 0u64;
    for iter in 0..4usize {
        *payload.add(7 + iter * 16) = b'0' + ((iter + 3) % 10) as u8;
        acc ^= scan_json_fnv1a(payload, len).wrapping_add(iter as u64);
    }
    acc
}

const QSORT_N: usize = 100_000;
const QSORT_ITERS: usize = 3;
const QSORT_TOTAL: usize = QSORT_N * QSORT_ITERS;

fn init_quicksort_buf(buf: &mut [u64]) {
    for iter in 0..QSORT_ITERS {
        let mut s = 0x9e3779b97f4a7c15u64 ^ ((iter as u64).wrapping_mul(0xbf58476d1ce4e5b9));
        let base = iter * QSORT_N;
        for i in 0..QSORT_N {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            buf[base + i] = s.wrapping_mul(0x2545f4914f6cdd1d);
        }
    }
}

#[inline(always)]
unsafe fn swap_at(data: *mut u64, a: usize, b: usize) {
    let tmp = *data.add(a);
    *data.add(a) = *data.add(b);
    *data.add(b) = tmp;
}

unsafe fn insertion_sort_u64(data: *mut u64, lo: usize, hi: usize) {
    for i in (lo + 1)..=hi {
        let key = *data.add(i);
        let mut j = i;
        while j > lo && *data.add(j - 1) > key {
            *data.add(j) = *data.add(j - 1);
            j -= 1;
        }
        *data.add(j) = key;
    }
}

#[inline(never)]
unsafe fn quicksort_u64(data: *mut u64, len: usize) {
    if len <= 1 { return; }
    let mut lo_stack = [0usize; 64];
    let mut hi_stack = [0usize; 64];
    *lo_stack.get_unchecked_mut(0) = 0;
    *hi_stack.get_unchecked_mut(0) = len - 1;
    let mut sp = 1usize;
    while sp > 0 {
        sp -= 1;
        let mut lo = *lo_stack.get_unchecked(sp);
        let mut hi = *hi_stack.get_unchecked(sp);
        while hi > lo {
            if hi - lo < 24 {
                insertion_sort_u64(data, lo, hi);
                break;
            }
            let mid = lo + ((hi - lo) >> 1);
            if *data.add(mid) < *data.add(lo) { swap_at(data, mid, lo); }
            if *data.add(hi) < *data.add(lo) { swap_at(data, hi, lo); }
            if *data.add(hi) < *data.add(mid) { swap_at(data, hi, mid); }
            let pivot = *data.add(mid);
            let mut i = lo;
            let mut j = hi;
            loop {
                while *data.add(i) < pivot { i += 1; }
                while *data.add(j) > pivot { j -= 1; }
                if i >= j { break; }
                swap_at(data, i, j);
                i += 1;
                j -= 1;
            }
            let left_len = j - lo;
            let right_len = hi - (j + 1);
            if left_len > right_len {
                if lo < j {
                    *lo_stack.get_unchecked_mut(sp) = lo;
                    *hi_stack.get_unchecked_mut(sp) = j;
                    sp += 1;
                }
                lo = j + 1;
            } else {
                if j + 1 < hi {
                    *lo_stack.get_unchecked_mut(sp) = j + 1;
                    *hi_stack.get_unchecked_mut(sp) = hi;
                    sp += 1;
                }
                hi = j;
            }
        }
    }
}

#[inline(never)]
unsafe fn run_quicksort_u64(buf: *mut u64) -> u64 {
    let mut acc = 0u64;
    for iter in 0..QSORT_ITERS {
        let chunk = buf.add(iter * QSORT_N);
        quicksort_u64(chunk, QSORT_N);
        for i in 1..QSORT_N {
            if *chunk.add(i - 1) > *chunk.add(i) { panic!("not sorted"); }
        }
        acc ^= (*chunk.add(0))
            .wrapping_add(*chunk.add(QSORT_N / 2))
            .wrapping_add(*chunk.add(QSORT_N - 1));
    }
    acc
}

const SHA256_LEN: usize = 4 * 1024 * 1024;
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn init_sha256_buf(buf: &mut [u8]) {
    let mut s = 0xdead_beefu32;
    for b in buf.iter_mut() {
        s = s.wrapping_mul(1103515245).wrapping_add(12345);
        *b = (s >> 16) as u8;
    }
}

#[inline(never)]
unsafe fn sha256_compress_block(state: *mut u32, block: *const u8) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let off = i * 4;
        *w.get_unchecked_mut(i) = ((*block.add(off) as u32) << 24)
            | ((*block.add(off + 1) as u32) << 16)
            | ((*block.add(off + 2) as u32) << 8)
            | (*block.add(off + 3) as u32);
    }
    for i in 16..64 {
        let w15 = *w.get_unchecked(i - 15);
        let w2 = *w.get_unchecked(i - 2);
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        *w.get_unchecked_mut(i) = (*w.get_unchecked(i - 16))
            .wrapping_add(s0)
            .wrapping_add(*w.get_unchecked(i - 7))
            .wrapping_add(s1);
    }
    let mut a = *state.add(0);
    let mut b = *state.add(1);
    let mut c = *state.add(2);
    let mut d = *state.add(3);
    let mut e = *state.add(4);
    let mut f = *state.add(5);
    let mut g = *state.add(6);
    let mut h = *state.add(7);
    for r in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(*SHA256_K.get_unchecked(r))
            .wrapping_add(*w.get_unchecked(r));
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        h = g; g = f; f = e; e = d.wrapping_add(temp1);
        d = c; c = b; b = a; a = temp1.wrapping_add(temp2);
    }
    *state.add(0) = (*state.add(0)).wrapping_add(a);
    *state.add(1) = (*state.add(1)).wrapping_add(b);
    *state.add(2) = (*state.add(2)).wrapping_add(c);
    *state.add(3) = (*state.add(3)).wrapping_add(d);
    *state.add(4) = (*state.add(4)).wrapping_add(e);
    *state.add(5) = (*state.add(5)).wrapping_add(f);
    *state.add(6) = (*state.add(6)).wrapping_add(g);
    *state.add(7) = (*state.add(7)).wrapping_add(h);
}

#[inline(never)]
unsafe fn run_sha256(buf: *const u8, len: usize) -> u64 {
    let mut state = [
        0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut off = 0;
    while off + 64 <= len {
        sha256_compress_block(state.as_mut_ptr(), buf.add(off));
        off += 64;
    }
    (((state[0] as u64) << 32) | (state[1] as u64))
        ^ (((state[2] as u64) << 32) | (state[3] as u64))
        ^ (((state[4] as u64) << 32) | (state[5] as u64))
        ^ (((state[6] as u64) << 32) | (state[7] as u64))
}

fn main() {
    let crc_table = make_crc32_table();
    let mut dot_a = vec![0.0f64; DOT_LEN];
    let mut dot_b = vec![0.0f64; DOT_LEN];
    let mut sax_x = vec![0.0f32; SAXPY_LEN];
    let mut sax_y = vec![0.0f32; SAXPY_LEN];
    let mut mm_a = vec![0.0f64; MATMUL_TOTAL];
    let mut mm_b = vec![0.0f64; MATMUL_TOTAL];
    let mut mm_c = vec![0.0f64; MATMUL_TOTAL];
    let mut crc_buf = vec![0u8; CRC32_LEN];
    let mut json_buf = vec![0u8; JSON_TOTAL_LEN];
    let mut qsort_buf = vec![0u64; QSORT_TOTAL];
    let mut sha_buf = vec![0u8; SHA256_LEN];

    let names = [
        "dot_f64", "saxpy_f32", "matmul_f64", "mandelbrot",
        "crc32_stream", "fnv1a_json_scan", "quicksort_u64", "sha256_bench",
    ];
    let mut samples = [[0u64; 6]; 8];
    let mut hashes = [0u64; 8];

    for run in 0..6 {
        init_dot_f64(&mut dot_a, &mut dot_b);
        let t0 = Instant::now();
        hashes[0] = unsafe { run_dot_f64(dot_a.as_mut_ptr(), dot_b.as_ptr(), DOT_LEN) };
        samples[0][run] = t0.elapsed().as_nanos() as u64;

        init_saxpy_f32(&mut sax_x, &mut sax_y);
        let t0 = Instant::now();
        hashes[1] = unsafe { run_saxpy_f32(sax_y.as_mut_ptr(), sax_x.as_ptr(), SAXPY_LEN) };
        samples[1][run] = t0.elapsed().as_nanos() as u64;

        init_matmul_f64(&mut mm_a, &mut mm_b, &mut mm_c);
        let t0 = Instant::now();
        hashes[2] = unsafe { run_matmul_f64(mm_c.as_mut_ptr(), mm_a.as_mut_ptr(), mm_b.as_ptr()) };
        samples[2][run] = t0.elapsed().as_nanos() as u64;

        let t0 = Instant::now();
        hashes[3] = run_mandelbrot();
        samples[3][run] = t0.elapsed().as_nanos() as u64;

        init_crc32_buf(&mut crc_buf);
        let t0 = Instant::now();
        hashes[4] = unsafe { run_crc32_stream(crc_table.as_ptr(), crc_buf.as_mut_ptr(), CRC32_LEN) };
        samples[4][run] = t0.elapsed().as_nanos() as u64;

        init_json_payload(&mut json_buf);
        let t0 = Instant::now();
        hashes[5] = unsafe { run_fnv1a_json_scan(json_buf.as_mut_ptr(), JSON_TOTAL_LEN) };
        samples[5][run] = t0.elapsed().as_nanos() as u64;

        init_quicksort_buf(&mut qsort_buf);
        let t0 = Instant::now();
        hashes[6] = unsafe { run_quicksort_u64(qsort_buf.as_mut_ptr()) };
        samples[6][run] = t0.elapsed().as_nanos() as u64;

        init_sha256_buf(&mut sha_buf);
        let t0 = Instant::now();
        hashes[7] = unsafe { run_sha256(sha_buf.as_ptr(), SHA256_LEN) };
        samples[7][run] = t0.elapsed().as_nanos() as u64;
    }

    let mut total_ns = 0u64;
    for k in 0..8 {
        let s = &mut samples[k][1..6];
        s.sort_unstable();
        let med = s[2];
        total_ns += med;
        println!("KERNEL {:<16} {:>12} 0x{:016x}", names[k], med, hashes[k]);
    }
    println!("TOTAL  {}", total_ns);
}
