//! Raw (`unsafe`) Rust CLBG spectralnorm (N = 5500) — matches C & Blood Raw.

#[inline(always)]
fn a(i: usize, j: usize) -> f64 {
    1.0 / (((i + j) * (i + j + 1) / 2 + i + 1) as f64)
}

#[inline(never)]
unsafe fn av(n: usize, v: *const f64, out: *mut f64) {
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..n {
            sum += a(i, j) * *v.add(j);
        }
        *out.add(i) = sum;
    }
}

#[inline(never)]
unsafe fn atv(n: usize, v: *const f64, out: *mut f64) {
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..n {
            sum += a(j, i) * *v.add(j);
        }
        *out.add(i) = sum;
    }
}

unsafe fn atav(n: usize, v: *const f64, out: *mut f64, tmp: *mut f64) {
    av(n, v, tmp);
    atv(n, tmp, out);
}

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(5500);
    let mut u = vec![1.0f64; n];
    let mut v = vec![0.0f64; n];
    let mut tmp = vec![0.0f64; n];

    unsafe {
        for _ in 0..10 {
            atav(n, u.as_ptr(), v.as_mut_ptr(), tmp.as_mut_ptr());
            atav(n, v.as_ptr(), u.as_mut_ptr(), tmp.as_mut_ptr());
        }
        let mut vbv = 0.0;
        let mut vv = 0.0;
        for i in 0..n {
            vbv += *u.as_ptr().add(i) * *v.as_ptr().add(i);
            vv += *v.as_ptr().add(i) * *v.as_ptr().add(i);
        }
        println!("{:.9}", (vbv / vv).sqrt());
    }
}
