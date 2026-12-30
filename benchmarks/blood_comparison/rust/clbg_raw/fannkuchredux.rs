//! Raw (`unsafe`) Rust CLBG fannkuchredux (fixed N = 12) — matches C `fannkuchredux_fixed.c` & Blood.

const N: usize = 12;

#[inline(never)]
unsafe fn fannkuch() -> (i32, i32) {
    let mut perm = [0i32; N];
    let mut perm1 = [0i32; N];
    let mut count = [0i32; N];

    for i in 0..N {
        *perm1.get_unchecked_mut(i) = i as i32;
    }

    let mut max_flips = 0i32;
    let mut checksum = 0i32;
    let mut r = N;
    let mut nperm = 0u64;

    loop {
        while r != 1 {
            *count.get_unchecked_mut(r - 1) = r as i32;
            r -= 1;
        }

        for i in 0..N {
            *perm.get_unchecked_mut(i) = *perm1.get_unchecked(i);
        }

        let mut flips = 0i32;
        let mut k = *perm.get_unchecked(0) as usize;
        while k != 0 {
            let k2 = (k + 1) >> 1;
            for i in 0..k2 {
                let tmp = *perm.get_unchecked(i);
                *perm.get_unchecked_mut(i) = *perm.get_unchecked(k - i);
                *perm.get_unchecked_mut(k - i) = tmp;
            }
            flips += 1;
            k = *perm.get_unchecked(0) as usize;
        }

        if flips > max_flips { max_flips = flips; }
        checksum += if (nperm & 1) == 0 { flips } else { -flips };
        nperm += 1;

        loop {
            if r == N { return (checksum, max_flips); }
            let perm0 = *perm1.get_unchecked(0);
            for i in 0..r {
                *perm1.get_unchecked_mut(i) = *perm1.get_unchecked(i + 1);
            }
            *perm1.get_unchecked_mut(r) = perm0;
            let cr = count.get_unchecked_mut(r);
            *cr -= 1;
            if *cr > 0 { break; }
            r += 1;
        }
    }
}

fn main() {
    let (checksum, max_flips) = unsafe { fannkuch() };
    println!("{}", checksum);
    println!("Pfannkuchen({}) = {}", N, max_flips);
}
