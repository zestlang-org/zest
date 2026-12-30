//! Raw (`unsafe`) Rust CLBG binarytrees (N = 21) — 16-byte Node with per-node alloc/dealloc,
//! matching C `binarytrees.c` and Blood `binarytrees.blood` 1-to-1.

use std::alloc::{alloc, dealloc, Layout};
use std::ptr;

#[repr(C)]
struct Node {
    left: *mut Node,
    right: *mut Node,
}

const NODE_LAYOUT: Layout = Layout::new::<Node>();

#[inline(always)]
unsafe fn new_node(left: *mut Node, right: *mut Node) -> *mut Node {
    let p = alloc(NODE_LAYOUT) as *mut Node;
    (*p).left = left;
    (*p).right = right;
    p
}

unsafe fn bottom_up_tree(depth: i32) -> *mut Node {
    if depth > 0 {
        new_node(bottom_up_tree(depth - 1), bottom_up_tree(depth - 1))
    } else {
        new_node(ptr::null_mut(), ptr::null_mut())
    }
}

unsafe fn item_check(tree: *const Node) -> i64 {
    if (*tree).left.is_null() {
        1
    } else {
        1 + item_check((*tree).left) + item_check((*tree).right)
    }
}

unsafe fn delete_tree(tree: *mut Node) {
    if !(*tree).left.is_null() {
        delete_tree((*tree).left);
        delete_tree((*tree).right);
    }
    dealloc(tree as *mut u8, NODE_LAYOUT);
}

fn main() {
    let n: i32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(21);
    let min_depth = 4;
    let max_depth = if min_depth + 2 > n { min_depth + 2 } else { n };

    unsafe {
        let stretch_depth = max_depth + 1;
        let stretch_tree = bottom_up_tree(stretch_depth);
        println!("stretch tree of depth {}\t check: {}", stretch_depth, item_check(stretch_tree));
        delete_tree(stretch_tree);

        let long_lived_tree = bottom_up_tree(max_depth);

        let mut depth = min_depth;
        while depth <= max_depth {
            let iterations = 1 << (max_depth - depth + min_depth);
            let mut check: i64 = 0;
            for _ in 0..iterations {
                let temp_tree = bottom_up_tree(depth);
                check += item_check(temp_tree);
                delete_tree(temp_tree);
            }
            println!("{}\t trees of depth {}\t check: {}", iterations, depth, check);
            depth += 2;
        }

        println!("long lived tree of depth {}\t check: {}", max_depth, item_check(long_lived_tree));
        delete_tree(long_lived_tree);
    }
}
