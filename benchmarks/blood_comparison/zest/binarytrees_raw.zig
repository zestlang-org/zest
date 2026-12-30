//! Raw-pointer CLBG binarytrees (N = 21) matching C (`binarytrees.c`) and Blood (`binarytrees.blood`)
//! 1-to-1: 16 bytes per node (`left: ?*Node, right: ?*Node`), per-node `c_allocator` (`malloc`/`free`).

const std = @import("std");

const Node = struct {
    left: ?*Node,
    right: ?*Node,
};

pub const Result = struct {
    stretch_check: i64,
    total_check: i64,
    long_lived_check: i64,
};

fn bottomUpTree(depth: i32) !*Node {
    const raw = std.c.malloc(@sizeOf(Node)) orelse return error.OutOfMemory;
    const node: *Node = @ptrCast(@alignCast(raw));
    if (depth > 0) {
        node.* = .{
            .left = try bottomUpTree(depth - 1),
            .right = try bottomUpTree(depth - 1),
        };
    } else {
        node.* = .{ .left = null, .right = null };
    }
    return node;
}

fn itemCheck(tree: *const Node) i64 {
    const left = tree.left orelse return 1;
    return 1 + itemCheck(left) + itemCheck(tree.right.?);
}

fn deleteTree(tree: *Node) void {
    if (tree.left) |left| {
        deleteTree(left);
        deleteTree(tree.right.?);
    }
    std.c.free(tree);
}

pub noinline fn runBinaryTreesRaw(n: i32) !Result {
    const min_depth: i32 = 4;
    const max_depth: i32 = if (min_depth + 2 > n) min_depth + 2 else n;

    const stretch_depth = max_depth + 1;
    const stretch_tree = try bottomUpTree(stretch_depth);
    const stretch_check = itemCheck(stretch_tree);
    deleteTree(stretch_tree);

    const long_lived_tree = try bottomUpTree(max_depth);
    defer deleteTree(long_lived_tree);

    var total_check: i64 = 0;
    var depth: i32 = min_depth;
    while (depth <= max_depth) : (depth += 2) {
        const shift: u5 = @intCast(max_depth - depth + min_depth);
        const iterations: i32 = @as(i32, 1) << shift;
        var check: i64 = 0;
        var i: i32 = 0;
        while (i < iterations) : (i += 1) {
            const temp_tree = try bottomUpTree(depth);
            check += itemCheck(temp_tree);
            deleteTree(temp_tree);
        }
        total_check += check;
    }

    const long_lived_check = itemCheck(long_lived_tree);
    return .{
        .stretch_check = stretch_check,
        .total_check = total_check,
        .long_lived_check = long_lived_check,
    };
}
