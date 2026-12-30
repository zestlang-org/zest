const std = @import("std");
const testing = std.testing;

const NodeTag = enum(u32) {
    leaf = 1,
    unary = 2,
    binary = 3,
    chain = 4,
    list = 5,
    skip = 6,
    invalid = 99,
};

const ExprNode = extern struct {
    tag: u32,
    value: i64,
    left: ?*const ExprNode,
    right: ?*const ExprNode,
};

const WalkCtx = extern struct {
    target: i64,
    visited: usize,
};

const WalkerFn = *const fn (?*const ExprNode, ?*anyopaque) callconv(.c) bool;

noinline fn checkDepthDummy() callconv(.c) void {
    std.mem.doNotOptimizeAway(@as(u64, 1));
}

noinline fn coldErrorTrap(tag: u32) callconv(.c) noreturn {
    std.debug.panic("unexpected node tag {d}", .{tag});
}

// Mirrors `expression_tree_walker_impl`: early null guard + switch with jump table +
// `if (self(child, walker, ctx)) return true; return false;` self-tail-recursion +
// cold `else` arm with `@branchHint(.cold)` + `unreachable`.
export fn walkExprTree(node: ?*const ExprNode, walker: WalkerFn, ctx: ?*anyopaque) callconv(.c) bool {
    if (node == null) return false;
    checkDepthDummy();
    const n = node.?;
    switch (n.tag) {
        1 => {
            const wctx: *WalkCtx = @ptrCast(@alignCast(ctx.?));
            wctx.visited += 1;
            return n.value == wctx.target;
        },
        2 => {
            if (walkExprTree(n.left, walker, ctx)) return true;
        },
        3 => {
            if (walker(n.left, ctx)) return true;
            if (walkExprTree(n.right, walker, ctx)) return true;
        },
        4 => {
            return walkExprTree(n.left, walker, ctx);
        },
        5 => {
            if (walkExprTree(n.left, walker, ctx)) return true;
            if (walker(n.right, ctx)) return true;
        },
        6 => {},
        else => {
            @branchHint(.cold);
            coldErrorTrap(n.tag);
        },
    }
    return false;
}

fn myWalker(node: ?*const ExprNode, ctx: ?*anyopaque) callconv(.c) bool {
    if (node == null) return false;
    return walkExprTree(node, myWalker, ctx);
}

// Escaping stack address passed down recursive calls MUST NOT apply TRE (each frame
// must preserve its own distinct stack slot address!).
const StackLink = extern struct {
    prev: ?*const StackLink,
    val: i64,
};

noinline fn stackEscapeRecurse(prev: ?*const StackLink, depth: i64) callconv(.c) i64 {
    if (depth == 0) {
        var sum: i64 = 0;
        var cur = prev;
        while (cur) |c| {
            sum += c.val;
            cur = c.prev;
        }
        return sum;
    }
    var link: StackLink = .{ .prev = prev, .val = depth };
    return stackEscapeRecurse(&link, depth - 1);
}

// Non-tail recursion (uses result after recursive call) MUST NOT apply TRE.
noinline fn factNonTail(n: i64) callconv(.c) i64 {
    if (n <= 1) return 1;
    return n * factNonTail(n - 1);
}

// Tiny guarded-loop helper with indirect callback (`MemoryContextCallResetCallbacks` pattern).
const CbNode = extern struct {
    func: *const fn (?*anyopaque) callconv(.c) void,
    arg: ?*anyopaque,
    next: ?*CbNode,
};

const FakeCtx = extern struct {
    cbs: ?*CbNode,
    deleted: usize,
};

fn runCallbacks(ctx: *FakeCtx) callconv(.c) void {
    while (ctx.cbs) |cb| {
        ctx.cbs = cb.next;
        cb.func(cb.arg);
    }
}

noinline fn deleteCtxLoop(ctxs: [*]FakeCtx, count: usize) callconv(.c) usize {
    var total: usize = 0;
    for (0..count) |i| {
        runCallbacks(&ctxs[i]);
        ctxs[i].deleted += 1;
        total += ctxs[i].deleted;
    }
    return total;
}

fn bumpCounter(arg: ?*anyopaque) callconv(.c) void {
    const p: *usize = @ptrCast(@alignCast(arg.?));
    p.* += 10;
}

test "Wave I10: deep self-tail-recursive tree walk (50k chain without stack overflow)" {
    const allocator = testing.allocator;
    const N: usize = 50_000;
    const nodes = try allocator.alloc(ExprNode, N);
    defer allocator.free(nodes);

    nodes[N - 1] = .{ .tag = 1, .value = 4242, .left = null, .right = null };
    var i: usize = N - 1;
    while (i > 0) {
        i -= 1;
        nodes[i] = .{
            .tag = if ((i & 1) == 0) 2 else 4,
            .value = @intCast(i),
            .left = &nodes[i + 1],
            .right = null,
        };
    }

    var ctx: WalkCtx = .{ .target = 4242, .visited = 0 };
    try testing.expect(walkExprTree(&nodes[0], myWalker, &ctx));
    try testing.expectEqual(@as(usize, 1), ctx.visited);

    var ctx_miss: WalkCtx = .{ .target = 9999, .visited = 0 };
    try testing.expect(!walkExprTree(&nodes[0], myWalker, &ctx_miss));
    try testing.expectEqual(@as(usize, 1), ctx_miss.visited);

    // Binary + list arms
    var leaf_a: ExprNode = .{ .tag = 1, .value = 7, .left = null, .right = null };
    var leaf_b: ExprNode = .{ .tag = 1, .value = 99, .left = null, .right = null };
    var bin: ExprNode = .{ .tag = 3, .value = 0, .left = &leaf_a, .right = &leaf_b };
    var ctx_bin: WalkCtx = .{ .target = 99, .visited = 0 };
    try testing.expect(walkExprTree(&bin, myWalker, &ctx_bin));
    try testing.expectEqual(@as(usize, 2), ctx_bin.visited);
}

test "Wave I10: escaping stack-slot recursion and non-tail recursion remain exact" {
    try testing.expectEqual(@as(i64, 55), stackEscapeRecurse(null, 10));
    try testing.expectEqual(@as(i64, 3628800), factNonTail(10));
}

test "Wave I10: tiny guarded-loop indirect callback helper" {
    var acc: usize = 0;
    var cb2: CbNode = .{ .func = bumpCounter, .arg = &acc, .next = null };
    var cb1: CbNode = .{ .func = bumpCounter, .arg = &acc, .next = &cb2 };
    var ctxs = [_]FakeCtx{
        .{ .cbs = null, .deleted = 0 },
        .{ .cbs = &cb1, .deleted = 0 },
        .{ .cbs = null, .deleted = 0 },
    };
    const total = deleteCtxLoop(&ctxs, ctxs.len);
    try testing.expectEqual(@as(usize, 3), total);
    try testing.expectEqual(@as(usize, 20), acc);
    try testing.expect(ctxs[1].cbs == null);
}
