//! Greedy MAP inference for a determinantal point process (Kulesza and Taskar 2012), with the
//! incremental Cholesky update of Chen, Zhang and Zhou (2018). Each step adds the item with the
//! largest remaining d_i^2, the factor by which it multiplies det(L_S); the run stops after
//! `max_items` items or when the best d_i^2 falls below `eps`. The first item is the one with the
//! largest L_ii. Ties go to the lowest index.

const std = @import("std");

/// Builds the quality-diversity kernel L_ij = q_i * <f_i, f_j> * q_j from n feature rows of
/// length d (row-major) into `l` (n x n, row-major).
pub fn kernel(features: []const f64, d: usize, quality: []const f64, l: []f64) error{ Overflow, LengthMismatch }!void {
    const n = quality.len;
    if (features.len != try std.math.mul(usize, n, d) or l.len != try std.math.mul(usize, n, n)) return error.LengthMismatch;
    for (0..n) |i| {
        for (i..n) |j| {
            var dot: f64 = 0;
            for (0..d) |k| dot += features[i * d + k] * features[j * d + k];
            const v = quality[i] * dot * quality[j];
            l[i * n + j] = v;
            l[j * n + i] = v;
        }
    }
}

/// Writes the chosen indices, in selection order, into `out` and returns how many were chosen.
pub fn greedy(gpa: std.mem.Allocator, l: []const f64, n: usize, max_items: usize, eps: f64, out: []u32) !usize {
    if (!(eps >= 0 and std.math.isFinite(eps))) return error.InvalidParameter;
    if (n > std.math.maxInt(u32)) return error.Overflow;
    if (l.len != try std.math.mul(usize, n, n) or out.len < @min(max_items, n)) return error.LengthMismatch;
    if (n == 0 or max_items == 0) return 0;
    const k_max = @min(max_items, n);
    // Transposed k_max x n layout: row r holds c_{r, 0..n} contiguously for SIMD updates.
    const cis = try gpa.alloc(f64, k_max * n);
    defer gpa.free(cis);
    @memset(cis, 0);
    const di2 = try gpa.alloc(f64, n);
    defer gpa.free(di2);
    for (0..n) |i| di2[i] = l[i * n + i];

    var j = argmax(di2) orelse return 0;
    if (di2[j] < eps or !(di2[j] > 0)) return 0;
    out[0] = @intCast(j);
    var count: usize = 1;
    const lanes = 4;
    const Vec = @Vector(lanes, f64);
    const vzero: Vec = @splat(0.0);
    while (count < k_max) {
        const k = count - 1;
        const dj = @sqrt(di2[j]);
        di2[j] = -std.math.inf(f64);
        const ck = cis[k * n ..][0..n];
        const lj = l[j * n ..][0..n];
        @memcpy(ck, lj);
        for (0..k) |r| {
            const cj_r = cis[r * n + j];
            const vcj: Vec = @splat(cj_r);
            const cr = cis[r * n ..][0..n];
            var i: usize = 0;
            while (i + lanes <= n) : (i += lanes) {
                const vck: Vec = ck[i..][0..lanes].*;
                const vcr: Vec = cr[i..][0..lanes].*;
                ck[i..][0..lanes].* = vck - vcj * vcr;
            }
            while (i < n) : (i += 1) ck[i] -= cj_r * cr[i];
        }
        const vdj: Vec = @splat(dj);
        var i: usize = 0;
        while (i + lanes <= n) : (i += lanes) {
            const vd: Vec = di2[i..][0..lanes].*;
            const active = vd > vzero;
            if (!@reduce(.Or, active)) {
                ck[i..][0..lanes].* = vzero;
                continue;
            }
            const ve: Vec = @as(Vec, ck[i..][0..lanes].*) / vdj;
            ck[i..][0..lanes].* = @select(f64, active, ve, vzero);
            di2[i..][0..lanes].* = @select(f64, active, vd - ve * ve, vd);
        }
        while (i < n) : (i += 1) {
            if (!(di2[i] > 0)) {
                ck[i] = 0;
                continue;
            }
            const e = ck[i] / dj;
            ck[i] = e;
            di2[i] -= e * e;
        }
        j = argmax(di2) orelse break;
        if (di2[j] < eps or !(di2[j] > 0)) break;
        out[count] = @intCast(j);
        count += 1;
    }
    return count;
}

fn argmax(xs: []const f64) ?usize {
    var best: ?usize = null;
    var best_val: f64 = -std.math.inf(f64);
    for (xs, 0..) |x, i| {
        if (!std.math.isFinite(x)) continue;
        if (best == null or x > best_val) {
            best = i;
            best_val = x;
        }
    }
    return best;
}

test "prefers a diverse second item over a near duplicate" {
    const f = [_]f64{
        1.0,   0.0,
        0.999, 0.0447,
        0.0,   1.0,
    };
    const q = [_]f64{ 1.0, 1.0, 0.9 };
    var l: [9]f64 = undefined;
    try kernel(&f, 2, &q, &l);
    var out: [3]u32 = undefined;
    const got = try greedy(std.testing.allocator, &l, 3, 2, 1e-10, &out);
    try std.testing.expectEqual(@as(usize, 2), got);
    try std.testing.expectEqual(@as(u32, 2), out[1]);
}

test "stops when the kernel has no more rank" {
    // Three items in a 1-dimensional space: rank 1, so only one item can be chosen.
    const f = [_]f64{ 1.0, 0.5, 0.25 };
    const q = [_]f64{ 1.0, 1.0, 1.0 };
    var l: [9]f64 = undefined;
    try kernel(&f, 1, &q, &l);
    var out: [3]u32 = undefined;
    const got = try greedy(std.testing.allocator, &l, 3, 3, 1e-10, &out);
    try std.testing.expectEqual(@as(usize, 1), got);
    try std.testing.expectEqual(@as(u32, 0), out[0]);
}

test "rank-0 kernel returns 0 items without dividing by zero" {
    const l = [_]f64{ 0, 0, 0, 0 };
    var out: [2]u32 = undefined;
    const got = try greedy(std.testing.allocator, &l, 2, 2, 1e-10, &out);
    try std.testing.expectEqual(@as(usize, 0), got);
}

test "rejects mismatched lengths" {
    const gpa = std.testing.allocator;
    var l: [4]f64 = undefined;
    var out: [2]u32 = undefined;
    try std.testing.expectError(error.LengthMismatch, kernel(&.{ 1, 0, 0 }, 2, &.{ 1, 1 }, &l));
    try std.testing.expectError(error.LengthMismatch, kernel(&.{ 1, 0, 0, 1 }, 2, &.{ 1, 1 }, l[0..3]));
    try std.testing.expectError(error.Overflow, kernel(&.{}, std.math.maxInt(usize), &.{ 1, 1 }, &l));
    try std.testing.expectError(error.LengthMismatch, greedy(gpa, l[0..3], 2, 2, 0, &out));
    try std.testing.expectError(error.LengthMismatch, greedy(gpa, &l, 2, 2, 0, out[0..1]));
    try std.testing.expectError(error.Overflow, greedy(gpa, &l, std.math.maxInt(usize), 2, 0, &out));
}

test "guards non-finite or negative eps, skips non-finite diagonals, and exercises SIMD path" {
    const gpa = std.testing.allocator;
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    var out: [6]u32 = undefined;
    const eye2 = [_]f64{ 1, 0, 0, 1 };
    try std.testing.expectError(error.InvalidParameter, greedy(gpa, &eye2, 2, 2, -1e-6, out[0..2]));
    try std.testing.expectError(error.InvalidParameter, greedy(gpa, &eye2, 2, 2, nan, out[0..2]));
    try std.testing.expectError(error.InvalidParameter, greedy(gpa, &eye2, 2, 2, inf, out[0..2]));

    // Non-finite diagonals at index 0 are skipped by argmax.
    const bad_diag = [_]f64{
        nan, 0, 0,
        0,   2, 0,
        0,   0, 1,
    };
    const got_bad = try greedy(gpa, &bad_diag, 3, 3, 1e-10, out[0..3]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, out[0..got_bad]);

    // n = 6 exercises the @Vector(4, f64) SIMD path and scalar tail across multiple steps.
    const f = [_]f64{
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
        1, 0, 0, 0,
        0, 1, 0, 0,
    };
    const q = [_]f64{ 1.0, 2.0, 3.0, 4.0, 0.5, 0.5 };
    var l6: [36]f64 = undefined;
    try kernel(&f, 4, &q, &l6);
    const got6 = try greedy(gpa, &l6, 6, 6, 1e-10, &out);
    try std.testing.expectEqualSlices(u32, &.{ 3, 2, 1, 0 }, out[0..got6]);
}
