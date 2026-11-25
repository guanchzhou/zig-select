//! Budgeted maximisation of a facility-location objective with a relevance term
//! (Lin and Bilmes 2011):
//!
//!     F(S) = sum_i rel[i] * max_{j in S} max(sim(i, j), 0) + lambda * sum_{j in S} rel[j]
//!
//! F is monotone and submodular for rel >= 0. The cost-scaled greedy repeatedly adds the unit
//! with the largest gain / cost^p among those that still fit, and stops when no fitting unit
//! has a positive gain. The result is the better of that set and the best single unit that
//! fits, which is the step that gives the budgeted greedy its constant-factor guarantee.
//! Ties go to the lowest index.

const std = @import("std");

pub const Result = struct {
    kept: usize,
    cost: u64,
    value: f64,
};

inline fn posSim(x: f64) f64 {
    return if (x > 0) x else if (std.math.isNan(x)) x else 0;
}

fn objectiveOf(rel: []const f64, sim: []const f64, lambda: f64, set: []const u32) f64 {
    const n = rel.len;
    var total: f64 = 0;
    for (0..n) |i| {
        var best: f64 = 0;
        for (set) |j| {
            const s = posSim(sim[i * n + j]);
            if (std.math.isNan(s)) return s;
            if (s > best) best = s;
        }
        total += rel[i] * best;
    }
    for (set) |j| total += lambda * rel[j];
    return total;
}

/// `sim` is row-major n x n. `rel` must be non-negative, `p` non-negative and finite, and
/// `lambda` finite. Writes the chosen indices, in the order they were added, into `out`.
pub fn select(
    gpa: std.mem.Allocator,
    rel: []const f64,
    sim: []const f64,
    costs: []const u32,
    budget: u64,
    lambda: f64,
    p: f64,
    out: []u32,
) !Result {
    const n = rel.len;
    if (n > std.math.maxInt(u32)) return error.Overflow;
    if (sim.len != try std.math.mul(usize, n, n) or costs.len != n or out.len < n) return error.LengthMismatch;
    if (!(p >= 0 and std.math.isFinite(p)) or !std.math.isFinite(lambda)) return error.InvalidParameter;

    const cover = try gpa.alloc(f64, n);
    defer gpa.free(cover);
    @memset(cover, 0);
    const taken = try gpa.alloc(bool, n);
    defer gpa.free(taken);
    @memset(taken, false);
    const inv_weight = try gpa.alloc(f64, n);
    defer gpa.free(inv_weight);
    for (costs, inv_weight) |cost, *iw| {
        if (p == 0) {
            iw.* = 1.0;
        } else if (cost == 0) {
            iw.* = std.math.inf(f64);
        } else {
            iw.* = 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(cost)), p);
        }
    }

    var kept: usize = 0;
    var used: u64 = 0;
    var value: f64 = 0;
    var single: ?u32 = null;
    var single_value: f64 = 0;
    while (true) {
        var best: ?usize = null;
        var best_ratio: f64 = 0;
        var best_gain: f64 = 0;
        for (0..n) |j| {
            if (taken[j] or costs[j] > budget - used) continue;
            var gain: f64 = if (lambda == 0) 0 else lambda * rel[j];
            for (0..n) |i| {
                const s = posSim(sim[i * n + j]);
                if (std.math.isNan(s)) {
                    gain = s;
                    break;
                }
                if (s > cover[i]) gain += rel[i] * (s - cover[i]);
            }
            if (!(gain > 0)) continue;
            if (kept == 0 and (single == null or gain > single_value)) {
                single = @intCast(j);
                single_value = gain;
            }
            const iw = inv_weight[j];
            const ratio = if (std.math.isInf(iw)) std.math.inf(f64) else gain * iw;
            if (std.math.isNan(ratio)) continue;
            if (best == null or ratio > best_ratio or (ratio == best_ratio and gain > best_gain)) {
                best = j;
                best_ratio = ratio;
                best_gain = gain;
            }
        }
        const j = best orelse break;
        taken[j] = true;
        out[kept] = @intCast(j);
        kept += 1;
        used += costs[j];
        value += best_gain;
        for (0..n) |i| {
            const s = posSim(sim[i * n + j]);
            if (s > cover[i]) cover[i] = s;
        }
    }

    if (single) |s| if (single_value > value) {
        out[0] = s;
        return .{ .kept = 1, .cost = costs[s], .value = single_value };
    };
    return .{ .kept = kept, .cost = used, .value = value };
}

test "covers two topics instead of repeating one" {
    // Units 0 and 1 cover the same topic; unit 2 covers another. Equal costs.
    const rel = [_]f64{ 0.9, 0.85, 0.5 };
    const sim = [_]f64{
        1.0,  0.95, 0.0,
        0.95, 1.0,  0.0,
        0.0,  0.0,  1.0,
    };
    const costs = [_]u32{ 100, 100, 100 };
    var out: [3]u32 = undefined;
    const r = try select(std.testing.allocator, &rel, &sim, &costs, 200, 0, 1, &out);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2 }, out[0..r.kept]);
}

test "objective of the chosen set equals the accumulated gains" {
    const rel = [_]f64{ 0.7, 0.2, 0.6, 0.4 };
    const sim = [_]f64{
        1.0, 0.3, 0.5, 0.1,
        0.3, 1.0, 0.2, 0.8,
        0.5, 0.2, 1.0, 0.4,
        0.1, 0.8, 0.4, 1.0,
    };
    const costs = [_]u32{ 50, 20, 80, 30 };
    var out: [4]u32 = undefined;
    const r = try select(std.testing.allocator, &rel, &sim, &costs, 120, 0.5, 0.5, &out);
    try std.testing.expectApproxEqAbs(objectiveOf(&rel, &sim, 0.5, out[0..r.kept]), r.value, 1e-12);
}

test "a NaN gain is never selected" {
    const rel = [_]f64{ std.math.nan(f64), 0.5 };
    const sim = [_]f64{ 1, 0, 0, 1 };
    const costs = [_]u32{ 1, 1 };
    var out: [2]u32 = undefined;
    const r = try select(std.testing.allocator, &rel, &sim, &costs, 1, 0, 1, &out);
    try std.testing.expectEqualSlices(u32, &.{1}, out[0..r.kept]);
}

test "rejects mismatched lengths" {
    const gpa = std.testing.allocator;
    const rel = [_]f64{ 1, 0.5 };
    const sim = [_]f64{ 1, 0, 0, 1 };
    var out: [2]u32 = undefined;
    try std.testing.expectError(error.LengthMismatch, select(gpa, &rel, sim[0..3], &.{ 1, 1 }, 2, 0, 1, &out));
    try std.testing.expectError(error.LengthMismatch, select(gpa, &rel, &sim, &.{1}, 2, 0, 1, &out));
    try std.testing.expectError(error.LengthMismatch, select(gpa, &rel, &sim, &.{ 1, 1 }, 2, 0, 1, out[0..1]));
}

test "rejects invalid p or lambda and handles NaN similarity without poisoning single_value" {
    const gpa = std.testing.allocator;
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    const rel = [_]f64{ 1.0, 0.5 };
    const sim = [_]f64{ 1, 0, 0, 1 };
    const costs = [_]u32{ 0, 1 };
    var out: [3]u32 = undefined;

    try std.testing.expectError(error.InvalidParameter, select(gpa, &rel, &sim, &costs, 2, 0, -1, out[0..2]));
    try std.testing.expectError(error.InvalidParameter, select(gpa, &rel, &sim, &costs, 2, 0, nan, out[0..2]));
    try std.testing.expectError(error.InvalidParameter, select(gpa, &rel, &sim, &costs, 2, 0, inf, out[0..2]));
    try std.testing.expectError(error.InvalidParameter, select(gpa, &rel, &sim, &costs, 2, nan, 1, out[0..2]));
    try std.testing.expectError(error.InvalidParameter, select(gpa, &rel, &sim, &costs, 2, inf, 1, out[0..2]));

    // NaN in sim for column 0 must not be masked to 0 and must not poison best_single for column 2.
    const rel3 = [_]f64{ 1.0, 0.1, 10.0 };
    const sim3 = [_]f64{
        nan, 0, 0,
        0,   1, 0,
        0,   0, 1,
    };
    const costs3 = [_]u32{ 1, 1, 100 };
    const r = try select(gpa, &rel3, &sim3, &costs3, 100, 0, 1, &out);
    try std.testing.expectEqualSlices(u32, &.{2}, out[0..r.kept]);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), r.value, 1e-12);
}
