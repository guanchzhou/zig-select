//! Maximal marginal relevance (Carbonell and Goldstein 1998): order items so that each next one
//! maximises lambda * relevance - (1 - lambda) * (largest similarity to an item already chosen).
//! The first item is the most relevant. Ties go to the lowest index.

const std = @import("std");

/// `sim` is the row-major n x n similarity matrix. Writes all n indices into `out` in MMR order;
/// `scratch` must hold n values.
pub fn order(rel: []const f64, sim: []const f64, lambda: f64, out: []u32, scratch: []f64) error{ Overflow, LengthMismatch }!void {
    const n = rel.len;
    if (n > std.math.maxInt(u32)) return error.Overflow;
    if (sim.len != try std.math.mul(usize, n, n) or out.len < n or scratch.len < n) return error.LengthMismatch;
    const max_sim = scratch[0..n];
    // max_sim[i] is item i's largest similarity to the chosen items; +inf marks a chosen item.
    @memset(max_sim, -std.math.inf(f64));
    var chosen: usize = 0;
    while (chosen < n) : (chosen += 1) {
        var best: usize = n;
        var best_score: f64 = -std.math.inf(f64);
        var fallback: usize = n;
        for (0..n) |i| {
            if (max_sim[i] == std.math.inf(f64)) continue; // already chosen
            if (fallback == n) fallback = i;
            const rel_term: f64 = if (lambda == 0) 0 else lambda * rel[i];
            const pen_term: f64 = if (chosen == 0 or lambda == 1) 0 else (1 - lambda) * max_sim[i];
            const score = rel_term - pen_term;
            if (std.math.isNan(score)) continue;
            if (best == n or score > best_score) {
                best = i;
                best_score = score;
            }
        }
        if (best == n) best = fallback;
        out[chosen] = @intCast(best);
        for (0..n) |i| {
            if (max_sim[i] == std.math.inf(f64)) continue;
            const raw = sim[i * n + best];
            if (std.math.isNan(raw)) continue;
            const s = @min(raw, std.math.floatMax(f64));
            if (s > max_sim[i]) max_sim[i] = s;
        }
        max_sim[best] = std.math.inf(f64);
    }
}

test "a near duplicate is pushed down" {
    // Items 0 and 1 are duplicates; 2 is less relevant but different.
    const rel = [_]f64{ 0.9, 0.89, 0.6 };
    const sim = [_]f64{
        1.0,  0.99, 0.1,
        0.99, 1.0,  0.1,
        0.1,  0.1,  1.0,
    };
    var out: [3]u32 = undefined;
    var scratch: [3]f64 = undefined;
    try order(&rel, &sim, 0.5, &out, &scratch);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 1 }, &out);
}

test "lambda 1 is the relevance order" {
    const rel = [_]f64{ 0.2, 0.9, 0.5 };
    const sim = [_]f64{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    var out: [3]u32 = undefined;
    var scratch: [3]f64 = undefined;
    try order(&rel, &sim, 1.0, &out, &scratch);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 0 }, &out);
}

test "non-finite similarity does not corrupt chosen sentinel" {
    const inf = std.math.inf(f64);
    const rel = [_]f64{ 1.0, 0.5 };
    const sim = [_]f64{ inf, inf, inf, inf };
    var out: [2]u32 = undefined;
    var scratch: [2]f64 = undefined;
    try order(&rel, &sim, 0.5, &out, &scratch);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, &out);
}

test "rejects mismatched lengths" {
    var out: [2]u32 = undefined;
    var scratch: [2]f64 = undefined;
    const rel = [_]f64{ 1, 0.5 };
    try std.testing.expectError(error.LengthMismatch, order(&rel, &.{ 1, 0, 0 }, 0.5, &out, &scratch));
    try std.testing.expectError(error.LengthMismatch, order(&rel, &.{ 1, 0, 0, 1 }, 0.5, out[0..1], &scratch));
    try std.testing.expectError(error.LengthMismatch, order(&rel, &.{ 1, 0, 0, 1 }, 0.5, &out, scratch[0..1]));
}

test "lambda 1 and lambda 0 handle -inf and NaN safely" {
    const nan = std.math.nan(f64);
    const ninf = -std.math.inf(f64);
    var out: [3]u32 = undefined;
    var scratch: [3]f64 = undefined;

    // lambda == 1.0 must not turn 0.0 * (-inf) into NaN.
    const sim_ninf = [_]f64{
        ninf, ninf, ninf,
        ninf, ninf, ninf,
        ninf, ninf, ninf,
    };
    try order(&.{ 0.2, 0.9, 0.5 }, &sim_ninf, 1.0, &out, &scratch);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 0 }, &out);

    // lambda == 0.0 ignores NaN relevance cleanly.
    const sim_div = [_]f64{
        1.0, 0.9, 0.1,
        0.9, 1.0, 0.1,
        0.1, 0.1, 1.0,
    };
    try order(&.{ nan, 0.5, 0.2 }, &sim_div, 0.0, &out, &scratch);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 1 }, &out);

    // rel[0] == NaN must not win round 0 over finite items.
    try order(&.{ nan, 0.5, 0.9 }, &sim_div, 1.0, &out, &scratch);
    try std.testing.expectEqualSlices(u32, &.{ 2, 1, 0 }, &out);

    // NaN similarity must not turn into floatMax via @min(NaN, floatMax).
    const sim_nan = [_]f64{
        1.0, nan, 0.8,
        nan, 1.0, 0.8,
        0.8, 0.8, 1.0,
    };
    try order(&.{ 1.0, 0.9, 0.85 }, &sim_nan, 0.5, &out, &scratch);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, &out);
}
