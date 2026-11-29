// Columns of one GEMV workgroup (gemv_q.glsl, gemv_q_q4k.comp). The includer declares NCOL,
// the Ids buffer `ids`, the push constants use_ids / cols / grouped, and emap.glsl.
//
//   grouped != 0 (E experts; NCOL slots per tile): Ids holds moe_group's output, built with
//     tile height NCOL: [0, E) counts, [E, 2E) offsets, [2E, 2E+S) slot ids per expert, then
//     the tile list (e | m0 << 8, 0xFFFFFFFF after the last). gl_WorkGroupID.y indexes the
//     tile list; the columns are the tile's slots, all routed to expert e.
//   use_ids != 0 (NCOL = 1): column gl_WorkGroupID.y, expert ids[column].
//   otherwise (dense): columns gl_WorkGroupID.y · NCOL + j for j < NCOL, below `cols`.
//
// Sets `expert` (index in the bound weights), `colv` (unused entries repeat the last column)
// and `nc` (columns used). Returns false when the workgroup has nothing to do: past the last
// tile, or its expert belongs to the other residency pass (emap.glsl). Uniform per workgroup.
bool gemv_columns(out uint expert, out uint colv[NCOL], out uint nc) {
    expert = 0u;
    nc = 0u;
    for (uint j = 0; j < NCOL; ++j) {
        colv[j] = 0u;
    }
    if (grouped != 0u) {
        const uint tile = ids[2u * grouped + cols + gl_WorkGroupID.y];
        if (tile == 0xFFFFFFFFu) {
            return false;
        }
        const uint e = tile & 0xFFu, m0 = tile >> 8;
        const uint cnt = ids[e];
        if (m0 >= cnt || !emap_lookup(e, expert)) {
            return false;
        }
        nc = min(NCOL, cnt - m0);
        const uint base = 2u * grouped + ids[grouped + e] + m0;
        for (uint j = 0; j < NCOL; ++j) {
            colv[j] = ids[base + min(j, nc - 1u)];
        }
        return true;
    }
    if (use_ids != 0u) {
        const uint c = gl_WorkGroupID.y;
        if (!emap_lookup(ids[c], expert)) {
            return false;
        }
        nc = 1u;
        for (uint j = 0; j < NCOL; ++j) {
            colv[j] = c;
        }
        return true;
    }
    const uint c0 = gl_WorkGroupID.y * NCOL;
    if (c0 >= cols) {
        return false;
    }
    nc = min(NCOL, cols - c0);
    for (uint j = 0; j < NCOL; ++j) {
        colv[j] = c0 + min(j, nc - 1u);
    }
    return true;
}
