// M13 expert residency: MoE kernels run in up to two passes over the same slots. emap[e]
// gives logical expert e's index in the bound weight buffer, with bit 31 set when the
// expert is cold (not in the VRAM pool: the cold pass binds pinned host memory or a VRAM
// slot it was copied into). The includer declares `emap` and the push constant `use_map`:
//   0: no map (index = e)    1: hot pass (skip cold experts)    2: cold pass (skip hot)
// Returns false when this workgroup's expert belongs to the other pass.
bool emap_lookup(uint e, out uint idx) {
    if (use_map == 0u) {
        idx = e;
        return true;
    }
    const uint m = emap[e];
    idx = m & 0x7FFFFFFFu;
    return ((m >> 31) != 0u) == (use_map == 2u);
}
