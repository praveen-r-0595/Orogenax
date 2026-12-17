@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;
@group(0) @binding(1) var<storage, read> in_0: array<f32>;
@group(0) @binding(2) var<storage, read> in_1: array<f32>;
@group(0) @binding(3) var<storage, read> in_2: array<f32>;
@group(0) @binding(4) var<storage, read> in_3: array<f32>;
@group(0) @binding(5) var<storage, read> in_sel: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_field: array<f32>;

fn pick_input(i: u32, idx: u32) -> f32 {
    if (i == 0u) { return in_0[idx]; }
    if (i == 1u) { return in_1[idx]; }
    if (i == 2u) { return in_2[idx]; }
    return in_3[idx];
}

@compute @workgroup_size(16, 16, 1)
fn cs_multi_switch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let has_sel = (uniforms.u.w & 1u) != 0u;

    if (!has_sel) {
        let pick = uniforms.u.y % 4u;
        out_field[idx] = pick_input(pick, idx);
        return;
    }

    let s = clamp(in_sel[idx], 0.0, 1.0) * 3.0;
    let i0 = min(u32(floor(s)), 3u);
    let i1 = min(i0 + 1u, 3u);
    let frac = s - f32(i0);
    let blend = clamp(uniforms.p0.x, 0.0, 1.0);
    let t = select(
        smoothstep(0.5 - 0.5 * blend, 0.5 + 0.5 * blend, frac),
        select(0.0, 1.0, frac >= 0.5),
        blend <= 1e-4
    );
    out_field[idx] = mix(pick_input(i0, idx), pick_input(i1, idx), t);
}
