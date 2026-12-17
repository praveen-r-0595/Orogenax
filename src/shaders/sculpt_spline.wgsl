@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;

// Sculpt / MaskPaint bindings
@group(0) @binding(1) var<storage, read> sc_in_base: array<f32>;
@group(0) @binding(2) var<storage, read> sc_delta_grid: array<f32>;
@group(0) @binding(3) var<storage, read_write> sc_out_field: array<f32>;

fn sample_delta_bilinear(uv: vec2<f32>, res: u32) -> f32 {
    let max_i = max(f32(res) - 1.0, 1.0);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(p);

    let v00 = sc_delta_grid[i0.y * res + i0.x];
    let v10 = sc_delta_grid[i0.y * res + i1.x];
    let v01 = sc_delta_grid[i1.y * res + i0.x];
    let v11 = sc_delta_grid[i1.y * res + i1.x];
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

@compute @workgroup_size(16, 16, 1)
fn cs_apply_sculpt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let delta_res = max(uniforms.u.y, 2u);
    let has_base = (uniforms.u.w & 1u) != 0u;
    let is_mask = (uniforms.u.w & 2u) != 0u;

    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
    let d = sample_delta_bilinear(uv, delta_res);
    let base = select(0.0, sc_in_base[idx], has_base);

    if (is_mask) {
        sc_out_field[idx] = clamp(base + d, 0.0, 1.0);
    } else {
        sc_out_field[idx] = clamp(base + d, -2.0, 4.0);
    }
}

// Spline evaluation bindings
struct SplineSegment {
    a: vec2<f32>,
    b: vec2<f32>,
    ha: f32,
    hb: f32,
    _pad: vec2<f32>,
};

@group(0) @binding(1) var<storage, read> sp_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> sp_segments: array<SplineSegment>;
@group(0) @binding(3) var<storage, read_write> sp_out_h: array<f32>;
@group(0) @binding(4) var<storage, read_write> sp_out_mask: array<f32>;
@group(0) @binding(5) var<storage, read_write> sp_out_dist: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_spline_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;

    let seg_count = uniforms.u.y;
    let kind = uniforms.u.z; // 0 = Road, 1 = River
    let has_in = (uniforms.u.w & 1u) != 0u;
    let base_h = select(0.25, sp_in_h[idx], has_in);

    let width = max(uniforms.p0.x, 0.002);
    let falloff = max(uniforms.p0.y, 0.002);
    let depth = uniforms.p0.z;

    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
    var min_d2 = 1e9;
    var best_h = base_h;

    for (var i = 0u; i < seg_count; i = i + 1u) {
        let seg = sp_segments[i];
        let ab = seg.b - seg.a;
        let denom = max(dot(ab, ab), 1e-8);
        let t = clamp(dot(uv - seg.a, ab) / denom, 0.0, 1.0);
        let closest = seg.a + ab * t;
        let diff = uv - closest;
        let d2 = dot(diff, diff);
        if (d2 < min_d2) {
            min_d2 = d2;
            best_h = mix(seg.ha, seg.hb, t);
        }
    }

    let d = sqrt(min_d2);
    let mask = 1.0 - smoothstep(width * 0.75, width + falloff * 0.35, d);
    let dist_field = clamp(1.0 - d / (width + falloff), 0.0, 1.0);

    var out_h = base_h;
    if (seg_count > 0u) {
        if (kind == 0u) {
            // Road: grade smoothly toward smoothed spline centerline elevation
            let blend = 1.0 - smoothstep(width, width + falloff, d);
            let strength = clamp(depth * 4.0 + 0.35, 0.0, 1.0);
            out_h = mix(base_h, best_h, blend * strength);
        } else {
            // River: carve U-shaped channel
            let carve_t = 1.0 - smoothstep(0.0, width + falloff, d);
            let carve = pow(carve_t, 1.6) * depth;
            out_h = clamp(base_h - carve, -2.0, 4.0);
        }
    }

    sp_out_h[idx] = out_h;
    sp_out_mask[idx] = clamp(mask, 0.0, 1.0);
    sp_out_dist[idx] = dist_field;
}
