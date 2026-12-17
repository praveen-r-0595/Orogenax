@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;
@group(0) @binding(1) var<storage, read> in_a: array<f32>;
@group(0) @binding(2) var<storage, read> in_b: array<f32>;
@group(0) @binding(3) var<storage, read> in_mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_field: array<f32>;

fn sample_clamped(uv: vec2<f32>, res: u32) -> f32 {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(p);

    let v00 = in_a[i0.y * res + i0.x];
    let v10 = in_a[i0.y * res + i1.x];
    let v01 = in_a[i1.y * res + i0.x];
    let v11 = in_a[i1.y * res + i1.x];

    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

fn sample_b_clamped(uv: vec2<f32>, res: u32) -> f32 {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(p);

    let v00 = in_b[i0.y * res + i0.x];
    let v10 = in_b[i0.y * res + i1.x];
    let v01 = in_b[i1.y * res + i0.x];
    let v11 = in_b[i1.y * res + i1.x];

    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

@compute @workgroup_size(16, 16, 1)
fn cs_combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let a = in_a[idx];
    let b = in_b[idx];
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(in_mask[idx], 0.0, 1.0), has_mask);
    let ratio = uniforms.p0.x * m;
    let mode = uniforms.u.y;

    var res_val = a;
    if (mode == 0u) {
        // Add
        res_val = a + b * ratio;
    } else if (mode == 1u) {
        // Subtract
        res_val = a - b * ratio;
    } else if (mode == 2u) {
        // Multiply
        res_val = mix(a, a * b, ratio);
    } else if (mode == 3u) {
        // Max
        res_val = mix(a, max(a, b), ratio);
    } else if (mode == 4u) {
        // Min
        res_val = mix(a, min(a, b), ratio);
    } else if (mode == 5u) {
        // Screen
        let scr = 1.0 - (1.0 - clamp(a, 0.0, 1.0)) * (1.0 - clamp(b, 0.0, 1.0));
        res_val = mix(a, scr, ratio);
    } else if (mode == 6u) {
        // Overlay
        let ac = clamp(a, 0.0, 1.0);
        let bc = clamp(b, 0.0, 1.0);
        let ov = select(1.0 - 2.0 * (1.0 - ac) * (1.0 - bc), 2.0 * ac * bc, ac < 0.5);
        res_val = mix(a, ov, ratio);
    } else {
        // Blend
        res_val = mix(a, b, ratio);
    }

    out_field[idx] = clamp(res_val, -1.0, 2.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
    let strength = uniforms.p0.x;
    let freq = uniforms.p0.y;
    let octaves = uniforms.u.y;
    let seed = uniforms.u.z;
    let has_field = (uniforms.u.w & 1u) != 0u;

    var dx = fbm2d(uv * freq, octaves, 0.5, 2.0, seed) - 0.5;
    var dy = fbm2d(uv * freq + vec2<f32>(5.2, 1.7), octaves, 0.5, 2.0, seed + 41u) - 0.5;
    if (has_field) {
        let eps = 1.0 / max(f32(res - 1u), 1.0);
        let gx = sample_b_clamped(uv + vec2<f32>(eps, 0.0), res) - sample_b_clamped(uv - vec2<f32>(eps, 0.0), res);
        let gy = sample_b_clamped(uv + vec2<f32>(0.0, eps), res) - sample_b_clamped(uv - vec2<f32>(0.0, eps), res);
        dx = dx * 0.4 + gx * 8.0;
        dy = dy * 0.4 + gy * 8.0;
    }

    out_field[gid.y * res + gid.x] = sample_clamped(uv + vec2<f32>(dx, dy) * strength, res);
}

@compute @workgroup_size(16, 16, 1)
fn cs_terrace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let h = in_a[idx];
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(in_mask[idx], 0.0, 1.0), has_mask);

    let steps = max(f32(uniforms.u.y), 2.0);
    let sharpness = clamp(uniforms.p0.x, 0.0, 1.0);
    let uniformity = clamp(uniforms.p0.y, 0.1, 1.0);

    let scaled = max(h, 0.0) * steps;
    let base_step = floor(scaled);
    let frac = scaled - base_step;
    let shaped = pow(frac, 1.0 + sharpness * 4.0 * uniformity);
    let terraced = (base_step + shaped) / steps;

    out_field[idx] = mix(h, terraced, sharpness * m);
}

@compute @workgroup_size(16, 16, 1)
fn cs_clamp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    var v = in_a[idx];

    let cmin = uniforms.p0.x;
    let cmax = uniforms.p0.y;
    let bias = clamp(uniforms.p0.z, 0.01, 0.99);
    let gain = clamp(uniforms.p0.w, 0.01, 0.99);
    let norm_min = uniforms.p1.x;
    let norm_max = uniforms.p1.y;
    let do_norm = (uniforms.u.w & 1u) != 0u;
    let do_inv = (uniforms.u.w & 2u) != 0u;

    if (do_norm) {
        let span = max(norm_max - norm_min, 1e-5);
        v = clamp((v - norm_min) / span, 0.0, 1.0);
    }
    v = clamp(v, min(cmin, cmax), max(cmin, cmax));

    // Schlick bias & gain on normalized [0..1]
    let t = clamp((v - cmin) / max(cmax - cmin, 1e-5), 0.0, 1.0);
    let biased = t / (((1.0 / bias) - 2.0) * (1.0 - t) + 1.0);
    var gained = biased;
    if (biased < 0.5) {
        gained = (2.0 * biased) / (((1.0 / gain) - 2.0) * (1.0 - 2.0 * biased) + 1.0) * 0.5;
    } else {
        let u = 2.0 * biased - 1.0;
        gained = 0.5 + 0.5 * (u / (((1.0 / (1.0 - gain)) - 2.0) * (1.0 - u) + 1.0));
    }
    v = mix(cmin, cmax, clamp(gained, 0.0, 1.0));
    if (do_inv) {
        v = cmax - (v - cmin);
    }
    out_field[idx] = v;
}

@compute @workgroup_size(16, 16, 1)
fn cs_blur_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let r = i32(clamp(uniforms.p0.x, 1.0, 8.0));
    var sum = 0.0;
    var wsum = 0.0;
    let sigma = max(f32(r) * 0.5, 0.5);
    for (var dx = -r; dx <= r; dx = dx + 1) {
        let sx = clamp(i32(gid.x) + dx, 0, i32(res) - 1);
        let w = exp(-f32(dx * dx) / (2.0 * sigma * sigma));
        sum = sum + in_a[gid.y * res + u32(sx)] * w;
        wsum = wsum + w;
    }
    out_field[gid.y * res + gid.x] = sum / max(wsum, 1e-5);
}

@compute @workgroup_size(16, 16, 1)
fn cs_blur_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let r = i32(clamp(uniforms.p0.x, 1.0, 8.0));
    var sum = 0.0;
    var wsum = 0.0;
    let sigma = max(f32(r) * 0.5, 0.5);
    for (var dy = -r; dy <= r; dy = dy + 1) {
        let sy = clamp(i32(gid.y) + dy, 0, i32(res) - 1);
        let w = exp(-f32(dy * dy) / (2.0 * sigma * sigma));
        sum = sum + in_a[u32(sy) * res + gid.x] * w;
        wsum = wsum + w;
    }
    out_field[gid.y * res + gid.x] = sum / max(wsum, 1e-5);
}

@compute @workgroup_size(16, 16, 1)
fn cs_transform(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
    let scale = max(uniforms.p0.x, 0.05);
    let ang = radians(uniforms.p0.y);
    let offset = uniforms.p0.zw;
    let tile = (uniforms.u.w & 1u) != 0u;

    let centered = (uv - vec2<f32>(0.5, 0.5)) / scale;
    let c = cos(ang);
    let s = sin(ang);
    let rot = vec2<f32>(centered.x * c - centered.y * s, centered.x * s + centered.y * c);
    var suv = rot + vec2<f32>(0.5, 0.5) - offset;
    if (tile) {
        suv = fract(suv);
    }
    out_field[gid.y * res + gid.x] = sample_clamped(suv, res);
}
