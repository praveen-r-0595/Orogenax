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

fn sample_texel(ix: i32, iy: i32, res: u32) -> f32 {
    let cx = clamp(ix, 0, i32(res) - 1);
    let cy = clamp(iy, 0, i32(res) - 1);
    return in_a[u32(cy) * res + u32(cx)];
}

fn cubic_weight(x: f32) -> f32 {
    let ax = abs(x);
    if (ax <= 1.0) {
        return 1.5 * ax * ax * ax - 2.5 * ax * ax + 1.0;
    } else if (ax < 2.0) {
        return -0.5 * ax * ax * ax + 2.5 * ax * ax - 4.0 * ax + 2.0;
    }
    return 0.0;
}

fn lanczos2_weight(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1e-4) {
        return 1.0;
    } else if (ax >= 2.0) {
        return 0.0;
    }
    let pix = 3.14159265 * ax;
    return (sin(pix) / pix) * (sin(pix * 0.5) / (pix * 0.5));
}

fn sample_filtered(uv: vec2<f32>, res: u32, filter_mode: u32) -> f32 {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    if (filter_mode == 0u) {
        let ix = i32(round(p.x));
        let iy = i32(round(p.y));
        return sample_texel(ix, iy, res);
    } else if (filter_mode == 1u) {
        return sample_clamped(uv, res);
    }
    let ix0 = i32(floor(p.x));
    let iy0 = i32(floor(p.y));
    let fx = p.x - f32(ix0);
    let fy = p.y - f32(iy0);
    var sum = 0.0;
    var wsum = 0.0;
    for (var dy = -1; dy <= 2; dy = dy + 1) {
        let wy = select(lanczos2_weight(f32(dy) - fy), cubic_weight(f32(dy) - fy), filter_mode == 2u);
        for (var dx = -1; dx <= 2; dx = dx + 1) {
            let wx = select(lanczos2_weight(f32(dx) - fx), cubic_weight(f32(dx) - fx), filter_mode == 2u);
            let w = wx * wy;
            sum = sum + sample_texel(ix0 + dx, iy0 + dy, res) * w;
            wsum = wsum + w;
        }
    }
    return sum / max(abs(wsum), 1e-5);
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
    let k = max(uniforms.p0.y, 1e-4);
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
    } else if (mode == 7u) {
        // Blend
        res_val = mix(a, b, ratio);
    } else if (mode == 8u) {
        // Divide
        let denom = select(-max(abs(b), 1e-4), max(abs(b), 1e-4), b >= 0.0);
        res_val = mix(a, clamp(a / denom, -1.0, 2.0), ratio);
    } else if (mode == 9u) {
        // Average
        res_val = mix(a, 0.5 * (a + b), ratio);
    } else if (mode == 10u) {
        // SmoothMin (polynomial smin)
        let h = max(k - abs(a - b), 0.0) / k;
        let smin_v = min(a, b) - h * h * k * 0.25;
        res_val = mix(a, smin_v, ratio);
    } else if (mode == 11u) {
        // SmoothMax
        let h = max(k - abs(a - b), 0.0) / k;
        let smax_v = max(a, b) + h * h * k * 0.25;
        res_val = mix(a, smax_v, ratio);
    } else if (mode == 12u) {
        // Difference
        res_val = mix(a, abs(a - b), ratio);
    } else if (mode == 13u) {
        // HeightBlend
        let sharp = max(uniforms.p0.y, 0.02);
        let ma = a + (1.0 - ratio);
        let mb = b + ratio;
        let mx = max(ma, mb);
        let wa = exp((ma - mx) / sharp);
        let wb = exp((mb - mx) / sharp);
        res_val = (a * wa + b * wb) / max(wa + wb, 1e-5);
    } else if (mode == 14u) {
        // SignedAdd
        res_val = a + (b - 0.5) * 2.0 * ratio;
    } else if (mode == 15u) {
        // SoftLight
        let ac = clamp(a, 0.0, 1.0);
        let bc = clamp(b, 0.0, 1.0);
        let sl = (1.0 - 2.0 * bc) * ac * ac + 2.0 * bc * ac;
        res_val = mix(a, sl, ratio);
    } else if (mode == 16u) {
        // HardLight
        let ac = clamp(a, 0.0, 1.0);
        let bc = clamp(b, 0.0, 1.0);
        let hl = select(1.0 - 2.0 * (1.0 - ac) * (1.0 - bc), 2.0 * ac * bc, bc < 0.5);
        res_val = mix(a, hl, ratio);
    } else if (mode == 17u) {
        // Exclusion
        let ac = clamp(a, 0.0, 1.0);
        let bc = clamp(b, 0.0, 1.0);
        res_val = mix(a, ac + bc - 2.0 * ac * bc, ratio);
    } else if (mode == 18u) {
        // Dodge
        let ac = clamp(a, 0.0, 1.0);
        let bc = clamp(b, 0.0, 1.0);
        let dg = select(1.5, clamp(ac / max(1.0 - bc, 1e-3), 0.0, 1.5), bc < 0.999);
        res_val = mix(a, dg, ratio);
    } else if (mode == 19u) {
        // Burn
        let ac = clamp(a, 0.0, 1.0);
        let bc = clamp(b, 0.0, 1.0);
        let bn = select(0.0, clamp(1.0 - (1.0 - ac) / max(bc, 1e-3), 0.0, 1.0), bc > 0.001);
        res_val = mix(a, bn, ratio);
    } else if (mode == 20u) {
        // LinearLight
        let ac = clamp(a, 0.0, 1.0);
        let bc = clamp(b, 0.0, 1.0);
        let ll = clamp(ac + 2.0 * bc - 1.0, 0.0, 1.5);
        res_val = mix(a, ll, ratio);
    } else if (mode == 21u) {
        // PinLight
        let ac = clamp(a, 0.0, 1.0);
        let bc = clamp(b, 0.0, 1.0);
        let pl = select(max(ac, 2.0 * (bc - 0.5)), min(ac, 2.0 * bc), bc < 0.5);
        res_val = mix(a, pl, ratio);
    } else if (mode == 22u) {
        // Hypotenuse
        let hyp = sqrt(max(a, 0.0) * max(a, 0.0) + max(b, 0.0) * max(b, 0.0));
        res_val = mix(a, hyp, ratio);
    } else if (mode == 23u) {
        // Power
        let exp_v = mix(1.0, 0.25 + clamp(b, 0.0, 1.0) * 2.5, ratio);
        res_val = pow(clamp(a, 1e-4, 2.0), exp_v);
    } else {
        res_val = a;
    }

    out_field[idx] = clamp(res_val, -1.0, 2.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    var p = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
    let strength = uniforms.p0.x;
    let freq = uniforms.p0.y;
    let dir_bias = clamp(uniforms.p0.z, 0.0, 1.0);
    let dir_vec = vec2<f32>(uniforms.p0.w, uniforms.p1.x);
    let octaves = uniforms.u.y;
    let seed = uniforms.u.z;
    let flags = uniforms.u.w;
    let has_field = (flags & 1u) != 0u;
    let has_mask = (flags & 2u) != 0u;
    let curl_mode = (flags & 4u) != 0u;
    let passes = clamp((flags >> 4u) & 15u, 1u, 8u);
    let idx = gid.y * res + gid.x;
    let mask_m = select(1.0, clamp(in_mask[idx], 0.0, 1.0), has_mask);
    let step_str = (strength * mask_m) / f32(passes);

    for (var pass_i = 0u; pass_i < passes; pass_i = pass_i + 1u) {
        let p_seed = seed + pass_i * 73u;
        var disp = vec2<f32>(0.0, 0.0);
        if (curl_mode) {
            let c = curl2d(p * freq, p_seed) * 0.22;
            disp = c;
        } else {
            let dx = fbm2d(p * freq, octaves, 0.5, 2.0, p_seed) - 0.5;
            let dy = fbm2d(p * freq + vec2<f32>(5.2, 1.7), octaves, 0.5, 2.0, p_seed + 41u) - 0.5;
            disp = vec2<f32>(dx, dy);
        }
        disp = mix(disp, dir_vec * (0.45 + length(disp)), dir_bias);
        if (has_field) {
            let eps = 1.0 / max(f32(res - 1u), 1.0);
            let gx = sample_b_clamped(p + vec2<f32>(eps, 0.0), res) - sample_b_clamped(p - vec2<f32>(eps, 0.0), res);
            let gy = sample_b_clamped(p + vec2<f32>(0.0, eps), res) - sample_b_clamped(p - vec2<f32>(0.0, eps), res);
            disp = disp * 0.4 + vec2<f32>(gx, gy) * 8.0;
        }
        p = p + disp * step_str;
    }

    out_field[idx] = sample_clamped(p, res);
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
    var uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
    let scale = max(uniforms.p0.x, 0.05);
    let ang = radians(uniforms.p0.y);
    let offset = uniforms.p0.zw;
    let crop_min = uniforms.p1.xy;
    let crop_max = uniforms.p1.zw;
    let flags = uniforms.u.w;
    let tile = (flags & 1u) != 0u;
    let flip_x = (flags & 2u) != 0u;
    let flip_y = (flags & 4u) != 0u;
    let filter_mode = (flags >> 3u) & 3u;
    let clamp_edges = (flags & 32u) != 0u;

    if (flip_x) { uv.x = 1.0 - uv.x; }
    if (flip_y) { uv.y = 1.0 - uv.y; }
    uv = mix(crop_min, crop_max, uv);

    let centered = (uv - vec2<f32>(0.5, 0.5)) / scale;
    let c = cos(ang);
    let s = sin(ang);
    let rot = vec2<f32>(centered.x * c - centered.y * s, centered.x * s + centered.y * c);
    var suv = rot + vec2<f32>(0.5, 0.5) - offset;
    if (tile) {
        suv = fract(suv);
    } else if (!clamp_edges && (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0)) {
        out_field[gid.y * res + gid.x] = 0.0;
        return;
    }
    out_field[gid.y * res + gid.x] = sample_filtered(suv, res, filter_mode);
}

@compute @workgroup_size(16, 16, 1)
fn cs_edge_falloff(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let width = clamp(uniforms.p0.x, 0.01, 0.5);
    let power = max(uniforms.p0.y, 0.1);
    let shape = uniforms.u.y;
    let seed = uniforms.u.z;

    let d = abs(uv - vec2<f32>(0.5, 0.5)) * 2.0;
    var r = 0.0;
    if (shape == 0u) {
        r = length(d);
    } else if (shape == 1u) {
        r = max(d.x, d.y);
    } else if (shape == 3u) {
        let j = (fbm2d(uv * 5.0, 4u, 0.5, 2.0, seed) - 0.5) * 0.25;
        r = length(d) + j;
    } else {
        r = pow(pow(d.x, 3.0) + pow(d.y, 3.0), 1.0 / 3.0);
    }
    let start_r = max(1.0 - width * 2.0, 0.0);
    let t = clamp((1.0 - r) / max(1.0 - start_r, 1e-4), 0.0, 1.0);
    let env = pow(smoothstep(0.0, 1.0, t), power);
    out_field[idx] = in_a[idx] * env;
}

@compute @workgroup_size(16, 16, 1)
fn cs_mask_utility(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let op = uniforms.u.y;
    let seed = uniforms.u.z;
    let r = i32(clamp(uniforms.u.w, 1u, 16u));
    let low = uniforms.p0.x;
    let high = uniforms.p0.y;
    let strength = uniforms.p0.z;
    let norm_min = uniforms.p1.x;
    let norm_max = uniforms.p1.y;
    let x = i32(gid.x);
    let y = i32(gid.y);
    let v = in_a[idx];
    var out_v = v;

    if (op == 0u) {
        // Levels
        out_v = clamp((v - low) / max(high - low, 1e-5), 0.0, 1.0);
    } else if (op == 1u) {
        // AutoLevel
        out_v = clamp((v - norm_min) / max(norm_max - norm_min, 1e-5), 0.0, 1.0);
    } else if (op == 2u) {
        // HistogramScan (pos=low, contrast=high)
        let w = mix(0.45, 0.01, clamp(high, 0.0, 1.0));
        out_v = smoothstep(low - w, low + w, v);
    } else if (op == 3u) {
        // Dilate (max in window)
        var mv = v;
        for (var dy = -r; dy <= r; dy = dy + 1) {
            for (var dx = -r; dx <= r; dx = dx + 1) {
                mv = max(mv, sample_texel(x + dx, y + dy, res));
            }
        }
        out_v = mv;
    } else if (op == 4u) {
        // Erode (min in window)
        var mv = v;
        for (var dy = -r; dy <= r; dy = dy + 1) {
            for (var dx = -r; dx <= r; dx = dx + 1) {
                mv = min(mv, sample_texel(x + dx, y + dy, res));
            }
        }
        out_v = mv;
    } else if (op == 5u) {
        // Sharpen
        let avg = (
            sample_texel(x - 1, y, res) + sample_texel(x + 1, y, res)
            + sample_texel(x, y - 1, res) + sample_texel(x, y + 1, res)
        ) * 0.25;
        out_v = clamp(v + (v - avg) * strength, 0.0, 1.0);
    } else if (op == 6u) {
        // NoiseBreakup
        let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
        let disp = vec2<f32>(
            fbm2d(uv * 8.0, 4u, 0.5, 2.0, seed) - 0.5,
            fbm2d(uv * 8.0 + vec2<f32>(4.1, 2.3), 4u, 0.5, 2.0, seed + 29u) - 0.5
        ) * strength * 0.05;
        out_v = clamp(sample_clamped(uv + disp, res), 0.0, 1.0);
    } else {
        // Quantize
        let steps = max(f32(r), 2.0);
        out_v = clamp(round(v * steps) / steps, 0.0, 1.0);
    }
    out_field[idx] = out_v;
}

fn mod_schlick_bias(x_in: f32, b_in: f32) -> f32 {
    let t = clamp(x_in, 0.0, 1.0);
    let b = clamp(b_in, 0.01, 0.99);
    return t / (((1.0 / b) - 2.0) * (1.0 - t) + 1.0);
}

fn mod_hash2_micro(ix: i32, iy: i32, seed: u32) -> f32 {
    var x = (bitcast<u32>(ix) * 374761393u + bitcast<u32>(iy) * 668265263u) ^ (seed * 1442695041u);
    x = (x ^ (x >> 13u)) * 1274126177u;
    x = x ^ (x >> 16u);
    return f32(x) * (1.0 / 4294967295.0);
}

fn mod_vnoise_micro(x: f32, y: f32, seed: u32) -> f32 {
    let ix = i32(floor(x));
    let iy = i32(floor(y));
    let fx = x - f32(ix);
    let fy = y - f32(iy);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = mod_hash2_micro(ix, iy, seed);
    let b = mod_hash2_micro(ix + 1, iy, seed);
    let c = mod_hash2_micro(ix, iy + 1, seed);
    let d = mod_hash2_micro(ix + 1, iy + 1, seed);
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
}

// Fast single-dispatch GPU inline modifier kernel.
// bindings: in_a = height, in_b = 256-entry spline LUT (for op 8), in_mask = optional mask.
// uniforms.u = (res, op_id, seed_or_int_param, flags: bit0=has_mask, bit1=bool_a, bit2=bool_b)
// uniforms.p2.w = mix_val [0..1]
@compute @workgroup_size(16, 16, 1)
fn cs_inline_modifier(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * res + gid.x;
    let op = uniforms.u.y;
    let seed = uniforms.u.z;
    let flags = uniforms.u.w;
    let has_mask = (flags & 1u) != 0u;
    let b_a = (flags & 2u) != 0u;
    let b_b = (flags & 4u) != 0u;

    let orig = in_a[idx];
    let v = select(0.0, orig, orig == orig); // NaN guard
    var out_v = v;

    if (op == 0u) {
        // Clamp { min, max }
        let lo = min(uniforms.p0.x, uniforms.p0.y);
        let hi = max(uniforms.p0.x, uniforms.p0.y);
        out_v = clamp(v, lo, hi);
    } else if (op == 1u) {
        // Invert
        out_v = 1.0 - v;
    } else if (op == 2u) {
        // BiasGain { bias, gain }
        let t = clamp(v, 0.0, 1.0);
        let g = clamp(uniforms.p0.y, 0.01, 0.99);
        let biased = mod_schlick_bias(t, uniforms.p0.x);
        if (biased < 0.5) {
            out_v = mod_schlick_bias(2.0 * biased, g) * 0.5;
        } else {
            out_v = 0.5 + 0.5 * mod_schlick_bias(2.0 * biased - 1.0, 1.0 - g);
        }
    } else if (op == 3u) {
        // Terrace { steps, sharpness }
        let s = max(f32(seed), 2.0);
        let sh = clamp(uniforms.p0.x, 0.0, 1.0);
        let scaled = max(v, 0.0) * s;
        let base = floor(scaled);
        let frac = scaled - base;
        let stepped = (base + pow(frac, 1.0 + sh * 4.0)) / s;
        out_v = v * (1.0 - sh) + stepped * sh;
    } else if (op == 4u) {
        // Sharpen { strength }
        let st = clamp(uniforms.p0.x, 0.0, 4.0);
        let avg = (
            sample_texel(x - 1, y, res) + sample_texel(x + 1, y, res)
            + sample_texel(x, y - 1, res) + sample_texel(x, y + 1, res)
        ) * 0.25;
        out_v = clamp(v + (v - avg) * st, 0.0, 1.5);
    } else if (op == 5u) {
        // Flip { flip_x=b_a, flip_y=b_b }
        let sx = select(gid.x, res - 1u - gid.x, b_a);
        let sy = select(gid.y, res - 1u - gid.y, b_b);
        out_v = in_a[sy * res + sx];
    } else if (op == 6u) {
        // Curve { gamma, strength }
        let t = clamp(v, 0.0, 1.5);
        let g = clamp(uniforms.p0.x, 0.1, 5.0);
        let s = clamp(uniforms.p0.y, 0.0, 1.0);
        let curved = pow(max(t, 0.0), g);
        out_v = t * (1.0 - s) + curved * s;
    } else if (op == 7u) {
        // Levels { in_min, in_max, gamma, out_min, out_max }
        let lo = clamp(uniforms.p0.x, 0.0, 0.99);
        let hi = clamp(max(uniforms.p0.y, lo + 0.005), 0.005, 1.0);
        let inv_g = 1.0 / clamp(uniforms.p0.z, 0.1, 4.0);
        let o0 = uniforms.p0.w;
        let o1 = uniforms.p1.x;
        let norm = clamp((v - lo) / (hi - lo), 0.0, 1.0);
        let mid = pow(norm, inv_g);
        out_v = clamp(o0 + (o1 - o0) * mid, -1.0, 2.0);
    } else if (op == 8u) {
        // SplineCurve (256-entry LUT in in_b)
        let f = clamp(v, 0.0, 1.0) * 255.0;
        let i0 = min(u32(floor(f)), 255u);
        let i1 = min(i0 + 1u, 255u);
        let frac = f - f32(i0);
        out_v = mix(in_b[i0], in_b[i1], frac);
    } else if (op == 9u) {
        // Contrast { contrast, pivot }
        let c = clamp(uniforms.p0.x, 0.0, 4.0);
        let pv = uniforms.p0.y;
        out_v = clamp((v - pv) * c + pv, 0.0, 1.5);
    } else if (op == 10u) {
        // HeightScale { scale, offset }
        out_v = clamp(v * uniforms.p0.x + uniforms.p0.y, -1.0, 2.0);
    } else if (op == 11u) {
        // Fold { threshold, strength }
        let th = uniforms.p0.x;
        let s = clamp(uniforms.p0.y, 0.0, 1.0);
        if (v > th) {
            let folded = th - (v - th);
            out_v = clamp(v + (folded - v) * s, 0.0, 1.5);
        }
    } else if (op == 12u) {
        // Abs { pivot, invert=b_a }
        let pv = uniforms.p0.x;
        let a = abs(v - pv);
        out_v = select(clamp(a, 0.0, 1.5), clamp(pv - a, 0.0, 1.5), b_a);
    } else if (op == 13u) {
        // Quantize { levels, blend }
        let l = max(f32(seed), 2.0);
        let b = clamp(uniforms.p0.x, 0.0, 1.0);
        let q = round(v * l) / l;
        out_v = v + (q - v) * b;
    } else if (op == 14u) {
        // MicroDetail { amplitude, frequency, seed }
        let amp = uniforms.p0.x;
        let freq = max(uniforms.p0.y, 0.5);
        let denom = max(f32(res) - 1.0, 1.0);
        let u = f32(gid.x) / denom;
        let vv = f32(gid.y) / denom;
        let n1 = mod_vnoise_micro(u * freq, vv * freq, seed) - 0.5;
        let n2 = mod_vnoise_micro(u * freq * 2.13, vv * freq * 2.13, seed + 97u) - 0.5;
        let delta = (n1 * 0.65 + n2 * 0.35) * amp * 2.0;
        out_v = clamp(v + delta, -1.0, 2.0);
    } else if (op == 15u) {
        // EdgeFalloff { width, power, radial=b_a }
        let width = clamp(uniforms.p0.x, 0.01, 0.5);
        let power = max(uniforms.p0.y, 0.1);
        let denom = max(f32(res) - 1.0, 1.0);
        let dx = abs(f32(gid.x) / denom - 0.5) * 2.0;
        let dy = abs(f32(gid.y) / denom - 0.5) * 2.0;
        let d = select(max(dx, dy), length(vec2<f32>(dx, dy)), b_a);
        let start = max(1.0 - width * 2.0, 0.0);
        let t = clamp((1.0 - d) / max(1.0 - start, 1e-4), 0.0, 1.0);
        let env = pow(smoothstep(0.0, 1.0, t), power);
        out_v = v * env;
    } else if (op == 16u) {
        // Inflate { strength, radius }
        let s = clamp(uniforms.p0.x, -1.0, 1.0);
        let r = i32(clamp(seed, 1u, 8u));
        let dilate = s > 0.0;
        let blend = abs(s);
        if (blend > 1e-4) {
            var acc = v;
            for (var dy = -r; dy <= r; dy = dy + 1) {
                for (var dx = -r; dx <= r; dx = dx + 1) {
                    let s_val = sample_texel(x + dx, y + dy, res);
                    acc = select(min(acc, s_val), max(acc, s_val), dilate);
                }
            }
            out_v = v + (acc - v) * blend;
        }
    }

    let mix_w = clamp(uniforms.p2.w, 0.0, 1.0) * select(1.0, clamp(in_mask[idx], 0.0, 1.0), has_mask);
    out_field[idx] = orig + (out_v - orig) * mix_w;
}

@compute @workgroup_size(16, 16, 1)
fn cs_stratify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let h = in_a[idx];
    let layers = clamp(uniforms.u.y, 3u, 48u);
    let seed = uniforms.u.z;
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let output_mode = (uniforms.u.w >> 1u) & 1u;
    let m = select(1.0, clamp(in_mask[idx], 0.0, 1.0), has_mask);

    let strength = clamp(uniforms.p0.x, 0.0, 1.0);
    let sharpness = clamp(uniforms.p0.y, 0.0, 1.0);
    let tilt_deg = clamp(uniforms.p0.z, -45.0, 45.0);
    let tilt_azimuth = uniforms.p0.w;
    let warp_strength = clamp(uniforms.p1.x, 0.0, 1.0);
    let warp_scale = max(uniforms.p1.y, 0.25);
    let thickness_var = clamp(uniforms.p1.z, 0.0, 1.0);
    let slope_bias = clamp(uniforms.p1.w, 0.0, 1.0);

    let uv = world_uv(gid.xy, uniforms);

    // Tilted geological bedding plane
    let az = radians(tilt_azimuth);
    let dir = vec2<f32>(cos(az), sin(az));
    let dip = tan(radians(tilt_deg)) * 0.35;
    let tilt_off = dot(uv - vec2<f32>(0.5, 0.5), dir) * dip;

    // Organic geological folding
    let fold = (fbm2d(uv * warp_scale, 3u, 0.5, 2.0, seed) - 0.5) * 0.32 * warp_strength;

    // Monotonic variable-thickness strata coordinate (never inverts layers)
    let layers_f = f32(layers);
    let base_s = (h + tilt_off + fold) * layers_f;
    let tv = thickness_var * 0.65;
    let ph1 = f32(hash_u32(seed ^ 0x9e3779b9u) & 0xffffu) * 0.0001;
    let ph2 = f32(hash_u32(seed ^ 0x85ebca6bu) & 0xffffu) * 0.0001;
    let s = base_s + tv * (0.28 * sin(base_s * 1.618034 + ph1) + 0.16 * sin(base_s * 2.718282 + ph2));
    let layer_i = i32(floor(s));
    let frac = fract(s);

    // Per-layer hardness & cliff-shelf profile
    let lh = f32(hash_u32(bitcast<u32>(layer_i) ^ (seed * 2654435761u)) & 0x00ffffffu) / f32(0x01000000u);
    let p = 1.0 + sharpness * (3.2 + 3.0 * lh);
    let sm = smoothstep(0.0, 1.0, frac);
    let shaped = mix(frac, pow(sm, p), 0.85);
    let ds = (shaped - frac) / layers_f;

    if (output_mode == 1u) {
        let band = clamp(lh * 0.78 + smoothstep(0.62, 0.98, frac) * 0.22, 0.0, 1.0) * m;
        out_field[idx] = band;
        return;
    }

    // Slope-weighted cliff focus using viewport-calibrated gradient
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let hx = 0.5 * (sample_texel(ix + 1, iy, res) - sample_texel(ix - 1, iy, res));
    let hy = 0.5 * (sample_texel(ix, iy + 1, res) - sample_texel(ix, iy - 1, res));
    let grad = length(vec2<f32>(hx, hy)) * 0.325 * f32(res - 1u);
    let slope_w = mix(1.0, smoothstep(0.06, 0.50, grad), slope_bias);
    let eff = clamp(strength * m * slope_w, 0.0, 1.0);
    out_field[idx] = clamp(h + ds * eff, -1.0, 2.0);
}

fn voronoi_edge_and_cell(p: vec2<f32>, seed: u32) -> vec2<f32> {
    let ip = vec2<i32>(floor(p));
    let fp = fract(p);
    var d1 = 10.0;
    var d2 = 10.0;
    var best_cell = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let cell = ip + vec2<i32>(dx, dy);
            let h1 = hash2_u32(cell.x, cell.y, seed);
            let h2 = hash2_u32(cell.x, cell.y, seed ^ 0x9e3779b9u);
            let jx = f32(h1 & 0xffffu) / 65535.0;
            let jy = f32(h2 & 0xffffu) / 65535.0;
            let pt = vec2<f32>(f32(dx), f32(dy)) + vec2<f32>(jx, jy) * 0.86 + vec2<f32>(0.07);
            let d = length(pt - fp);
            if (d < d1) {
                d2 = d1;
                d1 = d;
                best_cell = f32((h1 >> 16u) & 0xffffu) / 65535.0;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    return vec2<f32>(max(d2 - d1, 0.0), best_cell);
}

@compute @workgroup_size(16, 16, 1)
fn cs_fracture(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let h = in_a[idx];
    let seed = uniforms.u.z;
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let output_mode = (uniforms.u.w >> 1u) & 1u;
    let m = select(1.0, clamp(in_mask[idx], 0.0, 1.0), has_mask);

    let scale = max(uniforms.p0.x, 1.0);
    let depth = uniforms.p0.y;
    let crack_w = max(uniforms.p0.z, 0.005);
    let sharpness = clamp(uniforms.p0.w, 0.0, 1.0);
    let warp_str = clamp(uniforms.p1.x, 0.0, 1.0);
    let block_tilt = clamp(uniforms.p1.y, 0.0, 1.0);
    let slope_bias = clamp(uniforms.p1.z, 0.0, 1.0);

    let uv = world_uv(gid.xy, uniforms);
    let wx = (fbm2d(uv * 3.5, 3u, 0.5, 2.0, seed ^ 0x517cc1b7u) - 0.5) * 0.22 * warp_str;
    let wy = (fbm2d(uv * 3.5 + vec2<f32>(4.1, 2.7), 3u, 0.5, 2.0, seed ^ 0x2c1b3c6du) - 0.5) * 0.22 * warp_str;
    let wp = (uv + vec2<f32>(wx, wy)) * scale;

    let v1 = voronoi_edge_and_cell(wp, seed);
    let v2 = voronoi_edge_and_cell(wp * 2.3 + vec2<f32>(7.3, 1.9), seed ^ 0x63d83595u);

    let c1 = 1.0 - smoothstep(0.0, crack_w, v1.x);
    let c2 = 1.0 - smoothstep(0.0, crack_w * 0.8, v2.x);
    let c_raw = clamp(max(c1, c2 * 0.38), 0.0, 1.0);
    let c_shaped = pow(c_raw, mix(0.75, 2.2, sharpness));

    if (output_mode == 1u) {
        out_field[idx] = clamp(c_shaped * m, 0.0, 1.0);
        return;
    }

    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let hx = 0.5 * (sample_texel(ix + 1, iy, res) - sample_texel(ix - 1, iy, res));
    let hy = 0.5 * (sample_texel(ix, iy + 1, res) - sample_texel(ix, iy - 1, res));
    let grad = length(vec2<f32>(hx, hy)) * 0.325 * f32(res - 1u);
    let slope_w = mix(1.0, smoothstep(0.05, 0.55, grad), slope_bias);
    let eff = m * slope_w;

    let block_shift = (v1.y - 0.5) * depth * 0.72 * block_tilt;
    let carved = -c_shaped * depth;
    out_field[idx] = clamp(h + (carved + block_shift) * eff, -1.0, 2.0);
}

fn sample_in_a_bilinear(uv: vec2<f32>, res: u32) -> f32 {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * max_i;
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(p);
    let v00 = in_a[i0.y * res + i0.x];
    let v10 = in_a[i0.y * res + i1.x];
    let v01 = in_a[i1.y * res + i0.x];
    let v11 = in_a[i1.y * res + i1.x];
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

@compute @workgroup_size(16, 16, 1)
fn cs_fault(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let seed = uniforms.u.z;
    let count = clamp(uniforms.u.y, 1u, 6u);
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let output_mode = (uniforms.u.w >> 1u) & 1u;
    let m = select(1.0, clamp(in_mask[idx], 0.0, 1.0), has_mask);

    let angle = radians(uniforms.p0.x);
    let base_offset = uniforms.p0.y;
    let throw_h = uniforms.p0.z;
    let shear_amt = uniforms.p0.w;
    let width = max(uniforms.p1.x, 0.004);
    let curve_amp = uniforms.p1.y;
    let curve_freq = max(uniforms.p1.z, 0.25);

    let strike = vec2<f32>(cos(angle), sin(angle));
    let perp = vec2<f32>(-strike.y, strike.x);
    let uv = world_uv(gid.xy, uniforms);
    let local_uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);

    var sample_uv = local_uv;
    var throw_sum = 0.0;
    var line_mask = 0.0;
    let denom = max(f32(count), 1.0);

    for (var fi = 0u; fi < count; fi = fi + 1u) {
        let f_seed = seed ^ (fi * 0x9e3779b9u);
        let spread = select(0.0, (f32(fi) / max(denom - 1.0, 1.0) - 0.5) * 0.62, count > 1u);
        let rel = uv - vec2<f32>(0.5, 0.5);
        let along = dot(rel, strike);
        let across = dot(rel, perp) - base_offset - spread;
        let meander = (fbm2d(vec2<f32>(along * curve_freq + 3.1, f32(fi) * 1.7), 3u, 0.5, 2.0, f_seed) - 0.5) * 2.0 * curve_amp;
        let dist = across - meander;
        let step_t = smoothstep(-width, width, dist);
        let scarp = exp(-(dist * dist) / max(width * width * 1.2, 1e-5));
        let weight = 1.0 / sqrt(denom);
        sample_uv = sample_uv + strike * ((step_t - 0.5) * shear_amt * weight * m);
        throw_sum = throw_sum + (step_t - 0.5) * throw_h * weight;
        line_mask = max(line_mask, scarp);
    }

    if (output_mode == 1u) {
        out_field[idx] = clamp(line_mask * m, 0.0, 1.0);
        return;
    }

    let base_h = in_a[idx];
    let sheared_h = sample_in_a_bilinear(sample_uv, res);
    let h = mix(base_h, sheared_h, m);
    out_field[idx] = clamp(h + throw_sum * m, -1.0, 2.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_transpose_extract(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let detail_raw = in_a[idx];
    let detail_low = in_b[idx];
    let clamp_d = max(uniforms.p0.x, 0.01);
    out_field[idx] = clamp(detail_raw - detail_low, -clamp_d, clamp_d);
}

@compute @workgroup_size(16, 16, 1)
fn cs_transpose_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let output_mode = (uniforms.u.w >> 1u) & 1u;
    let m = select(1.0, clamp(in_mask[idx], 0.0, 1.0), has_mask);

    let target_h = in_a[idx];
    let detail_hi = in_b[idx];
    let strength = uniforms.p0.x;
    let slope_adapt = clamp(uniforms.p0.y, 0.0, 1.0);
    let vol_preserve = clamp(uniforms.p0.z, 0.0, 1.0);
    let clamp_d = max(uniforms.p0.w, 0.01);

    if (output_mode == 1u) {
        out_field[idx] = clamp(0.5 + detail_hi / (2.0 * clamp_d), 0.0, 1.0);
        return;
    }

    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let hx = 0.5 * (sample_texel(ix + 1, iy, res) - sample_texel(ix - 1, iy, res));
    let hy = 0.5 * (sample_texel(ix, iy + 1, res) - sample_texel(ix, iy - 1, res));
    let grad = length(vec2<f32>(hx, hy)) * 0.325 * f32(res - 1u);
    let slope_w = mix(1.0, 1.0 - smoothstep(0.18, 0.85, grad) * 0.65, slope_adapt);
    // Volume preservation gently compresses very small flat-area drift while keeping macro silhouette intact
    let flat_atten = mix(1.0, smoothstep(0.01, 0.22, grad), vol_preserve * 0.35);
    let delta = clamp(detail_hi * strength * slope_w * flat_atten, -clamp_d, clamp_d);
    out_field[idx] = clamp(target_h + delta * m, -1.0, 2.0);
}
