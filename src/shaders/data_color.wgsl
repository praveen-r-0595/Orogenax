@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;
@group(0) @binding(1) var<storage, read> in_f0: array<f32>;
@group(0) @binding(2) var<storage, read> in_f1: array<f32>;
@group(0) @binding(3) var<storage, read> in_f2: array<f32>;
@group(0) @binding(4) var<storage, read> in_f3: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_scalar: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_packed: array<u32>;

fn sample_h(x: i32, y: i32, res: u32) -> f32 {
    let cx = clamp(x, 0, i32(res) - 1);
    let cy = clamp(y, 0, i32(res) - 1);
    return in_f0[u32(cy) * res + u32(cx)];
}

@compute @workgroup_size(16, 16, 1)
fn cs_slope_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let h_scale = uniforms.p0.w;

    let dhdx = (sample_h(x + 1, y, res) - sample_h(x - 1, y, res)) * f32(res) * 0.5 * h_scale;
    let dhdy = (sample_h(x, y + 1, res) - sample_h(x, y - 1, res)) * f32(res) * 0.5 * h_scale;
    let slope_deg = degrees(atan(length(vec2<f32>(dhdx, dhdy))));

    let min_a = uniforms.p0.x;
    let max_a = max(uniforms.p0.y, min_a + 0.5);
    let falloff = max(uniforms.p0.z * (max_a - min_a), 0.5);

    let low = smoothstep(min_a - falloff, min_a + falloff, slope_deg);
    let high = 1.0 - smoothstep(max_a - falloff, max_a + falloff, slope_deg);
    out_scalar[gid.y * res + gid.x] = clamp(low * high, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_height_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let h = in_f0[idx];
    let min_h = uniforms.p0.x;
    let max_h = max(uniforms.p0.y, min_h + 1e-4);
    let falloff = max(uniforms.p0.z, 1e-3);

    let low = smoothstep(min_h - falloff, min_h + falloff, h);
    let high = 1.0 - smoothstep(max_h - falloff, max_h + falloff, h);
    out_scalar[idx] = clamp(low * high, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_curvature_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(max(round(uniforms.p0.y), 1.0));
    let strength = uniforms.p0.x;
    let mode = uniforms.u.y;

    let hc = sample_h(x, y, res);
    let hl = sample_h(x - r, y, res);
    let hr = sample_h(x + r, y, res);
    let hd = sample_h(x, y - r, res);
    let hu = sample_h(x, y + r, res);
    let avg = (hl + hr + hd + hu) * 0.25;
    let lap = (hc - avg) * f32(res) * 0.15 * strength;

    var val = 0.0;
    if (mode == 1u) {
        // Convex (ridges)
        val = clamp(lap, 0.0, 1.0);
    } else if (mode == 2u) {
        // Concave (crevices)
        val = clamp(-lap, 0.0, 1.0);
    } else if (mode == 3u || mode == 4u) {
        // Profile / Plan curvature via finite second derivatives
        let gx = (hr - hl) * 0.5;
        let gy = (hu - hd) * 0.5;
        let g2 = gx * gx + gy * gy + 1e-6;
        let dxx = hr - 2.0 * hc + hl;
        let dyy = hu - 2.0 * hc + hd;
        let dxy = (sample_h(x + r, y + r, res) - sample_h(x - r, y + r, res)
                 - sample_h(x + r, y - r, res) + sample_h(x - r, y - r, res)) * 0.25;
        let prof = -(dxx * gx * gx + 2.0 * dxy * gx * gy + dyy * gy * gy) / g2;
        let plan = -(dxx * gy * gy - 2.0 * dxy * gx * gy + dyy * gx * gx) / g2;
        let curv = select(plan, prof, mode == 3u);
        val = clamp(curv * f32(res) * 0.04 * strength + 0.5, 0.0, 1.0);
    } else {
        // All
        val = clamp(abs(lap), 0.0, 1.0);
    }
    out_scalar[gid.y * res + gid.x] = val;
}

@compute @workgroup_size(16, 16, 1)
fn cs_ambient_occlusion(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = f32(gid.x);
    let y = f32(gid.y);
    let h0 = in_f0[gid.y * res + gid.x];

    let radius_px = max(uniforms.p0.x * f32(res), 2.0);
    let strength = uniforms.p0.y;
    let h_scale = uniforms.p0.z;
    let dirs = clamp(uniforms.u.y, 4u, 16u);
    let steps = 6u;

    var occ_sum = 0.0;
    for (var d = 0u; d < dirs; d = d + 1u) {
        let ang = (f32(d) / f32(dirs)) * 6.2831853;
        let dir = vec2<f32>(cos(ang), sin(ang));
        var max_tan = 0.0;
        for (var s = 1u; s <= steps; s = s + 1u) {
            let dist_px = (f32(s) / f32(steps)) * radius_px;
            let sp = vec2<i32>(round(vec2<f32>(x, y) + dir * dist_px));
            let hs = sample_h(sp.x, sp.y, res);
            let dh = (hs - h0) * h_scale * f32(res) * 0.35;
            let t = dh / max(dist_px, 1e-3);
            if (t > max_tan) {
                max_tan = t;
            }
        }
        let horizon = atan(max_tan);
        occ_sum = occ_sum + sin(horizon);
    }

    let ao = clamp(1.0 - (occ_sum / f32(dirs)) * strength, 0.0, 1.0);
    out_scalar[gid.y * res + gid.x] = ao;
}

@compute @workgroup_size(16, 16, 1)
fn cs_color_ramp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let t = clamp(in_f0[idx], 0.0, 1.0);
    let count = clamp(uniforms.u.y, 1u, 8u);

    var col = uniforms.stops_color[0];
    if (count > 1u) {
        col = uniforms.stops_color[count - 1u];
        for (var i = 0u; i < count - 1u; i = i + 1u) {
            let p0 = uniforms.stops_pos[i >> 2u][i & 3u];
            let j = i + 1u;
            let p1 = uniforms.stops_pos[j >> 2u][j & 3u];
            if (t <= p0 && i == 0u) {
                col = uniforms.stops_color[0];
                break;
            }
            if (t >= p0 && t <= p1) {
                let u = clamp((t - p0) / max(p1 - p0, 1e-5), 0.0, 1.0);
                col = mix(uniforms.stops_color[i], uniforms.stops_color[j], u);
                break;
            }
        }
    }
    out_packed[idx] = pack4x8unorm(clamp(col, vec4<f32>(0.0), vec4<f32>(1.0)));
}

// ColorBlend: reads packed RGBA u32 buffers via bitcast on input buffers (passed as u32-equivalent f32 bit patterns)
@compute @workgroup_size(16, 16, 1)
fn cs_color_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;

    let base_c = unpack4x8unorm(bitcast<u32>(in_f0[idx]));
    let over_c = unpack4x8unorm(bitcast<u32>(in_f1[idx]));
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(in_f2[idx], 0.0, 1.0), has_mask);
    let opacity = clamp(uniforms.p0.x * m, 0.0, 1.0);
    let mode = uniforms.u.y;

    var blended = over_c.rgb;
    if (mode == 1u) {
        // Multiply
        blended = base_c.rgb * over_c.rgb;
    } else if (mode == 2u) {
        // Overlay
        let lo = 2.0 * base_c.rgb * over_c.rgb;
        let hi = vec3<f32>(1.0) - 2.0 * (vec3<f32>(1.0) - base_c.rgb) * (vec3<f32>(1.0) - over_c.rgb);
        blended = select(hi, lo, base_c.rgb < vec3<f32>(0.5));
    } else if (mode == 3u) {
        // Screen
        blended = vec3<f32>(1.0) - (vec3<f32>(1.0) - base_c.rgb) * (vec3<f32>(1.0) - over_c.rgb);
    } else if (mode == 4u) {
        // SoftLight
        blended = (vec3<f32>(1.0) - 2.0 * over_c.rgb) * base_c.rgb * base_c.rgb + 2.0 * over_c.rgb * base_c.rgb;
    } else if (mode == 5u) {
        // HardLight
        let lo = 2.0 * base_c.rgb * over_c.rgb;
        let hi = vec3<f32>(1.0) - 2.0 * (vec3<f32>(1.0) - base_c.rgb) * (vec3<f32>(1.0) - over_c.rgb);
        blended = select(hi, lo, over_c.rgb < vec3<f32>(0.5));
    } else if (mode == 6u) {
        // Darken
        blended = min(base_c.rgb, over_c.rgb);
    } else if (mode == 7u) {
        // Lighten
        blended = max(base_c.rgb, over_c.rgb);
    } else if (mode == 8u) {
        // Add
        blended = min(base_c.rgb + over_c.rgb, vec3<f32>(1.0));
    } else if (mode == 9u) {
        // Difference
        blended = abs(base_c.rgb - over_c.rgb);
    }

    let final_rgb = mix(base_c.rgb, blended, opacity);
    out_packed[idx] = pack4x8unorm(vec4<f32>(clamp(final_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}

@compute @workgroup_size(16, 16, 1)
fn cs_splat_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let flags = uniforms.u.w;

    var r = select(0.0, clamp(in_f0[idx], 0.0, 1.0), (flags & 1u) != 0u);
    var g = select(0.0, clamp(in_f1[idx], 0.0, 1.0), (flags & 2u) != 0u);
    var b = select(0.0, clamp(in_f2[idx], 0.0, 1.0), (flags & 4u) != 0u);
    var a = select(0.0, clamp(in_f3[idx], 0.0, 1.0), (flags & 8u) != 0u);

    let do_norm = (flags & 16u) != 0u;
    if (do_norm) {
        let sum = r + g + b + a;
        if (sum > 1e-5) {
            r = r / sum;
            g = g / sum;
            b = b / sum;
            a = a / sum;
        }
    }
    out_packed[idx] = pack4x8unorm(vec4<f32>(r, g, b, a));
}

@compute @workgroup_size(16, 16, 1)
fn cs_normal_map(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let h_scale = uniforms.p0.x;
    let invert_y = (uniforms.u.w & 1u) != 0u; // DirectX Y-

    let dhdx = (sample_h(x + 1, y, res) - sample_h(x - 1, y, res)) * f32(res) * 0.5 * h_scale;
    let dhdy = (sample_h(x, y + 1, res) - sample_h(x, y - 1, res)) * f32(res) * 0.5 * h_scale;
    let ny = select(-dhdy, dhdy, invert_y);
    let n = normalize(vec3<f32>(-dhdx, ny, 1.0));
    let encoded = n * 0.5 + vec3<f32>(0.5, 0.5, 0.5);
    out_packed[gid.y * res + gid.x] = pack4x8unorm(vec4<f32>(clamp(encoded, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}

@compute @workgroup_size(16, 16, 1)
fn cs_aspect_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let target_rad = radians(uniforms.p0.x);
    let spread_rad = max(radians(uniforms.p0.y), 0.05);
    let min_slope = uniforms.p0.z;
    let h_scale = uniforms.p0.w;

    let dhdx = (sample_h(x + 1, y, res) - sample_h(x - 1, y, res)) * f32(res) * 0.5 * h_scale;
    let dhdy = (sample_h(x, y + 1, res) - sample_h(x, y - 1, res)) * f32(res) * 0.5 * h_scale;
    let grad = vec2<f32>(-dhdx, -dhdy);
    let slope_deg = degrees(atan(length(grad)));
    let aspect_rad = atan2(grad.x, -grad.y);
    let cos_diff = cos(aspect_rad - target_rad);
    let ang_diff = acos(clamp(cos_diff, -1.0, 1.0));
    let ang_mask = clamp(1.0 - smoothstep(spread_rad * 0.5, spread_rad, ang_diff), 0.0, 1.0);
    let slope_mask = smoothstep(min_slope, min_slope + 4.0, slope_deg);
    out_scalar[gid.y * res + gid.x] = ang_mask * slope_mask;
}

@compute @workgroup_size(16, 16, 1)
fn cs_cavity_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(clamp(round(uniforms.p0.x), 1.0, 8.0));
    let strength = uniforms.p0.y;
    let bias = uniforms.p0.z;

    let hc = sample_h(x, y, res);
    var sum = 0.0;
    var count = 0.0;
    for (var dy = -r; dy <= r; dy = dy + 1) {
        for (var dx = -r; dx <= r; dx = dx + 1) {
            if (dx == 0 && dy == 0) { continue; }
            sum = sum + sample_h(x + dx, y + dy, res);
            count = count + 1.0;
        }
    }
    let avg = sum / max(count, 1.0);
    let diff = (hc - avg) * f32(res) * 0.08 * strength + bias;
    out_scalar[gid.y * res + gid.x] = clamp(diff, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_roughness_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let r = i32(clamp(round(uniforms.p0.x), 1.0, 8.0));
    let gain = uniforms.p0.y;
    let do_norm = (uniforms.u.w & 1u) != 0u;

    var sum = 0.0;
    var sum2 = 0.0;
    var count = 0.0;
    for (var dy = -r; dy <= r; dy = dy + 1) {
        for (var dx = -r; dx <= r; dx = dx + 1) {
            let v = sample_h(x + dx, y + dy, res);
            sum = sum + v;
            sum2 = sum2 + v * v;
            count = count + 1.0;
        }
    }
    let mean = sum / max(count, 1.0);
    let variance = max(sum2 / max(count, 1.0) - mean * mean, 0.0);
    let stddev = sqrt(variance);
    let scale = select(1.0, f32(res) * 0.025, do_norm);
    out_scalar[gid.y * res + gid.x] = clamp(stddev * gain * scale, 0.0, 1.0);
}
