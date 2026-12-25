@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;
@group(0) @binding(1) var<storage, read> in_f0: array<f32>;
@group(0) @binding(2) var<storage, read> in_f1: array<f32>;
@group(0) @binding(3) var<storage, read> in_f2: array<f32>;
@group(0) @binding(4) var<storage, read> in_f3: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_scalar: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_packed: array<u32>;

fn gdc_sample_f0(ix: i32, iy: i32, res: u32) -> f32 {
    let cx = clamp(ix, 0, i32(res) - 1);
    let cy = clamp(iy, 0, i32(res) - 1);
    return in_f0[u32(cy) * res + u32(cx)];
}

fn gdc_sample_f1(ix: i32, iy: i32, res: u32) -> f32 {
    let cx = clamp(ix, 0, i32(res) - 1);
    let cy = clamp(iy, 0, i32(res) - 1);
    return in_f1[u32(cy) * res + u32(cx)];
}

fn gdc_schlick_bias(t: f32, bias: f32) -> f32 {
    let b = clamp(bias, 0.01, 0.99);
    let x = clamp(t, 0.0, 1.0);
    return x / ((((1.0 / b) - 2.0) * (1.0 - x)) + 1.0);
}

fn gdc_rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let cmax = max(c.r, max(c.g, c.b));
    let cmin = min(c.r, min(c.g, c.b));
    let delta = cmax - cmin;
    let l = (cmax + cmin) * 0.5;
    var h = 0.0;
    var s = 0.0;
    if (delta > 1e-5) {
        s = delta / max(1.0 - abs(2.0 * l - 1.0), 1e-5);
        if (cmax == c.r) {
            h = (c.g - c.b) / delta;
            if (h < 0.0) { h = h + 6.0; }
        } else if (cmax == c.g) {
            h = (c.b - c.r) / delta + 2.0;
        } else {
            h = (c.r - c.g) / delta + 4.0;
        }
        h = h / 6.0;
    }
    return vec3<f32>(h, clamp(s, 0.0, 1.0), clamp(l, 0.0, 1.0));
}

fn gdc_hue_to_rgb(p: f32, q: f32, t_in: f32) -> f32 {
    var t = fract(t_in);
    if (t < 1.0 / 6.0) { return p + (q - p) * 6.0 * t; }
    if (t < 0.5) { return q; }
    if (t < 2.0 / 3.0) { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
    return p;
}

fn gdc_hsl_to_rgb(hsl: vec3<f32>) -> vec3<f32> {
    let h = fract(hsl.x);
    let s = clamp(hsl.y, 0.0, 1.0);
    let l = clamp(hsl.z, 0.0, 1.0);
    if (s <= 1e-5) {
        return vec3<f32>(l);
    }
    let q = select(l + s - l * s, l * (1.0 + s), l < 0.5);
    let p = 2.0 * l - q;
    return vec3<f32>(
        gdc_hue_to_rgb(p, q, h + 1.0 / 3.0),
        gdc_hue_to_rgb(p, q, h),
        gdc_hue_to_rgb(p, q, h - 1.0 / 3.0)
    );
}

@compute @workgroup_size(16, 16, 1)
fn cs_sat_map(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let count = clamp(uniforms.u.y, 1u, 8u);
    let seed = uniforms.u.z;
    let reverse = (uniforms.u.w & 2u) != 0u;

    let lo = uniforms.p0.x;
    let hi = max(uniforms.p0.y, lo + 1e-4);
    let bias = uniforms.p0.z;
    let jitter = uniforms.p0.w;

    let jn = (fbm2d(uv * 10.0, 3u, 0.5, 2.0, seed) - 0.5) * jitter;
    var t = clamp((in_f0[idx] + jn - lo) / (hi - lo), 0.0, 1.0);
    t = gdc_schlick_bias(t, bias);
    if (reverse) {
        t = 1.0 - t;
    }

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

    if ((uniforms.u.w & 1u) != 0u) {
        let m = clamp(in_f1[idx], 0.0, 1.0);
        col = vec4<f32>(col.rgb * m, 1.0);
    }
    out_packed[idx] = pack4x8unorm(clamp(col, vec4<f32>(0.0), vec4<f32>(1.0)));
}

@compute @workgroup_size(16, 16, 1)
fn cs_texture_base(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let uv = world_uv(gid.xy, uniforms);

    let slope_w = uniforms.p0.x;
    let curv_w = uniforms.p0.y;
    let h_w = uniforms.p0.z;
    let det_scale = max(uniforms.p0.w, 1.0);
    let det_str = uniforms.p1.x;
    let contrast = uniforms.p1.y;
    let seed = uniforms.u.z;

    let h = clamp(in_f0[idx], 0.0, 1.0);
    let dx = (gdc_sample_f0(ix + 1, iy, res) - gdc_sample_f0(ix - 1, iy, res)) * f32(res) * 0.5;
    let dy = (gdc_sample_f0(ix, iy + 1, res) - gdc_sample_f0(ix, iy - 1, res)) * f32(res) * 0.5;
    let slope_n = clamp(length(vec2<f32>(dx, dy)) / 2.2, 0.0, 1.0);

    let avg1 = (gdc_sample_f0(ix - 1, iy, res) + gdc_sample_f0(ix + 1, iy, res)
              + gdc_sample_f0(ix, iy - 1, res) + gdc_sample_f0(ix, iy + 1, res)) * 0.25;
    let avg4 = (gdc_sample_f0(ix - 4, iy, res) + gdc_sample_f0(ix + 4, iy, res)
              + gdc_sample_f0(ix, iy - 4, res) + gdc_sample_f0(ix, iy + 4, res)) * 0.25;
    let curv_n = clamp(((h - avg1) * 0.5 + (h - avg4) * 0.5) * f32(res) * 0.14 + 0.5, 0.0, 1.0);

    let detail = fbm2d(uv * det_scale, 4u, 0.54, 2.08, seed);
    let wsum = max(slope_w + curv_w + h_w, 1e-4);
    var v = (h * h_w + slope_n * slope_w + curv_n * curv_w) / wsum;
    v = v + (detail - 0.5) * det_str;
    v = (v - 0.5) * contrast + 0.5;
    out_scalar[idx] = clamp(v, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_hsl(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let orig = unpack4x8unorm(bitcast<u32>(in_f0[idx]));
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(in_f1[idx], 0.0, 1.0), has_mask);

    let hue_shift = uniforms.p0.x / 360.0;
    let sat_mul = max(uniforms.p0.y, 0.0);
    let light_off = uniforms.p0.z;
    let contrast = max(uniforms.p0.w, 0.05);
    let gamma = max(uniforms.p1.x, 0.1);
    let tint = vec3<f32>(uniforms.p1.y, uniforms.p1.z, uniforms.p1.w);
    let tint_str = clamp(uniforms.p2.x, 0.0, 1.0);

    var hsl = gdc_rgb_to_hsl(orig.rgb);
    hsl.x = fract(hsl.x + hue_shift);
    hsl.y = clamp(hsl.y * sat_mul, 0.0, 1.0);
    hsl.z = clamp(hsl.z + light_off, 0.0, 1.0);

    var rgb = gdc_hsl_to_rgb(hsl);
    rgb = clamp((rgb - vec3<f32>(0.5)) * contrast + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    rgb = pow(max(rgb, vec3<f32>(1e-5)), vec3<f32>(1.0 / gamma));
    rgb = mix(rgb, rgb * tint, tint_str);
    rgb = mix(orig.rgb, clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), m);
    out_packed[idx] = pack4x8unorm(vec4<f32>(rgb, orig.a));
}

@compute @workgroup_size(16, 16, 1)
fn cs_rgb_split(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let c = unpack4x8unorm(bitcast<u32>(in_f0[idx]));
    let ch = uniforms.u.y;
    var v = c.r;
    if (ch == 1u) { v = c.g; }
    else if (ch == 2u) { v = c.b; }
    else if (ch == 3u) { v = c.a; }
    out_scalar[idx] = v;
}

@compute @workgroup_size(16, 16, 1)
fn cs_weathering(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let orig = unpack4x8unorm(bitcast<u32>(in_f0[idx]));
    let has_h = (uniforms.u.w & 1u) != 0u;
    let has_flow = (uniforms.u.w & 2u) != 0u;
    let has_mask = (uniforms.u.w & 4u) != 0u;
    let m = select(1.0, clamp(in_f3[idx], 0.0, 1.0), has_mask);

    let grime_str = uniforms.p0.x;
    let moss_str = uniforms.p0.y;
    let dust_str = uniforms.p0.z;
    let streak_str = uniforms.p0.w;
    let slope_max = uniforms.p1.x;
    let grime_col = vec3<f32>(uniforms.p1.y, uniforms.p1.z, uniforms.p1.w);
    let moss_col = vec3<f32>(uniforms.p2.x, uniforms.p2.y, uniforms.p2.z);
    let dust_col = uniforms.stops_color[0].rgb;

    var slope_deg = 20.0;
    var cavity = 0.0;
    var ridge = 0.0;
    var h0 = 0.5;
    if (has_h) {
        h0 = in_f1[idx];
        let hl = gdc_sample_f1(ix - 1, iy, res);
        let hr = gdc_sample_f1(ix + 1, iy, res);
        let hd = gdc_sample_f1(ix, iy - 1, res);
        let hu = gdc_sample_f1(ix, iy + 1, res);
        let gx = (hr - hl) * f32(res) * 0.5;
        let gy = (hu - hd) * f32(res) * 0.5;
        slope_deg = degrees(atan(length(vec2<f32>(gx, gy))));
        let avg = (hl + hr + hd + hu) * 0.25;
        cavity = clamp((avg - h0) * f32(res) * 0.35, 0.0, 1.0);
        ridge = clamp((h0 - avg) * f32(res) * 0.35, 0.0, 1.0);
    }
    let flow = select(0.0, clamp(in_f2[idx], 0.0, 1.0), has_flow);
    let moss_w = (1.0 - smoothstep(slope_max * 0.55, slope_max + 8.0, slope_deg)) * moss_str;
    let grime_w = clamp((cavity * 0.85 + flow * 0.35) * grime_str, 0.0, 1.0);
    let dust_w = clamp((ridge * 0.6 + h0 * 0.4) * dust_str, 0.0, 1.0);
    let streak_w = clamp(flow * streak_str, 0.0, 1.0);

    var rgb = orig.rgb;
    rgb = mix(rgb, moss_col, clamp(moss_w * m, 0.0, 1.0));
    rgb = mix(rgb, grime_col, clamp(grime_w * m, 0.0, 1.0));
    rgb = mix(rgb, dust_col, clamp(dust_w * m, 0.0, 1.0));
    rgb = mix(rgb, rgb * 0.68, clamp(streak_w * m * 0.65, 0.0, 1.0));
    out_packed[idx] = pack4x8unorm(vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), orig.a));
}

@compute @workgroup_size(16, 16, 1)
fn cs_flow_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let mode = uniforms.u.y; // 0 = MFD-8 step, 1 = tonemap flow, 2 = tonemap primary

    if (mode != 0u) {
        let contrast = max(uniforms.p0.z, 0.1);
        let v = max(in_f1[idx], 0.0);
        let mapped = 1.0 - exp(-v * contrast);
        if (mode == 2u) {
            out_scalar[idx] = clamp(pow(max(mapped, 1e-5), max(contrast * 0.85, 1.2)), 0.0, 1.0);
        } else {
            out_scalar[idx] = clamp(mapped, 0.0, 1.0);
        }
        return;
    }

    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let rain = uniforms.p0.x;
    let decay = clamp(uniforms.p0.y, 0.1, 1.0);
    let min_slope = uniforms.p0.w;

    let dirs = array<vec2<i32>, 8>(
        vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1),
        vec2<i32>(-1, -1), vec2<i32>(1, -1), vec2<i32>(-1, 1), vec2<i32>(1, 1)
    );
    let h_cur = gdc_sample_f0(ix, iy, res);
    var inflow = 0.0;

    for (var n = 0; n < 8; n = n + 1) {
        let nx = ix + dirs[n].x;
        let ny = iy + dirs[n].y;
        if (nx < 0 || ny < 0 || nx >= i32(res) || ny >= i32(res)) { continue; }
        let h_nb = gdc_sample_f0(nx, ny, res);
        let dist_to_me = select(1.41421356, 1.0, n < 4);
        let drop_to_me = (h_nb - h_cur) / dist_to_me;
        if (drop_to_me <= min_slope) { continue; }

        var total_drop = 0.0;
        for (var k = 0; k < 8; k = k + 1) {
            let kx = nx + dirs[k].x;
            let ky = ny + dirs[k].y;
            let h_k = gdc_sample_f0(kx, ky, res);
            let dk = select(1.41421356, 1.0, k < 4);
            let dp = (h_nb - h_k) / dk;
            if (dp > min_slope) {
                total_drop = total_drop + dp;
            }
        }
        if (total_drop > 1e-6) {
            let f_nb = gdc_sample_f1(nx, ny, res);
            inflow = inflow + f_nb * (drop_to_me / total_drop);
        }
    }

    out_scalar[idx] = rain + inflow * decay;
}

@compute @workgroup_size(16, 16, 1)
fn cs_sunlight(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let emit_shadow = uniforms.u.y == 1u;
    let steps = clamp(uniforms.u.z, 8u, 48u);

    let az = radians(uniforms.p0.x);
    let el = radians(clamp(uniforms.p0.y, 2.0, 88.0));
    let h_scale = max(uniforms.p0.z, 0.05);
    let softness = max(uniforms.p0.w, 0.005);
    let ambient = clamp(uniforms.p1.x, 0.0, 0.9);

    let sun_xy = vec2<f32>(cos(az), sin(az));
    let sun_dir = normalize(vec3<f32>(sun_xy.x * cos(el), sun_xy.y * cos(el), sin(el)));

    let h0 = gdc_sample_f0(ix, iy, res);
    let dx = (gdc_sample_f0(ix + 1, iy, res) - gdc_sample_f0(ix - 1, iy, res)) * f32(res) * 0.5 * h_scale;
    let dy = (gdc_sample_f0(ix, iy + 1, res) - gdc_sample_f0(ix, iy - 1, res)) * f32(res) * 0.5 * h_scale;
    let n = normalize(vec3<f32>(-dx, -dy, 1.0));
    let ndotl = max(dot(n, sun_dir), 0.0);

    let tan_el = tan(el);
    let max_dist = f32(res) * 0.45;
    var occ = 0.0;
    for (var s = 1u; s <= steps; s = s + 1u) {
        let dist = (f32(s) / f32(steps)) * max_dist;
        let sp = vec2<i32>(round(vec2<f32>(f32(ix), f32(iy)) + sun_xy * dist));
        if (sp.x < 0 || sp.y < 0 || sp.x >= i32(res) || sp.y >= i32(res)) { break; }
        let hs = gdc_sample_f0(sp.x, sp.y, res);
        let ray_h = h0 + (dist / max(f32(res) * 0.5 * h_scale, 1.0)) * tan_el;
        let diff = hs - ray_h;
        if (diff > 0.0) {
            occ = max(occ, smoothstep(0.0, softness, diff));
        }
    }
    let shadow = 1.0 - clamp(occ, 0.0, 1.0);
    if (emit_shadow) {
        out_scalar[idx] = clamp(occ, 0.0, 1.0);
    } else {
        out_scalar[idx] = clamp(ambient + (1.0 - ambient) * ndotl * shadow, 0.0, 1.0);
    }
}

@compute @workgroup_size(16, 16, 1)
fn cs_peaks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let h0 = in_f0[idx];

    let r1 = i32(clamp(round(uniforms.p0.x), 1.0, 16.0));
    let r2 = r1 * 2;
    let prom = uniforms.p0.y;
    let sharp = max(uniforms.p0.z, 0.2);
    let min_h = uniforms.p0.w;
    let ridge_mix = clamp(uniforms.p1.x, 0.0, 1.0);

    var m1 = 0.0;
    var m2 = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let ang = f32(i) * 0.78539816;
        let d = vec2<f32>(cos(ang), sin(ang));
        m1 = m1 + gdc_sample_f0(ix + i32(round(d.x * f32(r1))), iy + i32(round(d.y * f32(r1))), res);
        m2 = m2 + gdc_sample_f0(ix + i32(round(d.x * f32(r2))), iy + i32(round(d.y * f32(r2))), res);
    }
    m1 = m1 * 0.125;
    m2 = m2 * 0.125;

    let d1 = max(h0 - m1, 0.0) * f32(res) * 0.04 * prom;
    let d2 = max(h0 - m2, 0.0) * f32(res) * 0.025 * prom;
    let peak_score = mix(min(d1, d2) * 1.4, (d1 + d2) * 0.6, ridge_mix);
    let elev_gate = smoothstep(min_h - 0.06, min_h + 0.08, h0);
    out_scalar[idx] = clamp(pow(max(peak_score, 1e-5), sharp) * elev_gate, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_edge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let thr = uniforms.p0.x;
    let w_px = i32(clamp(round(uniforms.p0.y), 1.0, 12.0));
    let feather = max(uniforms.p0.z, 0.01);
    let mode = uniforms.u.y; // 0 = Both, 1 = Outer, 2 = Inner

    let center_bin = select(0.0, 1.0, in_f0[idx] >= thr);
    var lo = center_bin;
    var hi = center_bin;
    let w2 = w_px * w_px;
    for (var dy = -w_px; dy <= w_px; dy = dy + 1) {
        for (var dx = -w_px; dx <= w_px; dx = dx + 1) {
            if (dx * dx + dy * dy <= w2) {
                let s = select(0.0, 1.0, gdc_sample_f0(ix + dx, iy + dy, res) >= thr);
                lo = min(lo, s);
                hi = max(hi, s);
            }
        }
    }

    var edge = hi - lo;
    if (mode == 1u) {
        edge = max(hi - center_bin, 0.0);
    } else if (mode == 2u) {
        edge = max(center_bin - lo, 0.0);
    }
    let soft = smoothstep(0.0, feather, edge);
    out_scalar[idx] = clamp(soft, 0.0, 1.0);
}
