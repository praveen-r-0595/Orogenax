@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;
@group(0) @binding(1) var<storage, read> in_a: array<f32>;
@group(0) @binding(2) var<storage, read> in_b: array<f32>;
@group(0) @binding(3) var<storage, read> in_mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_field: array<f32>;

fn gsm_sample_a(ix: i32, iy: i32, res: u32) -> f32 {
    let cx = clamp(ix, 0, i32(res) - 1);
    let cy = clamp(iy, 0, i32(res) - 1);
    return in_a[u32(cy) * res + u32(cx)];
}

fn gsm_sample_b(ix: i32, iy: i32, res: u32) -> f32 {
    let cx = clamp(ix, 0, i32(res) - 1);
    let cy = clamp(iy, 0, i32(res) - 1);
    return in_b[u32(cy) * res + u32(cx)];
}

fn gsm_sample_a_uv(uv: vec2<f32>, res: u32) -> f32 {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * max_i;
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u), vec2<u32>(res - 1u));
    let f = fract(p);
    let v00 = in_a[i0.y * res + i0.x];
    let v10 = in_a[i0.y * res + i1.x];
    let v01 = in_a[i1.y * res + i0.x];
    let v11 = in_a[i1.y * res + i1.x];
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

fn gsm_sample_a_wrap(uv: vec2<f32>, res: u32) -> f32 {
    let max_i = f32(res);
    let p = fract(uv) * max_i;
    let x0 = u32(floor(p.x)) % res;
    let y0 = u32(floor(p.y)) % res;
    let x1 = (x0 + 1u) % res;
    let y1 = (y0 + 1u) % res;
    let f = fract(p);
    let v00 = in_a[y0 * res + x0];
    let v10 = in_a[y0 * res + x1];
    let v01 = in_a[y1 * res + x0];
    let v11 = in_a[y1 * res + x1];
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

fn gsm_grad_a(ix: i32, iy: i32, res: u32, r: i32) -> vec2<f32> {
    let gx = (gsm_sample_a(ix + r, iy, res) - gsm_sample_a(ix - r, iy, res)) * 0.5 / f32(max(r, 1));
    let gy = (gsm_sample_a(ix, iy + r, res) - gsm_sample_a(ix, iy - r, res)) * 0.5 / f32(max(r, 1));
    return vec2<f32>(gx, gy) * f32(res) * 0.5;
}

fn gsm_grad_b(ix: i32, iy: i32, res: u32, r: i32) -> vec2<f32> {
    let gx = (gsm_sample_b(ix + r, iy, res) - gsm_sample_b(ix - r, iy, res)) * 0.5 / f32(max(r, 1));
    let gy = (gsm_sample_b(ix, iy + r, res) - gsm_sample_b(ix, iy - r, res)) * 0.5 / f32(max(r, 1));
    return vec2<f32>(gx, gy) * f32(res) * 0.5;
}

fn gsm_mask(idx: u32, flag_bit: u32) -> f32 {
    if ((uniforms.u.w & flag_bit) != 0u) {
        return clamp(in_mask[idx], 0.0, 1.0);
    }
    return 1.0;
}

fn gsm_voronoi_f1_f2(p: vec2<f32>, seed: u32) -> vec3<f32> {
    let cell = vec2<i32>(floor(p));
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    var cell_h = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let nc = cell + vec2<i32>(dx, dy);
            let pt = vec2<f32>(
                f32(dx) + hash2_f32(nc.x, nc.y, seed),
                f32(dy) + hash2_f32(nc.x, nc.y, seed + 131u)
            );
            let d = length(pt - f);
            if (d < d1) {
                d2 = d1;
                d1 = d;
                cell_h = hash2_f32(nc.x, nc.y, seed + 257u);
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    return vec3<f32>(d1, d2, cell_h);
}

@compute @workgroup_size(16, 16, 1)
fn cs_constant(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    out_field[gid.y * res + gid.x] = uniforms.p0.x;
}

@compute @workgroup_size(16, 16, 1)
fn cs_crater_field(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let has_base = (uniforms.u.w & 1u) != 0u;
    let emit_mask = (uniforms.u.w & 2u) != 0u;
    let base_h = select(0.5, in_a[idx], has_base);
    let count = clamp(uniforms.u.y, 1u, 64u);
    let seed = uniforms.u.z;
    let min_r = max(uniforms.p0.x, 0.008);
    let max_r = max(uniforms.p0.y, min_r + 0.005);
    let depth = uniforms.p0.z;
    let rim_h = uniforms.p0.w;
    let age_soft = clamp(uniforms.p1.x, 0.0, 1.0);

    var delta = 0.0;
    var cmask = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let h0 = hash_u32(seed ^ (i * 1973u + 17u));
        let h1 = hash_u32(seed ^ (i * 4099u + 53u));
        let h2 = hash_u32(seed ^ (i * 7919u + 101u));
        let h3 = hash_u32(seed ^ (i * 104729u + 211u));
        let cx = f32(h0 & 0xFFFFu) / 65535.0;
        let cy = f32(h1 & 0xFFFFu) / 65535.0;
        let rf = f32(h2 & 0xFFFFu) / 65535.0;
        let r = mix(min_r, max_r, rf * rf);
        let age = f32(h3 & 0xFFFFu) / 65535.0;
        let soft = mix(1.0, 0.45, age * age_soft);

        let dvec = uv - vec2<f32>(cx, cy);
        let ang = atan2(dvec.y, dvec.x);
        let wobble = (perlin2d(vec2<f32>(cos(ang), sin(ang)) * 2.5 + vec2<f32>(f32(i) * 3.1, 0.0), seed + i) - 0.5) * 0.14;
        let dist = length(dvec) / max(r * (1.0 + wobble), 1e-4);
        if (dist < 2.2) {
            let bowl_t = clamp(dist / 0.85, 0.0, 1.0);
            let bowl = -(1.0 - bowl_t * bowl_t) * depth * (r / max_r * 0.7 + 0.3) * soft;
            let rim_d = (dist - 1.0) / mix(0.28, 0.52, age * age_soft);
            let rim = exp(-rim_d * rim_d * 2.8) * rim_h * (r / max_r * 0.65 + 0.35) * soft;
            delta = delta + bowl + rim;
            let hit = clamp(1.0 - smoothstep(0.95, 1.75, dist), 0.0, 1.0);
            cmask = max(cmask, hit * soft);
        }
    }

    if (emit_mask) {
        out_field[idx] = clamp(cmask, 0.0, 1.0);
    } else {
        out_field[idx] = base_h + delta;
    }
}

@compute @workgroup_size(16, 16, 1)
fn cs_outcrops(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let h = in_a[idx];
    let emit_mask = (uniforms.u.w & 2u) != 0u;
    let m = gsm_mask(idx, 1u);

    let scale = max(uniforms.p0.x, 1.0);
    let strength = uniforms.p0.y;
    let min_slope = uniforms.p0.z;
    let sharpness = max(uniforms.p0.w, 0.1);
    let strata_bias = clamp(uniforms.p1.x, 0.0, 1.0);
    let oct = clamp(uniforms.u.y, 1u, 6u);
    let seed = uniforms.u.z;

    let g = gsm_grad_a(i32(gid.x), i32(gid.y), res, 1);
    let slope_deg = degrees(atan(length(g)));
    let slope_w = smoothstep(min_slope - 6.0, min_slope + 14.0, slope_deg);

    let w_x = (fbm2d(uv * scale * 0.45, 3u, 0.5, 2.0, seed + 17u) - 0.5) * 0.45;
    let w_y = (fbm2d(uv * scale * 0.45 + vec2<f32>(4.1, 2.3), 3u, 0.5, 2.0, seed + 71u) - 0.5) * 0.45;
    let wp = uv * scale + vec2<f32>(w_x, w_y);

    var slab = 0.0;
    var amp = 0.6;
    var norm = 0.0;
    var qp = wp;
    for (var i = 0u; i < oct; i = i + 1u) {
        let vf = gsm_voronoi_f1_f2(qp, seed + i * 97u);
        let edge = clamp((vf.y - vf.x) * 2.2, 0.0, 1.0);
        let step_h = mix(vf.z, edge, 0.55);
        slab = slab + pow(max(step_h, 1e-4), sharpness) * amp;
        norm = norm + amp;
        amp = amp * 0.48;
        qp = vec2<f32>(qp.x * 0.8 - qp.y * 0.6, qp.x * 0.6 + qp.y * 0.8) * 2.08;
    }
    slab = slab / max(norm, 1e-5);
    let ledge = floor(h * 14.0) / 14.0;
    let strata_m = mix(1.0, 0.65 + 0.7 * fract((h - ledge) * 14.0 + slab * 0.4), strata_bias);
    let out_m = clamp(slab * slope_w * m, 0.0, 1.0);
    if (emit_mask) {
        out_field[idx] = out_m;
    } else {
        out_field[idx] = h + (slab - 0.38) * strata_m * strength * slope_w * m;
    }
}

@compute @workgroup_size(16, 16, 1)
fn cs_stones(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let h = in_a[idx];
    let emit_mask = (uniforms.u.w & 2u) != 0u;
    let m = gsm_mask(idx, 1u);

    let scale = max(uniforms.p0.x, 2.0);
    let density = clamp(uniforms.p0.y, 0.01, 1.0);
    let stone_h = uniforms.p0.z;
    let min_slope = uniforms.p0.w;
    let max_slope = max(uniforms.p1.x, min_slope + 2.0);
    let angularity = clamp(uniforms.p1.y, 0.0, 1.0);
    let embed = clamp(uniforms.p1.z, 0.0, 1.0);
    let seed = uniforms.u.z;

    let g = gsm_grad_a(i32(gid.x), i32(gid.y), res, 1);
    let slope_deg = degrees(atan(length(g)));
    let sw = smoothstep(min_slope - 4.0, min_slope + 6.0, slope_deg)
           * (1.0 - smoothstep(max_slope - 6.0, max_slope + 6.0, slope_deg));

    var rock_val = 0.0;
    for (var layer = 0u; layer < 2u; layer = layer + 1u) {
        let lscale = select(scale * 2.15, scale, layer == 0u);
        let lweight = select(0.52, 1.0, layer == 0u);
        let lseed = seed + layer * 313u;
        let p = uv * lscale;
        let cell = vec2<i32>(floor(p));
        let f = fract(p);
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let nc = cell + vec2<i32>(dx, dy);
                let prob = hash2_f32(nc.x, nc.y, lseed + 19u);
                if (prob > density) { continue; }
                let ctr = vec2<f32>(
                    f32(dx) + 0.15 + 0.7 * hash2_f32(nc.x, nc.y, lseed),
                    f32(dy) + 0.15 + 0.7 * hash2_f32(nc.x, nc.y, lseed + 59u)
                );
                let rad = 0.14 + 0.24 * hash2_f32(nc.x, nc.y, lseed + 109u);
                let dvec = f - ctr;
                let facet = (perlin2d(uv * lscale * 3.8 + vec2<f32>(f32(nc.x), f32(nc.y)), lseed + 223u) - 0.5) * angularity * 0.45;
                let dist = length(dvec) / max(rad * (1.0 + facet), 1e-4);
                if (dist < 1.0) {
                    let dome = sqrt(max(1.0 - dist * dist, 0.0));
                    let ch = (dome - embed * 0.25) * lweight;
                    rock_val = max(rock_val, ch);
                }
            }
        }
    }

    let r_mask = clamp(rock_val * sw * m, 0.0, 1.0);
    if (emit_mask) {
        out_field[idx] = r_mask;
    } else {
        out_field[idx] = h + max(rock_val, 0.0) * stone_h * sw * m;
    }
}

@compute @workgroup_size(16, 16, 1)
fn cs_fractal_terraces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let h = in_a[idx];
    let emit_mask = (uniforms.u.w & 2u) != 0u;
    let m = gsm_mask(idx, 1u);

    let steps = f32(clamp(uniforms.u.y, 2u, 48u));
    let seed = uniforms.u.z;
    let strength = clamp(uniforms.p0.x, 0.0, 1.0);
    let sharpness = clamp(uniforms.p0.y, 0.0, 1.0);
    let warp_str = uniforms.p0.z;
    let warp_scale = max(uniforms.p0.w, 0.5);
    let jitter = clamp(uniforms.p1.x, 0.0, 1.0);

    let wn = (fbm2d(uv * warp_scale, 4u, 0.52, 2.05, seed) - 0.5) * warp_str;
    let sh = (h + wn) * steps;
    let base_step = floor(sh);
    let frac = sh - base_step;
    let j = (hash2_f32(i32(base_step), 3, seed + 41u) - 0.5) * 0.45 * jitter;
    let edge = mix(0.48, 0.04, sharpness);
    let riser = smoothstep(0.5 - edge + j * 0.5, 0.5 + edge + j * 0.5, frac);
    let stepped = (base_step + riser) / steps - wn;
    let ledge_mask = clamp(4.0 * riser * (1.0 - riser) * m, 0.0, 1.0);

    if (emit_mask) {
        out_field[idx] = ledge_mask;
    } else {
        out_field[idx] = mix(h, stepped, strength * m);
    }
}

@compute @workgroup_size(16, 16, 1)
fn cs_sandstone(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let h = in_a[idx];
    let emit_mask = (uniforms.u.w & 2u) != 0u;
    let m = gsm_mask(idx, 1u);

    let layers = f32(clamp(uniforms.u.y, 4u, 64u));
    let seed = uniforms.u.z;
    let strength = clamp(uniforms.p0.x, 0.0, 1.0);
    let fluting = clamp(uniforms.p0.y, 0.0, 1.0);
    let weathering = clamp(uniforms.p0.z, 0.0, 1.0);
    let tilt_rad = radians(uniforms.p0.w);

    let g = gsm_grad_a(i32(gid.x), i32(gid.y), res, 1);
    let slope_deg = degrees(atan(length(g)));
    let cliff_w = smoothstep(8.0, 32.0, slope_deg);

    let fold = (fbm2d(uv * 3.5, 3u, 0.5, 2.0, seed) - 0.5) * 0.08 * weathering;
    let h_tilt = h + (uv.x - 0.5) * tan(tilt_rad) * 0.35 + fold;
    let band_pos = h_tilt * layers;
    let band_id = i32(floor(band_pos));
    let hard = hash2_f32(band_id, 11, seed + 17u);
    let frac = fract(band_pos);
    let shelf = smoothstep(0.15, 0.85, frac) * (0.4 + 0.6 * hard);

    let flute_uv = vec2<f32>(uv.x * 24.0 + uv.y * 6.0, uv.y * 4.0 + h * 18.0);
    let flute = (fbm2d(flute_uv, 3u, 0.55, 2.1, seed + 193u) - 0.5) * fluting * cliff_w;
    let delta = ((shelf - 0.5) * 0.032 * (0.5 + cliff_w) + flute * 0.022) * strength * m;

    if (emit_mask) {
        out_field[idx] = clamp((hard * cliff_w + abs(flute) * 0.8) * m, 0.0, 1.0);
    } else {
        out_field[idx] = h + delta;
    }
}

@compute @workgroup_size(16, 16, 1)
fn cs_shear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let h = in_a[idx];
    let m = gsm_mask(idx, 1u);

    let ang = radians(uniforms.p0.x);
    let strength = uniforms.p0.y;
    let hpow = max(uniforms.p0.z, 0.1);
    let curve = uniforms.p0.w;
    let dir = vec2<f32>(cos(ang), sin(ang));
    let perp = vec2<f32>(-dir.y, dir.x);
    let lat = dot(uv - vec2<f32>(0.5), perp);
    let meander = sin(lat * 6.2831853 + f32(uniforms.u.z & 1023u) * 0.01) * curve * 0.25;
    let shift = dir * (pow(max(h, 1e-5), hpow) * strength + meander * strength) * m;
    out_field[idx] = gsm_sample_a_uv(uv - shift, res);
}

@compute @workgroup_size(16, 16, 1)
fn cs_swirl(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let m = gsm_mask(idx, 1u);

    let base_c = vec2<f32>(uniforms.p0.x, uniforms.p0.y);
    let radius = max(uniforms.p0.z, 0.01);
    let angle_rad = radians(uniforms.p0.w);
    let falloff = max(uniforms.p1.x, 0.2);
    let count = clamp(uniforms.u.y, 1u, 6u);
    let seed = uniforms.u.z;

    var p = uv;
    for (var i = 0u; i < count; i = i + 1u) {
        var c = base_c;
        var ang = angle_rad;
        if (i > 0u) {
            let hx = hash_u32(seed ^ (i * 2654435761u));
            let hy = hash_u32(seed ^ (i * 2246822519u + 77u));
            c = vec2<f32>(0.15 + 0.7 * (f32(hx & 0xFFFFu) / 65535.0), 0.15 + 0.7 * (f32(hy & 0xFFFFu) / 65535.0));
            let sign_v = select(-1.0, 1.0, (i & 1u) == 0u);
            ang = angle_rad * 0.7 * sign_v;
        }
        let d = p - c;
        let dist = length(d);
        if (dist < radius) {
            let t = pow(max(1.0 - dist / radius, 1e-5), falloff) * m;
            let theta = ang * t;
            let cs = cos(theta);
            let sn = sin(theta);
            p = c + vec2<f32>(d.x * cs - d.y * sn, d.x * sn + d.y * cs);
        }
    }
    out_field[idx] = gsm_sample_a_uv(p, res);
}

@compute @workgroup_size(16, 16, 1)
fn cs_slope_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let has_guide = (uniforms.u.w & 1u) != 0u;
    let uphill = (uniforms.u.w & 4u) != 0u;
    let m = gsm_mask(idx, 2u);

    let strength = uniforms.p0.x;
    let slope_pow = max(uniforms.p0.y, 0.1);
    let gr = i32(clamp(round(uniforms.p0.z), 1.0, 6.0));

    let g = select(gsm_grad_a(i32(gid.x), i32(gid.y), res, gr), gsm_grad_b(i32(gid.x), i32(gid.y), res, gr), has_guide);
    let mag = length(g);
    let dir = select(vec2<f32>(0.0), g / max(mag, 1e-5), mag > 1e-5);
    let sign_v = select(-1.0, 1.0, uphill);
    let disp = dir * sign_v * pow(max(mag, 1e-5), slope_pow) * strength * m;
    out_field[idx] = gsm_sample_a_uv(uv - disp, res);
}

@compute @workgroup_size(16, 16, 1)
fn cs_slope_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let h0 = in_a[idx];
    let has_guide = (uniforms.u.w & 1u) != 0u;
    let m = gsm_mask(idx, 2u);

    let mode = uniforms.u.y; // 0 = downhill, 1 = uphill, 2 = both
    let samples = clamp(uniforms.u.z, 2u, 16u);
    let radius_uv = uniforms.p0.x / max(f32(res), 1.0);
    let strength = clamp(uniforms.p0.y, 0.0, 1.0);
    let slope_scale = uniforms.p0.z;

    let g = select(gsm_grad_a(i32(gid.x), i32(gid.y), res, 1), gsm_grad_b(i32(gid.x), i32(gid.y), res, 1), has_guide);
    let mag = length(g);
    if (mag < 1e-5) {
        out_field[idx] = h0;
        return;
    }
    let dir = g / mag;
    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
    let step_len = radius_uv * clamp(mag * slope_scale, 0.05, 1.5);

    var sum = h0;
    var wsum = 1.0;
    for (var s = 1u; s <= samples; s = s + 1u) {
        let t = f32(s) / f32(samples);
        let w = exp(-t * t * 1.6);
        if (mode == 0u || mode == 2u) {
            sum = sum + gsm_sample_a_uv(uv - dir * step_len * t, res) * w;
            wsum = wsum + w;
        }
        if (mode == 1u || mode == 2u) {
            sum = sum + gsm_sample_a_uv(uv + dir * step_len * t, res) * w;
            wsum = wsum + w;
        }
    }
    let blurred = sum / max(wsum, 1e-5);
    out_field[idx] = mix(h0, blurred, strength * m);
}

@compute @workgroup_size(16, 16, 1)
fn cs_aperture_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let mode = uniforms.u.y; // 0 = dilate(max), 1 = erode(min), 2 = masked blend(in_a -> in_b)
    if (mode == 2u) {
        let m = gsm_mask(idx, 1u);
        let str = clamp(uniforms.p0.x, 0.0, 1.0);
        out_field[idx] = mix(in_a[idx], in_b[idx], str * m);
        return;
    }

    let r = i32(clamp(uniforms.u.z, 1u, 6u));
    let r2 = r * r;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    var acc = in_a[idx];
    for (var dy = -r; dy <= r; dy = dy + 1) {
        for (var dx = -r; dx <= r; dx = dx + 1) {
            if (dx * dx + dy * dy <= r2) {
                let v = gsm_sample_a(ix + dx, iy + dy, res);
                acc = select(min(acc, v), max(acc, v), mode == 0u);
            }
        }
    }
    out_field[idx] = acc;
}

fn gsm_sort2(a: ptr<function, f32>, b: ptr<function, f32>) {
    let lo = min(*a, *b);
    let hi = max(*a, *b);
    *a = lo;
    *b = hi;
}

@compute @workgroup_size(16, 16, 1)
fn cs_denoise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let hc = in_a[idx];
    let mode = uniforms.u.y; // 0 = bilateral, 1 = median, 2 = heal
    let r = i32(clamp(uniforms.u.z, 1u, 4u));
    let m = gsm_mask(idx, 1u);
    let edge_sigma = max(uniforms.p0.x, 0.002);
    let strength = clamp(uniforms.p0.y, 0.0, 1.0);

    var filtered = hc;
    if (mode == 0u) {
        // Bilateral
        let sp_inv = 1.0 / max(f32(r * r) * 1.5, 1.0);
        let rg_inv = 1.0 / (2.0 * edge_sigma * edge_sigma);
        var sum = 0.0;
        var wsum = 0.0;
        for (var dy = -r; dy <= r; dy = dy + 1) {
            for (var dx = -r; dx <= r; dx = dx + 1) {
                let v = gsm_sample_a(ix + dx, iy + dy, res);
                let dh = v - hc;
                let w = exp(-f32(dx * dx + dy * dy) * sp_inv - dh * dh * rg_inv);
                sum = sum + v * w;
                wsum = wsum + w;
            }
        }
        filtered = sum / max(wsum, 1e-5);
    } else if (mode == 1u) {
        // 3x3 median sorting network
        var v0 = gsm_sample_a(ix - r, iy - r, res);
        var v1 = gsm_sample_a(ix,     iy - r, res);
        var v2 = gsm_sample_a(ix + r, iy - r, res);
        var v3 = gsm_sample_a(ix - r, iy,     res);
        var v4 = hc;
        var v5 = gsm_sample_a(ix + r, iy,     res);
        var v6 = gsm_sample_a(ix - r, iy + r, res);
        var v7 = gsm_sample_a(ix,     iy + r, res);
        var v8 = gsm_sample_a(ix + r, iy + r, res);
        gsm_sort2(&v1, &v2); gsm_sort2(&v4, &v5); gsm_sort2(&v7, &v8);
        gsm_sort2(&v0, &v1); gsm_sort2(&v3, &v4); gsm_sort2(&v6, &v7);
        gsm_sort2(&v1, &v2); gsm_sort2(&v4, &v5); gsm_sort2(&v7, &v8);
        gsm_sort2(&v0, &v3); gsm_sort2(&v5, &v8); gsm_sort2(&v4, &v7);
        gsm_sort2(&v3, &v6); gsm_sort2(&v1, &v4); gsm_sort2(&v2, &v5);
        gsm_sort2(&v4, &v7); gsm_sort2(&v4, &v2); gsm_sort2(&v6, &v4);
        gsm_sort2(&v4, &v2);
        filtered = v4;
    } else {
        // Heal spikes / pinholes
        var sum = 0.0;
        var cnt = 0.0;
        for (var dy = -r; dy <= r; dy = dy + 1) {
            for (var dx = -r; dx <= r; dx = dx + 1) {
                if (dx == 0 && dy == 0) { continue; }
                sum = sum + gsm_sample_a(ix + dx, iy + dy, res);
                cnt = cnt + 1.0;
            }
        }
        let avg = sum / max(cnt, 1.0);
        let diff = abs(hc - avg);
        let w = smoothstep(edge_sigma * 0.5, edge_sigma * 1.5, diff);
        filtered = mix(hc, avg, w);
    }

    out_field[idx] = mix(hc, filtered, strength * m);
}

@compute @workgroup_size(16, 16, 1)
fn cs_seamless(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res), 1.0);
    let mode = uniforms.u.y; // 0 = MirrorBlend, 1 = OffsetCrossfade, 2 = EdgeMargin
    let seed = uniforms.u.z;
    let margin = clamp(uniforms.p0.x, 0.04, 0.48);
    let breakup = clamp(uniforms.p0.y, 0.0, 1.0);

    let nb = (fbm2d(uv * 8.0, 3u, 0.5, 2.0, seed) - 0.5) * breakup * 0.25;
    let h0 = gsm_sample_a_wrap(uv, res);

    if (mode == 0u) {
        let m_uv = vec2<f32>(1.0 - abs(uv.x * 2.0 - 1.0), 1.0 - abs(uv.y * 2.0 - 1.0));
        let ex = smoothstep(0.0, margin, min(uv.x, 1.0 - uv.x) + nb);
        let ey = smoothstep(0.0, margin, min(uv.y, 1.0 - uv.y) + nb);
        let w = ex * ey;
        let mirror_h = gsm_sample_a_wrap(m_uv * 0.5 + vec2<f32>(0.25), res);
        out_field[idx] = mix(mirror_h, h0, w);
    } else if (mode == 1u) {
        let h_shift = gsm_sample_a_wrap(uv + vec2<f32>(0.5, 0.5), res);
        let dx = abs(uv.x - 0.5) * 2.0;
        let dy = abs(uv.y - 0.5) * 2.0;
        let edge_d = max(dx, dy);
        let w = smoothstep(1.0 - margin * 2.0, 1.0, edge_d + nb);
        out_field[idx] = mix(h0, h_shift, w);
    } else {
        let h_opp = gsm_sample_a_wrap(vec2<f32>(1.0 - uv.x, uv.y), res);
        let h_opp_y = gsm_sample_a_wrap(vec2<f32>(uv.x, 1.0 - uv.y), res);
        let avg_edge = (h_opp + h_opp_y) * 0.5;
        let ex = smoothstep(0.0, margin, min(uv.x, 1.0 - uv.x) + nb);
        let ey = smoothstep(0.0, margin, min(uv.y, 1.0 - uv.y) + nb);
        out_field[idx] = mix(avg_edge, h0, ex * ey);
    }
}

@compute @workgroup_size(16, 16, 1)
fn cs_shaper(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let h = in_a[idx];
    let hc = clamp(h, 0.0, 1.0);
    let m = gsm_mask(idx, 1u);
    let mode = uniforms.u.y;
    let strength = clamp(uniforms.p0.x, 0.0, 1.0);
    let exp_v = max(uniforms.p0.y, 0.2);
    let mid = clamp(uniforms.p0.z, 0.05, 0.95);

    var shaped = hc;
    if (mode == 0u) {
        // ConcavePeaks
        shaped = pow(max(hc, 1e-5), exp_v);
    } else if (mode == 1u) {
        // ConvexDomes
        shaped = 1.0 - pow(max(1.0 - hc, 1e-5), exp_v);
    } else if (mode == 2u) {
        // ThermalProfile
        let lo = pow(max(hc / mid, 1e-5), 0.72) * mid;
        let hi = mid + (1.0 - pow(max((1.0 - hc) / (1.0 - mid), 1e-5), exp_v)) * (1.0 - mid);
        shaped = select(hi, lo, hc < mid);
    } else if (mode == 3u) {
        // PlateauLift
        let t = smoothstep(0.0, mid, hc);
        shaped = mix(hc * 0.4, 0.85 + (hc - mid) * 0.25, t);
        shaped = clamp(shaped, 0.0, 1.0);
    } else {
        // SCurve
        let s = hc * hc * (3.0 - 2.0 * hc);
        shaped = pow(max(mix(hc, s, 0.85), 1e-5), mix(1.0, exp_v * 0.75, 0.5));
    }

    out_field[idx] = mix(h, shaped, strength * m);
}

@compute @workgroup_size(16, 16, 1)
fn cs_compare(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let a = in_a[idx];
    let b = in_b[idx];
    let op = uniforms.u.y;
    let tol = max(uniforms.p0.x, 1e-4);
    let gain = uniforms.p0.y;

    var v = 0.0;
    if (op == 0u) {
        v = abs(a - b) * gain;
    } else if (op == 1u) {
        v = 0.5 + (a - b) * gain * 0.5;
    } else if (op == 2u) {
        v = smoothstep(-tol, tol, a - b);
    } else if (op == 3u) {
        v = smoothstep(-tol, tol, b - a);
    } else if (op == 4u) {
        v = 1.0 - smoothstep(0.0, tol, abs(a - b));
    } else if (op == 5u) {
        v = min(a, b);
    } else if (op == 6u) {
        v = max(a, b);
    } else {
        v = (a / max(abs(b), 1e-4)) * gain * 0.25;
    }
    out_field[idx] = clamp(v, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_crumble(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let h0 = in_a[idx];
    let m = gsm_mask(idx, 1u);
    let uv = world_uv(gid.xy, uniforms);

    let talus_tan = tan(radians(clamp(uniforms.p0.x, 5.0, 75.0))) / max(f32(res) * 0.5, 1.0);
    let strength = clamp(uniforms.p0.y, 0.02, 0.95);
    let roughness = clamp(uniforms.p0.z, 0.0, 1.0);
    let spread = clamp(uniforms.p0.w, 0.0, 1.0);
    let seed = uniforms.u.z;

    let rn = (perlin2d(uv * 28.0, seed) - 0.5) * roughness * 0.65;
    let thr = talus_tan * (1.0 + rn);

    var out_delta = 0.0;
    var in_delta = 0.0;
    let dirs = array<vec2<i32>, 8>(
        vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1),
        vec2<i32>(-1, -1), vec2<i32>(1, -1), vec2<i32>(-1, 1), vec2<i32>(1, 1)
    );
    for (var i = 0; i < 8; i = i + 1) {
        let d = dirs[i];
        let dist = select(1.41421356, 1.0, i < 4);
        let hn = gsm_sample_a(ix + d.x, iy + d.y, res);
        let diff = h0 - hn;
        let t_lim = thr * dist;
        if (diff > t_lim) {
            out_delta = out_delta + (diff - t_lim);
        } else if (-diff > t_lim) {
            in_delta = in_delta + (-diff - t_lim);
        }
    }
    let move_rate = strength * 0.0625 * (0.65 + spread * 0.55);
    out_field[idx] = h0 + (in_delta - out_delta) * move_rate * m;
}

@compute @workgroup_size(16, 16, 1)
fn cs_alluvium(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let h0 = in_a[idx];
    let has_flow = (uniforms.u.w & 1u) != 0u;
    let flow = select(0.5, clamp(in_b[idx], 0.0, 1.0), has_flow);
    let m = gsm_mask(idx, 2u);

    let strength = clamp(uniforms.p0.x, 0.01, 1.0);
    let max_slope = uniforms.p0.y;
    let smoothing = clamp(uniforms.p0.z, 0.0, 1.0);
    let leveling = clamp(uniforms.p0.w, 0.0, 1.0);

    let g = gsm_grad_a(ix, iy, res, 1);
    let slope_deg = degrees(atan(length(g)));
    let flat_w = 1.0 - smoothstep(max_slope * 0.4, max_slope + 8.0, slope_deg);

    let avg4 = (gsm_sample_a(ix - 1, iy, res) + gsm_sample_a(ix + 1, iy, res)
              + gsm_sample_a(ix, iy - 1, res) + gsm_sample_a(ix, iy + 1, res)) * 0.25;
    let avg8 = (avg4 * 4.0 + gsm_sample_a(ix - 1, iy - 1, res) + gsm_sample_a(ix + 1, iy - 1, res)
              + gsm_sample_a(ix - 1, iy + 1, res) + gsm_sample_a(ix + 1, iy + 1, res)) * 0.125;
    let nb_avg = mix(avg4, avg8, smoothing);
    let concavity = max(nb_avg - h0, 0.0);
    let target_h = mix(h0 + concavity * 0.85, max(h0, nb_avg), leveling);
    let weight = clamp(flat_w * (0.45 + flow * 0.85) * strength * m * 0.55, 0.0, 0.75);
    out_field[idx] = mix(h0, target_h, weight);
}

@compute @workgroup_size(16, 16, 1)
fn cs_anastomosis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = world_uv(gid.xy, uniforms);
    let h0 = in_a[idx];
    let emit_mask = (uniforms.u.w & 2u) != 0u;
    let m = gsm_mask(idx, 1u);

    let count = clamp(uniforms.u.y, 2u, 10u);
    let seed = uniforms.u.z;
    let freq = max(uniforms.p0.x, 0.5);
    let depth = uniforms.p0.y;
    let width = max(uniforms.p0.z, 0.004);
    let ang = radians(uniforms.p0.w);
    let spread = max(uniforms.p1.x, 0.02);

    let cs = cos(ang);
    let sn = sin(ang);
    let d = uv - vec2<f32>(0.5);
    let ruv = vec2<f32>(d.x * cs - d.y * sn, d.x * sn + d.y * cs);
    let warp_n = (fbm2d(ruv * freq * 0.8, 3u, 0.5, 2.0, seed) - 0.5) * 0.12;

    var ch = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let fi = f32(i);
        let ph = fi * 2.13 + f32(hash_u32(seed + i * 97u) & 255u) * 0.024;
        let offset_y = (fi / f32(max(count - 1u, 1u)) - 0.5) * spread * 0.5;
        let y_curve = offset_y + sin(ruv.x * freq * 3.14159265 + ph) * spread * 0.35 + warp_n;
        let dist = abs(ruv.y - y_curve) / width;
        let strand = clamp(1.0 - smoothstep(0.25, 1.0, dist), 0.0, 1.0);
        ch = max(ch, strand);
    }

    let low_w = 1.0 - smoothstep(0.45, 0.92, h0);
    let cm = ch * low_w * m;
    if (emit_mask) {
        out_field[idx] = cm;
    } else {
        out_field[idx] = h0 - cm * depth;
    }
}

@compute @workgroup_size(16, 16, 1)
fn cs_dusting(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let h0 = in_a[idx];
    let emit_mask = (uniforms.u.w & 2u) != 0u;
    let m = gsm_mask(idx, 1u);

    let wind_rad = radians(uniforms.p0.x);
    let amount = uniforms.p0.y;
    let max_slope = uniforms.p0.z;
    let crevice_bias = clamp(uniforms.p0.w, 0.0, 1.0);
    let smoothing = clamp(uniforms.p1.x, 0.0, 1.0);

    let g = gsm_grad_a(ix, iy, res, 1);
    let slope_deg = degrees(atan(length(g)));
    let slope_w = 1.0 - smoothstep(max_slope * mix(0.65, 0.2, smoothing), max_slope + 8.0, slope_deg);

    let wind_dir = vec2<f32>(cos(wind_rad), sin(wind_rad));
    let nxy = select(vec2<f32>(0.0), -g / max(length(g), 1e-4), length(g) > 1e-4);
    let wind_exp = clamp(dot(nxy, -wind_dir) * 0.5 + 0.5, 0.0, 1.0);

    let avg = (gsm_sample_a(ix - 2, iy, res) + gsm_sample_a(ix + 2, iy, res)
             + gsm_sample_a(ix, iy - 2, res) + gsm_sample_a(ix, iy + 2, res)) * 0.25;
    let crevice = clamp((avg - h0) * f32(res) * 0.25 + 0.2, 0.0, 1.0);
    let dust_m = clamp(slope_w * mix(0.4 + 0.6 * wind_exp, crevice, crevice_bias * 0.65) * m, 0.0, 1.0);

    if (emit_mask) {
        out_field[idx] = dust_m;
    } else {
        out_field[idx] = h0 + dust_m * amount;
    }
}
