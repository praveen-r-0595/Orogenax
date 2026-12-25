// Reworked Erosion System:
// 1. Multiscale Pyramid Helpers (downsample, upsample_delta, upsample_blend)
// 2. 2-Pass Strictly Mass-Conserving 8-Neighbor Thermal/Talus Solver (with wet-bank slumping)
// 3. 8-Neighbor Damped Virtual-Pipe Hydraulic Erosion (dual-load, lithology, anti-spike cap)
// 4. Wind (Aeolian) Erosion (upwind shadow raymarch, scour, suspension advection, ripple finish)

@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;

// Viewport-calibrated slope scale: terrain spans [-1..1]^2 (width 2.0) with height_scale 0.65.
// dh / dx_world = (dh_cell) * (res - 1) * 0.65 / 2.0 = dh_cell * 0.325 * (res - 1).
fn phys_slope_scale(res: u32) -> f32 {
    return max(0.325 * f32(max(res, 2u) - 1u), 1.0);
}

fn compute_rock_hardness(
    uv: vec2<f32>,
    h: f32,
    mask_val: f32,
    has_mask: bool,
    strata_strength: f32,
    strata_freq: f32,
    strata_tilt_deg: f32,
) -> f32 {
    let base_h = select(0.5, clamp(mask_val, 0.08, 1.0), has_mask);
    if (strata_strength <= 0.001) {
        return base_h;
    }
    let ang = radians(strata_tilt_deg);
    let dip = uv.x * sin(ang) + uv.y * cos(ang);
    let n_warp = (value2d(uv * 3.5, 17u) - 0.5) * 0.35;
    let ph = (h + dip * 0.22 + n_warp * 0.05) * max(strata_freq, 1.0);
    // Softened sinusoidal strata band to carve clean benches without sawtooth ringing.
    let band = smoothstep(0.18, 0.82, 0.5 + 0.5 * sin(ph * 6.2831853));
    return clamp(mix(base_h, 0.25 + 0.75 * band, clamp(strata_strength, 0.0, 1.0)), 0.08, 1.0);
}

// ============================================================
// 1. Multiscale Pyramid Helpers (<= 4 storage buffers each)
// ============================================================

@group(0) @binding(1) var<storage, read> pyr_src_a: array<f32>;
@group(0) @binding(2) var<storage, read> pyr_src_b: array<f32>;
@group(0) @binding(3) var<storage, read> pyr_src_c: array<f32>;
@group(0) @binding(4) var<storage, read_write> pyr_dst: array<f32>;

// uniforms.u = (dst_res, src_res, _, _)
@compute @workgroup_size(16, 16, 1)
fn cs_field_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_res = uniforms.u.x;
    let src_res = uniforms.u.y;
    if (gid.x >= dst_res || gid.y >= dst_res) { return; }

    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(dst_res - 1u), 1.0);
    let c = uv * f32(src_res - 1u);
    let cx = i32(round(c.x));
    let cy = i32(round(c.y));
    let max_i = i32(src_res - 1u);

    // Tent filter proportional to downsample ratio (sharp, alias-free).
    let radius = max(1, i32(ceil(f32(src_res) / max(f32(dst_res), 1.0) * 0.5)));
    let r_f = f32(radius) + 0.5;
    var sum = 0.0;
    var wsum = 0.0;
    for (var dy = -radius; dy <= radius; dy = dy + 1) {
        let sy = u32(clamp(cy + dy, 0, max_i));
        let wy = max(0.0, 1.0 - abs(f32(dy)) / r_f);
        for (var dx = -radius; dx <= radius; dx = dx + 1) {
            let sx = u32(clamp(cx + dx, 0, max_i));
            let wx = max(0.0, 1.0 - abs(f32(dx)) / r_f);
            let w = wx * wy;
            sum = sum + pyr_src_a[sy * src_res + sx] * w;
            wsum = wsum + w;
        }
    }
    pyr_dst[gid.y * dst_res + gid.x] = sum / max(wsum, 1e-6);
}

fn bilerp_pyr_b(src_res: u32, uv: vec2<f32>) -> f32 {
    let max_i = f32(src_res - 1u);
    let c = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * max_i;
    let i0 = vec2<u32>(floor(c));
    let i1 = min(i0 + vec2<u32>(1u), vec2<u32>(src_res - 1u));
    let f = fract(c);
    let a = pyr_src_b[i0.y * src_res + i0.x];
    let b = pyr_src_b[i0.y * src_res + i1.x];
    let d = pyr_src_b[i1.y * src_res + i0.x];
    let e = pyr_src_b[i1.y * src_res + i1.x];
    return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

fn bilerp_pyr_c(src_res: u32, uv: vec2<f32>) -> f32 {
    let max_i = f32(src_res - 1u);
    let c = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * max_i;
    let i0 = vec2<u32>(floor(c));
    let i1 = min(i0 + vec2<u32>(1u), vec2<u32>(src_res - 1u));
    let f = fract(c);
    let a = pyr_src_c[i0.y * src_res + i0.x];
    let b = pyr_src_c[i0.y * src_res + i1.x];
    let d = pyr_src_c[i1.y * src_res + i0.x];
    let e = pyr_src_c[i1.y * src_res + i1.x];
    return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

fn pyr_bspline_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        (1.0 - 3.0 * t + 3.0 * t2 - t3) / 6.0,
        (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0,
        (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0,
        t3 / 6.0,
    );
}

fn bspline_pyr_b(src_res: u32, uv: vec2<f32>) -> f32 {
    let max_i = i32(src_res) - 1;
    let p = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * f32(max_i);
    let i0 = vec2<i32>(floor(p));
    let f = fract(p);
    let wx = pyr_bspline_weights(f.x);
    let wy = pyr_bspline_weights(f.y);
    var sum = 0.0;
    for (var dy = -1; dy <= 2; dy = dy + 1) {
        let sy = u32(clamp(i0.y + dy, 0, max_i));
        let wy_k = wy[u32(dy + 1)];
        for (var dx = -1; dx <= 2; dx = dx + 1) {
            let sx = u32(clamp(i0.x + dx, 0, max_i));
            sum = sum + pyr_src_b[sy * src_res + sx] * (wx[u32(dx + 1)] * wy_k);
        }
    }
    return sum;
}

fn bspline_pyr_c(src_res: u32, uv: vec2<f32>) -> f32 {
    let max_i = i32(src_res) - 1;
    let p = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * f32(max_i);
    let i0 = vec2<i32>(floor(p));
    let f = fract(p);
    let wx = pyr_bspline_weights(f.x);
    let wy = pyr_bspline_weights(f.y);
    var sum = 0.0;
    for (var dy = -1; dy <= 2; dy = dy + 1) {
        let sy = u32(clamp(i0.y + dy, 0, max_i));
        let wy_k = wy[u32(dy + 1)];
        for (var dx = -1; dx <= 2; dx = dx + 1) {
            let sx = u32(clamp(i0.x + dx, 0, max_i));
            sum = sum + pyr_src_c[sy * src_res + sx] * (wx[u32(dx + 1)] * wy_k);
        }
    }
    return sum;
}

// dst = fine_base + (upsample(coarse_new) - upsample(coarse_orig)) * p0.x
// uniforms.u = (dst_res, coarse_res, _, _), uniforms.p0.x = delta_weight
@compute @workgroup_size(16, 16, 1)
fn cs_field_upsample_delta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_res = uniforms.u.x;
    let coarse_res = uniforms.u.y;
    if (gid.x >= dst_res || gid.y >= dst_res) { return; }
    let idx = gid.y * dst_res + gid.x;
    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(dst_res - 1u), 1.0);
    let base_fine = pyr_src_a[idx];
    let c_new = bspline_pyr_b(coarse_res, uv);
    let c_orig = bspline_pyr_c(coarse_res, uv);
    let w = select(1.0, uniforms.p0.x, uniforms.p0.x > 0.0);
    pyr_dst[idx] = clamp(base_fine + (c_new - c_orig) * w, -2.0, 4.0);
}

// dst = clamp(fine_mask * p0.x + upsample(coarse_mask) * p0.y, 0.0, p0.z)
// uniforms.u = (dst_res, coarse_res, _, _)
@compute @workgroup_size(16, 16, 1)
fn cs_field_upsample_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_res = uniforms.u.x;
    let coarse_res = uniforms.u.y;
    if (gid.x >= dst_res || gid.y >= dst_res) { return; }
    let idx = gid.y * dst_res + gid.x;
    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(dst_res - 1u), 1.0);
    let fine_v = pyr_src_a[idx];
    let coarse_v = bilerp_pyr_b(coarse_res, uv);
    let hi = select(1.0, uniforms.p0.z, uniforms.p0.z > 0.0);
    pyr_dst[idx] = clamp(fine_v * uniforms.p0.x + coarse_v * uniforms.p0.y, 0.0, hi);
}

// Tone-map scalar accumulation buffer (e.g. flow, wear, deposition) -> [0..1]
// dst = clamp(1.0 - exp(-p0.x * src_a), 0.0, 1.0)
@compute @workgroup_size(16, 16, 1)
fn cs_mask_tonemap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let v = max(pyr_src_a[idx], 0.0);
    let k = max(uniforms.p0.x, 0.01);
    pyr_dst[idx] = clamp(1.0 - exp(-v * k), 0.0, 1.0);
}

// ============================================================
// 2. Hydraulic Init & Clear Flux
// ============================================================

@group(0) @binding(1) var<storage, read> init_in_h: array<f32>;
@group(0) @binding(2) var<storage, read_write> init_out_h: array<f32>;
@group(0) @binding(3) var<storage, read_write> init_water: array<f32>;
@group(0) @binding(4) var<storage, read_write> init_sediment: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> init_flow: array<f32>;
@group(0) @binding(6) var<storage, read_write> init_wear_dep: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    init_out_h[idx] = init_in_h[idx];
    init_water[idx] = 0.0;
    init_sediment[idx] = vec2<f32>(0.0, 0.0);
    init_flow[idx] = 0.0;
    init_wear_dep[idx] = vec2<f32>(0.0, 0.0);
}

@group(0) @binding(1) var<storage, read_write> clear_flux_c: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> clear_flux_d: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_clear_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    clear_flux_c[idx] = vec4<f32>(0.0);
    clear_flux_d[idx] = vec4<f32>(0.0);
}

// ============================================================
// 3. 8-Neighbor Damped Virtual-Pipe Hydraulic Erosion
// ============================================================

// Pass 1: 8-neighbor outflow flux (cardinal L,R,T,B + diagonal TL,TR,BL,BR)
// Storage buffers: 5 read + 2 write = 7 (<= 8)
@group(0) @binding(1) var<storage, read> flux_h: array<f32>;
@group(0) @binding(2) var<storage, read> flux_w: array<f32>;
@group(0) @binding(3) var<storage, read> flux_rain_mask: array<f32>;
@group(0) @binding(4) var<storage, read> flux_prev_c: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> flux_prev_d: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> flux_out_c: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> flux_out_d: array<vec4<f32>>;

fn get_rain(idx: u32) -> f32 {
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(flux_rain_mask[idx], 0.0, 1.0), has_mask);
    return uniforms.p0.x * m;
}

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = gid.x;
    let y = gid.y;
    let idx = y * res + x;

    let dt = 0.08;
    let pipe_accel = 9.81;
    let damp = 0.72;
    let inv_sqrt2 = 0.70710678;
    // Gentle resolution scaling so pipe velocity remains CFL-stable across pyramid levels.
    let res_scale = clamp(f32(res) / 256.0, 0.4, 1.4);
    let rain_dt = get_rain(idx) * dt;
    let w_here = flux_w[idx] + rain_dt;
    let h_total = flux_h[idx] + w_here;

    let prev_c = flux_prev_c[idx];
    let prev_d = flux_prev_d[idx];
    var f_l = 0.0;
    var f_r = 0.0;
    var f_t = 0.0;
    var f_b = 0.0;
    var f_tl = 0.0;
    var f_tr = 0.0;
    var f_bl = 0.0;
    var f_br = 0.0;

    if (x > 0u) {
        let li = idx - 1u;
        let dh = h_total - (flux_h[li] + flux_w[li] + get_rain(li) * dt);
        f_l = max(0.0, prev_c.x * damp + dt * pipe_accel * dh * res_scale);
    }
    if (x + 1u < res) {
        let ri = idx + 1u;
        let dh = h_total - (flux_h[ri] + flux_w[ri] + get_rain(ri) * dt);
        f_r = max(0.0, prev_c.y * damp + dt * pipe_accel * dh * res_scale);
    }
    if (y > 0u) {
        let ti = idx - res;
        let dh = h_total - (flux_h[ti] + flux_w[ti] + get_rain(ti) * dt);
        f_t = max(0.0, prev_c.z * damp + dt * pipe_accel * dh * res_scale);
    }
    if (y + 1u < res) {
        let bi = idx + res;
        let dh = h_total - (flux_h[bi] + flux_w[bi] + get_rain(bi) * dt);
        f_b = max(0.0, prev_c.w * damp + dt * pipe_accel * dh * res_scale);
    }
    if (x > 0u && y > 0u) {
        let tli = idx - res - 1u;
        let dh = h_total - (flux_h[tli] + flux_w[tli] + get_rain(tli) * dt);
        f_tl = max(0.0, prev_d.x * damp + dt * pipe_accel * dh * res_scale * inv_sqrt2 * inv_sqrt2);
    }
    if (x + 1u < res && y > 0u) {
        let tri = idx - res + 1u;
        let dh = h_total - (flux_h[tri] + flux_w[tri] + get_rain(tri) * dt);
        f_tr = max(0.0, prev_d.y * damp + dt * pipe_accel * dh * res_scale * inv_sqrt2 * inv_sqrt2);
    }
    if (x > 0u && y + 1u < res) {
        let bli = idx + res - 1u;
        let dh = h_total - (flux_h[bli] + flux_w[bli] + get_rain(bli) * dt);
        f_bl = max(0.0, prev_d.z * damp + dt * pipe_accel * dh * res_scale * inv_sqrt2 * inv_sqrt2);
    }
    if (x + 1u < res && y + 1u < res) {
        let bri = idx + res + 1u;
        let dh = h_total - (flux_h[bri] + flux_w[bri] + get_rain(bri) * dt);
        f_br = max(0.0, prev_d.w * damp + dt * pipe_accel * dh * res_scale * inv_sqrt2 * inv_sqrt2);
    }

    let sum_f = f_l + f_r + f_t + f_b + f_tl + f_tr + f_bl + f_br;
    let k = min(1.0, w_here / max(sum_f * dt, 1e-6));
    flux_out_c[idx] = vec4<f32>(f_l, f_r, f_t, f_b) * k;
    flux_out_d[idx] = vec4<f32>(f_tl, f_tr, f_bl, f_br) * k;
}

// Pass 2: 8-neighbor water depth, soft-saturated regularized velocity & flow accumulation
// Storage buffers: 4 read + 3 write = 7 (<= 8)
@group(0) @binding(1) var<storage, read> wat_in_w: array<f32>;
@group(0) @binding(2) var<storage, read> wat_rain_mask: array<f32>;
@group(0) @binding(3) var<storage, read> wat_flux_c: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> wat_flux_d: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> wat_out_w: array<f32>;
@group(0) @binding(6) var<storage, read_write> wat_vel: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> wat_flow: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_water(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = gid.x;
    let y = gid.y;
    let idx = y * res + x;
    let dt = 0.08;
    let inv_sqrt2 = 0.70710678;

    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(wat_rain_mask[idx], 0.0, 1.0), has_mask);
    let w1 = wat_in_w[idx] + uniforms.p0.x * m * dt;

    let fc = wat_flux_c[idx];
    let fd = wat_flux_d[idx];
    let out_sum = fc.x + fc.y + fc.z + fc.w + fd.x + fd.y + fd.z + fd.w;

    // Cardinal inflows (L->R, R->L, T->B, B->T)
    let in_l = select(0.0, wat_flux_c[idx - 1u].y, x > 0u);
    let in_r = select(0.0, wat_flux_c[idx + 1u].x, x + 1u < res);
    let in_t = select(0.0, wat_flux_c[idx - res].w, y > 0u);
    let in_b = select(0.0, wat_flux_c[idx + res].z, y + 1u < res);

    // Diagonal inflows (TL->BR, TR->BL, BL->TR, BR->TL)
    let in_tl = select(0.0, wat_flux_d[idx - res - 1u].w, x > 0u && y > 0u);
    let in_tr = select(0.0, wat_flux_d[idx - res + 1u].z, x + 1u < res && y > 0u);
    let in_bl = select(0.0, wat_flux_d[idx + res - 1u].y, x > 0u && y + 1u < res);
    let in_br = select(0.0, wat_flux_d[idx + res + 1u].x, x + 1u < res && y + 1u < res);

    let in_sum = in_l + in_r + in_t + in_b + in_tl + in_tr + in_bl + in_br;
    let w2 = max(0.0, w1 + dt * (in_sum - out_sum));
    let w_avg = (w1 + w2) * 0.5;

    let qx = (in_l - fc.x + fc.y - in_r) * 0.5
        + ((in_tl - fd.x + fd.y - in_tr) + (in_bl - fd.z + fd.w - in_br)) * 0.5 * inv_sqrt2;
    let qy = (in_t - fc.z + fc.w - in_b) * 0.5
        + ((in_tl - fd.x + fd.z - in_bl) + (in_tr - fd.y + fd.w - in_br)) * 0.5 * inv_sqrt2;

    // Regularized velocity denominator prevents blow-up on thin films over steep cliffs.
    let raw_vel = vec2<f32>(qx, qy) / (w_avg + 0.015);
    let raw_spd = length(raw_vel);
    let vel = raw_vel / (1.0 + raw_spd / 2.2);

    wat_out_w[idx] = w2;
    wat_vel[idx] = vel;
    wat_flow[idx] = wat_flow[idx] + length(vel) * w2 * 0.75;
}

// Pass 3: Dual-Load & Differential Lithology Erosion & Deposition with Anti-Spike Bound
// Storage buffers: 5 read + 3 write = 8 (<= 8)
@group(0) @binding(1) var<storage, read> er_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> er_w: array<f32>;
@group(0) @binding(3) var<storage, read> er_vel: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> er_in_sed: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> er_hardness: array<f32>;
@group(0) @binding(6) var<storage, read_write> er_out_h: array<f32>;
@group(0) @binding(7) var<storage, read_write> er_out_sed: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> er_wear_dep: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_erode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = gid.x;
    let y = gid.y;
    let idx = y * res + x;
    let dt = 0.08;

    let xL = select(x, x - 1u, x > 0u);
    let xR = select(x, x + 1u, x + 1u < res);
    let yT = select(y, y - 1u, y > 0u);
    let yB = select(y, y + 1u, y + 1u < res);

    // Full 3x3 neighborhood for smooth Sobel slope + anti-spike min/max bounds.
    let hTL = er_in_h[yT * res + xL];
    let hT  = er_in_h[yT * res + x];
    let hTR = er_in_h[yT * res + xR];
    let hL  = er_in_h[y * res + xL];
    let h   = er_in_h[idx];
    let hR  = er_in_h[y * res + xR];
    let hBL = er_in_h[yB * res + xL];
    let hB  = er_in_h[yB * res + x];
    let hBR = er_in_h[yB * res + xR];

    let sscale = phys_slope_scale(res);
    let gx = ((hTR + 2.0 * hR + hBR) - (hTL + 2.0 * hL + hBL)) * 0.125 * sscale;
    let gy = ((hBL + 2.0 * hB + hBR) - (hTL + 2.0 * hT + hTR)) * 0.125 * sscale;
    let grad_len = length(vec2<f32>(gx, gy));
    let sin_alpha = clamp(grad_len / sqrt(1.0 + grad_len * grad_len), uniforms.p1.y, 1.0);

    let h_min = min(min(min(hTL, hT), min(hTR, hL)), min(min(hR, hBL), min(hB, hBR)));
    let h_max = max(max(max(hTL, hT), max(hTR, hL)), max(max(hR, hBL), max(hB, hBR)));

    let uv = vec2<f32>(f32(x), f32(y)) / max(f32(res - 1u), 1.0);
    let has_hardness = (uniforms.u.w & 2u) != 0u;
    let strata_str = clamp(uniforms.p2.z, 0.0, 1.0);
    let strata_freq = max(uniforms.p2.w, 1.0);
    let strata_tilt = uniforms.stops_pos[0].x;
    let hardness = compute_rock_hardness(uv, h, er_hardness[idx], has_hardness, strata_str, strata_freq, strata_tilt);

    let downcutting = clamp(uniforms.p1.z, 0.05, 4.0);
    let rock_softness = clamp(uniforms.p2.x, 0.05, 2.5);
    let susp_ratio = clamp(uniforms.p2.y, 0.0, 1.0);
    let erodibility = rock_softness * (1.10 - 0.85 * hardness);

    let speed = length(er_vel[idx]);
    let w_factor = smoothstep(0.0, 0.06, er_w[idx]);
    let cap_base = uniforms.p0.y * 0.035 * sin_alpha * speed * w_factor;
    let cap_susp = cap_base * susp_ratio;
    let cap_bed = cap_base * (1.0 - susp_ratio) * (0.45 + 0.95 * sin_alpha) * downcutting;

    let sed = er_in_sed[idx];
    var wd = er_wear_dep[idx];
    var dh = 0.0;
    var ds_s = 0.0;
    var ds_b = 0.0;

    // Anti-spike budget: a cell cannot dig below its lowest neighbor or pile above its highest neighbor.
    let max_erode = 0.22 * max(h - h_min, 0.0);
    let max_dep = 0.22 * max(h_max - h, 0.0) + 0.002 * (1.0 - sin_alpha);
    var rem_erode = max_erode;
    var rem_dep = max_dep;

    // Suspended load (fine silt traveling long distances, slower settling)
    if (cap_susp > sed.x) {
        let raw = (cap_susp - sed.x) * uniforms.p0.z * erodibility * dt * 2.2;
        let amt = min(min(raw, rem_erode), 0.012);
        dh = dh - amt;
        ds_s = amt;
        rem_erode = rem_erode - amt;
        wd.x = wd.x + amt;
    } else {
        let raw = (sed.x - cap_susp) * uniforms.p0.w * 0.45 * dt * 2.2;
        let amt = min(min(raw, sed.x), rem_dep);
        dh = dh + amt;
        ds_s = -amt;
        rem_dep = rem_dep - amt;
        wd.y = wd.y + amt;
    }

    // Bed load (coarse gravel carving clean valleys, faster settling on gentle slopes)
    if (cap_bed > sed.y) {
        let raw = (cap_bed - sed.y) * uniforms.p0.z * erodibility * downcutting * dt * 2.2;
        let amt = min(min(raw, rem_erode), 0.016);
        dh = dh - amt;
        ds_b = amt;
        rem_erode = rem_erode - amt;
        wd.x = wd.x + amt * 1.15;
    } else {
        let raw = (sed.y - cap_bed) * uniforms.p0.w * 1.35 * dt * 2.2;
        let amt = min(min(raw, sed.y), rem_dep);
        dh = dh + amt;
        ds_b = -amt;
        rem_dep = rem_dep - amt;
        wd.y = wd.y + amt * 1.25;
    }

    // Lateral bank undercutting is handled physically by the interleaved wet-bank thermal pass.
    er_out_h[idx] = clamp(h + dh, -2.0, 4.0);
    er_out_sed[idx] = vec2<f32>(max(0.0, sed.x + ds_s), max(0.0, sed.y + ds_b));
    er_wear_dep[idx] = wd;
}

// Pass 4: CFL-Safe Semi-Lagrangian Dual-Load Sediment Advection + Evaporation
// Storage buffers: 3 read + 2 write = 5 (<= 8)
@group(0) @binding(1) var<storage, read> adv_in_sed: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> adv_vel: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> adv_in_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> adv_out_sed: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> adv_out_w: array<f32>;

fn sample_sed(src: vec2<f32>, res: u32, is_bed: bool) -> f32 {
    let max_i = f32(res - 1u);
    let c = clamp(src, vec2<f32>(0.0), vec2<f32>(max_i));
    let i0 = vec2<u32>(floor(c));
    let i1 = min(i0 + vec2<u32>(1u), vec2<u32>(res - 1u));
    let f = fract(c);
    let a = adv_in_sed[i0.y * res + i0.x];
    let b = adv_in_sed[i0.y * res + i1.x];
    let d = adv_in_sed[i1.y * res + i0.x];
    let e = adv_in_sed[i1.y * res + i1.x];
    if (is_bed) {
        return mix(mix(a.y, b.y, f.x), mix(d.y, e.y, f.x), f.y);
    }
    return mix(mix(a.x, b.x, f.x), mix(d.x, e.x, f.x), f.y);
}

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let pos = vec2<f32>(f32(gid.x), f32(gid.y));
    let vel = adv_vel[idx];
    let spd = length(vel);
    let max_step = 1.25;
    let step_susp = select(vel * 0.85, vel * (max_step / max(spd, 1e-5)), spd * 0.85 > max_step);
    let step_bed = step_susp * 0.42;

    let s_susp = sample_sed(pos - step_susp, res, false);
    let s_bed = sample_sed(pos - step_bed, res, true);
    adv_out_sed[idx] = vec2<f32>(s_susp, s_bed);

    let evap = clamp(uniforms.p1.x, 0.0, 0.5);
    adv_out_w[idx] = max(0.0, adv_in_w[idx] * (1.0 - evap));
}

// Pass 5: Unpack packed (wear, deposition) vec2 buffer with smooth tone-mapping
// Storage buffers: 1 read + 2 write = 3 (<= 8)
@group(0) @binding(1) var<storage, read> unp_wd: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> unp_wear: array<f32>;
@group(0) @binding(3) var<storage, read_write> unp_dep: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_unpack_wd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let wd = unp_wd[idx];
    unp_wear[idx] = clamp(1.0 - exp(-max(wd.x, 0.0) * 14.0), 0.0, 1.0);
    unp_dep[idx] = clamp(1.0 - exp(-max(wd.y, 0.0) * 18.0), 0.0, 1.0);
}

// ============================================================
// 4. 2-Pass Strictly Mass-Conserving 8-Neighbor Thermal / Talus Solver
// ============================================================

// Pass A: Compute outgoing mass-transfer fluxes (L,R,T,B) & (TL,TR,BL,BR)
// Storage buffers: 4 read + 2 write = 6 (<= 8)
// Flags in uniforms.u.w: bit 0 = has_mask, bit 1 = has_hardness, bit 2 = has_wetness
// uniforms.p0 = (talus_angle_deg, strength, hardness_repose_boost, strata_strength)
// uniforms.p1 = (strata_freq, strata_tilt_deg, wet_repose_drop_deg, _)
@group(0) @binding(1) var<storage, read> thf_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> thf_mask: array<f32>;
@group(0) @binding(3) var<storage, read> thf_hardness: array<f32>;
@group(0) @binding(4) var<storage, read> thf_wetness: array<f32>;
@group(0) @binding(5) var<storage, read_write> thf_out_c: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> thf_out_d: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_thermal_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let max_i = i32(res) - 1;
    let idx = gid.y * res + gid.x;

    let h = thf_in_h[idx];
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let has_hardness = (uniforms.u.w & 2u) != 0u;
    let has_wetness = (uniforms.u.w & 4u) != 0u;
    let m = select(1.0, clamp(thf_mask[idx], 0.0, 1.0), has_mask);
    let wet = select(0.0, smoothstep(0.0, 0.05, thf_wetness[idx]), has_wetness);

    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
    let hardness = compute_rock_hardness(
        uv,
        h,
        thf_hardness[idx],
        has_hardness,
        uniforms.p0.w,
        uniforms.p1.x,
        uniforms.p1.y,
    );
    let wet_drop = wet * uniforms.p1.z;
    let repose_deg = clamp(uniforms.p0.x + (hardness - 0.5) * uniforms.p0.z - wet_drop, 4.0, 82.0);
    let talus_thresh = tan(radians(repose_deg)) / phys_slope_scale(res);
    let strength = clamp(uniforms.p0.y, 0.0, 1.0) * m * (1.0 - 0.55 * hardness * (1.0 - 0.5 * wet));

    let sqrt2 = 1.41421356;
    let t_card = talus_thresh;
    let t_diag = talus_thresh * sqrt2;

    var e_l = 0.0;
    var e_r = 0.0;
    var e_t = 0.0;
    var e_b = 0.0;
    var e_tl = 0.0;
    var e_tr = 0.0;
    var e_bl = 0.0;
    var e_br = 0.0;

    if (x > 0) { e_l = max(0.0, h - thf_in_h[idx - 1u] - t_card); }
    if (x < max_i) { e_r = max(0.0, h - thf_in_h[idx + 1u] - t_card); }
    if (y > 0) { e_t = max(0.0, h - thf_in_h[idx - res] - t_card); }
    if (y < max_i) { e_b = max(0.0, h - thf_in_h[idx + res] - t_card); }
    if (x > 0 && y > 0) { e_tl = max(0.0, h - thf_in_h[idx - res - 1u] - t_diag); }
    if (x < max_i && y > 0) { e_tr = max(0.0, h - thf_in_h[idx - res + 1u] - t_diag); }
    if (x > 0 && y < max_i) { e_bl = max(0.0, h - thf_in_h[idx + res - 1u] - t_diag); }
    if (x < max_i && y < max_i) { e_br = max(0.0, h - thf_in_h[idx + res + 1u] - t_diag); }

    let sum_e = e_l + e_r + e_t + e_b + e_tl + e_tr + e_bl + e_br;
    if (sum_e <= 1e-7 || strength <= 1e-6) {
        thf_out_c[idx] = vec4<f32>(0.0);
        thf_out_d[idx] = vec4<f32>(0.0);
        return;
    }
    let max_e = max(
        max(max(e_l, e_r), max(e_t, e_b)),
        max(max(e_tl, e_tr), max(e_bl, e_br)),
    );
    // Outgoing mass <= 0.42 * max_excess < 0.5 guarantees zero oscillation and strict mass conservation.
    let m_out = 0.42 * strength * max_e;
    let scale = m_out / sum_e;
    thf_out_c[idx] = vec4<f32>(e_l, e_r, e_t, e_b) * scale;
    thf_out_d[idx] = vec4<f32>(e_tl, e_tr, e_bl, e_br) * scale;
}

// Pass B: Apply exact mass-conserving outgoing/incoming flux exchange + talus/bedrock masks
// Storage buffers: 3 read + 3 write = 6 (<= 8)
@group(0) @binding(1) var<storage, read> tha_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> tha_flux_c: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> tha_flux_d: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> tha_out_h: array<f32>;
@group(0) @binding(5) var<storage, read_write> tha_talus: array<f32>;
@group(0) @binding(6) var<storage, read_write> tha_bedrock: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_thermal_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = gid.x;
    let y = gid.y;
    let idx = y * res + x;

    let fc = tha_flux_c[idx];
    let fd = tha_flux_d[idx];
    let out_sum = fc.x + fc.y + fc.z + fc.w + fd.x + fd.y + fd.z + fd.w;

    let in_l = select(0.0, tha_flux_c[idx - 1u].y, x > 0u);
    let in_r = select(0.0, tha_flux_c[idx + 1u].x, x + 1u < res);
    let in_t = select(0.0, tha_flux_c[idx - res].w, y > 0u);
    let in_b = select(0.0, tha_flux_c[idx + res].z, y + 1u < res);

    let in_tl = select(0.0, tha_flux_d[idx - res - 1u].w, x > 0u && y > 0u);
    let in_tr = select(0.0, tha_flux_d[idx - res + 1u].z, x + 1u < res && y > 0u);
    let in_bl = select(0.0, tha_flux_d[idx + res - 1u].y, x > 0u && y + 1u < res);
    let in_br = select(0.0, tha_flux_d[idx + res + 1u].x, x + 1u < res && y + 1u < res);

    let in_sum = in_l + in_r + in_t + in_b + in_tl + in_tr + in_bl + in_br;

    tha_out_h[idx] = clamp(tha_in_h[idx] + in_sum - out_sum, -2.0, 4.0);
    tha_talus[idx] = tha_talus[idx] + in_sum;
    tha_bedrock[idx] = tha_bedrock[idx] + out_sum;
}

// ============================================================
// 5. Wind (Aeolian) Erosion
// ============================================================

// Init: copy in_h, clear sand and scour/dep
// Storage buffers: 1 read + 3 write = 4 (<= 8)
@group(0) @binding(1) var<storage, read> wi_in_h: array<f32>;
@group(0) @binding(2) var<storage, read_write> wi_out_h: array<f32>;
@group(0) @binding(3) var<storage, read_write> wi_sand: array<f32>;
@group(0) @binding(4) var<storage, read_write> wi_scour_dep: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_wind_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    wi_out_h[idx] = wi_in_h[idx];
    wi_sand[idx] = 0.0;
    wi_scour_dep[idx] = vec2<f32>(0.0, 0.0);
}

// Step: upwind wind-shadow raymarch + windward scour + downwind sand suspension & lee deposition
// Storage buffers: 4 read + 3 write = 7 (<= 8)
// uniforms.p0 = (wind_angle_rad, wind_strength, abrasion, suspension)
// uniforms.p1 = (deposition, ripple_strength, repose_angle_deg, _)
@group(0) @binding(1) var<storage, read> ws_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> ws_mask: array<f32>;
@group(0) @binding(3) var<storage, read> ws_hardness: array<f32>;
@group(0) @binding(4) var<storage, read> ws_in_sand: array<f32>;
@group(0) @binding(5) var<storage, read_write> ws_out_h: array<f32>;
@group(0) @binding(6) var<storage, read_write> ws_out_sand: array<f32>;
@group(0) @binding(7) var<storage, read_write> ws_scour_dep: array<vec2<f32>>;

fn ws_sample_h(pos: vec2<f32>, res: u32) -> f32 {
    let max_i = f32(res - 1u);
    let c = clamp(pos, vec2<f32>(0.0), vec2<f32>(max_i));
    let i0 = vec2<u32>(floor(c));
    let i1 = min(i0 + vec2<u32>(1u), vec2<u32>(res - 1u));
    let f = fract(c);
    let a = ws_in_h[i0.y * res + i0.x];
    let b = ws_in_h[i0.y * res + i1.x];
    let d = ws_in_h[i1.y * res + i0.x];
    let e = ws_in_h[i1.y * res + i1.x];
    return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

fn ws_sample_sand(pos: vec2<f32>, res: u32) -> f32 {
    let max_i = f32(res - 1u);
    let c = clamp(pos, vec2<f32>(0.0), vec2<f32>(max_i));
    let i0 = vec2<u32>(floor(c));
    let i1 = min(i0 + vec2<u32>(1u), vec2<u32>(res - 1u));
    let f = fract(c);
    let a = ws_in_sand[i0.y * res + i0.x];
    let b = ws_in_sand[i0.y * res + i1.x];
    let d = ws_in_sand[i1.y * res + i0.x];
    let e = ws_in_sand[i1.y * res + i1.x];
    return mix(mix(a, b, f.x), mix(d, e, f.x), f.y);
}

@compute @workgroup_size(16, 16, 1)
fn cs_wind_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = gid.x;
    let y = gid.y;
    let idx = y * res + x;
    let pos = vec2<f32>(f32(x), f32(y));

    let has_mask = (uniforms.u.w & 1u) != 0u;
    let has_hardness = (uniforms.u.w & 2u) != 0u;
    let m = select(1.0, clamp(ws_mask[idx], 0.0, 1.0), has_mask);
    let hardness = select(0.45, clamp(ws_hardness[idx], 0.05, 1.0), has_hardness);
    let erodibility = 1.05 - 0.80 * hardness;

    let wind_ang = uniforms.p0.x;
    let wind_str = clamp(uniforms.p0.y, 0.0, 2.0);
    let abrasion = clamp(uniforms.p0.z, 0.0, 2.0);
    let suspension = clamp(uniforms.p0.w, 0.0, 2.0);
    let dep_rate = clamp(uniforms.p1.x, 0.0, 2.0);
    let wdir = vec2<f32>(cos(wind_ang), sin(wind_ang));

    let xL = select(x, x - 1u, x > 0u);
    let xR = select(x, x + 1u, x + 1u < res);
    let yT = select(y, y - 1u, y > 0u);
    let yB = select(y, y + 1u, y + 1u < res);

    let h = ws_in_h[idx];
    let hTL = ws_in_h[yT * res + xL];
    let hT  = ws_in_h[yT * res + x];
    let hTR = ws_in_h[yT * res + xR];
    let hL  = ws_in_h[y * res + xL];
    let hR  = ws_in_h[y * res + xR];
    let hBL = ws_in_h[yB * res + xL];
    let hB  = ws_in_h[yB * res + x];
    let hBR = ws_in_h[yB * res + xR];

    let sscale = phys_slope_scale(res);
    let gx = ((hTR + 2.0 * hR + hBR) - (hTL + 2.0 * hL + hBL)) * 0.125 * sscale;
    let gy = ((hBL + 2.0 * hB + hBR) - (hTL + 2.0 * hT + hTR)) * 0.125 * sscale;
    let grad = vec2<f32>(gx, gy);
    let slope_len = length(grad);
    let sin_slope = slope_len / sqrt(1.0 + slope_len * slope_len);

    // Positive when wind blows uphill against a windward face.
    let windward = clamp(dot(grad, wdir) / sqrt(1.0 + slope_len * slope_len), -1.0, 1.0);
    let h_min = min(min(min(hTL, hT), min(hTR, hL)), min(min(hR, hBL), min(hB, hBR)));
    let h_max = max(max(max(hTL, hT), max(hTR, hL)), max(max(hR, hBL), max(hB, hBR)));

    // 6-sample upwind shadow raymarch: shelters leeward zones behind ridges.
    var max_up_slope = 0.0;
    let step_px = max(1.5, f32(res) / 128.0);
    for (var s = 1; s <= 6; s = s + 1) {
        let d_px = f32(s) * step_px;
        let h_up = ws_sample_h(pos - wdir * d_px, res);
        let tan_a = (h_up - h) * sscale / d_px;
        max_up_slope = max(max_up_slope, tan_a);
    }
    let shelter = smoothstep(0.05, 0.55, max_up_slope);
    let exposure = 1.0 - shelter;

    // Advect airborne sand from upwind.
    let adv_step = clamp(0.65 + suspension * wind_str * 0.85, 0.35, 2.0);
    let sand_in = ws_sample_sand(pos - wdir * adv_step, res);

    // Windward abrasion/scour capped by local minimum to guarantee zero spikes.
    let scour_drive = (max(windward, 0.0) * 0.85 + 0.15 * (1.0 - sin_slope)) * exposure;
    let raw_scour = scour_drive * abrasion * wind_str * erodibility * m * 0.0085;
    let scour = min(raw_scour, 0.25 * max(h - h_min, 0.0));

    let cur_sand = sand_in + scour * 1.15;

    // Deposit sand in leeward wind shadows and gentle basins.
    let lee_drive = shelter * 0.72 + clamp(-windward, 0.0, 1.0) * 0.45 + (1.0 - sin_slope) * 0.28;
    let raw_dep = cur_sand * clamp(lee_drive * dep_rate * 0.16, 0.0, 0.55);
    let dep = min(raw_dep, min(cur_sand, 0.25 * max(h_max - h, 0.0) + 0.003 * (1.0 - sin_slope)));

    var sd = ws_scour_dep[idx];
    sd.x = sd.x + scour;
    sd.y = sd.y + dep;

    ws_out_h[idx] = clamp(h - scour + dep, -2.0, 4.0);
    ws_out_sand[idx] = max(0.0, cur_sand - dep) * 0.992;
    ws_scour_dep[idx] = sd;
}

// Finalize: optional subtle transverse wind ripples on deposited sand + normalized scour/sand masks
// Storage buffers: 2 read + 3 write = 5 (<= 8)
@group(0) @binding(1) var<storage, read> wf_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> wf_scour_dep: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> wf_out_h: array<f32>;
@group(0) @binding(4) var<storage, read_write> wf_out_scour: array<f32>;
@group(0) @binding(5) var<storage, read_write> wf_out_sand: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_wind_finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
    let sd = wf_scour_dep[idx];

    let scour_m = clamp(1.0 - exp(-max(sd.x, 0.0) * 18.0), 0.0, 1.0);
    let sand_m = clamp(1.0 - exp(-max(sd.y, 0.0) * 20.0), 0.0, 1.0);

    let wind_ang = uniforms.p0.x;
    let ripple_str = clamp(uniforms.p1.y, 0.0, 1.0);
    let wdir = vec2<f32>(cos(wind_ang), sin(wind_ang));
    let perp = vec2<f32>(-wdir.y, wdir.x);
    let warp = (perlin2d(uv * 8.0 + perp * 3.0, 91u) - 0.5) * 0.14;
    let along = dot(uv, wdir) + warp;
    // Asymmetric wind ripple profile weighted by deposited sand.
    let phase = along * 28.0 * 6.2831853;
    let rip = (sin(phase) + 0.30 * sin(phase * 2.0 + 0.6)) * 0.0045 * ripple_str * sand_m;

    wf_out_h[idx] = clamp(wf_in_h[idx] + rip, -2.0, 4.0);
    wf_out_scour[idx] = scour_m;
    wf_out_sand[idx] = sand_m;
}
