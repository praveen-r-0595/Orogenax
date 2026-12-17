// Hydraulic Erosion (Mei et al. 2007 Shallow-Water Pipe Model) + Thermal Erosion

@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;

// Advection input/output sediment carries (x = suspended_load, y = bed_load).

fn compute_rock_hardness(
    uv: vec2<f32>,
    h: f32,
    mask_val: f32,
    has_mask: bool,
    strata_strength: f32,
    strata_freq: f32,
    strata_tilt_deg: f32,
) -> f32 {
    let base_h = select(0.5, clamp(mask_val, 0.05, 1.0), has_mask);
    if (strata_strength <= 0.001) {
        return base_h;
    }
    let ang = radians(strata_tilt_deg);
    let dip = uv.x * sin(ang) + uv.y * cos(ang);
    let n_warp = (value2d(uv * 5.0, 17u) - 0.5) * 0.55;
    let ph = (h + dip * 0.28 + n_warp * 0.08) * max(strata_freq, 1.0);
    let band = smoothstep(0.28, 0.72, 0.5 + 0.5 * sin(ph * 6.2831853));
    return clamp(mix(base_h, 0.15 + 0.85 * band, clamp(strata_strength, 0.0, 1.0)), 0.05, 1.0);
}

// Hydraulic Init bindings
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

// Clear flux buffer pass
@group(0) @binding(1) var<storage, read_write> clear_flux: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_clear_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    clear_flux[gid.y * res + gid.x] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

// Pass 1: Outflow Flux computation (L, R, T, B)
@group(0) @binding(1) var<storage, read> flux_h: array<f32>;
@group(0) @binding(2) var<storage, read> flux_w: array<f32>;
@group(0) @binding(3) var<storage, read> flux_rain_mask: array<f32>;
@group(0) @binding(4) var<storage, read> flux_prev: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> flux_out: array<vec4<f32>>;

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

    let dt = 0.02;
    let pipe_accel = 9.81;
    let w_here = flux_w[idx] + get_rain(idx) * dt;
    let h_total = flux_h[idx] + w_here;

    let prev = flux_prev[idx];
    var f_l = 0.0;
    var f_r = 0.0;
    var f_t = 0.0;
    var f_b = 0.0;

    if (x > 0u) {
        let li = idx - 1u;
        let dh = h_total - (flux_h[li] + flux_w[li] + get_rain(li) * dt);
        f_l = max(0.0, prev.x + dt * pipe_accel * dh);
    }
    if (x + 1u < res) {
        let ri = idx + 1u;
        let dh = h_total - (flux_h[ri] + flux_w[ri] + get_rain(ri) * dt);
        f_r = max(0.0, prev.y + dt * pipe_accel * dh);
    }
    if (y > 0u) {
        let ti = idx - res;
        let dh = h_total - (flux_h[ti] + flux_w[ti] + get_rain(ti) * dt);
        f_t = max(0.0, prev.z + dt * pipe_accel * dh);
    }
    if (y + 1u < res) {
        let bi = idx + res;
        let dh = h_total - (flux_h[bi] + flux_w[bi] + get_rain(bi) * dt);
        f_b = max(0.0, prev.w + dt * pipe_accel * dh);
    }

    let sum_f = f_l + f_r + f_t + f_b;
    let k = min(1.0, w_here / max(sum_f * dt, 1e-6));
    flux_out[idx] = vec4<f32>(f_l, f_r, f_t, f_b) * k;
}

// Pass 2: Water depth, velocity, and flow accumulation
@group(0) @binding(1) var<storage, read> wat_in_w: array<f32>;
@group(0) @binding(2) var<storage, read> wat_rain_mask: array<f32>;
@group(0) @binding(3) var<storage, read> wat_flux: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> wat_out_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> wat_vel: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> wat_flow: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_water(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = gid.x;
    let y = gid.y;
    let idx = y * res + x;
    let dt = 0.02;

    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(wat_rain_mask[idx], 0.0, 1.0), has_mask);
    let w1 = wat_in_w[idx] + uniforms.p0.x * m * dt;

    let f_here = wat_flux[idx];
    let out_sum = f_here.x + f_here.y + f_here.z + f_here.w;

    let in_from_l = select(0.0, wat_flux[idx - 1u].y, x > 0u);
    let in_from_r = select(0.0, wat_flux[idx + 1u].x, x + 1u < res);
    let in_from_t = select(0.0, wat_flux[idx - res].w, y > 0u);
    let in_from_b = select(0.0, wat_flux[idx + res].z, y + 1u < res);
    let in_sum = in_from_l + in_from_r + in_from_t + in_from_b;

    let w2 = max(0.0, w1 + dt * (in_sum - out_sum));
    let w_avg = max((w1 + w2) * 0.5, 1e-4);

    let vx = (in_from_l - f_here.x + f_here.y - in_from_r) * 0.5 / w_avg;
    let vy = (in_from_t - f_here.z + f_here.w - in_from_b) * 0.5 / w_avg;
    let vel = clamp(vec2<f32>(vx, vy), vec2<f32>(-4.0, -4.0), vec2<f32>(4.0, 4.0));

    wat_out_w[idx] = w2;
    wat_vel[idx] = vel;
    wat_flow[idx] = clamp(wat_flow[idx] + length(vel) * w2 * 0.4, 0.0, 1.0);
}

// Pass 3: Dual-Load & Differential Lithology Erosion & Deposition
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
    let dt = 0.02;

    let xL = select(x, x - 1u, x > 0u);
    let xR = select(x, x + 1u, x + 1u < res);
    let yT = select(y, y - 1u, y > 0u);
    let yB = select(y, y + 1u, y + 1u < res);

    let hL = er_in_h[y * res + xL];
    let hR = er_in_h[y * res + xR];
    let hT = er_in_h[yT * res + x];
    let hB = er_in_h[yB * res + x];
    let dx = (hR - hL) * f32(res) * 0.12;
    let dy = (hB - hT) * f32(res) * 0.12;
    let grad_len = length(vec2<f32>(dx, dy));
    let sin_alpha = clamp(grad_len / sqrt(1.0 + grad_len * grad_len), uniforms.p1.y, 1.0);

    let h = er_in_h[idx];
    let uv = vec2<f32>(f32(x), f32(y)) / max(f32(res - 1u), 1.0);
    let has_hardness = (uniforms.u.w & 2u) != 0u;
    let strata_str = clamp(uniforms.p2.z, 0.0, 1.0);
    let strata_freq = max(uniforms.p2.w, 1.0);
    let strata_tilt = uniforms.stops_pos[0].x;
    let hardness = compute_rock_hardness(uv, h, er_hardness[idx], has_hardness, strata_str, strata_freq, strata_tilt);

    let downcutting = clamp(uniforms.p1.z, 0.05, 4.0);
    let lateral = clamp(uniforms.p1.w, 0.0, 2.5);
    let rock_softness = clamp(uniforms.p2.x, 0.05, 2.5);
    let susp_ratio = clamp(uniforms.p2.y, 0.0, 1.0);
    let erodibility = rock_softness * (1.15 - 0.92 * hardness);

    let speed = length(er_vel[idx]);
    let w_factor = clamp(er_w[idx] * 8.0, 0.0, 1.0);
    let cap_base = uniforms.p0.y * sin_alpha * speed * w_factor;
    let cap_susp = cap_base * susp_ratio;
    let cap_bed = cap_base * (1.0 - susp_ratio) * (0.4 + 1.2 * sin_alpha) * downcutting;

    let sed = er_in_sed[idx];
    var wd = er_wear_dep[idx];
    var dh = 0.0;
    var ds_s = 0.0;
    var ds_b = 0.0;

    // Suspended load (fine silt traveling long distances, slower deposition)
    if (cap_susp > sed.x) {
        let amt = min((cap_susp - sed.x) * uniforms.p0.z * erodibility * dt, 0.018);
        dh = dh - amt;
        ds_s = amt;
        wd.x = clamp(wd.x + amt * 5.0, 0.0, 1.0);
    } else {
        let amt = min((sed.x - cap_susp) * uniforms.p0.w * 0.35 * dt, sed.x);
        dh = dh + amt;
        ds_s = -amt;
        wd.y = clamp(wd.y + amt * 5.5, 0.0, 1.0);
    }

    // Bed load (coarse gravel carving gullies, faster settling on gentle slopes)
    if (cap_bed > sed.y) {
        let amt = min((cap_bed - sed.y) * uniforms.p0.z * erodibility * downcutting * dt, 0.022);
        dh = dh - amt;
        ds_b = amt;
        wd.x = clamp(wd.x + amt * 6.0, 0.0, 1.0);
    } else {
        let amt = min((sed.y - cap_bed) * uniforms.p0.w * 1.6 * dt, sed.y);
        dh = dh + amt;
        ds_b = -amt;
        wd.y = clamp(wd.y + amt * 6.5, 0.0, 1.0);
    }

    // Lateral bank undercutting
    let avg4 = 0.25 * (hL + hR + hT + hB);
    let bank_delta = lateral * speed * erodibility * 0.0025 * clamp(avg4 - h, 0.0, 0.25);
    dh = clamp(dh + bank_delta, -0.025, 0.025);

    er_out_h[idx] = clamp(h + dh, -2.0, 4.0);
    er_out_sed[idx] = vec2<f32>(max(0.0, sed.x + ds_s), max(0.0, sed.y + ds_b));
    er_wear_dep[idx] = wd;
}

// Pass 4: Semi-Lagrangian Dual-Load Sediment Advection + Evaporation
@group(0) @binding(1) var<storage, read> adv_in_sed: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> adv_vel: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> adv_in_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> adv_out_sed: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> adv_out_w: array<f32>;

fn sample_sed(src: vec2<f32>, res: u32, is_bed: bool) -> f32 {
    let max_i = f32(res - 1u);
    let c = clamp(src, vec2<f32>(0.0, 0.0), vec2<f32>(max_i, max_i));
    let i0 = vec2<u32>(floor(c));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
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
    let dt = 0.02;
    let pos = vec2<f32>(f32(gid.x), f32(gid.y));
    let vel = adv_vel[idx];

    let s_susp = sample_sed(pos - vel * dt * 10.0, res, false);
    let s_bed = sample_sed(pos - vel * dt * 3.5, res, true);
    adv_out_sed[idx] = vec2<f32>(s_susp, s_bed);

    let evap = clamp(uniforms.p1.x, 0.0, 0.5);
    adv_out_w[idx] = max(0.0, adv_in_w[idx] * (1.0 - evap));
}

// Unpack packed (wear, deposition) vec2 buffer into scalar output fields
@group(0) @binding(1) var<storage, read> unp_wd: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> unp_wear: array<f32>;
@group(0) @binding(3) var<storage, read_write> unp_dep: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_unpack_wd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let wd = unp_wd[idx];
    unp_wear[idx] = clamp(wd.x, 0.0, 1.0);
    unp_dep[idx] = clamp(wd.y, 0.0, 1.0);
}

// Thermal Erosion: 8-neighbor hardness-driven talus relaxation + Exposed Bedrock mask
@group(0) @binding(1) var<storage, read> thm_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> thm_mask: array<f32>;
@group(0) @binding(3) var<storage, read> thm_hardness: array<f32>;
@group(0) @binding(4) var<storage, read_write> thm_out_h: array<f32>;
@group(0) @binding(5) var<storage, read_write> thm_talus: array<f32>;
@group(0) @binding(6) var<storage, read_write> thm_bedrock: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_thermal_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * res + gid.x;

    let h = thm_in_h[idx];
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let has_hardness = (uniforms.u.w & 2u) != 0u;
    let m = select(1.0, clamp(thm_mask[idx], 0.0, 1.0), has_mask);
    let uv = vec2<f32>(f32(gid.x), f32(gid.y)) / max(f32(res - 1u), 1.0);
    let hardness = compute_rock_hardness(
        uv,
        h,
        thm_hardness[idx],
        has_hardness,
        uniforms.p0.w,
        uniforms.p1.x,
        8.0,
    );
    let repose_deg = clamp(uniforms.p0.x + (hardness - 0.5) * uniforms.p0.z, 5.0, 82.0);
    let talus_thresh = tan(radians(repose_deg)) / max(f32(res) * 0.5, 1.0);
    let strength = clamp(uniforms.p0.y, 0.0, 1.0) * m * (1.15 - 0.65 * hardness);

    var net = 0.0;
    var talus_acc = 0.0;
    var eroded_out = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) { continue; }
            let nx = x + dx;
            let ny = y + dy;
            if (nx < 0 || ny < 0 || nx >= i32(res) || ny >= i32(res)) { continue; }
            let nidx = u32(ny) * res + u32(nx);
            let dist = select(1.0, 1.41421356, dx != 0 && dy != 0);
            let thresh = talus_thresh * dist;
            let nh = thm_in_h[nidx];
            let diff = h - nh;
            if (diff > thresh) {
                let move_amt = (diff - thresh) * 0.1 * strength;
                net = net - move_amt;
                eroded_out = eroded_out + move_amt;
            } else if (-diff > thresh) {
                let recv_amt = (-diff - thresh) * 0.1 * strength;
                net = net + recv_amt;
                talus_acc = talus_acc + recv_amt;
            }
        }
    }

    thm_out_h[idx] = clamp(h + net, -2.0, 4.0);
    thm_talus[idx] = clamp(thm_talus[idx] + talus_acc * 14.0, 0.0, 1.0);
    thm_bedrock[idx] = clamp(thm_bedrock[idx] + eroded_out * 18.0, 0.0, 1.0);
}
