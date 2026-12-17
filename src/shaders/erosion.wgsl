// Hydraulic Erosion (Mei et al. 2007 Shallow-Water Pipe Model) + Thermal Erosion

@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;

// Hydraulic Init bindings
@group(0) @binding(1) var<storage, read> init_in_h: array<f32>;
@group(0) @binding(2) var<storage, read_write> init_out_h: array<f32>;
@group(0) @binding(3) var<storage, read_write> init_water: array<f32>;
@group(0) @binding(4) var<storage, read_write> init_sediment: array<f32>;
@group(0) @binding(5) var<storage, read_write> init_flow: array<f32>;
@group(0) @binding(6) var<storage, read_write> init_wear: array<f32>;
@group(0) @binding(7) var<storage, read_write> init_dep: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    init_out_h[idx] = init_in_h[idx];
    init_water[idx] = 0.0;
    init_sediment[idx] = 0.0;
    init_flow[idx] = 0.0;
    init_wear[idx] = 0.0;
    init_dep[idx] = 0.0;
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

// Pass 3: Erosion & Deposition
@group(0) @binding(1) var<storage, read> er_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> er_w: array<f32>;
@group(0) @binding(3) var<storage, read> er_vel: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> er_in_sed: array<f32>;
@group(0) @binding(5) var<storage, read_write> er_out_h: array<f32>;
@group(0) @binding(6) var<storage, read_write> er_out_sed: array<f32>;
@group(0) @binding(7) var<storage, read_write> er_wear: array<f32>;
@group(0) @binding(8) var<storage, read_write> er_dep: array<f32>;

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

    let dx = (er_in_h[y * res + xR] - er_in_h[y * res + xL]) * f32(res) * 0.12;
    let dy = (er_in_h[yB * res + x] - er_in_h[yT * res + x]) * f32(res) * 0.12;
    let grad_len = length(vec2<f32>(dx, dy));
    let sin_alpha = clamp(grad_len / sqrt(1.0 + grad_len * grad_len), uniforms.p1.y, 1.0);

    let speed = length(er_vel[idx]);
    let capacity = uniforms.p0.y * sin_alpha * speed * clamp(er_w[idx] * 8.0, 0.0, 1.0);
    let s = er_in_sed[idx];
    let h = er_in_h[idx];

    var dh = 0.0;
    var ds = 0.0;
    if (capacity > s) {
        let delta = min((capacity - s) * uniforms.p0.z * dt, 0.03);
        dh = -delta;
        ds = delta;
        er_wear[idx] = clamp(er_wear[idx] + delta * 6.0, 0.0, 1.0);
    } else {
        let delta = min((s - capacity) * uniforms.p0.w * dt, s);
        dh = delta;
        ds = -delta;
        er_dep[idx] = clamp(er_dep[idx] + delta * 6.0, 0.0, 1.0);
    }

    er_out_h[idx] = clamp(h + dh, -2.0, 4.0);
    er_out_sed[idx] = max(0.0, s + ds);
}

// Pass 4: Semi-Lagrangian Sediment Advection + Evaporation
@group(0) @binding(1) var<storage, read> adv_in_sed: array<f32>;
@group(0) @binding(2) var<storage, read> adv_vel: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> adv_in_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> adv_out_sed: array<f32>;
@group(0) @binding(5) var<storage, read_write> adv_out_w: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_hydraulic_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let dt = 0.02;

    let src = vec2<f32>(f32(gid.x), f32(gid.y)) - adv_vel[idx] * dt * 8.0;
    let clamped = clamp(src, vec2<f32>(0.0, 0.0), vec2<f32>(f32(res - 1u), f32(res - 1u)));
    let i0 = vec2<u32>(floor(clamped));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(clamped);

    let s00 = adv_in_sed[i0.y * res + i0.x];
    let s10 = adv_in_sed[i0.y * res + i1.x];
    let s01 = adv_in_sed[i1.y * res + i0.x];
    let s11 = adv_in_sed[i1.y * res + i1.x];
    adv_out_sed[idx] = mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);

    let evap = clamp(uniforms.p1.x, 0.0, 0.5);
    adv_out_w[idx] = max(0.0, adv_in_w[idx] * (1.0 - evap));
}

// Thermal Erosion: 8-neighbor talus-angle material transfer
@group(0) @binding(1) var<storage, read> thm_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> thm_mask: array<f32>;
@group(0) @binding(3) var<storage, read_write> thm_out_h: array<f32>;
@group(0) @binding(4) var<storage, read_write> thm_talus: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_thermal_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * res + gid.x;

    let h = thm_in_h[idx];
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(thm_mask[idx], 0.0, 1.0), has_mask);
    let talus_thresh = tan(radians(clamp(uniforms.p0.x, 5.0, 80.0))) / max(f32(res) * 0.5, 1.0);
    let strength = clamp(uniforms.p0.y, 0.0, 1.0) * m;

    var net = 0.0;
    var talus_acc = 0.0;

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
            } else if (-diff > thresh) {
                let recv_amt = (-diff - thresh) * 0.1 * strength;
                net = net + recv_amt;
                talus_acc = talus_acc + recv_amt;
            }
        }
    }

    thm_out_h[idx] = clamp(h + net, -2.0, 4.0);
    thm_talus[idx] = clamp(thm_talus[idx] + talus_acc * 14.0, 0.0, 1.0);
}
