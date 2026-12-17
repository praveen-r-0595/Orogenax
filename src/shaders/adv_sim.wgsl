@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;

// 1) ColorErosion advection pass
@group(0) @binding(1) var<storage, read> advc_in_col: array<u32>;
@group(0) @binding(2) var<storage, read> advc_vel: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> advc_dep: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> advc_out_col: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn cs_color_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;

    let adv_str = uniforms.p0.x;
    let tint = uniforms.p1.xyz;
    let dt = 0.02;

    let src = vec2<f32>(f32(gid.x), f32(gid.y)) - advc_vel[idx] * dt * 10.0 * adv_str;
    let max_i = f32(res - 1u);
    let clamped = clamp(src, vec2<f32>(0.0, 0.0), vec2<f32>(max_i, max_i));
    let i0 = vec2<u32>(floor(clamped));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(clamped);

    let c00 = unpack4x8unorm(advc_in_col[i0.y * res + i0.x]);
    let c10 = unpack4x8unorm(advc_in_col[i0.y * res + i1.x]);
    let c01 = unpack4x8unorm(advc_in_col[i1.y * res + i0.x]);
    let c11 = unpack4x8unorm(advc_in_col[i1.y * res + i1.x]);
    let adv_c = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);

    let cur_c = unpack4x8unorm(advc_in_col[idx]);
    let speed = clamp(length(advc_vel[idx]) * 0.6 * adv_str, 0.0, 0.85);
    var rgb = mix(cur_c.rgb, adv_c.rgb, speed);

    let dep_mix = clamp(advc_dep[idx].y * 0.55 * adv_str, 0.0, 0.75);
    rgb = mix(rgb, tint, dep_mix);

    advc_out_col[idx] = pack4x8unorm(vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}

// 2) Snowfield Init & Relax (shared 3-storage-buffer layout)
@group(0) @binding(1) var<storage, read> sn_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> sn_in_aux: array<f32>; // mask in init, snow_in in relax
@group(0) @binding(3) var<storage, read_write> sn_out_snow: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_snow_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * res + gid.x;

    let alt = uniforms.p0.x;
    let max_slope = max(uniforms.p0.y, 1.0);
    let depth = max(uniforms.p0.z, 0.0);
    let wind_rad = radians(uniforms.p0.w);
    let has_mask = (uniforms.u.w & 1u) != 0u;

    let xL = u32(max(x - 1, 0));
    let xR = u32(min(x + 1, i32(res) - 1));
    let yD = u32(max(y - 1, 0));
    let yU = u32(min(y + 1, i32(res) - 1));

    let dhdx = (sn_in_h[gid.y * res + xR] - sn_in_h[gid.y * res + xL]) * f32(res) * 0.25;
    let dhdy = (sn_in_h[yU * res + gid.x] - sn_in_h[yD * res + gid.x]) * f32(res) * 0.25;
    let slope_deg = degrees(atan(length(vec2<f32>(dhdx, dhdy))));

    let h = sn_in_h[idx];
    let alt_f = smoothstep(alt - 0.12, alt + 0.16, h);
    let slope_f = 1.0 - smoothstep(max_slope * 0.55, max_slope, slope_deg);

    // Wind drift shelters leeward slopes facing opposite wind direction
    let wind_dir = vec2<f32>(cos(wind_rad), sin(wind_rad));
    let aspect_dot = clamp(dot(vec2<f32>(-dhdx, -dhdy), wind_dir), -1.0, 1.0);
    let wind_f = 0.8 + 0.35 * max(-aspect_dot, 0.0);

    let m = select(1.0, clamp(sn_in_aux[idx], 0.0, 1.0), has_mask);
    sn_out_snow[idx] = clamp(alt_f * slope_f * wind_f * depth * m, 0.0, 1.5);
}

@compute @workgroup_size(16, 16, 1)
fn cs_snow_relax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * res + gid.x;

    let snow_here = sn_in_aux[idx];
    let total_here = sn_in_h[idx] + snow_here;
    let repose = tan(radians(clamp(uniforms.p0.y, 10.0, 75.0))) / max(f32(res) * 0.5, 1.0);

    var net = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) { continue; }
            let nx = x + dx;
            let ny = y + dy;
            if (nx < 0 || ny < 0 || nx >= i32(res) || ny >= i32(res)) { continue; }
            let nidx = u32(ny) * res + u32(nx);
            let dist = select(1.0, 1.41421356, dx != 0 && dy != 0);
            let thresh = repose * dist;
            let n_snow = sn_in_aux[nidx];
            let n_total = sn_in_h[nidx] + n_snow;
            let diff = total_here - n_total;
            if (diff > thresh && snow_here > 0.0) {
                let amt = min((diff - thresh) * 0.08, snow_here * 0.12);
                net = net - amt;
            } else if (-diff > thresh && n_snow > 0.0) {
                let amt = min((-diff - thresh) * 0.08, n_snow * 0.12);
                net = net + amt;
            }
        }
    }

    sn_out_snow[idx] = max(0.0, snow_here + net);
}

// 3) Snowfield Compose
@group(0) @binding(1) var<storage, read> snc_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> snc_in_snow: array<f32>;
@group(0) @binding(3) var<storage, read_write> snc_out_h: array<f32>;
@group(0) @binding(4) var<storage, read_write> snc_out_mask: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_snow_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    let snow = max(snc_in_snow[idx], 0.0);
    let depth = max(uniforms.p0.z, 1e-4);
    snc_out_h[idx] = clamp(snc_in_h[idx] + snow, -2.0, 4.0);
    snc_out_mask[idx] = clamp(snow / depth, 0.0, 1.0);
}

// 4) Glacier Step: accumulation/ablation + viscous ice flow + glacial valley carving
@group(0) @binding(1) var<storage, read> gl_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> gl_in_ice: array<f32>;
@group(0) @binding(3) var<storage, read> gl_mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> gl_out_h: array<f32>;
@group(0) @binding(5) var<storage, read_write> gl_out_ice: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_glacier_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * res + gid.x;

    let snowline = uniforms.p0.x;
    let flow_rate = clamp(uniforms.p0.y, 0.0, 1.0);
    let carve_strength = clamp(uniforms.p0.z, 0.0, 1.5);
    let max_ice = max(uniforms.p0.w, 0.01);
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(gl_mask[idx], 0.0, 1.0), has_mask);

    let h_here = gl_in_h[idx];
    var ice_here = gl_in_ice[idx];

    // Accumulation above snowline, ablation below
    if (h_here >= snowline) {
        ice_here = min(max_ice, ice_here + (h_here - snowline + 0.05) * 0.05 * m);
    } else {
        ice_here = max(0.0, ice_here - (snowline - h_here) * 0.015);
    }

    let surf_here = h_here + ice_here;
    var net_ice = 0.0;
    var abrasion = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) { continue; }
            let nx = x + dx;
            let ny = y + dy;
            if (nx < 0 || ny < 0 || nx >= i32(res) || ny >= i32(res)) { continue; }
            let nidx = u32(ny) * res + u32(nx);
            let n_surf = gl_in_h[nidx] + gl_in_ice[nidx];
            let diff = surf_here - n_surf;
            if (diff > 0.0 && ice_here > 0.0) {
                let out_flux = min(ice_here * 0.10, diff * 0.18 * flow_rate);
                net_ice = net_ice - out_flux;
                abrasion = abrasion + out_flux;
            } else if (diff < 0.0 && gl_in_ice[nidx] > 0.0) {
                let in_flux = min(gl_in_ice[nidx] * 0.10, (-diff) * 0.18 * flow_rate);
                net_ice = net_ice + in_flux;
                abrasion = abrasion + in_flux * 0.5;
            }
        }
    }

    gl_out_ice[idx] = clamp(ice_here + net_ice, 0.0, max_ice * 1.5);
    gl_out_h[idx] = clamp(h_here - abrasion * carve_strength * 0.25 * m, -2.0, 4.0);
}
