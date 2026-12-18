@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;

// ============================================================
// 1) ColorErosion High-Precision Float RGBA Advection
// ============================================================

// Unpack u32 RGBA8 -> vec4<f32>
@group(0) @binding(1) var<storage, read> cu_in_col: array<u32>;
@group(0) @binding(2) var<storage, read_write> cu_out_col: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_color_unpack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    cu_out_col[idx] = unpack4x8unorm(cu_in_col[idx]);
}

// Pack vec4<f32> -> u32 RGBA8
@group(0) @binding(1) var<storage, read> cp_in_col: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> cp_out_col: array<u32>;

@compute @workgroup_size(16, 16, 1)
fn cs_color_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;
    cp_out_col[idx] = pack4x8unorm(clamp(cp_in_col[idx], vec4<f32>(0.0), vec4<f32>(1.0)));
}

// High-precision float RGBA advection using clean 8-neighbor velocity & deposition buffer.
// Storage buffers: 3 read + 1 write = 4 (<= 8)
@group(0) @binding(1) var<storage, read> advc_in_col: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> advc_vel: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> advc_dep: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> advc_out_col: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_color_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let idx = gid.y * res + gid.x;

    let adv_str = clamp(uniforms.p0.x, 0.0, 2.0);
    let tint = uniforms.p1.xyz;

    let vel = advc_vel[idx];
    let spd_raw = length(vel);
    let max_step = 1.25;
    let step_v = select(vel * 0.72 * adv_str, vel * (max_step / max(spd_raw, 1e-5)), spd_raw * 0.72 * adv_str > max_step);

    let src = vec2<f32>(f32(gid.x), f32(gid.y)) - step_v;
    let max_i = f32(res - 1u);
    let clamped = clamp(src, vec2<f32>(0.0), vec2<f32>(max_i));
    let i0 = vec2<u32>(floor(clamped));
    let i1 = min(i0 + vec2<u32>(1u), vec2<u32>(res - 1u));
    let f = fract(clamped);

    let c00 = advc_in_col[i0.y * res + i0.x];
    let c10 = advc_in_col[i0.y * res + i1.x];
    let c01 = advc_in_col[i1.y * res + i0.x];
    let c11 = advc_in_col[i1.y * res + i1.x];
    let adv_c = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);

    let cur_c = advc_in_col[idx];
    let blend = clamp(spd_raw * 0.45 * adv_str, 0.0, 0.65);
    var rgb = mix(cur_c.rgb, adv_c.rgb, blend);

    // Subtle deposition tinting from raw accumulated bed+suspended deposit.
    let dep_norm = 1.0 - exp(-max(advc_dep[idx].y, 0.0) * 14.0);
    let dep_mix = clamp(dep_norm * 0.28 * adv_str, 0.0, 0.62);
    rgb = mix(rgb, tint, dep_mix);

    advc_out_col[idx] = vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// ============================================================
// 2) Snowfield: Calibrated Slope + Gully Infilling + 2-Pass Conservative Drift
// ============================================================

fn adv_slope_scale(res: u32) -> f32 {
    return max(0.325 * f32(max(res, 2u) - 1u), 1.0);
}

@group(0) @binding(1) var<storage, read> sn_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> sn_in_aux: array<f32>; // mask in init
@group(0) @binding(3) var<storage, read_write> sn_out_snow: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_snow_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let max_i = i32(res) - 1;
    let idx = gid.y * res + gid.x;

    let alt = uniforms.p0.x;
    let max_slope = max(uniforms.p0.y, 1.0);
    let depth = max(uniforms.p0.z, 0.0);
    let wind_rad = radians(uniforms.p0.w);
    let has_mask = (uniforms.u.w & 1u) != 0u;

    let xL = u32(max(x - 1, 0));
    let xR = u32(min(x + 1, max_i));
    let yT = u32(max(y - 1, 0));
    let yB = u32(min(y + 1, max_i));

    let h = sn_in_h[idx];
    let hTL = sn_in_h[yT * res + xL];
    let hT  = sn_in_h[yT * res + gid.x];
    let hTR = sn_in_h[yT * res + xR];
    let hL  = sn_in_h[gid.y * res + xL];
    let hR  = sn_in_h[gid.y * res + xR];
    let hBL = sn_in_h[yB * res + xL];
    let hB  = sn_in_h[yB * res + gid.x];
    let hBR = sn_in_h[yB * res + xR];

    let sscale = adv_slope_scale(res);
    let gx = ((hTR + 2.0 * hR + hBR) - (hTL + 2.0 * hL + hBL)) * 0.125 * sscale;
    let gy = ((hBL + 2.0 * hB + hBR) - (hTL + 2.0 * hT + hTR)) * 0.125 * sscale;
    let grad = vec2<f32>(gx, gy);
    let slope_deg = degrees(atan(length(grad)));

    let alt_f = smoothstep(alt - 0.10, alt + 0.14, h);
    let slope_f = 1.0 - smoothstep(max_slope * 0.48, max_slope, slope_deg);

    // Concave gully infilling: snow collects deeper inside hollows and ravines.
    let avg8 = (hTL + hT + hTR + hL + hR + hBL + hB + hBR) * 0.125;
    let concavity = clamp((avg8 - h) * 18.0, -0.35, 0.75);
    let gully_f = clamp(1.0 + concavity * 0.65, 0.65, 1.45);

    // Wind drift shelters leeward slopes facing opposite wind direction.
    let wind_dir = vec2<f32>(cos(wind_rad), sin(wind_rad));
    let n_len = sqrt(1.0 + dot(grad, grad));
    let lee = clamp(dot(-grad / n_len, wind_dir), -1.0, 1.0);
    let wind_f = 0.78 + 0.48 * max(lee, 0.0);

    let m = select(1.0, clamp(sn_in_aux[idx], 0.0, 1.0), has_mask);
    sn_out_snow[idx] = clamp(alt_f * slope_f * gully_f * wind_f * depth * m, 0.0, 1.5);
}

// 2-Pass Mass-Conserving 8-Neighbor Wind-Biased Snow Drift
@group(0) @binding(1) var<storage, read> snf_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> snf_in_snow: array<f32>;
@group(0) @binding(3) var<storage, read_write> snf_out_c: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> snf_out_d: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_snow_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let max_i = i32(res) - 1;
    let idx = gid.y * res + gid.x;

    let snow_here = max(snf_in_snow[idx], 0.0);
    if (snow_here <= 1e-6) {
        snf_out_c[idx] = vec4<f32>(0.0);
        snf_out_d[idx] = vec4<f32>(0.0);
        return;
    }

    let surf_here = snf_in_h[idx] + snow_here;
    let repose = tan(radians(clamp(uniforms.p0.y, 12.0, 72.0))) / adv_slope_scale(res);
    let wind_rad = radians(uniforms.p0.w);
    let wdir = vec2<f32>(cos(wind_rad), sin(wind_rad));
    let inv_s2 = 0.70710678;
    let sqrt2 = 1.41421356;

    var e_l = 0.0; var e_r = 0.0; var e_t = 0.0; var e_b = 0.0;
    var e_tl = 0.0; var e_tr = 0.0; var e_bl = 0.0; var e_br = 0.0;

    if (x > 0) {
        let b = 1.0 + 0.25 * max(dot(vec2<f32>(-1.0, 0.0), wdir), 0.0);
        e_l = max(0.0, surf_here - (snf_in_h[idx - 1u] + snf_in_snow[idx - 1u]) - repose) * b;
    }
    if (x < max_i) {
        let b = 1.0 + 0.25 * max(dot(vec2<f32>(1.0, 0.0), wdir), 0.0);
        e_r = max(0.0, surf_here - (snf_in_h[idx + 1u] + snf_in_snow[idx + 1u]) - repose) * b;
    }
    if (y > 0) {
        let b = 1.0 + 0.25 * max(dot(vec2<f32>(0.0, -1.0), wdir), 0.0);
        e_t = max(0.0, surf_here - (snf_in_h[idx - res] + snf_in_snow[idx - res]) - repose) * b;
    }
    if (y < max_i) {
        let b = 1.0 + 0.25 * max(dot(vec2<f32>(0.0, 1.0), wdir), 0.0);
        e_b = max(0.0, surf_here - (snf_in_h[idx + res] + snf_in_snow[idx + res]) - repose) * b;
    }
    if (x > 0 && y > 0) {
        let b = 1.0 + 0.25 * max(dot(vec2<f32>(-inv_s2, -inv_s2), wdir), 0.0);
        e_tl = max(0.0, surf_here - (snf_in_h[idx - res - 1u] + snf_in_snow[idx - res - 1u]) - repose * sqrt2) * b;
    }
    if (x < max_i && y > 0) {
        let b = 1.0 + 0.25 * max(dot(vec2<f32>(inv_s2, -inv_s2), wdir), 0.0);
        e_tr = max(0.0, surf_here - (snf_in_h[idx - res + 1u] + snf_in_snow[idx - res + 1u]) - repose * sqrt2) * b;
    }
    if (x > 0 && y < max_i) {
        let b = 1.0 + 0.25 * max(dot(vec2<f32>(-inv_s2, inv_s2), wdir), 0.0);
        e_bl = max(0.0, surf_here - (snf_in_h[idx + res - 1u] + snf_in_snow[idx + res - 1u]) - repose * sqrt2) * b;
    }
    if (x < max_i && y < max_i) {
        let b = 1.0 + 0.25 * max(dot(vec2<f32>(inv_s2, inv_s2), wdir), 0.0);
        e_br = max(0.0, surf_here - (snf_in_h[idx + res + 1u] + snf_in_snow[idx + res + 1u]) - repose * sqrt2) * b;
    }

    let sum_e = e_l + e_r + e_t + e_b + e_tl + e_tr + e_bl + e_br;
    if (sum_e <= 1e-7) {
        snf_out_c[idx] = vec4<f32>(0.0);
        snf_out_d[idx] = vec4<f32>(0.0);
        return;
    }
    let max_e = max(
        max(max(e_l, e_r), max(e_t, e_b)),
        max(max(e_tl, e_tr), max(e_bl, e_br)),
    );
    let m_out = min(snow_here * 0.45, 0.36 * max_e);
    let sc = m_out / sum_e;
    snf_out_c[idx] = vec4<f32>(e_l, e_r, e_t, e_b) * sc;
    snf_out_d[idx] = vec4<f32>(e_tl, e_tr, e_bl, e_br) * sc;
}

@group(0) @binding(1) var<storage, read> sna_in_snow: array<f32>;
@group(0) @binding(2) var<storage, read> sna_flux_c: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> sna_flux_d: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> sna_out_snow: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_snow_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = gid.x;
    let y = gid.y;
    let idx = y * res + x;

    let fc = sna_flux_c[idx];
    let fd = sna_flux_d[idx];
    let out_sum = fc.x + fc.y + fc.z + fc.w + fd.x + fd.y + fd.z + fd.w;

    let in_l = select(0.0, sna_flux_c[idx - 1u].y, x > 0u);
    let in_r = select(0.0, sna_flux_c[idx + 1u].x, x + 1u < res);
    let in_t = select(0.0, sna_flux_c[idx - res].w, y > 0u);
    let in_b = select(0.0, sna_flux_c[idx + res].z, y + 1u < res);
    let in_tl = select(0.0, sna_flux_d[idx - res - 1u].w, x > 0u && y > 0u);
    let in_tr = select(0.0, sna_flux_d[idx - res + 1u].z, x + 1u < res && y > 0u);
    let in_bl = select(0.0, sna_flux_d[idx + res - 1u].y, x > 0u && y + 1u < res);
    let in_br = select(0.0, sna_flux_d[idx + res + 1u].x, x + 1u < res && y + 1u < res);
    let in_sum = in_l + in_r + in_t + in_b + in_tl + in_tr + in_bl + in_br;

    sna_out_snow[idx] = clamp(sna_in_snow[idx] + in_sum - out_sum, 0.0, 1.5);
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

// ============================================================
// 3) Glacier: 2-Pass Mass-Conserving Glen's Flow Law + U-Valley Carving + Moraines
// ============================================================

// Pass A: Compute outgoing viscous ice fluxes (L,R,T,B) & (TL,TR,BL,BR)
// Storage buffers: 3 read + 2 write = 5 (<= 8)
@group(0) @binding(1) var<storage, read> glf_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> glf_in_ice: array<f32>;
@group(0) @binding(3) var<storage, read> glf_mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> glf_out_c: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> glf_out_d: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn cs_glacier_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let max_i = i32(res) - 1;
    let idx = gid.y * res + gid.x;

    let snowline = uniforms.p0.x;
    let flow_rate = clamp(uniforms.p0.y, 0.0, 1.0);
    let max_ice = max(uniforms.p0.w, 0.01);
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(glf_mask[idx], 0.0, 1.0), has_mask);

    let h_here = glf_in_h[idx];
    var ice_here = glf_in_ice[idx];
    if (h_here >= snowline) {
        ice_here = min(max_ice, ice_here + (h_here - snowline + 0.04) * 0.06 * m);
    } else {
        ice_here = max(0.0, ice_here - (snowline - h_here) * 0.018);
    }

    if (ice_here <= 1e-6 || flow_rate <= 1e-6) {
        glf_out_c[idx] = vec4<f32>(0.0);
        glf_out_d[idx] = vec4<f32>(0.0);
        return;
    }

    let surf_here = h_here + ice_here;
    let inv_s2 = 0.70710678;

    var d_l = 0.0; var d_r = 0.0; var d_t = 0.0; var d_b = 0.0;
    var d_tl = 0.0; var d_tr = 0.0; var d_bl = 0.0; var d_br = 0.0;

    if (x > 0) { d_l = max(0.0, surf_here - (glf_in_h[idx - 1u] + glf_in_ice[idx - 1u])); }
    if (x < max_i) { d_r = max(0.0, surf_here - (glf_in_h[idx + 1u] + glf_in_ice[idx + 1u])); }
    if (y > 0) { d_t = max(0.0, surf_here - (glf_in_h[idx - res] + glf_in_ice[idx - res])); }
    if (y < max_i) { d_b = max(0.0, surf_here - (glf_in_h[idx + res] + glf_in_ice[idx + res])); }
    if (x > 0 && y > 0) { d_tl = max(0.0, surf_here - (glf_in_h[idx - res - 1u] + glf_in_ice[idx - res - 1u])) * inv_s2; }
    if (x < max_i && y > 0) { d_tr = max(0.0, surf_here - (glf_in_h[idx - res + 1u] + glf_in_ice[idx - res + 1u])) * inv_s2; }
    if (x > 0 && y < max_i) { d_bl = max(0.0, surf_here - (glf_in_h[idx + res - 1u] + glf_in_ice[idx + res - 1u])) * inv_s2; }
    if (x < max_i && y < max_i) { d_br = max(0.0, surf_here - (glf_in_h[idx + res + 1u] + glf_in_ice[idx + res + 1u])) * inv_s2; }

    let sum_d = d_l + d_r + d_t + d_b + d_tl + d_tr + d_bl + d_br;
    if (sum_d <= 1e-7) {
        glf_out_c[idx] = vec4<f32>(0.0);
        glf_out_d[idx] = vec4<f32>(0.0);
        return;
    }

    // Simplified Glen's flow law: ice flux scales nonlinearly with ice thickness.
    let ice_n = clamp(ice_here / max_ice, 0.0, 1.5);
    let max_d = max(max(max(d_l, d_r), max(d_t, d_b)), max(max(d_tl, d_tr), max(d_bl, d_br)));
    let m_out = min(ice_here * 0.42, max_d * 0.28 * flow_rate * (0.35 + 0.65 * ice_n * ice_n));
    let sc = m_out / sum_d;

    glf_out_c[idx] = vec4<f32>(d_l, d_r, d_t, d_b) * sc;
    glf_out_d[idx] = vec4<f32>(d_tl, d_tr, d_bl, d_br) * sc;
}

// Pass B: Apply conservative ice movement + smooth U-valley trough carving + terminal moraine deposit
// Storage buffers: 5 read + 2 write = 7 (<= 8)
@group(0) @binding(1) var<storage, read> gla_in_h: array<f32>;
@group(0) @binding(2) var<storage, read> gla_in_ice: array<f32>;
@group(0) @binding(3) var<storage, read> gla_mask: array<f32>;
@group(0) @binding(4) var<storage, read> gla_flux_c: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> gla_flux_d: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> gla_out_h: array<f32>;
@group(0) @binding(7) var<storage, read_write> gla_out_ice: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_glacier_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let x = gid.x;
    let y = gid.y;
    let idx = y * res + x;

    let snowline = uniforms.p0.x;
    let carve_strength = clamp(uniforms.p0.z, 0.0, 1.5);
    let max_ice = max(uniforms.p0.w, 0.01);
    let has_mask = (uniforms.u.w & 1u) != 0u;
    let m = select(1.0, clamp(gla_mask[idx], 0.0, 1.0), has_mask);

    let h_here = gla_in_h[idx];
    var ice_here = gla_in_ice[idx];
    var ablate = 0.0;
    if (h_here >= snowline) {
        ice_here = min(max_ice, ice_here + (h_here - snowline + 0.04) * 0.06 * m);
    } else {
        let prev_i = ice_here;
        ice_here = max(0.0, ice_here - (snowline - h_here) * 0.018);
        ablate = prev_i - ice_here;
    }

    let fc = gla_flux_c[idx];
    let fd = gla_flux_d[idx];
    let out_sum = fc.x + fc.y + fc.z + fc.w + fd.x + fd.y + fd.z + fd.w;

    let in_l = select(0.0, gla_flux_c[idx - 1u].y, x > 0u);
    let in_r = select(0.0, gla_flux_c[idx + 1u].x, x + 1u < res);
    let in_t = select(0.0, gla_flux_c[idx - res].w, y > 0u);
    let in_b = select(0.0, gla_flux_c[idx + res].z, y + 1u < res);
    let in_tl = select(0.0, gla_flux_d[idx - res - 1u].w, x > 0u && y > 0u);
    let in_tr = select(0.0, gla_flux_d[idx - res + 1u].z, x + 1u < res && y > 0u);
    let in_bl = select(0.0, gla_flux_d[idx + res - 1u].y, x > 0u && y + 1u < res);
    let in_br = select(0.0, gla_flux_d[idx + res + 1u].x, x + 1u < res && y + 1u < res);
    let in_sum = in_l + in_r + in_t + in_b + in_tl + in_tr + in_bl + in_br;

    let new_ice = clamp(ice_here + in_sum - out_sum, 0.0, max_ice * 1.5);
    let flux_speed = (out_sum + in_sum) * 0.5;

    // Gentle local averaging under moving ice carves broad, smooth U-shaped valleys (no noisy gouges).
    let xL = select(x, x - 1u, x > 0u);
    let xR = select(x, x + 1u, x + 1u < res);
    let yT = select(y, y - 1u, y > 0u);
    let yB = select(y, y + 1u, y + 1u < res);
    let avg4 = 0.25 * (
        gla_in_h[y * res + xL] + gla_in_h[y * res + xR]
        + gla_in_h[yT * res + x] + gla_in_h[yB * res + x]
    );
    let ice_cov = clamp(new_ice / max_ice, 0.0, 1.0);
    let smooth_t = clamp(ice_cov * carve_strength * 0.08, 0.0, 0.16);
    let h_smoothed = mix(h_here, avg4, smooth_t);

    // U-valley bedrock abrasion + subtle terminal moraine deposit where ice melts below snowline.
    let abrasion = flux_speed * carve_strength * 0.28 * (0.4 + 0.6 * ice_cov) * m;
    let moraine = ablate * carve_strength * 0.12 * m;

    gla_out_h[idx] = clamp(h_smoothed - abrasion + moraine, -2.0, 4.0);
    gla_out_ice[idx] = new_ice;
}
