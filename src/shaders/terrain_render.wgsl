struct RenderUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    // [height_scale, water_level, field_res, shading_mode]
    params0: vec4<f32>,
    // [has_color, contours_on, is_mask_preview, light_mode]
    params1: vec4<f32>,
    // [u, v, radius, active]
    brush: vec4<f32>,
    // [split_x, active, viewport_w, shadows_enabled]
    compare: vec4<f32>,
    // [tiling_scale, triplanar_angle_deg, height_contrast, seam_tiles]
    pbr: vec4<f32>,
    // [env_preset_id, exposure, fog_density, ao_strength]
    atmo: vec4<f32>,
    // [elapsed_sec, ground_grid_on, diorama_base_on, viewport_h]
    extra: vec4<f32>,
    // [has_river_water, has_river_flow, river_res, reserved]
    water_info: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> height_buf: array<f32>;
@group(0) @binding(2) var<storage, read> color_buf: array<u32>;
@group(0) @binding(3) var<storage, read> mask_buf: array<f32>;
@group(0) @binding(4) var<storage, read> compare_height_buf: array<f32>;
@group(0) @binding(5) var<storage, read> river_water_buf: array<f32>;
@group(0) @binding(6) var<storage, read> river_flow_buf: array<u32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) raw_h: f32,
};

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

struct SkirtOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) normal_xz: vec2<f32>,
    @location(3) wall_kind: f32,
};

const PI: f32 = 3.14159265;

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn aces_film(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_buf(uv: vec2<f32>, res: u32, is_mask: bool) -> f32 {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(p);

    if (is_mask) {
        let v00 = mask_buf[i0.y * res + i0.x];
        let v10 = mask_buf[i0.y * res + i1.x];
        let v01 = mask_buf[i1.y * res + i0.x];
        let v11 = mask_buf[i1.y * res + i1.x];
        return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
    }
    let v00 = height_buf[i0.y * res + i0.x];
    let v10 = height_buf[i0.y * res + i1.x];
    let v01 = height_buf[i1.y * res + i0.x];
    let v11 = height_buf[i1.y * res + i1.x];
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

fn sample_compare(uv: vec2<f32>, res: u32) -> f32 {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(p);

    let v00 = compare_height_buf[i0.y * res + i0.x];
    let v10 = compare_height_buf[i0.y * res + i1.x];
    let v01 = compare_height_buf[i1.y * res + i0.x];
    let v11 = compare_height_buf[i1.y * res + i1.x];
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

fn sample_field_or_compare(uv: vec2<f32>, res: u32, use_compare: bool) -> f32 {
    if (use_compare) {
        return sample_compare(uv, res);
    }
    return sample_buf(uv, res, false);
}

fn sample_texel_height(ix: i32, iy: i32, res: u32, use_compare: bool) -> f32 {
    let cx = u32(clamp(ix, 0, i32(res) - 1));
    let cy = u32(clamp(iy, 0, i32(res) - 1));
    let idx = cy * res + cx;
    if (use_compare) {
        return compare_height_buf[idx];
    }
    return height_buf[idx];
}

fn bspline_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        (1.0 - 3.0 * t + 3.0 * t2 - t3) / 6.0,
        (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0,
        (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0,
        t3 / 6.0,
    );
}

fn bspline_derivs(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let omt = 1.0 - t;
    return vec4<f32>(
        -0.5 * omt * omt,
        1.5 * t2 - 2.0 * t,
        -1.5 * t2 + t + 0.5,
        0.5 * t2,
    );
}

fn sample_bspline_height_and_grad(uv: vec2<f32>, res: u32, use_compare: bool) -> vec3<f32> {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    let i0 = vec2<i32>(floor(p));
    let f = fract(p);

    let wx = bspline_weights(f.x);
    let wy = bspline_weights(f.y);
    let dx_w = bspline_derivs(f.x);
    let dy_w = bspline_derivs(f.y);

    var h = 0.0;
    var dh_dx = 0.0;
    var dh_dy = 0.0;

    for (var dy = -1; dy <= 2; dy = dy + 1) {
        let wy_k = wy[u32(dy + 1)];
        let dy_k = dy_w[u32(dy + 1)];
        let sy = i0.y + dy;
        for (var dx = -1; dx <= 2; dx = dx + 1) {
            let s = sample_texel_height(i0.x + dx, sy, res, use_compare);
            let wx_k = wx[u32(dx + 1)];
            let dx_k = dx_w[u32(dx + 1)];
            h = h + s * (wx_k * wy_k);
            dh_dx = dh_dx + s * (dx_k * wy_k);
            dh_dy = dh_dy + s * (wx_k * dy_k);
        }
    }
    return vec3<f32>(h, dh_dx, dh_dy);
}

fn sample_bspline_height(uv: vec2<f32>, res: u32, use_compare: bool) -> f32 {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    let i0 = vec2<i32>(floor(p));
    let f = fract(p);
    let wx = bspline_weights(f.x);
    let wy = bspline_weights(f.y);

    var h = 0.0;
    for (var dy = -1; dy <= 2; dy = dy + 1) {
        let wy_k = wy[u32(dy + 1)];
        let sy = i0.y + dy;
        for (var dx = -1; dx <= 2; dx = dx + 1) {
            h = h + sample_texel_height(i0.x + dx, sy, res, use_compare) * (wx[u32(dx + 1)] * wy_k);
        }
    }
    return h;
}

fn sample_color_bilinear(uv: vec2<f32>, res: u32) -> vec3<f32> {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(p);

    let c00 = unpack4x8unorm(color_buf[i0.y * res + i0.x]).rgb;
    let c10 = unpack4x8unorm(color_buf[i0.y * res + i1.x]).rgb;
    let c01 = unpack4x8unorm(color_buf[i1.y * res + i0.x]).rgb;
    let c11 = unpack4x8unorm(color_buf[i1.y * res + i1.x]).rgb;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn hash2_pbr(p: vec2<i32>) -> f32 {
    let n = sin(f32(p.x) * 127.1 + f32(p.y) * 311.7) * 43758.5453;
    return fract(n);
}

fn vnoise2(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let sm = f * f * (vec2<f32>(3.0) - 2.0 * f);
    return mix(
        mix(hash2_pbr(i), hash2_pbr(i + vec2<i32>(1, 0)), sm.x),
        mix(hash2_pbr(i + vec2<i32>(0, 1)), hash2_pbr(i + vec2<i32>(1, 1)), sm.x),
        sm.y
    );
}

fn fbm2(p: vec2<f32>) -> f32 {
    var acc = 0.0;
    var amp = 0.55;
    var freq = 1.0;
    for (var i = 0; i < 3; i = i + 1) {
        acc = acc + vnoise2(p * freq) * amp;
        freq = freq * 2.07;
        amp = amp * 0.48;
    }
    return acc;
}

fn interleaved_gradient_noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn eval_sky_ex(dir_in: vec3<f32>, sun: vec3<f32>, env_id: u32, light_mode: f32, include_sharp: bool) -> vec3<f32> {
    let dir = normalize(dir_in);
    let y = clamp(dir.y, -1.0, 1.0);
    let up_t = pow(clamp(y, 0.0, 1.0), 0.52);
    let horizon_t = pow(1.0 - abs(y), 5.0);
    let sun_dot = max(dot(dir, sun), 0.0);

    var zenith = vec3<f32>(0.11, 0.28, 0.62);
    var horizon = vec3<f32>(0.52, 0.70, 0.88);
    var ground = vec3<f32>(0.07, 0.08, 0.10);
    var sun_glow_col = vec3<f32>(1.0, 0.84, 0.58);
    var mie_strength = 0.36;
    var disc_strength = 2.4;

    if (env_id == 1u) {
        // Golden Hour
        zenith = vec3<f32>(0.08, 0.13, 0.30);
        horizon = vec3<f32>(0.88, 0.44, 0.20);
        ground = vec3<f32>(0.07, 0.05, 0.05);
        sun_glow_col = vec3<f32>(1.0, 0.58, 0.22);
        mie_strength = 0.85;
        disc_strength = 3.2;
    } else if (env_id == 2u) {
        // Overcast
        zenith = vec3<f32>(0.24, 0.28, 0.34);
        horizon = vec3<f32>(0.48, 0.52, 0.57);
        ground = vec3<f32>(0.10, 0.11, 0.13);
        sun_glow_col = vec3<f32>(0.82, 0.85, 0.88);
        mie_strength = 0.18;
        disc_strength = 0.35;
    } else if (env_id == 3u) {
        // Studio LookDev
        if (light_mode > 0.5) {
            zenith = vec3<f32>(0.55, 0.57, 0.60);
            horizon = vec3<f32>(0.76, 0.78, 0.81);
            ground = vec3<f32>(0.38, 0.39, 0.41);
        } else {
            zenith = vec3<f32>(0.018, 0.020, 0.026);
            horizon = vec3<f32>(0.055, 0.062, 0.076);
            ground = vec3<f32>(0.014, 0.015, 0.019);
        }
        sun_glow_col = vec3<f32>(0.90, 0.92, 0.96);
        mie_strength = 0.12;
        disc_strength = 0.0;
    } else if (env_id == 4u) {
        // Moonlight
        zenith = vec3<f32>(0.008, 0.014, 0.040);
        horizon = vec3<f32>(0.045, 0.085, 0.165);
        ground = vec3<f32>(0.007, 0.010, 0.018);
        sun_glow_col = vec3<f32>(0.45, 0.68, 1.0);
        mie_strength = 0.28;
        disc_strength = 1.6;
    } else if (env_id == 5u) {
        // Desert Sun
        zenith = vec3<f32>(0.10, 0.26, 0.56);
        horizon = vec3<f32>(0.90, 0.72, 0.48);
        ground = vec3<f32>(0.24, 0.18, 0.12);
        sun_glow_col = vec3<f32>(1.0, 0.80, 0.48);
        mie_strength = 0.62;
        disc_strength = 2.8;
    } else if (light_mode > 0.5) {
        zenith = vec3<f32>(0.16, 0.36, 0.70);
        horizon = vec3<f32>(0.62, 0.76, 0.90);
        ground = vec3<f32>(0.36, 0.38, 0.42);
    }

    var col = mix(horizon, zenith, up_t);
    if (y < 0.0) {
        let down_t = clamp(-y * 3.5, 0.0, 1.0);
        col = mix(horizon, ground, down_t);
    }

    // Subtle procedural cirrus streaks on atmospheric sky domes
    if (include_sharp && (env_id == 0u || env_id == 1u || env_id == 5u) && dir.y > 0.05) {
        let cloud_uv = dir.xz / (dir.y + 0.18) * 1.4 + vec2<f32>(u.extra.x * 0.004, 0.0);
        let c = smoothstep(0.54, 0.88, fbm2(cloud_uv));
        let cloud_col = mix(horizon * 1.25, sun_glow_col * 1.1, pow(sun_dot, 2.0) * 0.5);
        col = mix(col, cloud_col, c * 0.22 * smoothstep(0.05, 0.35, dir.y));
    }

    // Faint starfield for Moonlight
    if (include_sharp && env_id == 4u && dir.y > 0.08) {
        let star_cell = floor(dir.xz / max(dir.y, 0.12) * 110.0);
        let s = hash2_pbr(vec2<i32>(star_cell));
        if (s > 0.9965) {
            let tw = (s - 0.9965) / 0.0035;
            col = col + vec3<f32>(0.55, 0.72, 1.0) * tw * smoothstep(0.08, 0.3, dir.y) * 0.8;
        }
    }

    // Horizon warm scatter & Mie sun/moon halo (exclude pinpoint solar disc for rough IBL)
    col = col + horizon * horizon_t * 0.14;
    if (include_sharp) {
        let mie = pow(sun_dot, 6.0) * mie_strength + pow(sun_dot, 48.0) * mie_strength * 1.1;
        let disc = smoothstep(0.9991, 0.99975, sun_dot) * disc_strength;
        col = col + sun_glow_col * (mie + disc) * smoothstep(-0.08, 0.12, dir.y);
    } else {
        let soft_mie = pow(sun_dot, 6.0) * mie_strength * 0.5;
        col = col + sun_glow_col * soft_mie * smoothstep(-0.08, 0.12, dir.y);
    }

    return max(col, vec3<f32>(0.0));
}

fn eval_sky(dir_in: vec3<f32>, sun: vec3<f32>, env_id: u32, light_mode: f32) -> vec3<f32> {
    return eval_sky_ex(dir_in, sun, env_id, light_mode, true);
}

fn env_sun_color(env_id: u32, sun_y: f32) -> vec3<f32> {
    let low_sun = clamp(1.0 - sun_y * 2.2, 0.0, 1.0);
    if (env_id == 1u) {
        return vec3<f32>(4.10, 2.05, 0.95);
    } else if (env_id == 2u) {
        return vec3<f32>(1.85, 1.92, 2.02);
    } else if (env_id == 3u) {
        return vec3<f32>(3.15, 3.08, 2.98);
    } else if (env_id == 4u) {
        return vec3<f32>(1.18, 1.42, 1.95);
    } else if (env_id == 5u) {
        return vec3<f32>(4.25, 3.55, 2.55);
    }
    return mix(vec3<f32>(3.65, 3.45, 3.12), vec3<f32>(3.90, 2.35, 1.35), low_sun * 0.65);
}

// ---------- Sky Dome Pass ----------

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: SkyOut;
    out.clip_pos = vec4<f32>(p, 0.9999, 1.0);
    out.ndc = p;
    return out;
}

fn eval_backdrop(dir_in: vec3<f32>, env_id: u32, light_mode: f32) -> vec3<f32> {
    let dir = normalize(dir_in);
    let y = clamp(dir.y, -1.0, 1.0);

    var zenith = vec3<f32>(0.032, 0.044, 0.068);
    var mid = vec3<f32>(0.055, 0.068, 0.090);
    var ground = vec3<f32>(0.022, 0.026, 0.034);

    if (env_id == 1u) {
        // Golden Hour
        zenith = vec3<f32>(0.038, 0.032, 0.056);
        mid = vec3<f32>(0.115, 0.068, 0.048);
        ground = vec3<f32>(0.024, 0.019, 0.021);
    } else if (env_id == 2u) {
        // Overcast
        zenith = vec3<f32>(0.052, 0.056, 0.064);
        mid = vec3<f32>(0.078, 0.082, 0.090);
        ground = vec3<f32>(0.032, 0.034, 0.038);
    } else if (env_id == 3u) {
        // Studio LookDev
        zenith = vec3<f32>(0.015, 0.016, 0.019);
        mid = vec3<f32>(0.028, 0.030, 0.034);
        ground = vec3<f32>(0.012, 0.013, 0.015);
    } else if (env_id == 4u) {
        // Moonlight
        zenith = vec3<f32>(0.008, 0.012, 0.028);
        mid = vec3<f32>(0.018, 0.028, 0.052);
        ground = vec3<f32>(0.006, 0.008, 0.014);
    } else if (env_id == 5u) {
        // Desert Sun
        zenith = vec3<f32>(0.042, 0.056, 0.082);
        mid = vec3<f32>(0.095, 0.078, 0.058);
        ground = vec3<f32>(0.028, 0.024, 0.020);
    }

    if (light_mode > 0.5 && (env_id == 0u || env_id == 2u || env_id == 3u)) {
        zenith = vec3<f32>(0.36, 0.38, 0.41);
        mid = vec3<f32>(0.48, 0.50, 0.53);
        ground = vec3<f32>(0.30, 0.31, 0.34);
    }

    var col = mix(mid, zenith, smoothstep(0.0, 0.72, y));
    col = mix(col, ground, smoothstep(0.0, -0.58, y));

    // Faint starfield for Moonlight
    if (env_id == 4u && dir.y > 0.08) {
        let star_cell = floor(dir.xz / max(dir.y, 0.12) * 110.0);
        let s = hash2_pbr(vec2<i32>(star_cell));
        if (s > 0.9965) {
            let tw = (s - 0.9965) / 0.0035;
            col = col + vec3<f32>(0.55, 0.72, 1.0) * tw * smoothstep(0.08, 0.3, dir.y) * 0.65;
        }
    }

    return max(col, vec3<f32>(0.0));
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let mode = u32(u.params0.w);
    if (mode == 6u) {
        let map_bg = select(vec3<f32>(0.025, 0.028, 0.034), vec3<f32>(0.62, 0.64, 0.68), u.params1.w > 0.5);
        return vec4<f32>(map_bg, 1.0);
    }
    let near_h = u.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far_h = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let near_w = near_h.xyz / max(near_h.w, 1e-5);
    let far_w = far_h.xyz / max(far_h.w, 1e-5);
    let ray = normalize(far_w - near_w);

    let env_id = u32(u.atmo.x + 0.5);
    let backdrop = eval_backdrop(ray, env_id, u.params1.w);
    let vig = 1.0 - smoothstep(0.55, 1.55, length(in.ndc)) * 0.22;
    let exposure = max(u.atmo.y, 0.25);
    let mapped = aces_film(backdrop * vig * exposure);
    return vec4<f32>(mapped, 1.0);
}

// ---------- Ground Grid & Studio Floor Pass ----------

@vertex
fn vs_floor(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>) -> VsOut {
    let world_pos = vec3<f32>(pos.x, -0.076, pos.y);
    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.uv = uv;
    out.raw_h = 0.0;
    return out;
}

@fragment
fn fs_floor(in: VsOut) -> @location(0) vec4<f32> {
    let p_xz = in.world_pos.xz;
    let minor_uv = p_xz * 4.0;
    let major_uv = p_xz * 1.0;
    let fw_minor = max(fwidth(minor_uv), vec2<f32>(1e-4));
    let fw_major = max(fwidth(major_uv), vec2<f32>(1e-4));
    let fw_axis = max(fwidth(p_xz), vec2<f32>(1e-4));

    let d_minor = abs(fract(minor_uv - 0.5) - 0.5) / fw_minor;
    let d_major = abs(fract(major_uv - 0.5) - 0.5) / fw_major;
    let line_minor = 1.0 - min(min(d_minor.x, d_minor.y), 1.0);
    let line_major = 1.0 - min(min(d_major.x, d_major.y), 1.0);

    let x_axis = 1.0 - smoothstep(0.0, 1.6, abs(p_xz.y) / fw_axis.y);
    let z_axis = 1.0 - smoothstep(0.0, 1.6, abs(p_xz.x) / fw_axis.x);

    // Distance fade & soft studio shadow directly underneath [-1..1]^2 terrain block
    let r = length(p_xz);
    let fade = exp(-r * 0.16) * smoothstep(23.5, 8.0, r);
    let box_d = length(max(abs(p_xz) - vec2<f32>(1.0, 1.0), vec2<f32>(0.0)));
    let contact_shadow = 1.0 - smoothstep(0.0, 0.75, box_d);

    let env_id = u32(u.atmo.x + 0.5);
    let is_light = (u.params1.w > 0.5) && (env_id == 3u || env_id == 0u);
    let minor_col = select(vec3<f32>(0.18, 0.21, 0.26), vec3<f32>(0.14, 0.15, 0.17), is_light);
    let major_col = select(vec3<f32>(0.30, 0.35, 0.42), vec3<f32>(0.08, 0.09, 0.11), is_light);
    let x_col = vec3<f32>(0.68, 0.22, 0.22);
    let z_col = vec3<f32>(0.22, 0.44, 0.76);

    var grid_col = minor_col;
    var grid_alpha = line_minor * 0.14;
    grid_col = mix(grid_col, major_col, line_major);
    grid_alpha = max(grid_alpha, line_major * 0.34);
    grid_col = mix(grid_col, x_col, x_axis * 0.85);
    grid_alpha = max(grid_alpha, x_axis * 0.46);
    grid_col = mix(grid_col, z_col, z_axis * 0.85);
    grid_alpha = max(grid_alpha, z_axis * 0.46);

    // Combine contact shadow with faint grid lines
    let shadow_alpha = contact_shadow * 0.38;
    let out_alpha = clamp(grid_alpha * fade + shadow_alpha, 0.0, 0.68);
    let out_col = mix(grid_col, vec3<f32>(0.01, 0.012, 0.016), shadow_alpha / max(out_alpha, 1e-4));
    return vec4<f32>(out_col, out_alpha);
}

// ---------- Terrain Mesh Pass ----------

@vertex
fn vs_terrain(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>) -> VsOut {
    let res = max(u32(u.params0.z), 2u);
    var h = sample_bspline_height(uv, res, false);
    if (u.compare.y > 0.5) {
        let tmp_clip = u.view_proj * vec4<f32>(pos.x, h * u.params0.x, pos.y, 1.0);
        let sx = (tmp_clip.x / max(tmp_clip.w, 1e-4)) * 0.5 + 0.5;
        if (sx < u.compare.x) {
            h = sample_bspline_height(uv, res, true);
        }
    }
    let world_y = h * u.params0.x;
    let world_pos = vec3<f32>(pos.x, world_y, pos.y);

    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.uv = uv;
    out.raw_h = h;
    return out;
}

fn heatmap(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    var col = vec3<f32>(0.0);
    if (t < 0.25) {
        col = mix(vec3<f32>(0.05, 0.09, 0.26), vec3<f32>(0.08, 0.58, 0.84), t / 0.25);
    } else if (t < 0.55) {
        col = mix(vec3<f32>(0.08, 0.58, 0.84), vec3<f32>(0.24, 0.86, 0.48), (t - 0.25) / 0.30);
    } else if (t < 0.82) {
        col = mix(vec3<f32>(0.24, 0.86, 0.48), vec3<f32>(0.98, 0.78, 0.16), (t - 0.55) / 0.27);
    } else {
        col = mix(vec3<f32>(0.98, 0.78, 0.16), vec3<f32>(0.98, 0.26, 0.38), (t - 0.82) / 0.18);
    }
    return srgb_to_linear(col);
}

fn triplanar_rock_and_detail(world_pos: vec3<f32>, n: vec3<f32>, tile: f32) -> vec4<f32> {
    let wp = world_pos * tile;
    let bw = pow(abs(n), vec3<f32>(4.0));
    let w = bw / max(bw.x + bw.y + bw.z, 1e-4);

    let gx = fbm2(wp.yz * 11.0);
    let gy = fbm2(wp.xz * 11.0);
    let gz = fbm2(wp.xy * 11.0);
    let grain = gx * w.x + gy * w.y + gz * w.z;

    let fine_x = vnoise2(wp.yz * 42.0);
    let fine_y = vnoise2(wp.xz * 42.0);
    let fine_z = vnoise2(wp.xy * 42.0);
    let fine = fine_x * w.x + fine_y * w.y + fine_z * w.z;

    let strata = fbm2(vec2<f32>(wp.x + wp.z, wp.y * 6.0) * 5.5 + vec2<f32>(grain * 2.2, fine * 1.4));
    let rock_dark = vec3<f32>(0.055, 0.052, 0.050);
    let rock_mid = vec3<f32>(0.165, 0.155, 0.145);
    let rock_warm = vec3<f32>(0.24, 0.20, 0.17);
    var rock = mix(rock_dark, rock_mid, clamp(grain * 0.75 + strata * 0.35, 0.0, 1.0));
    rock = mix(rock, rock_warm, fine * 0.28);

    let bump = (fine - 0.5) * 0.55 + (strata - 0.5) * 0.25;
    return vec4<f32>(rock, bump);
}

fn triplanar_micro_normal(world_pos: vec3<f32>, n: vec3<f32>, tile: f32, dist: f32) -> vec3<f32> {
    let atten = smoothstep(6.0, 0.7, dist);
    if (atten <= 0.005) {
        return n;
    }
    let wp = world_pos * tile;
    let bw = pow(abs(n), vec3<f32>(4.0));
    let w = bw / max(bw.x + bw.y + bw.z, 1e-4);
    let e = 0.015;
    let f0 = fbm2(wp.yz * 19.0) * w.x + fbm2(wp.xz * 19.0) * w.y + fbm2(wp.xy * 19.0) * w.z;
    let fx = fbm2((wp + vec3<f32>(e, 0.0, 0.0)).yz * 19.0) * w.x
           + fbm2((wp + vec3<f32>(e, 0.0, 0.0)).xz * 19.0) * w.y
           + fbm2((wp + vec3<f32>(e, 0.0, 0.0)).xy * 19.0) * w.z;
    let fy = fbm2((wp + vec3<f32>(0.0, e, 0.0)).yz * 19.0) * w.x
           + fbm2((wp + vec3<f32>(0.0, e, 0.0)).xz * 19.0) * w.y
           + fbm2((wp + vec3<f32>(0.0, e, 0.0)).xy * 19.0) * w.z;
    let fz = fbm2((wp + vec3<f32>(0.0, 0.0, e)).yz * 19.0) * w.x
           + fbm2((wp + vec3<f32>(0.0, 0.0, e)).xz * 19.0) * w.y
           + fbm2((wp + vec3<f32>(0.0, 0.0, e)).xy * 19.0) * w.z;
    let g = vec3<f32>(fx - f0, fy - f0, fz - f0) / e;
    var g_proj = g - n * dot(g, n);
    let gl = length(g_proj);
    if (gl > 2.0) {
        g_proj = g_proj * (2.0 / gl);
    }
    let steep = clamp((0.92 - n.y) * 2.2 + 0.28, 0.25, 1.0);
    return normalize(n - g_proj * (0.018 * steep * atten));
}

fn compute_terrain_ao(
    uv: vec2<f32>,
    _raw_h: f32,
    h_scale: f32,
    res: u32,
    use_compare: bool,
    ao_strength: f32,
) -> f32 {
    if (ao_strength <= 0.01) {
        return 1.0;
    }
    let center_h = sample_field_or_compare(uv, res, use_compare);
    let eps = 1.0 / f32(res);
    var dirs = array<vec2<f32>, 8>(
        vec2<f32>( 1.0,  0.0),
        vec2<f32>( 0.7071,  0.7071),
        vec2<f32>( 0.0,  1.0),
        vec2<f32>(-0.7071,  0.7071),
        vec2<f32>(-1.0,  0.0),
        vec2<f32>(-0.7071, -0.7071),
        vec2<f32>( 0.0, -1.0),
        vec2<f32>( 0.7071, -0.7071),
    );
    var occ = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let d = dirs[i];
        let s1 = sample_field_or_compare(uv + d * (eps * 1.8), res, use_compare);
        let s2 = sample_field_or_compare(uv + d * (eps * 5.5), res, use_compare);
        let s3 = sample_field_or_compare(uv + d * (eps * 15.0), res, use_compare);

        let a1 = clamp((s1 - center_h) * h_scale * 26.0, 0.0, 1.0) * 0.42;
        let a2 = clamp((s2 - center_h) * h_scale * 13.0, 0.0, 1.0) * 0.36;
        let a3 = clamp((s3 - center_h) * h_scale * 5.5, 0.0, 1.0) * 0.28;
        occ = occ + max(max(a1, a2), a3);
    }

    // Two-scale high-frequency Laplacian concavity (same bilinear basis to avoid curvature hairlines)
    let e1 = eps * 1.3;
    let avg_fine = 0.25 * (
        sample_field_or_compare(uv + vec2<f32>(e1, 0.0), res, use_compare) +
        sample_field_or_compare(uv - vec2<f32>(e1, 0.0), res, use_compare) +
        sample_field_or_compare(uv + vec2<f32>(0.0, e1), res, use_compare) +
        sample_field_or_compare(uv - vec2<f32>(0.0, e1), res, use_compare)
    );
    let e2 = eps * 3.8;
    let avg_mid = 0.25 * (
        sample_field_or_compare(uv + vec2<f32>(e2, 0.0), res, use_compare) +
        sample_field_or_compare(uv - vec2<f32>(e2, 0.0), res, use_compare) +
        sample_field_or_compare(uv + vec2<f32>(0.0, e2), res, use_compare) +
        sample_field_or_compare(uv - vec2<f32>(0.0, e2), res, use_compare)
    );
    let crevice = clamp((avg_fine - center_h) * h_scale * 16.0, 0.0, 0.28) * 0.45
                + clamp((avg_mid - center_h) * h_scale * 9.0, 0.0, 0.28) * 0.35;

    let raw_ao = clamp(1.0 - ((occ / 8.0) * 1.15 + crevice) * ao_strength, 0.34, 1.0);
    return raw_ao;
}

fn compute_sun_shadow(
    uv: vec2<f32>,
    raw_h: f32,
    sun: vec3<f32>,
    h_scale: f32,
    res: u32,
    use_compare: bool,
    pixel: vec2<f32>,
) -> f32 {
    if (u.compare.w < 0.5 || sun.y <= 0.025) {
        return 1.0;
    }
    let horiz_len = max(length(sun.xz), 0.06);
    let dir_xz = sun.xz / max(length(sun.xz), 1e-5);
    // uv.xy in [0..1] maps to world xz in [-1..1] (2.0 world units per uv unit)
    let dir_uv = dir_xz * 0.5;
    let slope_per_world = sun.y / horiz_len;
    let jitter = interleaved_gradient_noise(pixel);

    var t = 0.0018 + jitter * 0.0007;
    var min_shadow = 1.0;
    for (var i = 0; i < 44; i = i + 1) {
        let step_sz = 0.0018 + f32(i) * 0.00045;
        t = t + step_sz;
        let suv = uv + dir_uv * t;
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
            break;
        }
        let sh = sample_field_or_compare(suv, res, use_compare) * h_scale;
        let ray_y = raw_h * h_scale + t * slope_per_world;
        let diff = sh - ray_y;
        if (diff > 0.0004) {
            let penumbra = clamp(1.0 - diff / max(t * 0.14 + 0.008, 0.008), 0.0, 1.0);
            min_shadow = min(min_shadow, penumbra);
            if (min_shadow <= 0.02) {
                return 0.0;
            }
        }
    }
    return clamp(min_shadow, 0.0, 1.0);
}

fn brdf_ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, albedo: vec3<f32>, rough: f32) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let r = clamp(rough, 0.08, 0.99);
    let a = r * r;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * denom * denom);

    let k = (r + 1.0) * (r + 1.0) / 8.0;
    let Gv = ndotv / (ndotv * (1.0 - k) + k);
    let Gl = ndotl / (ndotl * (1.0 - k) + k);
    let G = Gv * Gl;

    let f0 = vec3<f32>(0.04);
    let F = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);

    let spec = (D * G * F) / max(4.0 * ndotv * ndotl, 1e-4);
    let kd = vec3<f32>(1.0) - F;
    let diff = kd * albedo / PI;
    return (diff + spec) * ndotl;
}

@fragment
fn fs_terrain(in: VsOut) -> @location(0) vec4<f32> {
    // Evaluate screen-space derivatives in uniform control flow first
    let wf_uv = in.uv * 128.0;
    let wf_fw = max(fwidth(wf_uv), vec2<f32>(1e-4));
    let wf_coarse_uv = in.uv * 32.0;
    let wf_coarse_fw = max(fwidth(wf_coarse_uv), vec2<f32>(1e-4));
    let seam_t_uv = in.uv * max(u.pbr.w, 1.0);
    let seam_fw = max(fwidth(seam_t_uv), vec2<f32>(1e-4));
    let c_steps_20 = in.raw_h * 20.0;
    let c_fw_20 = max(fwidth(c_steps_20), 1e-4);
    let c_steps_24 = in.raw_h * 24.0;
    let c_fw_24 = max(fwidth(c_steps_24), 1e-4);

    let res = max(u32(u.params0.z), 2u);
    let h_scale = u.params0.x;
    let mode = u32(u.params0.w);
    if (u.cam_pos.w > 0.5 && mode != 2u && u.params1.z < 0.5) {
        if (sample_buf(in.uv, res, true) > 0.5) {
            discard;
        }
    }

    let screen_u = in.clip_pos.x / max(u.compare.z, 1.0);
    let use_compare = (u.compare.y > 0.5) && (screen_u < u.compare.x);
    let h_grad = sample_bspline_height_and_grad(in.uv, res, use_compare);
    let smooth_h = h_grad.x;
    let max_i = f32(res - 1u);
    let dy_dx = h_grad.y * h_scale * 0.5 * max_i;
    let dy_dz = h_grad.z * h_scale * 0.5 * max_i;
    let n = normalize(vec3<f32>(-dy_dx, 1.0, -dy_dz));

    let env_id = u32(u.atmo.x + 0.5);
    let exposure = max(u.atmo.y, 0.25);
    let fog_density = max(u.atmo.z, 0.0);
    let ao_strength = max(u.atmo.w, 0.0);

    let sun = normalize(u.sun_dir.xyz);
    let view_dir = normalize(u.cam_pos.xyz - in.world_pos);
    let ndotl = max(dot(n, sun), 0.0);
    let sun_col = env_sun_color(env_id, sun.y);

    let ao = compute_terrain_ao(in.uv, smooth_h, h_scale, res, use_compare, ao_strength);
    let sun_shadow = compute_sun_shadow(in.uv, smooth_h, sun, h_scale, res, use_compare, in.clip_pos.xy);

    let tile = max(u.pbr.x, 0.2);
    let cliff_cos = cos(radians(clamp(u.pbr.y, 5.0, 80.0)));
    let h_contrast = clamp(u.pbr.z, 0.05, 1.0);
    let rock_data = triplanar_rock_and_detail(in.world_pos, n, tile);
    let rock_col = rock_data.rgb;
    let rock_bump = rock_data.a;

    // Distance-attenuated triplanar micro-normal for crisp close-up relief without double-perturbation
    let cam_dist = length(u.cam_pos.xyz - in.world_pos);
    let n_detail = triplanar_micro_normal(in.world_pos, n, tile, cam_dist);

    var color = vec3<f32>(0.0);
    if (mode == 3u) {
        // Normals
        color = n * 0.5 + vec3<f32>(0.5);
    } else if (mode == 4u) {
        // Macro Albedo (flat-lit linear-accurate inspection)
        let alb_srgb = select(vec3<f32>(0.55, 0.53, 0.50), sample_color_bilinear(in.uv, res), u.params1.x > 0.5);
        let alb = srgb_to_linear(alb_srgb);
        color = aces_film(alb * (0.85 + 0.35 * ndotl) * (0.55 + 0.45 * ao) * exposure);
    } else if (mode == 5u) {
        // Wireframe over softly lit slate surface
        let d_fine = abs(fract(wf_uv - 0.5) - 0.5) / wf_fw;
        let d_coarse = abs(fract(wf_coarse_uv - 0.5) - 0.5) / wf_coarse_fw;
        let wire_fine = 1.0 - min(min(d_fine.x, d_fine.y), 1.0);
        let wire_coarse = 1.0 - min(min(d_coarse.x, d_coarse.y), 1.0);
        let base_clay = vec3<f32>(0.055, 0.062, 0.075) * (0.45 + 0.75 * ndotl * sun_shadow) * ao;
        let wire_col = vec3<f32>(0.36, 0.62, 0.86);
        let c_lin = mix(base_clay, wire_col * 0.55, wire_fine * 0.55);
        color = aces_film(mix(c_lin, wire_col * 1.15, wire_coarse * 0.85) * exposure);
    } else if (mode == 6u) {
        // 2D Top-Down Cartographic Map
        let alb_srgb = select(vec3<f32>(0.52, 0.56, 0.50), sample_color_bilinear(in.uv, res), u.params1.x > 0.5);
        let alb = srgb_to_linear(alb_srgb);
        let hillshade = (0.38 + 0.85 * ndotl * (0.4 + 0.6 * sun_shadow)) * ao;
        let c_line = 1.0 - smoothstep(0.0, 1.35, abs(fract(c_steps_24 - 0.5) - 0.5) / c_fw_24);
        let map_lit = mix(alb * hillshade, vec3<f32>(0.015, 0.02, 0.03), c_line * 0.65);
        color = aces_film(map_lit * exposure);
    } else if (mode == 2u || u.params1.z > 0.5) {
        // Mask Heatmap
        let m_val = sample_buf(in.uv, res, true);
        let hm = heatmap(m_val);
        let lit = hm * (vec3<f32>(0.24, 0.26, 0.30) * ao + sun_col * ndotl * 0.65 * sun_shadow);
        color = aces_film(lit * exposure);
    } else if (mode == 1u) {
        // Sculptural Clay (3-point lighting + strong cavity AO + soft shadows)
        let clay = vec3<f32>(0.52, 0.495, 0.465);
        let rim = pow(1.0 - max(dot(n_detail, view_dir), 0.0), 3.0) * 0.22;
        let sky_fill = eval_sky_ex(n_detail, sun, env_id, u.params1.w, false) * 0.72;
        let direct = brdf_ggx(n_detail, view_dir, sun, clay, 0.72) * sun_col * sun_shadow * 1.15;
        let ambient = clay * (sky_fill + vec3<f32>(0.08, 0.08, 0.085)) * ao;
        let lit = direct + ambient + vec3<f32>(rim * ao * 0.38);
        color = aces_film(lit * exposure);
    } else {
        // Full Studio Lit PBR
        let anti_tile = (vnoise2(in.uv * 17.0 * tile) * 0.6 + vnoise2(in.uv * 43.0 * tile) * 0.4) - 0.5;
        let slope_rock = clamp((cliff_cos - n.y) * 4.5, 0.0, 1.0);
        let edge_lo = 0.5 - h_contrast * 0.35;
        let edge_hi = 0.5 + h_contrast * 0.35;
        let rock_mix = smoothstep(edge_lo, edge_hi, slope_rock + anti_tile * 0.16);

        var surf_albedo = rock_col;
        var rough = mix(0.86, 0.76, rock_mix);

        if (u.params1.x > 0.5) {
            // Color map connected -> linearize + blend subtle high-freq cliff strata breakup
            let mapped_lin = srgb_to_linear(sample_color_bilinear(in.uv, res));
            let breakup = clamp(1.0 + anti_tile * 0.14 + rock_bump * 0.10, 0.72, 1.28);
            let col_broken = clamp(mapped_lin * breakup, vec3<f32>(0.0), vec3<f32>(1.0));
            surf_albedo = mix(col_broken, rock_col, rock_mix * 0.28);
            let luma = dot(surf_albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
            rough = clamp(mix(0.95, 0.78, smoothstep(0.68, 0.96, luma)) + rock_mix * 0.04, 0.76, 0.97);
        } else {
            // Rich default multi-zone alpine surface when no Color node is connected
            let meadow = srgb_to_linear(vec3<f32>(0.24, 0.34, 0.18));
            let dirt = srgb_to_linear(vec3<f32>(0.36, 0.29, 0.22));
            let scree = srgb_to_linear(vec3<f32>(0.38, 0.37, 0.35));
            let snow = srgb_to_linear(vec3<f32>(0.88, 0.91, 0.95));

            let veg_t = smoothstep(0.08, 0.46, smooth_h + anti_tile * 0.08);
            var ground_col = mix(meadow, dirt, veg_t);
            ground_col = mix(ground_col, scree, smoothstep(0.45, 0.75, smooth_h + anti_tile * 0.06));
            ground_col = ground_col * clamp(1.0 + anti_tile * 0.18, 0.75, 1.25);

            let snow_line = smoothstep(0.60, 0.80, smooth_h + anti_tile * 0.06)
                * smoothstep(0.58, 0.84, n.y);
            surf_albedo = mix(ground_col, rock_col, rock_mix * 0.92);
            surf_albedo = mix(surf_albedo, snow, snow_line);
            rough = mix(0.90, 0.84, rock_mix);
            rough = mix(rough, 0.74, snow_line);
        }

        // Ambient Occlusion micro-crevice darkening (subtle tint in deep valleys)
        let ao_tint = mix(vec3<f32>(0.32, 0.36, 0.44), vec3<f32>(1.0), ao);
        let direct = brdf_ggx(n_detail, view_dir, sun, surf_albedo, rough) * sun_col * sun_shadow;

        let sky_irr = eval_sky_ex(n_detail, sun, env_id, u.params1.w, false);
        let refl_dir = reflect(-view_dir, n_detail);
        let ibl_dir = normalize(mix(refl_dir, n_detail, rough * rough));
        let sky_spec = eval_sky_ex(ibl_dir, sun, env_id, u.params1.w, false);
        let fresnel_ibl = 0.04 + 0.96 * pow(1.0 - max(dot(n_detail, view_dir), 0.0), 5.0);
        let ground_bounce = sun_col * 0.075 * max(-n_detail.y * 0.5 + 0.5, 0.0);

        let ibl_diff = surf_albedo * (sky_irr * 0.68 + ground_bounce) * ao_tint;
        let ibl_spec = sky_spec * fresnel_ibl * pow(1.0 - rough, 2.0) * 0.12 * ao;
        var lit = direct + ibl_diff + ibl_spec;

        // Aerial perspective atmospheric fog (disabled when fog_density == 0)
        if (fog_density > 0.001) {
            let cam_to_p = in.world_pos - u.cam_pos.xyz;
            let dist = length(cam_to_p);
            let ray_dir = cam_to_p / max(dist, 1e-4);
            let elev_atten = clamp(1.0 - smooth_h * 0.65, 0.20, 1.0);
            let fog_f = clamp(1.0 - exp(-max(dist - 2.65, 0.0) * 0.095 * fog_density * elev_atten), 0.0, 0.36);
            let fog_col = eval_sky(ray_dir, sun, env_id, u.params1.w);
            lit = mix(lit, fog_col, fog_f);
        }

        color = aces_film(lit * exposure);
    }

    // Tile Grid & Seam Boundary Inspector
    if (u.pbr.w > 0.5) {
        let d_seam = abs(fract(seam_t_uv - 0.5) - 0.5) / seam_fw;
        let seam_line = 1.0 - min(min(d_seam.x, d_seam.y), 1.0);
        color = mix(color, srgb_to_linear(vec3<f32>(0.96, 0.68, 0.18)), seam_line * 0.85);
    }

    // Walkability Slope Heatmap Overlay
    if (u.sun_dir.w > 0.5) {
        let slope_deg = degrees(acos(clamp(n.y, 0.0, 1.0)));
        let max_walk = u.sun_dir.w;
        let walk_srgb = select(
            select(vec3<f32>(0.90, 0.22, 0.20), vec3<f32>(0.95, 0.72, 0.16), slope_deg <= max_walk + 13.0),
            vec3<f32>(0.18, 0.80, 0.36),
            slope_deg <= max_walk,
        );
        color = mix(color, srgb_to_linear(walk_srgb), 0.48);
    }

    // Topographic contour lines
    if (u.params1.y > 0.5) {
        let dist_line = abs(fract(c_steps_20 - 0.5) - 0.5) / c_fw_20;
        let line_alpha = 1.0 - smoothstep(0.0, 1.35, dist_line);
        color = mix(color, vec3<f32>(0.01, 0.015, 0.02), line_alpha * 0.62);
    }

    // 3D Brush ring cursor (outer radius + subtle inner falloff ring)
    if (u.brush.w > 0.5) {
        let r_signed = u.brush.z;
        let r = abs(r_signed);
        let d = length(in.uv - u.brush.xy);
        let ring_w = max(r * 0.06, 0.0025);
        let outer = 1.0 - smoothstep(0.0, ring_w, abs(d - r));
        let inner = (1.0 - smoothstep(0.0, ring_w * 0.75, abs(d - r * 0.55))) * 0.42;
        let fill = select(0.0, 0.10, d < r);
        let tint = select(
            vec3<f32>(0.15, 0.88, 0.98),
            vec3<f32>(0.98, 0.48, 0.26),
            r_signed < 0.0,
        );
        color = mix(color, srgb_to_linear(tint), clamp(outer * 0.94 + inner + fill, 0.0, 1.0));
    }

    // Compare A/B split-screen divider line
    if (u.compare.y > 0.5) {
        let px_dist = abs(screen_u - u.compare.x) * max(u.compare.z, 1.0);
        if (px_dist < 1.5) {
            color = srgb_to_linear(vec3<f32>(0.98, 0.82, 0.25));
        }
    }

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// ---------- Geological Diorama Cross-Section Base Pass ----------

@vertex
fn vs_skirt(
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) normal_xz: vec2<f32>,
    @location(3) flags: vec2<f32>,
) -> SkirtOut {
    let res = max(u32(u.params0.z), 2u);
    var h = sample_bspline_height(uv, res, false);
    if (u.compare.y > 0.5) {
        let tmp_clip = u.view_proj * vec4<f32>(pos.x, h * u.params0.x, pos.y, 1.0);
        let sx = (tmp_clip.x / max(tmp_clip.w, 1e-4)) * 0.5 + 0.5;
        if (sx < u.compare.x) {
            h = sample_bspline_height(uv, res, true);
        }
    }
    let top_y = h * u.params0.x;
    let bottom_y = min(top_y - 0.03, -0.075);
    let world_y = mix(top_y, bottom_y, flags.x);
    let world_pos = vec3<f32>(pos.x, world_y, pos.y);

    var out: SkirtOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.uv = uv;
    out.normal_xz = normal_xz;
    out.wall_kind = flags.y;
    return out;
}

@fragment
fn fs_skirt(in: SkirtOut) -> @location(0) vec4<f32> {
    let env_id = u32(u.atmo.x + 0.5);
    let exposure = max(u.atmo.y, 0.25);
    let sun = normalize(u.sun_dir.xyz);

    if (in.wall_kind > 0.5) {
        return vec4<f32>(vec3<f32>(0.014, 0.016, 0.020), 1.0);
    }

    let n = normalize(vec3<f32>(in.normal_xz.x, 0.0, in.normal_xz.y));
    let ndotl = max(dot(n, sun), 0.0);
    let wrap = max(dot(n, sun) * 0.5 + 0.5, 0.0) * 0.25;

    let strata_n = fbm2(vec2<f32>(in.uv.x + in.uv.y, in.world_pos.y) * 24.0);
    let bands = sin(in.world_pos.y * 160.0 + strata_n * 2.0) * 0.5 + 0.5;
    let base_slate = mix(vec3<f32>(0.014, 0.015, 0.018), vec3<f32>(0.024, 0.025, 0.028), bands * 0.35);

    // Subtle darkening at both the bottom base edge and right beneath the terrain lip
    let res = max(u32(u.params0.z), 2u);
    let top_y = sample_bspline_height(in.uv, res, false) * u.params0.x;
    let lip_ao = smoothstep(0.0, 0.032, top_y - in.world_pos.y) * 0.30 + 0.70;
    let base_ao = smoothstep(-0.075, 0.06, in.world_pos.y) * 0.35 + 0.65;
    let sky_fill = eval_sky(n, sun, env_id, u.params1.w) * 0.38;
    let sun_col = env_sun_color(env_id, sun.y);

    let lit = base_slate * (sky_fill + sun_col * (ndotl * 0.26 + wrap)) * base_ao * lip_ao;
    return vec4<f32>(aces_film(lit * exposure), 1.0);
}

// ---------- Animated Physical Water Pass ----------

@vertex
fn vs_water(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>) -> VsOut {
    let wy = u.params0.y * u.params0.x;
    let world_pos = vec3<f32>(pos.x, wy, pos.y);
    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.uv = uv;
    out.raw_h = u.params0.y;
    return out;
}

@fragment
fn fs_water(in: VsOut) -> @location(0) vec4<f32> {
    let res = max(u32(u.params0.z), 2u);
    let terrain_h = sample_bspline_height(in.uv, res, false);
    if (terrain_h > u.params0.y + 0.002) {
        discard;
    }

    let depth = max(u.params0.y - terrain_h, 0.0);
    let t = u.extra.x;
    let wp = in.world_pos.xz;

    // Animated two-layer capillary ripples via analytic finite difference
    let p1 = wp * 16.0 + vec2<f32>(t * 0.45, -t * 0.30);
    let p2 = wp * 31.0 + vec2<f32>(-t * 0.38, t * 0.52);
    let h0 = vnoise2(p1) * 0.65 + vnoise2(p2) * 0.35;
    let hx = vnoise2(p1 + vec2<f32>(0.08, 0.0)) * 0.65 + vnoise2(p2 + vec2<f32>(0.08, 0.0)) * 0.35;
    let hz = vnoise2(p1 + vec2<f32>(0.0, 0.08)) * 0.65 + vnoise2(p2 + vec2<f32>(0.0, 0.08)) * 0.35;
    let n_water = normalize(vec3<f32>((h0 - hx) * 0.55, 1.0, (h0 - hz) * 0.55));

    let env_id = u32(u.atmo.x + 0.5);
    let exposure = max(u.atmo.y, 0.25);
    let sun = normalize(u.sun_dir.xyz);
    let v_dir = normalize(u.cam_pos.xyz - in.world_pos);

    // Beer-Lambert water absorption + Fresnel sky reflection + GGX sun glint
    let absorb = exp(-depth * vec3<f32>(7.2, 2.5, 1.5) * max(u.params0.x * 1.4, 0.5));
    let shallow_col = srgb_to_linear(vec3<f32>(0.12, 0.56, 0.62));
    let deep_col = srgb_to_linear(vec3<f32>(0.015, 0.09, 0.19));
    let body_col = mix(deep_col, shallow_col, absorb.g);

    let refl_dir = reflect(-v_dir, n_water);
    let sky_refl = eval_sky(refl_dir, sun, env_id, u.params1.w);
    let fresnel = 0.03 + 0.97 * pow(clamp(1.0 - max(dot(n_water, v_dir), 0.0), 0.0, 1.0), 5.0);

    let half_v = normalize(sun + v_dir);
    let spec = pow(max(dot(n_water, half_v), 0.0), 220.0) * 3.5 * env_sun_color(env_id, sun.y);

    // Textured shoreline foam
    let foam_noise = vnoise2(wp * 45.0 + vec2<f32>(t * 0.2, -t * 0.15));
    let foam = (1.0 - smoothstep(0.0, 0.016 + foam_noise * 0.010, depth)) * (0.45 + 0.55 * foam_noise);

    var col = mix(body_col, sky_refl, clamp(fresnel * 0.85, 0.08, 0.92)) + spec;
    col = mix(col, srgb_to_linear(vec3<f32>(0.88, 0.94, 0.98)), clamp(foam * 0.78, 0.0, 1.0));
    let alpha = clamp(0.32 + (1.0 - absorb.r) * 0.58 + foam * 0.45, 0.32, 0.94);

    return vec4<f32>(aces_film(col * exposure), alpha);
}

// ---------- Flow-Advected River & Lake Water Surface Pass ----------

fn sample_river_water(uv: vec2<f32>, res: u32) -> f32 {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(p);

    let v00 = river_water_buf[i0.y * res + i0.x];
    let v10 = river_water_buf[i0.y * res + i1.x];
    let v01 = river_water_buf[i1.y * res + i0.x];
    let v11 = river_water_buf[i1.y * res + i1.x];
    return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

fn sample_river_flow(uv: vec2<f32>, res: u32) -> vec3<f32> {
    let max_i = f32(res - 1u);
    let p = clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)) * max_i;
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u, 1u), vec2<u32>(res - 1u, res - 1u));
    let f = fract(p);

    let c00 = unpack4x8unorm(river_flow_buf[i0.y * res + i0.x]).rgb;
    let c10 = unpack4x8unorm(river_flow_buf[i0.y * res + i1.x]).rgb;
    let c01 = unpack4x8unorm(river_flow_buf[i1.y * res + i0.x]).rgb;
    let c11 = unpack4x8unorm(river_flow_buf[i1.y * res + i1.x]).rgb;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

@vertex
fn vs_river_water(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>) -> VsOut {
    let t_res = max(u32(u.params0.z), 2u);
    let r_res = max(u32(u.water_info.z), 2u);
    let t_h = sample_bspline_height(uv, t_res, false);
    let w_h = sample_river_water(uv, r_res);
    let wy = max(w_h, t_h - 0.002) * u.params0.x;
    let world_pos = vec3<f32>(pos.x, wy, pos.y);
    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.uv = uv;
    out.raw_h = w_h;
    return out;
}

@fragment
fn fs_river_water(in: VsOut) -> @location(0) vec4<f32> {
    let t_res = max(u32(u.params0.z), 2u);
    let r_res = max(u32(u.water_info.z), 2u);
    let t_h = sample_bspline_height(in.uv, t_res, false);
    let w_h = sample_river_water(in.uv, r_res);
    let depth = w_h - t_h;
    if (depth <= 0.0006) {
        discard;
    }

    // Flow direction (vx, vz) and normalized speed from FlowMap, or downhill terrain gradient fallback
    var flow_dir = vec2<f32>(0.0, 1.0);
    var speed = 0.25;
    if (u.water_info.y > 0.5) {
        let f_rgb = sample_river_flow(in.uv, r_res);
        let raw_d = f_rgb.rg * 2.0 - vec2<f32>(1.0, 1.0);
        let d_len = length(raw_d);
        if (d_len > 0.05) {
            flow_dir = raw_d / d_len;
            speed = clamp(max(f_rgb.b, d_len * 0.85), 0.12, 1.0);
        }
    } else {
        let eps = 1.0 / f32(t_res);
        let gx = sample_buf(in.uv + vec2<f32>(eps, 0.0), t_res, false) - sample_buf(in.uv - vec2<f32>(eps, 0.0), t_res, false);
        let gz = sample_buf(in.uv + vec2<f32>(0.0, eps), t_res, false) - sample_buf(in.uv - vec2<f32>(0.0, eps), t_res, false);
        let g = vec2<f32>(-gx, -gz);
        let gl = length(g);
        if (gl > 1e-4) {
            flow_dir = g / gl;
            speed = clamp(gl * 18.0, 0.15, 1.0);
        }
    }

    // Dual-phase flow-advected ripples (seamless looping downstream)
    let t = u.extra.x * (0.35 + speed * 0.65);
    let ph0 = fract(t * 0.55);
    let ph1 = fract(t * 0.55 + 0.5);
    let blend_w = abs(2.0 * ph0 - 1.0);
    let base_uv = in.world_pos.xz * 20.0;
    let adv0 = base_uv - flow_dir * (ph0 * 2.4);
    let adv1 = base_uv - flow_dir * (ph1 * 2.4);

    let r0 = vnoise2(adv0) * 0.65 + vnoise2(adv0 * 2.13) * 0.35;
    let r1 = vnoise2(adv1) * 0.65 + vnoise2(adv1 * 2.13) * 0.35;
    let rx0 = vnoise2(adv0 + vec2<f32>(0.09, 0.0)) * 0.65 + vnoise2((adv0 + vec2<f32>(0.09, 0.0)) * 2.13) * 0.35;
    let rx1 = vnoise2(adv1 + vec2<f32>(0.09, 0.0)) * 0.65 + vnoise2((adv1 + vec2<f32>(0.09, 0.0)) * 2.13) * 0.35;
    let rz0 = vnoise2(adv0 + vec2<f32>(0.0, 0.09)) * 0.65 + vnoise2((adv0 + vec2<f32>(0.0, 0.09)) * 2.13) * 0.35;
    let rz1 = vnoise2(adv1 + vec2<f32>(0.0, 0.09)) * 0.65 + vnoise2((adv1 + vec2<f32>(0.0, 0.09)) * 2.13) * 0.35;
    let h0 = mix(r0, r1, blend_w);
    let hx = mix(rx0, rx1, blend_w);
    let hz = mix(rz0, rz1, blend_w);
    let n_water = normalize(vec3<f32>((h0 - hx) * (0.48 + speed * 0.45), 1.0, (h0 - hz) * (0.48 + speed * 0.45)));

    let env_id = u32(u.atmo.x + 0.5);
    let exposure = max(u.atmo.y, 0.25);
    let sun = normalize(u.sun_dir.xyz);
    let v_dir = normalize(u.cam_pos.xyz - in.world_pos);

    let absorb = exp(-depth * vec3<f32>(8.0, 2.8, 1.7) * max(u.params0.x * 1.6, 0.5));
    let shallow_col = srgb_to_linear(vec3<f32>(0.10, 0.54, 0.60));
    let deep_col = srgb_to_linear(vec3<f32>(0.014, 0.085, 0.17));
    let body_col = mix(deep_col, shallow_col, absorb.g);

    let refl_dir = reflect(-v_dir, n_water);
    let sky_refl = eval_sky(refl_dir, sun, env_id, u.params1.w);
    let fresnel = 0.03 + 0.97 * pow(clamp(1.0 - max(dot(n_water, v_dir), 0.0), 0.0, 1.0), 5.0);
    let half_v = normalize(sun + v_dir);
    let spec = pow(max(dot(n_water, half_v), 0.0), 200.0) * 3.8 * env_sun_color(env_id, sun.y);

    // Shoreline edge foam + rapids whitewater foam driven by flow speed
    let shore_foam = (1.0 - smoothstep(0.0, 0.011 + h0 * 0.008, depth)) * (0.5 + 0.5 * h0);
    let rapid_foam = smoothstep(0.45, 0.95, speed) * smoothstep(0.42, 0.85, h0) * 0.85;
    let foam = clamp(max(shore_foam * 0.82, rapid_foam), 0.0, 1.0);

    var col = mix(body_col, sky_refl, clamp(fresnel * 0.84, 0.10, 0.90)) + spec;
    col = mix(col, srgb_to_linear(vec3<f32>(0.90, 0.95, 0.99)), foam * 0.78);
    let alpha = clamp(0.36 + (1.0 - absorb.r) * 0.56 + foam * 0.42, 0.36, 0.95);
    return vec4<f32>(aces_film(col * exposure), alpha);
}
