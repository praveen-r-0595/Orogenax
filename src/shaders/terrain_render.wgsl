struct RenderUniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    // [height_scale, water_level, field_res, shading_mode (0=PBR,1=Clay,2=Mask,3=Normals)]
    params0: vec4<f32>,
    // [has_color, contours_on, is_mask_preview, 0]
    params1: vec4<f32>,
    // [u, v, radius, active]
    brush: vec4<f32>,
    // [split_x, active, viewport_w, 0]
    compare: vec4<f32>,
    // [tiling_scale, triplanar_angle_deg, height_contrast, 0]
    pbr: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> height_buf: array<f32>;
@group(0) @binding(2) var<storage, read> color_buf: array<u32>;
@group(0) @binding(3) var<storage, read> mask_buf: array<f32>;
@group(0) @binding(4) var<storage, read> compare_height_buf: array<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) raw_h: f32,
};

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

fn heatmap(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    if (t < 0.35) {
        let u0 = t / 0.35;
        return mix(vec3<f32>(0.06, 0.10, 0.24), vec3<f32>(0.13, 0.67, 0.87), u0);
    } else if (t < 0.72) {
        let u0 = (t - 0.35) / 0.37;
        return mix(vec3<f32>(0.13, 0.67, 0.87), vec3<f32>(0.96, 0.73, 0.18), u0);
    } else {
        let u0 = (t - 0.72) / 0.28;
        return mix(vec3<f32>(0.96, 0.73, 0.18), vec3<f32>(0.98, 0.32, 0.42), u0);
    }
}

@vertex
fn vs_terrain(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>) -> VsOut {
    let res = max(u32(u.params0.z), 2u);
    var h = sample_buf(uv, res, false);
    if (u.compare.y > 0.5) {
        let tmp_clip = u.view_proj * vec4<f32>(pos.x, h * u.params0.x, pos.y, 1.0);
        let sx = (tmp_clip.x / max(tmp_clip.w, 1e-4)) * 0.5 + 0.5;
        if (sx < u.compare.x) {
            h = sample_compare(uv, res);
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

fn hash2_pbr(p: vec2<i32>) -> f32 {
    let n = sin(f32(p.x) * 127.1 + f32(p.y) * 311.7) * 43758.5453;
    return fract(n);
}

fn vnoise2(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    return mix(
        mix(hash2_pbr(i), hash2_pbr(i + vec2<i32>(1, 0)), u.x),
        mix(hash2_pbr(i + vec2<i32>(0, 1)), hash2_pbr(i + vec2<i32>(1, 1)), u.x),
        u.y
    );
}

fn triplanar_rock(world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let bw = pow(abs(n), vec3<f32>(4.0));
    let w = bw / max(bw.x + bw.y + bw.z, 1e-4);
    let nx = vnoise2(world_pos.yz * 14.0) * 0.6 + vnoise2(world_pos.yz * 37.0) * 0.4;
    let ny = vnoise2(world_pos.xz * 14.0) * 0.6 + vnoise2(world_pos.xz * 37.0) * 0.4;
    let nz = vnoise2(world_pos.xy * 14.0) * 0.6 + vnoise2(world_pos.xy * 37.0) * 0.4;
    let grain = nx * w.x + ny * w.y + nz * w.z;
    let strata = sin(world_pos.y * 42.0 + grain * 3.5) * 0.06;
    return clamp(vec3<f32>(0.27, 0.25, 0.24) + vec3<f32>(grain * 0.16 + strata), vec3<f32>(0.12), vec3<f32>(0.55));
}

fn compute_sun_shadow(uv: vec2<f32>, raw_h: f32, sun: vec3<f32>, h_scale: f32, res: u32) -> f32 {
    if (u.compare.w < 0.5 || sun.y <= 0.05) {
        return 1.0;
    }
    let dir_xz = normalize(vec2<f32>(sun.x, sun.z) + vec2<f32>(1e-5, 0.0));
    let step_uv = dir_xz * 0.012;
    let dy_per_step = (sun.y / max(length(sun.xz), 0.1)) * 0.024 / max(h_scale, 0.15);
    var cur_uv = uv;
    var cur_h = raw_h;
    var occ = 0.0;
    for (var i = 1; i <= 14; i = i + 1) {
        cur_uv = cur_uv + step_uv;
        cur_h = cur_h + dy_per_step;
        if (cur_uv.x < 0.0 || cur_uv.x > 1.0 || cur_uv.y < 0.0 || cur_uv.y > 1.0) {
            break;
        }
        let sample_h = sample_buf(cur_uv, res, false);
        let diff = sample_h - cur_h;
        if (diff > 0.004) {
            occ = max(occ, clamp(diff * 16.0, 0.0, 0.68));
        }
    }
    return 1.0 - occ;
}

@fragment
fn fs_terrain(in: VsOut) -> @location(0) vec4<f32> {
    let res = max(u32(u.params0.z), 2u);
    let eps = 1.0 / f32(res);
    let h_scale = u.params0.x;
    let mode = u32(u.params0.w);
    if (u.cam_pos.w > 0.5 && mode != 2u && u.params1.z < 0.5) {
        if (sample_buf(in.uv, res, true) > 0.5) {
            discard;
        }
    }
    let screen_u = in.clip_pos.x / max(u.compare.z, 1.0);
    let use_compare = (u.compare.y > 0.5) && (screen_u < u.compare.x);

    var hL = sample_buf(in.uv - vec2<f32>(eps, 0.0), res, false) * h_scale;
    var hR = sample_buf(in.uv + vec2<f32>(eps, 0.0), res, false) * h_scale;
    var hD = sample_buf(in.uv - vec2<f32>(0.0, eps), res, false) * h_scale;
    var hU = sample_buf(in.uv + vec2<f32>(0.0, eps), res, false) * h_scale;
    if (use_compare) {
        hL = sample_compare(in.uv - vec2<f32>(eps, 0.0), res) * h_scale;
        hR = sample_compare(in.uv + vec2<f32>(eps, 0.0), res) * h_scale;
        hD = sample_compare(in.uv - vec2<f32>(0.0, eps), res) * h_scale;
        hU = sample_compare(in.uv + vec2<f32>(0.0, eps), res) * h_scale;
    }

    let dx_world = 4.0 * eps;
    let n = normalize(vec3<f32>((hL - hR) / dx_world, 1.0, (hD - hU) / dx_world));

    let sun = normalize(u.sun_dir.xyz);
    let view_dir = normalize(u.cam_pos.xyz - in.world_pos);
    let ndotl = max(dot(n, sun), 0.0);
    let half_v = normalize(sun + view_dir);
    let spec = pow(max(dot(n, half_v), 0.0), 42.0) * 0.12;
    let fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 4.0) * 0.12;

    let sky_hemi = mix(vec3<f32>(0.16, 0.16, 0.16), vec3<f32>(0.46, 0.47, 0.49), n.y * 0.5 + 0.5);
    let sun_col = vec3<f32>(1.05, 0.98, 0.88);

    var albedo = vec3<f32>(0.55, 0.53, 0.50);
    if (u.params1.x > 0.5) {
        albedo = sample_color_bilinear(in.uv, res);
    }

    var color = vec3<f32>(0.0);
    if (mode == 3u) {
        // Normals
        color = n * 0.5 + vec3<f32>(0.5);
    } else if (mode == 4u) {
        // Macro Albedo (flat-lit inspection of macro colors)
        color = albedo * (0.78 + 0.22 * ndotl);
    } else if (mode == 5u) {
        // Wireframe (anti-aliased screen-space wireframe grid)
        let grid_uv = in.uv * 128.0;
        let d = abs(fract(grid_uv - 0.5) - 0.5) / max(fwidth(grid_uv), vec2<f32>(1e-4));
        let wire = 1.0 - min(min(d.x, d.y), 1.0);
        let fill = vec3<f32>(0.14, 0.15, 0.17) * (0.55 + 0.45 * ndotl);
        color = mix(fill, vec3<f32>(0.82, 0.86, 0.92), wire * 0.85);
    } else if (mode == 6u) {
        // 2D Top-Down Cartographic Map
        let hillshade = 0.45 + 0.55 * ndotl;
        let h_steps = in.raw_h * 24.0;
        let fw = max(fwidth(h_steps), 1e-4);
        let c_line = 1.0 - smoothstep(0.0, 1.35, abs(fract(h_steps - 0.5) - 0.5) / fw);
        color = mix(albedo * hillshade, vec3<f32>(0.07, 0.09, 0.12), c_line * 0.55);
    } else if (mode == 2u || u.params1.z > 0.5) {
        // Mask Heatmap
        let m_val = sample_buf(in.uv, res, true);
        let hm = heatmap(m_val);
        color = hm * (sky_hemi * 0.65 + sun_col * ndotl * 0.85);
    } else if (mode == 1u) {
        // Clay
        let clay = vec3<f32>(0.72, 0.69, 0.65);
        color = clay * (sky_hemi * 0.65 + sun_col * ndotl * 0.95) + vec3<f32>(spec * 0.4);
    } else {
        // Lit PBR with anti-tiling breakup + triplanar cliff projection driven by PBR slot LookDev
        let tile = max(u.pbr.x, 0.2);
        let cliff_cos = cos(radians(clamp(u.pbr.y, 5.0, 80.0)));
        let h_contrast = clamp(u.pbr.z, 0.05, 1.0);
        let anti_tile = (vnoise2(in.uv * 17.0 * tile) * 0.6 + vnoise2(in.uv * 43.0 * tile) * 0.4) - 0.5;
        let tinted_albedo = clamp(albedo * (1.0 + anti_tile * 0.12), vec3<f32>(0.0), vec3<f32>(1.0));
        let slope_rock = clamp((cliff_cos - n.y) * 4.5, 0.0, 0.9);
        let rock_col = triplanar_rock(in.world_pos * tile, n);
        let edge_lo = 0.5 - h_contrast * 0.35;
        let edge_hi = 0.5 + h_contrast * 0.35;
        let h_blend = smoothstep(edge_lo, edge_hi, slope_rock + anti_tile * 0.18);
        let sun_shadow = compute_sun_shadow(in.uv, in.raw_h, sun, h_scale, res);
        let base_col = mix(tinted_albedo, rock_col, h_blend * (1.0 - u.params1.x * 0.35));
        color = base_col * (sky_hemi * 0.72 + sun_col * ndotl * sun_shadow * 1.15)
            + vec3<f32>((spec + fresnel) * sun_shadow);

        // Procedural sky horizon gradient & height/distance atmospheric fog
        let dist = length(u.cam_pos.xyz - in.world_pos);
        let elev_atten = clamp(1.0 - in.raw_h * 0.6, 0.25, 1.0);
        let fog_f = clamp((dist - 2.4) * 0.14 * elev_atten, 0.0, 0.48);
        let sky_horizon = select(vec3<f32>(0.12, 0.14, 0.18), vec3<f32>(0.76, 0.82, 0.90), u.params1.w > 0.5);
        let sun_glow = pow(max(dot(view_dir, -sun), 0.0), 8.0) * 0.16;
        let fog_col = sky_horizon + sun_col * sun_glow;
        color = mix(color, fog_col, fog_f);
    }

    // Tile Grid & Seam Boundary Inspector
    if (u.pbr.w > 0.5) {
        let t_uv = in.uv * u.pbr.w;
        let d_seam = abs(fract(t_uv - 0.5) - 0.5) / max(fwidth(t_uv), vec2<f32>(1e-4));
        let seam_line = 1.0 - min(min(d_seam.x, d_seam.y), 1.0);
        color = mix(color, vec3<f32>(0.96, 0.68, 0.18), seam_line * 0.85);
    }

    // Walkability Slope Heatmap Overlay (green <= max_deg, amber <= +13 deg, red > +13 deg)
    if (u.sun_dir.w > 0.5) {
        let slope_deg = degrees(acos(clamp(n.y, 0.0, 1.0)));
        let max_walk = u.sun_dir.w;
        let walk_col = select(
            select(vec3<f32>(0.90, 0.22, 0.20), vec3<f32>(0.95, 0.72, 0.16), slope_deg <= max_walk + 13.0),
            vec3<f32>(0.18, 0.80, 0.36),
            slope_deg <= max_walk,
        );
        color = mix(color, walk_col, 0.48);
    }

    // Topographic contour lines
    if (u.params1.y > 0.5) {
        let h_steps = in.raw_h * 20.0;
        let fw = max(fwidth(h_steps), 1e-4);
        let dist_line = abs(fract(h_steps - 0.5) - 0.5) / fw;
        let line_alpha = 1.0 - smoothstep(0.0, 1.35, dist_line);
        color = mix(color, vec3<f32>(0.04, 0.06, 0.09), line_alpha * 0.58);
    }

    // 3D Brush ring cursor
    if (u.brush.w > 0.5) {
        let d = length(in.uv - u.brush.xy);
        let ring_w = max(u.brush.z * 0.06, 0.0025);
        let ring = 1.0 - smoothstep(0.0, ring_w, abs(d - u.brush.z));
        let fill = select(0.0, 0.10, d < u.brush.z);
        color = mix(color, vec3<f32>(0.15, 0.88, 0.98), clamp(ring * 0.9 + fill, 0.0, 1.0));
    }

    // Compare A/B split-screen divider line
    if (u.compare.y > 0.5) {
        let px_dist = abs(screen_u - u.compare.x) * max(u.compare.z, 1.0);
        if (px_dist < 1.5) {
            color = vec3<f32>(0.98, 0.82, 0.25);
        }
    }

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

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
    let terrain_h = sample_buf(in.uv, res, false);
    let depth = max(u.params0.y - terrain_h, 0.0);
    if (terrain_h > u.params0.y + 0.002) {
        discard;
    }
    let shallow = vec3<f32>(0.16, 0.62, 0.72);
    let deep = vec3<f32>(0.03, 0.18, 0.34);
    let v_dir = normalize(u.cam_pos.xyz - in.world_pos);
    let fresnel = pow(clamp(1.0 - abs(v_dir.y), 0.0, 1.0), 4.0);
    let sky_refl = select(vec3<f32>(0.24, 0.34, 0.46), vec3<f32>(0.76, 0.84, 0.92), u.params1.w > 0.5);
    var col = mix(shallow, deep, clamp(depth * 5.0, 0.0, 1.0));
    col = mix(col, sky_refl, fresnel * 0.65);
    let foam = 1.0 - smoothstep(0.0, 0.022, depth);
    col = mix(col, vec3<f32>(0.88, 0.94, 0.98), foam * 0.75);
    let alpha = clamp(0.42 + depth * 2.4 + foam * 0.35, 0.42, 0.90);
    return vec4<f32>(col, alpha);
}
