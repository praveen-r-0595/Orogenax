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
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> height_buf: array<f32>;
@group(0) @binding(2) var<storage, read> color_buf: array<u32>;
@group(0) @binding(3) var<storage, read> mask_buf: array<f32>;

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
    let h = sample_buf(uv, res, false);
    let world_y = h * u.params0.x;
    let world_pos = vec3<f32>(pos.x, world_y, pos.y);

    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.uv = uv;
    out.raw_h = h;
    return out;
}

@fragment
fn fs_terrain(in: VsOut) -> @location(0) vec4<f32> {
    let res = max(u32(u.params0.z), 2u);
    let eps = 1.0 / f32(res);
    let h_scale = u.params0.x;
    let mode = u32(u.params0.w);

    let hL = sample_buf(in.uv - vec2<f32>(eps, 0.0), res, false) * h_scale;
    let hR = sample_buf(in.uv + vec2<f32>(eps, 0.0), res, false) * h_scale;
    let hD = sample_buf(in.uv - vec2<f32>(0.0, eps), res, false) * h_scale;
    let hU = sample_buf(in.uv + vec2<f32>(0.0, eps), res, false) * h_scale;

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
        // Lit PBR
        let slope_rock = clamp((1.0 - n.y) * 2.4, 0.0, 0.65);
        let rock_col = vec3<f32>(0.32, 0.30, 0.29);
        let base_col = mix(albedo, rock_col, slope_rock * (1.0 - u.params1.x * 0.5));
        color = base_col * (sky_hemi * 0.72 + sun_col * ndotl * 1.1) + vec3<f32>(spec + fresnel);

        // Atmospheric distance fog
        let dist = length(u.cam_pos.xyz - in.world_pos);
        let fog_f = clamp((dist - 2.6) * 0.14, 0.0, 0.45);
        let fog_col = select(vec3<f32>(0.09, 0.09, 0.09), vec3<f32>(0.84, 0.84, 0.84), u.params1.w > 0.5);
        color = mix(color, fog_col, fog_f);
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
    let shallow = vec3<f32>(0.16, 0.58, 0.72);
    let deep = vec3<f32>(0.04, 0.22, 0.36);
    let col = mix(shallow, deep, clamp(depth * 4.5, 0.0, 1.0));
    let alpha = clamp(0.45 + depth * 2.2, 0.45, 0.85);
    return vec4<f32>(col, alpha);
}
