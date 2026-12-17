@group(0) @binding(0) var<uniform> uniforms: NodeUniforms;
@group(0) @binding(1) var<storage, read_write> out_field: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_perlin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv = world_uv(gid.xy, uniforms);
    let scale = uniforms.p0.x;
    let persistence = uniforms.p0.y;
    let lacunarity = uniforms.p0.z;
    let offset = uniforms.p1.xy;
    let octaves = uniforms.u.y;
    let seed = uniforms.u.z;
    let val = fbm2d((uv + offset) * scale, octaves, persistence, lacunarity, seed);
    out_field[gid.y * res + gid.x] = val;
}

@compute @workgroup_size(16, 16, 1)
fn cs_ridged(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv = world_uv(gid.xy, uniforms);
    let scale = uniforms.p0.x;
    let lacunarity = uniforms.p0.y;
    let gain = uniforms.p0.z;
    let sharpness = uniforms.p0.w;
    let val = ridged2d(uv * scale, uniforms.u.y, lacunarity, gain, sharpness, uniforms.u.z);
    out_field[gid.y * res + gid.x] = val;
}

@compute @workgroup_size(16, 16, 1)
fn cs_voronoi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv = world_uv(gid.xy, uniforms) * uniforms.p0.x;
    let jitter = uniforms.p0.y;
    let mode = uniforms.u.y;
    let seed = uniforms.u.z;
    let invert = (uniforms.u.w & 1u) != 0u;

    let cell = vec2<i32>(floor(uv));
    let f = fract(uv);

    var d1 = 8.0;
    var d2 = 8.0;
    var smooth_acc = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let nc = cell + vec2<i32>(dx, dy);
            let rx = hash2_f32(nc.x, nc.y, seed) - 0.5;
            let ry = hash2_f32(nc.x, nc.y, seed + 131u) - 0.5;
            let pt = vec2<f32>(f32(dx) + 0.5 + rx * jitter, f32(dy) + 0.5 + ry * jitter);
            let dist = length(pt - f);
            if (dist < d1) {
                d2 = d1;
                d1 = dist;
            } else if (dist < d2) {
                d2 = dist;
            }
            smooth_acc = smooth_acc + exp(-8.0 * dist);
        }
    }

    var val = d1;
    if (mode == 1u) {
        val = clamp(d2 - d1, 0.0, 1.0);
    } else if (mode == 2u) {
        val = clamp(-log(max(smooth_acc, 1e-6)) / 8.0, 0.0, 1.0);
    } else {
        val = clamp(d1, 0.0, 1.0);
    }
    if (invert) {
        val = 1.0 - val;
    }
    out_field[gid.y * res + gid.x] = val;
}

@compute @workgroup_size(16, 16, 1)
fn cs_mountain(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv = world_uv(gid.xy, uniforms);
    let scale = uniforms.p0.x;
    let height = uniforms.p0.y;
    let ridge_strength = uniforms.p0.z;
    let falloff = uniforms.p0.w;
    let seed = uniforms.u.z;

    let d = length(uv - vec2<f32>(0.5, 0.5));
    let mask = pow(clamp(1.0 - d * falloff, 0.0, 1.0), 1.35);
    let base_fbm = fbm2d(uv * scale, 5u, 0.52, 2.05, seed);
    let ridge = ridged2d(uv * scale * 1.15, 5u, 2.1, 0.52, 1.6, seed + 19u);
    let combined = mix(base_fbm, ridge, clamp(ridge_strength, 0.0, 1.0));
    let val = clamp(combined * mask * height * 1.25, 0.0, 1.5);
    out_field[gid.y * res + gid.x] = val;
}

@compute @workgroup_size(16, 16, 1)
fn cs_crater(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv = world_uv(gid.xy, uniforms);
    let radius = max(uniforms.p0.x, 0.05);
    let rim_height = uniforms.p0.y;
    let rim_width = max(uniforms.p0.z, 0.02);
    let floor_depth = uniforms.p0.w;
    let breakup = uniforms.p1.x;
    let seed = uniforms.u.z;

    let delta = uv - vec2<f32>(0.5, 0.5);
    let warp_n = (fbm2d(uv * 5.5, 4u, 0.5, 2.0, seed) - 0.5) * breakup * 0.14;
    let d = length(delta) + warp_n;

    let rim_r = radius * 0.65;
    let rim = exp(-pow((d - rim_r) / rim_width, 2.0)) * rim_height;
    let bowl = select(0.0, -floor_depth * (1.0 - pow(d / max(rim_r, 1e-4), 1.8)), d < rim_r);
    let skirt = clamp(1.0 - d * 1.45, 0.0, 1.0) * 0.42;
    let detail = (fbm2d(uv * 9.0, 4u, 0.5, 2.1, seed + 77u) - 0.45) * breakup * 0.25;

    out_field[gid.y * res + gid.x] = clamp(skirt + rim + bowl + detail, 0.0, 1.5);
}

@compute @workgroup_size(16, 16, 1)
fn cs_gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv = world_uv(gid.xy, uniforms);
    let kind = uniforms.u.y;
    let angle = radians(uniforms.p0.x);
    let falloff = max(uniforms.p0.y, 0.1);
    let invert = (uniforms.u.w & 1u) != 0u;

    var val = 0.0;
    if (kind == 0u) {
        // Linear
        let dir = vec2<f32>(cos(angle), sin(angle));
        val = clamp(dot(uv - vec2<f32>(0.5, 0.5), dir) + 0.5, 0.0, 1.0);
    } else if (kind == 1u) {
        // Radial
        let d = length(uv - vec2<f32>(0.5, 0.5)) * 2.0;
        val = clamp(1.0 - d, 0.0, 1.0);
        val = val * val * (3.0 - 2.0 * val);
    } else if (kind == 2u) {
        // Cone
        let d = length(uv - vec2<f32>(0.5, 0.5)) * 2.0;
        val = clamp(1.0 - d, 0.0, 1.0);
    } else {
        // Plateau
        let d = length(uv - vec2<f32>(0.5, 0.5)) * 2.0;
        val = clamp((1.0 - d) * 2.2, 0.0, 1.0);
        val = smoothstep(0.0, 1.0, val);
    }

    val = pow(clamp(val, 0.0, 1.0), falloff);
    if (invert) {
        val = 1.0 - val;
    }
    out_field[gid.y * res + gid.x] = val;
}
