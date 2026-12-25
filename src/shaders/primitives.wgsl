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
    let metric = (uniforms.u.w >> 1u) & 3u;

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
            let diff = pt - f;
            var dist = length(diff);
            if (metric == 1u) {
                dist = (abs(diff.x) + abs(diff.y)) * 0.75;
            } else if (metric == 2u) {
                dist = max(abs(diff.x), abs(diff.y));
            }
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
        val = clamp(d2, 0.0, 1.0);
    } else if (mode == 2u) {
        val = clamp(d2 - d1, 0.0, 1.0);
    } else if (mode == 3u) {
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
    } else if (kind == 4u) {
        // Angular
        let delta = uv - vec2<f32>(0.5, 0.5);
        let theta = atan2(delta.y, delta.x) + angle;
        val = fract(theta / 6.2831853);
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

@compute @workgroup_size(16, 16, 1)
fn cs_noise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv0 = world_uv(gid.xy, uniforms);
    let freq0 = max(uniforms.p0.x, 0.05);
    let persistence = clamp(uniforms.p0.y, 0.05, 0.95);
    let lacunarity = max(uniforms.p0.z, 1.05);
    let aniso = max(uniforms.p0.w, 0.1);
    let cos_r = uniforms.p1.x;
    let sin_r = uniforms.p1.y;
    let offset = uniforms.p1.zw;
    let angle_rad = atan2(sin_r, cos_r);

    let centered = uv0 - vec2<f32>(0.5, 0.5) + offset;
    let rotated = vec2<f32>(
        centered.x * cos_r - centered.y * sin_r,
        centered.x * sin_r + centered.y * cos_r
    );
    let p_base = vec2<f32>(rotated.x * aniso, rotated.y) * freq0 + vec2<f32>(4.2, 7.1);

    let octaves = clamp(uniforms.u.y, 1u, 12u);
    let seed = uniforms.u.z;
    let basis = uniforms.u.w & 15u;
    let fractal = (uniforms.u.w >> 4u) & 15u;

    if (fractal == 0u) {
        out_field[gid.y * res + gid.x] = sample_basis2d(p_base, basis, angle_rad, seed);
        return;
    }

    var sum = 0.0;
    var amp = 0.5;
    var q = p_base;
    var norm = 0.0;
    var weight = 1.0;
    var deriv_acc = 0.0;

    for (var i = 0u; i < octaves; i = i + 1u) {
        let s_i = seed + i * 43u;
        let raw = sample_basis2d(q, basis, angle_rad, s_i);
        var term = raw;

        if (fractal == 2u) {
            // Ridged
            let d = raw * 2.0 - 1.0;
            let r = max(1.0 - sqrt(d * d + 0.008), 0.0);
            let sq = r * r * weight;
            weight = 1.0 - exp(-sq * 2.4);
            term = sq;
        } else if (fractal == 3u) {
            // Billow
            let d = raw * 2.0 - 1.0;
            term = sqrt(d * d + 0.008);
        } else if (fractal == 4u) {
            // Hybrid multifractal
            let h = raw * weight;
            weight = 1.0 - exp(-h * 2.0);
            term = h;
        } else if (fractal == 5u) {
            // Swiss turbulence (finite-diff slope damping)
            let eps = 0.04;
            let gx = sample_basis2d(q + vec2<f32>(eps, 0.0), basis, angle_rad, s_i) - raw;
            let gy = sample_basis2d(q + vec2<f32>(0.0, eps), basis, angle_rad, s_i) - raw;
            deriv_acc = deriv_acc + length(vec2<f32>(gx, gy)) / eps * amp;
            let damped = amp / (1.0 + 0.15 * deriv_acc);
            let d = raw * 2.0 - 1.0;
            sum = sum + max(1.0 - sqrt(d * d + 0.008), 0.0) * damped;
            norm = norm + amp;
            amp = amp * persistence;
            q = vec2<f32>(q.x * 0.8 - q.y * 0.6, q.x * 0.6 + q.y * 0.8) * lacunarity;
            continue;
        } else if (fractal == 6u) {
            // Jordan turbulence
            let eps = 0.04;
            let gx = sample_basis2d(q + vec2<f32>(eps, 0.0), basis, angle_rad, s_i) - raw;
            let gy = sample_basis2d(q + vec2<f32>(0.0, eps), basis, angle_rad, s_i) - raw;
            deriv_acc = deriv_acc + length(vec2<f32>(gx, gy)) / eps * amp * 0.6;
            let n_sq = raw * raw;
            sum = sum + (n_sq / (1.0 + 0.12 * deriv_acc)) * amp;
            norm = norm + amp;
            amp = amp * persistence;
            q = vec2<f32>(q.x * 0.8 - q.y * 0.6, q.x * 0.6 + q.y * 0.8) * lacunarity;
            continue;
        }

        sum = sum + term * amp;
        norm = norm + amp;
        amp = amp * persistence;
        q = vec2<f32>(q.x * 0.8 - q.y * 0.6, q.x * 0.6 + q.y * 0.8) * lacunarity;
    }

    out_field[gid.y * res + gid.x] = clamp(sum / max(norm, 1e-5), 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn cs_tectonic_plates(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv = world_uv(gid.xy, uniforms);
    let uplift_h = uniforms.p0.x;
    let trench_d = uniforms.p0.y;
    let ridge_w = max(uniforms.p0.z, 0.005);
    let plates = clamp(uniforms.u.y, 2u, 32u);
    let seed = uniforms.u.z;

    let warp = vec2<f32>(
        fbm2d(uv * 3.5, 3u, 0.5, 2.0, seed + 17u) - 0.5,
        fbm2d(uv * 3.5 + vec2<f32>(3.1, 1.9), 3u, 0.5, 2.0, seed + 53u) - 0.5
    ) * 0.09;
    let p = uv + warp;

    var d1 = 10.0;
    var d2 = 10.0;
    var id1 = 0u;
    var id2 = 0u;
    var vel1 = vec2<f32>(0.0, 0.0);
    var vel2 = vec2<f32>(0.0, 0.0);
    var site1 = vec2<f32>(0.5, 0.5);
    var site2 = vec2<f32>(0.5, 0.5);

    for (var i = 0u; i < plates; i = i + 1u) {
        let sx = hash_u32(seed ^ (i * 1973u + 11u));
        let sy = hash_u32(seed ^ (i * 3571u + 29u));
        let svx = hash_u32(seed ^ (i * 4999u + 7u));
        let svy = hash_u32(seed ^ (i * 6133u + 41u));
        let site = vec2<f32>(f32(sx & 0xffffu) / 65535.0, f32(sy & 0xffffu) / 65535.0);
        let vel = vec2<f32>(f32(svx & 0xffffu) / 32767.5 - 1.0, f32(svy & 0xffffu) / 32767.5 - 1.0);
        let dist = length(p - site);
        if (dist < d1) {
            d2 = d1; id2 = id1; vel2 = vel1; site2 = site1;
            d1 = dist; id1 = i; vel1 = vel; site1 = site;
        } else if (dist < d2) {
            d2 = dist; id2 = i; vel2 = vel; site2 = site;
        }
    }

    let edge_dist = (d2 - d1) * 0.5;
    let boundary_t = exp(-pow(edge_dist / ridge_w, 2.0));
    let axis = normalize(site2 - site1 + vec2<f32>(1e-5, 0.0));
    let convergence = dot(vel1 - vel2, axis);

    let plate_base = 0.25 + 0.35 * (f32(hash_u32(seed ^ (id1 * 8191u)) & 0xffffu) / 65535.0);
    let fold = 0.75 + 0.35 * ridged2d(uv * 8.0, 4u, 2.0, 0.5, 1.4, seed + 99u);
    let uplift = max(convergence, 0.0) * boundary_t * uplift_h * fold;
    let subduction = max(-convergence, 0.0) * boundary_t * trench_d;
    let relief = (fbm2d(uv * 5.0, 4u, 0.5, 2.0, seed + 131u) - 0.5) * 0.14;

    out_field[gid.y * res + gid.x] = clamp(plate_base + uplift - subduction + relief, 0.0, 1.5);
}

@compute @workgroup_size(16, 16, 1)
fn cs_geo_primitive(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = uniforms.u.x;
    if (gid.x >= res || gid.y >= res) { return; }
    let uv = world_uv(gid.xy, uniforms);
    let kind = uniforms.u.y;
    let seed = uniforms.u.z;

    let freq = max(uniforms.p0.x, 0.25);
    let amp = uniforms.p0.y;
    let sharp = max(uniforms.p0.z, 0.1);
    let asym = clamp(uniforms.p0.w, 0.0, 1.0);
    let detail = uniforms.p1.x;
    let ang = radians(uniforms.p1.y);
    let c = cos(ang);
    let s = sin(ang);
    let d_uv = uv - vec2<f32>(0.5, 0.5);
    let rot = vec2<f32>(d_uv.x * c - d_uv.y * s, d_uv.x * s + d_uv.y * c);

    var val = 0.0;
    if (kind == 0u) {
        // MountainRange
        let spine = exp(-pow(abs(rot.y + (fbm2d(uv * 2.5, 3u, 0.5, 2.0, seed) - 0.5) * 0.22) * (2.5 + asym * 2.0), 1.4));
        let ridge = ridged2d(uv * freq * 1.4, 5u, 2.05, 0.52, 1.0 + sharp, seed + 17u);
        val = spine * (0.35 + 0.85 * ridge) * amp;
    } else if (kind == 1u) {
        // Volcano (cone + caldera + radial gullies)
        let r = length(d_uv) * 2.0 + (fbm2d(uv * 5.0, 3u, 0.5, 2.0, seed) - 0.5) * 0.08;
        let cone = pow(clamp(1.0 - r * 0.9, 0.0, 1.0), 1.25);
        let caldera_r = 0.16;
        let rim = exp(-pow((r - caldera_r) / 0.055, 2.0)) * 0.35;
        let hole = select(0.0, 0.42 * (1.0 - r / caldera_r), r < caldera_r);
        let ang_radial = atan2(d_uv.y, d_uv.x);
        let gullies = abs(sin(ang_radial * 11.0 + fbm2d(uv * 4.0, 3u, 0.5, 2.0, seed + 31u) * 2.5)) * 0.08 * detail * cone;
        val = clamp(cone * 0.85 + rim - hole - gullies, 0.0, 1.4) * amp;
    } else if (kind == 2u) {
        // Canyon (meandering river gorge + stepped strata walls)
        let meander = (fbm2d(vec2<f32>(rot.y * 2.2, 0.5), 3u, 0.5, 2.0, seed + 5u) - 0.5) * 0.35;
        let dist = abs(rot.x - meander);
        let wall = smoothstep(0.04, 0.38, dist);
        let steps = (floor(wall * 7.0) + pow(fract(wall * 7.0), 1.0 + sharp * 3.0)) / 7.0;
        let tex = fbm2d(uv * freq * 2.0, 4u, 0.5, 2.0, seed + 41u) * 0.15 * detail;
        val = (mix(wall, steps, 0.55) * 0.85 + tex) * amp;
    } else if (kind == 3u) {
        // Mesa (flat caprock + steep scarp + talus skirt)
        let j = (fbm2d(uv * freq * 1.5, 4u, 0.5, 2.0, seed) - 0.5) * 0.18;
        let r = length(d_uv) * 2.0 + j;
        let cap = 1.0 - smoothstep(0.32, 0.32 + max(0.08 / sharp, 0.02), r);
        let skirt = clamp((0.85 - r) * 0.45, 0.0, 0.35);
        val = max(cap * 0.9, skirt) * amp;
    } else if (kind == 4u) {
        // Island (warped archipelago coastline + underwater shelf)
        let w = (fbm2d(uv * freq, 4u, 0.52, 2.0, seed) - 0.5) * 0.32;
        let r = length(d_uv) * 2.0 + w;
        let land = clamp((1.0 - r) * 1.15, 0.0, 1.0);
        let shelf = pow(land, 0.65 + sharp * 0.7) * (0.65 + 0.35 * ridged2d(uv * freq * 1.6, 4u, 2.0, 0.5, 1.3, seed + 19u));
        val = shelf * amp;
    } else if (kind == 5u) {
        // SandDunes (asymmetric windward / steep leeward crests)
        let warp = (fbm2d(uv * freq * 0.6, 3u, 0.5, 2.0, seed) - 0.5) * 0.65;
        let phase = rot.x * freq * 3.2 + warp;
        let ph = fract(phase);
        let lee = clamp(0.65 + asym * 0.25, 0.55, 0.92);
        let profile = select((1.0 - ph) / max(1.0 - lee, 0.05), ph / lee, ph < lee);
        val = pow(profile, 0.75 + sharp * 0.4) * (0.7 + 0.3 * fbm2d(uv * 2.5, 3u, 0.5, 2.0, seed + 11u)) * amp;
    } else if (kind == 6u) {
        // FaultEscarpment (tilted seismic fault block)
        let fault_shift = (fbm2d(vec2<f32>(rot.y * 3.0, 1.3), 3u, 0.5, 2.0, seed) - 0.5) * 0.12;
        let side = rot.x + fault_shift;
        let step = smoothstep(-0.08 / sharp, 0.08 / sharp, side);
        let tilt = clamp(0.5 - side * (0.4 + asym * 0.5), 0.1, 1.0);
        let detail_n = ridged2d(uv * freq * 1.8, 4u, 2.0, 0.5, 1.4, seed + 23u) * 0.2 * detail;
        val = clamp(step * 0.55 * tilt + step * detail_n + (1.0 - step) * 0.15, 0.0, 1.4) * amp;
    } else if (kind == 7u) {
        // FoldedRidges (anticline/syncline strata wave folds)
        let bend = (fbm2d(uv * freq * 0.5, 3u, 0.5, 2.0, seed) - 0.5) * 1.4;
        let w = abs(sin((rot.x * freq * 2.8 + bend) * 3.14159));
        let strata = pow(w, sharp);
        let mod_h = fbm2d(uv * freq, 4u, 0.5, 2.0, seed + 51u);
        val = clamp(strata * (0.5 + 0.5 * mod_h), 0.0, 1.4) * amp;
    } else if (kind == 8u) {
        // Badlands (dense sharp eroded gullies + flat cap tables)
        let mesa_band = smoothstep(0.32, 0.65, fbm2d(uv * freq * 0.8, 3u, 0.5, 2.0, seed));
        let gullies = ridged2d(uv * freq * 2.6, 5u, 2.1, 0.54, 1.4 + sharp * 0.6, seed + 77u);
        val = clamp(mix(gullies * 0.65, 0.85, mesa_band * (1.0 - gullies * 0.5)), 0.0, 1.4) * amp;
    } else {
        // GlacialValley (U-shaped trough + headwall cirque)
        let bend = (fbm2d(vec2<f32>(rot.y * 1.8, 0.3), 3u, 0.5, 2.0, seed) - 0.5) * 0.18;
        let u_dist = abs(rot.x - bend);
        let u_trough = pow(clamp(u_dist * 3.2, 0.0, 1.0), 2.2);
        let headwall = smoothstep(0.2, 0.45, -rot.y);
        let valley = max(u_trough, headwall * 0.85);
        let walls = ridged2d(uv * freq * 1.5, 4u, 2.0, 0.5, 1.4, seed + 61u) * 0.35 * detail;
        val = clamp(valley * (0.65 + walls), 0.0, 1.4) * amp;
    }
    out_field[gid.y * res + gid.x] = clamp(val, 0.0, 1.5);
}
