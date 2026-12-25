struct NodeUniforms {
    u: vec4<u32>,
    world: vec4<f32>,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    stops_color: array<vec4<f32>, 8>,
    stops_pos: array<vec4<f32>, 2>,
};

fn hash_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = ((x >> 16u) ^ x) * 0x45d9f3bu;
    x = (x >> 16u) ^ x;
    return x;
}

fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    let ux = bitcast<u32>(ix) * 374761393u;
    let uy = bitcast<u32>(iy) * 668265263u;
    return hash_u32(ux ^ uy ^ (seed * 1442695041u));
}

fn hash2_f32(ix: i32, iy: i32, seed: u32) -> f32 {
    return f32(hash2_u32(ix, iy, seed) & 0x00ffffffu) / f32(0x01000000u);
}

fn grad2(ix: i32, iy: i32, fx: f32, fy: f32, seed: u32) -> f32 {
    let h = hash2_u32(ix, iy, seed) & 15u;
    let ang = f32(h) * 0.3926990817; // 2*PI / 16
    return cos(ang) * fx + sin(ang) * fy;
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn perlin2d(p: vec2<f32>, seed: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = fade(f.x);
    let v = fade(f.y);

    let n00 = grad2(i.x, i.y, f.x, f.y, seed);
    let n10 = grad2(i.x + 1, i.y, f.x - 1.0, f.y, seed);
    let n01 = grad2(i.x, i.y + 1, f.x, f.y - 1.0, seed);
    let n11 = grad2(i.x + 1, i.y + 1, f.x - 1.0, f.y - 1.0, seed);

    let nx0 = mix(n00, n10, u);
    let nx1 = mix(n01, n11, u);
    return clamp(mix(nx0, nx1, v) * 0.70710678 + 0.5, 0.0, 1.0);
}

fn fbm2d(p: vec2<f32>, octaves: u32, persistence: f32, lacunarity: f32, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = p;
    var norm = 0.0;
    let oct = min(octaves, 12u);
    for (var i = 0u; i < oct; i = i + 1u) {
        sum = sum + perlin2d(q, seed + i * 37u) * amp;
        norm = norm + amp;
        amp = amp * persistence;
        q = vec2<f32>(q.x * 0.8 - q.y * 0.6, q.x * 0.6 + q.y * 0.8) * lacunarity;
    }
    return sum / max(norm, 1e-5);
}

fn ridged2d(p: vec2<f32>, octaves: u32, lacunarity: f32, gain: f32, sharpness: f32, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var q = p;
    var weight = 1.0;
    var norm = 0.0;
    let oct = min(octaves, 12u);
    for (var i = 0u; i < oct; i = i + 1u) {
        let n = perlin2d(q, seed + i * 53u);
        let d = n * 2.0 - 1.0;
        var signal = max(1.0 - sqrt(d * d + 0.008), 0.0);
        signal = pow(clamp(signal, 0.0, 1.0), max(sharpness, 0.1)) * weight;
        weight = 1.0 - exp(-signal * 2.4);
        sum = sum + signal * amp;
        norm = norm + amp;
        amp = amp * gain;
        q = vec2<f32>(q.x * 0.8 - q.y * 0.6, q.x * 0.6 + q.y * 0.8) * lacunarity;
    }
    return clamp(sum / max(norm, 1e-5), 0.0, 1.0);
}

fn value2d(p: vec2<f32>, seed: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = fade(f.x);
    let v = fade(f.y);
    let a = hash2_f32(i.x, i.y, seed);
    let b = hash2_f32(i.x + 1, i.y, seed);
    let c = hash2_f32(i.x, i.y + 1, seed);
    let d = hash2_f32(i.x + 1, i.y + 1, seed);
    return mix(mix(a, b, u), mix(c, d, u), v);
}

fn simplex2d(p: vec2<f32>, seed: u32) -> f32 {
    let f2 = 0.36602540378;
    let g2 = 0.21132486540;
    let s = (p.x + p.y) * f2;
    let i = floor(p + vec2<f32>(s, s));
    let t = (i.x + i.y) * g2;
    let x0 = p - (i - vec2<f32>(t, t));
    let i1 = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), x0.x > x0.y);
    let x1 = x0 - i1 + vec2<f32>(g2, g2);
    let x2 = x0 - vec2<f32>(1.0, 1.0) + vec2<f32>(2.0 * g2, 2.0 * g2);
    let ii = vec2<i32>(i);
    var n = 0.0;
    let t0 = 0.5 - dot(x0, x0);
    if (t0 > 0.0) {
        let t02 = t0 * t0;
        n = n + t02 * t02 * grad2(ii.x, ii.y, x0.x, x0.y, seed);
    }
    let t1 = 0.5 - dot(x1, x1);
    if (t1 > 0.0) {
        let t12 = t1 * t1;
        n = n + t12 * t12 * grad2(ii.x + i32(i1.x), ii.y + i32(i1.y), x1.x, x1.y, seed);
    }
    let t2 = 0.5 - dot(x2, x2);
    if (t2 > 0.0) {
        let t22 = t2 * t2;
        n = n + t22 * t22 * grad2(ii.x + 1, ii.y + 1, x2.x, x2.y, seed);
    }
    return clamp(n * 35.0 * 0.5 + 0.5, 0.0, 1.0);
}

fn worley2d(p: vec2<f32>, seed: u32) -> f32 {
    let cell = vec2<i32>(floor(p));
    let f = fract(p);
    var d1 = 8.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let nc = cell + vec2<i32>(dx, dy);
            let pt = vec2<f32>(
                f32(dx) + hash2_f32(nc.x, nc.y, seed),
                f32(dy) + hash2_f32(nc.x, nc.y, seed + 131u)
            );
            d1 = min(d1, length(pt - f));
        }
    }
    return clamp(d1, 0.0, 1.0);
}

fn gabor2d(p: vec2<f32>, angle_rad: f32, seed: u32) -> f32 {
    let cell = vec2<i32>(floor(p));
    let f = fract(p);
    let dir = vec2<f32>(cos(angle_rad), sin(angle_rad));
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let nc = cell + vec2<i32>(dx, dy);
            let center = vec2<f32>(
                f32(dx) + hash2_f32(nc.x, nc.y, seed),
                f32(dy) + hash2_f32(nc.x, nc.y, seed + 79u)
            );
            let d = f - center;
            let gauss = exp(-3.5 * dot(d, d));
            let phase = (hash2_f32(nc.x, nc.y, seed + 211u) - 0.5) * 6.2831853;
            sum = sum + gauss * cos(dot(d, dir) * 12.0 + phase);
        }
    }
    return clamp(sum * 0.4 + 0.5, 0.0, 1.0);
}

fn curl2d(p: vec2<f32>, seed: u32) -> vec2<f32> {
    let eps = 0.01;
    let n1 = perlin2d(p + vec2<f32>(0.0, eps), seed);
    let n2 = perlin2d(p - vec2<f32>(0.0, eps), seed);
    let n3 = perlin2d(p + vec2<f32>(eps, 0.0), seed);
    let n4 = perlin2d(p - vec2<f32>(eps, 0.0), seed);
    let dndy = (n1 - n2) / (2.0 * eps);
    let dndx = (n3 - n4) / (2.0 * eps);
    return vec2<f32>(dndy, -dndx);
}

fn sample_basis2d(p: vec2<f32>, basis: u32, angle_rad: f32, seed: u32) -> f32 {
    if (basis == 1u) {
        return simplex2d(p, seed);
    } else if (basis == 2u) {
        return value2d(p, seed);
    } else if (basis == 3u) {
        return worley2d(p, seed);
    } else if (basis == 4u) {
        return gabor2d(p, angle_rad, seed);
    } else if (basis == 5u) {
        let c = curl2d(p, seed);
        return clamp(length(c) * 0.28, 0.0, 1.0);
    }
    return perlin2d(p, seed);
}

fn world_uv(gid: vec2<u32>, uniforms: NodeUniforms) -> vec2<f32> {
    let res = max(f32(uniforms.u.x) - 1.0, 1.0);
    let local_uv = vec2<f32>(f32(gid.x), f32(gid.y)) / res;
    return uniforms.world.xy + local_uv * uniforms.world.zw;
}
