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
    let h = hash2_u32(ix, iy, seed) & 7u;
    let u = select(fy, fx, h < 4u);
    let v = select(fx, fy, h < 4u);
    let s1 = select(u, -u, (h & 1u) != 0u);
    let s2 = select(v, -v, (h & 2u) != 0u);
    return s1 + s2;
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
    return clamp(mix(nx0, nx1, v) * 0.5 + 0.5, 0.0, 1.0);
}

fn fbm2d(p: vec2<f32>, octaves: u32, persistence: f32, lacunarity: f32, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    var norm = 0.0;
    let oct = min(octaves, 12u);
    for (var i = 0u; i < oct; i = i + 1u) {
        sum = sum + perlin2d(p * freq, seed + i * 37u) * amp;
        norm = norm + amp;
        amp = amp * persistence;
        freq = freq * lacunarity;
    }
    return sum / max(norm, 1e-5);
}

fn ridged2d(p: vec2<f32>, octaves: u32, lacunarity: f32, gain: f32, sharpness: f32, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    var weight = 1.0;
    var norm = 0.0;
    let oct = min(octaves, 12u);
    for (var i = 0u; i < oct; i = i + 1u) {
        var n = perlin2d(p * freq, seed + i * 53u);
        var signal = 1.0 - abs(n * 2.0 - 1.0);
        signal = pow(clamp(signal, 0.0, 1.0), max(sharpness, 0.1));
        signal = signal * weight;
        weight = clamp(signal * 1.8, 0.0, 1.0);
        sum = sum + signal * amp;
        norm = norm + amp;
        amp = amp * gain;
        freq = freq * lacunarity;
    }
    return clamp(sum / max(norm, 1e-5), 0.0, 1.0);
}

fn world_uv(gid: vec2<u32>, uniforms: NodeUniforms) -> vec2<f32> {
    let res = max(f32(uniforms.u.x) - 1.0, 1.0);
    let local_uv = vec2<f32>(f32(gid.x), f32(gid.y)) / res;
    return uniforms.world.xy + local_uv * uniforms.world.zw;
}
