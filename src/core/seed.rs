pub const DEFAULT_WORLD_SEED: u64 = 0x4F52_4F47_454E_4158;

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub fn derive_node_seed(world_seed: u64, scope: u64, node_id: u64, local_seed: u32) -> u64 {
    let mut h = splitmix64(world_seed);
    h = splitmix64(h ^ scope);
    h = splitmix64(h ^ node_id);
    splitmix64(h ^ (local_seed as u64))
}

#[inline]
pub fn derive_node_seed_u32(world_seed: u64, scope: u64, node_id: u64, local_seed: u32) -> u32 {
    let h = derive_node_seed(world_seed, scope, node_id, local_seed);
    (h ^ (h >> 32)) as u32
}

#[inline]
pub fn coord_hash_u64(seed: u64, x_mm: i64, z_mm: i64) -> u64 {
    let hx = splitmix64(x_mm as u64);
    let hz = splitmix64((z_mm as u64).rotate_left(31));
    splitmix64(seed ^ hx ^ hz)
}

#[derive(Clone, Copy, Debug)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.state)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}
