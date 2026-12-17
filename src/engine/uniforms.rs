use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct NodeUniforms {
    /// [resolution, param_u0 (mode/octaves/steps), param_u1 (seed/iters), flags (invert/normalize/tile/y_flip)]
    pub u: [u32; 4],
    /// [world_origin.x, world_origin.y, world_extent.x, world_extent.y]
    pub world: [f32; 4],
    /// General float parameter blocks
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub p2: [f32; 4],
    /// Up to 8 RGBA color stops (for ColorRamp)
    pub stops_color: [[f32; 4]; 8],
    /// Up to 8 stop positions packed into two vec4s
    pub stops_pos: [[f32; 4]; 2],
}

impl Default for NodeUniforms {
    fn default() -> Self {
        Self {
            u: [512, 0, 0, 0],
            world: [0.0, 0.0, 1.0, 1.0],
            p0: [0.0; 4],
            p1: [0.0; 4],
            p2: [0.0; 4],
            stops_color: [[0.0; 4]; 8],
            stops_pos: [[0.0; 4]; 2],
        }
    }
}
