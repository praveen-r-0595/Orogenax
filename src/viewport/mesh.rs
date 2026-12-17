use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TerrainVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
}

pub struct GridMesh {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
}

pub fn create_grid_mesh(device: &wgpu::Device, subdivisions: u32) -> GridMesh {
    let n = subdivisions.max(2);
    let mut vertices = Vec::with_capacity((n * n) as usize);
    for z in 0..n {
        let v = z as f32 / (n - 1) as f32;
        let pz = (v - 0.5) * 2.0;
        for x in 0..n {
            let u = x as f32 / (n - 1) as f32;
            let px = (u - 0.5) * 2.0;
            vertices.push(TerrainVertex {
                pos: [px, pz],
                uv: [u, v],
            });
        }
    }

    let mut indices = Vec::with_capacity(((n - 1) * (n - 1) * 6) as usize);
    for z in 0..(n - 1) {
        for x in 0..(n - 1) {
            let i0 = z * n + x;
            let i1 = i0 + 1;
            let i2 = i0 + n;
            let i3 = i2 + 1;
            indices.push(i0);
            indices.push(i2);
            indices.push(i1);
            indices.push(i1);
            indices.push(i2);
            indices.push(i3);
        }
    }

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-grid-vb"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-grid-ib"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });

    GridMesh {
        vertex_buffer,
        index_buffer,
        index_count: indices.len() as u32,
    }
}

pub fn create_water_quad(device: &wgpu::Device) -> GridMesh {
    create_grid_mesh(device, 2)
}

/// Build concentric adaptive clipmap geometry covering `[-1..1]^2` with high inner LOD
/// and geometrically coarsening outer rings (strictly watertight grid vertices/indices).
pub fn build_clipmap_geometry(rings: u32, ring_cells: u32) -> (Vec<TerrainVertex>, Vec<u32>) {
    let r_count = rings.clamp(2, 6);
    let mut n = ring_cells.clamp(8, 96);
    if !n.is_multiple_of(4) {
        n += 4 - (n % 4);
    }

    let mut verts = Vec::new();
    let mut idxs = Vec::new();

    for ring in 0..r_count {
        let scale = 1.0f32 / (1u32 << (r_count - 1 - ring)) as f32;
        let base_v = verts.len() as u32;
        let stride = n + 1;
        for z in 0..=n {
            let tz = z as f32 / n as f32;
            let pz = (tz * 2.0 - 1.0) * scale;
            let vz = (pz * 0.5 + 0.5).clamp(0.0, 1.0);
            for x in 0..=n {
                let tx = x as f32 / n as f32;
                let px = (tx * 2.0 - 1.0) * scale;
                let ux = (px * 0.5 + 0.5).clamp(0.0, 1.0);
                verts.push(TerrainVertex {
                    pos: [px, pz],
                    uv: [ux, vz],
                });
            }
        }
        let hole_lo = n / 4;
        let hole_hi = (3 * n) / 4;
        for z in 0..n {
            for x in 0..n {
                if ring > 0 && x >= hole_lo && x < hole_hi && z >= hole_lo && z < hole_hi {
                    continue;
                }
                let i0 = base_v + z * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                idxs.push(i0);
                idxs.push(i2);
                idxs.push(i1);
                idxs.push(i1);
                idxs.push(i2);
                idxs.push(i3);
            }
        }
    }

    (verts, idxs)
}

pub fn create_clipmap_mesh(device: &wgpu::Device, rings: u32, ring_cells: u32) -> GridMesh {
    let (vertices, indices) = build_clipmap_geometry(rings, ring_cells);
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-clipmap-vb"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-clipmap-ib"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GridMesh {
        vertex_buffer,
        index_buffer,
        index_count: indices.len() as u32,
    }
}

