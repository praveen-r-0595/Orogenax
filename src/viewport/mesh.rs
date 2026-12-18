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
            if (x + z) % 2 == 0 {
                indices.push(i0);
                indices.push(i2);
                indices.push(i3);
                indices.push(i0);
                indices.push(i3);
                indices.push(i1);
            } else {
                indices.push(i0);
                indices.push(i2);
                indices.push(i1);
                indices.push(i1);
                indices.push(i2);
                indices.push(i3);
            }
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
    create_grid_mesh(device, 64)
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SkirtVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub normal_xz: [f32; 2],
    /// `flags[0]`: 0.0 = top rim (follows terrain height), 1.0 = bottom base.
    /// `flags[1]`: 0.0 = vertical geological wall, 1.0 = bottom cap.
    pub flags: [f32; 2],
}

pub struct SkirtMesh {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
}

/// Builds a watertight 4-wall geological diorama cross-section + bottom cap
/// matching `create_grid_mesh(device, edge_subdivisions)` boundary vertices.
pub fn create_diorama_skirt_mesh(device: &wgpu::Device, edge_subdivisions: u32) -> SkirtMesh {
    let n = edge_subdivisions.max(2);
    let mut vertices = Vec::with_capacity((n as usize) * 8 + 4);
    let mut indices = Vec::with_capacity((n as usize - 1) * 24 + 6);

    // Helper to append one vertical wall edge with verified outward CCW winding.
    let mut push_wall = |nrm: [f32; 2], flip_winding: bool, sample_pt: &dyn Fn(u32) -> ([f32; 2], [f32; 2])| {
        let base = vertices.len() as u32;
        for i in 0..n {
            let (pos, uv) = sample_pt(i);
            vertices.push(SkirtVertex {
                pos,
                uv,
                normal_xz: nrm,
                flags: [0.0, 0.0],
            });
            vertices.push(SkirtVertex {
                pos,
                uv,
                normal_xz: nrm,
                flags: [1.0, 0.0],
            });
        }
        for i in 0..(n - 1) {
            let t0 = base + i * 2;
            let b0 = t0 + 1;
            let t1 = t0 + 2;
            let b1 = t0 + 3;
            if flip_winding {
                indices.extend_from_slice(&[t0, t1, b0, t1, b1, b0]);
            } else {
                indices.extend_from_slice(&[t0, b0, t1, t1, b0, b1]);
            }
        }
    };

    // Front wall: z = +1, v = 1, outward +Z
    push_wall([0.0, 1.0], false, &|i| {
        let u = i as f32 / (n - 1) as f32;
        ([(u - 0.5) * 2.0, 1.0], [u, 1.0])
    });
    // Back wall: z = -1, v = 0, outward -Z
    push_wall([0.0, -1.0], true, &|i| {
        let u = i as f32 / (n - 1) as f32;
        ([(u - 0.5) * 2.0, -1.0], [u, 0.0])
    });
    // Right wall: x = +1, u = 1, outward +X
    push_wall([1.0, 0.0], true, &|i| {
        let v = i as f32 / (n - 1) as f32;
        ([1.0, (v - 0.5) * 2.0], [1.0, v])
    });
    // Left wall: x = -1, u = 0, outward -X
    push_wall([-1.0, 0.0], false, &|i| {
        let v = i as f32 / (n - 1) as f32;
        ([-1.0, (v - 0.5) * 2.0], [0.0, v])
    });

    // Bottom cap (y = base, outward -Y)
    let cap_base = vertices.len() as u32;
    for &(pos, uv) in &[
        ([-1.0, -1.0], [0.0, 0.0]),
        ([1.0, -1.0], [1.0, 0.0]),
        ([-1.0, 1.0], [0.0, 1.0]),
        ([1.0, 1.0], [1.0, 1.0]),
    ] {
        vertices.push(SkirtVertex {
            pos,
            uv,
            normal_xz: [0.0, 0.0],
            flags: [1.0, 1.0],
        });
    }
    indices.extend_from_slice(&[
        cap_base,
        cap_base + 1,
        cap_base + 2,
        cap_base + 1,
        cap_base + 3,
        cap_base + 2,
    ]);

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-skirt-vb"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-skirt-ib"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    SkirtMesh {
        vertex_buffer,
        index_buffer,
        index_count: indices.len() as u32,
    }
}

pub fn create_floor_quad(device: &wgpu::Device, half_extent: f32) -> GridMesh {
    let e = half_extent.max(2.0);
    let vertices = [
        TerrainVertex { pos: [-e, -e], uv: [0.0, 0.0] },
        TerrainVertex { pos: [e, -e], uv: [1.0, 0.0] },
        TerrainVertex { pos: [-e, e], uv: [0.0, 1.0] },
        TerrainVertex { pos: [e, e], uv: [1.0, 1.0] },
    ];
    let indices: [u32; 6] = [0, 2, 1, 1, 2, 3];
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-floor-vb"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("terrain-floor-ib"),
        contents: bytemuck::cast_slice(&indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GridMesh {
        vertex_buffer,
        index_buffer,
        index_count: 6,
    }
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

