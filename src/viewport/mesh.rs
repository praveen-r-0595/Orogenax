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
