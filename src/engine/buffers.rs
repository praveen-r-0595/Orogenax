use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldFormat {
    ScalarF32,
    RgbaU8Packed,
}

#[derive(Clone)]
pub struct GpuField {
    pub buffer: Arc<wgpu::Buffer>,
    pub width: u32,
    pub height: u32,
    pub format: FieldFormat,
}

impl GpuField {
    pub fn byte_len(&self) -> u64 {
        (self.width as u64) * (self.height as u64) * 4
    }

    pub fn create_storage(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: FieldFormat,
        label: &str,
    ) -> Self {
        let size = ((width as u64) * (height as u64) * 4).max(16);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buffer: Arc::new(buffer),
            width,
            height,
            format,
        }
    }
}

pub fn read_buffer_bytes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    size: u64,
) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("matgen-readback-staging"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("matgen-readback-encoder"),
    });
    encoder.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .expect("GPU readback channel closed")
        .expect("GPU readback map_async failed");

    let data = slice
        .get_mapped_range()
        .expect("GPU buffer map range failed")
        .to_vec();
    staging.unmap();
    data
}

pub fn read_scalar_field(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    field: &GpuField,
) -> Vec<f32> {
    let bytes = read_buffer_bytes(device, queue, &field.buffer, field.byte_len());
    bytemuck::cast_slice(&bytes).to_vec()
}

pub fn read_color_field(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    field: &GpuField,
) -> Vec<u8> {
    // Packed as u32 little-endian RGBA (R = bits 0..7, G = 8..15, B = 16..23, A = 24..31),
    // which in memory bytes on little-endian x86_64 IS [R, G, B, A] directly.
    read_buffer_bytes(device, queue, &field.buffer, field.byte_len())
}
