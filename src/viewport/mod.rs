pub mod camera;
pub mod mesh;
pub mod raycast;

use std::sync::Arc;

use bytemuck::{bytes_of, Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu;
use glam::Vec3;

use crate::engine::buffers::GpuField;
use crate::viewport::camera::OrbitCamera;
use crate::viewport::mesh::{create_grid_mesh, create_water_quad, GridMesh, TerrainVertex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadingMode {
    LitPbr,
    Clay,
    MaskHeatmap,
    Normals,
}

impl ShadingMode {
    pub fn as_u32(self) -> u32 {
        match self {
            Self::LitPbr => 0,
            Self::Clay => 1,
            Self::MaskHeatmap => 2,
            Self::Normals => 3,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::LitPbr => "Lit PBR",
            Self::Clay => "Clay",
            Self::MaskHeatmap => "Mask",
            Self::Normals => "Normals",
        }
    }
}

pub struct ViewportSettings {
    pub shading: ShadingMode,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub height_scale: f32,
    pub water_enabled: bool,
    pub water_level: f32,
    pub contours: bool,
    pub lock_preview: bool,
    pub brush_paint_mode: bool,
    pub light_mode: bool,
    /// [u, v, radius, active (1.0 = show ring)]
    pub brush_cursor: [f32; 4],
}

impl Default for ViewportSettings {
    fn default() -> Self {
        Self {
            shading: ShadingMode::LitPbr,
            sun_azimuth_deg: 42.0,
            sun_elevation_deg: 36.0,
            height_scale: 0.65,
            water_enabled: false,
            water_level: 0.22,
            contours: false,
            lock_preview: false,
            brush_paint_mode: true,
            light_mode: false,
            brush_cursor: [0.5, 0.5, 0.08, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct RenderUniforms {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    params0: [f32; 4],
    params1: [f32; 4],
    brush: [f32; 4],
}

pub struct ViewportRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    bgl: wgpu::BindGroupLayout,
    terrain_pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    grid: GridMesh,
    water_quad: GridMesh,
    uniform_buf: wgpu::Buffer,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    size: [u32; 2],
    egui_tex_id: Option<egui::TextureId>,
}

impl ViewportRenderer {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_render.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/terrain_render.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("viewport-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viewport-pipeline-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TerrainVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        };

        let terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain-render-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_terrain"),
                buffers: &[Some(vertex_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_terrain"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let water_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("water-render-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_water"),
                buffers: &[Some(vertex_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_water"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let grid = create_grid_mesh(&device, 256);
        let water_quad = create_water_quad(&device);
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewport-uniform"),
            size: std::mem::size_of::<RenderUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let init_size = [800, 480];
        let (color_tex, color_view, depth_view) = create_targets(&device, init_size);

        Self {
            device,
            queue,
            bgl,
            terrain_pipeline,
            water_pipeline,
            grid,
            water_quad,
            uniform_buf,
            color_tex,
            color_view,
            depth_view,
            size: init_size,
            egui_tex_id: None,
        }
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    pub fn resize_headless(&mut self, desired_size: [u32; 2]) {
        let clamped = [desired_size[0].max(64), desired_size[1].max(64)];
        if clamped != self.size {
            self.size = clamped;
            let (ct, cv, dv) = create_targets(&self.device, clamped);
            self.color_tex = ct;
            self.color_view = cv;
            self.depth_view = dv;
        }
    }

    pub fn readback_rgba(&self) -> (u32, u32, Vec<u8>) {
        let [w, h] = self.size;
        let unpadded_bpr = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let buf_size = (padded_bpr as u64) * (h as u64);

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewport-readback-staging"),
            size: buf_size.max(256),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("viewport-readback-encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .expect("viewport readback channel dropped")
            .expect("viewport readback map failed");

        let mapped = slice.get_mapped_range().expect("viewport readback range failed");
        let mut pixels = Vec::with_capacity((unpadded_bpr * h) as usize);
        for row in 0..h as usize {
            let start = row * padded_bpr as usize;
            pixels.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
        }
        drop(mapped);
        staging.unmap();
        (w, h, pixels)
    }

    pub fn save_png(&self, path: &std::path::Path) -> Result<[u32; 2], String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create dir {}: {e}", parent.display()))?;
            }
        }
        let (w, h, pixels) = self.readback_rgba();
        let img = image::RgbaImage::from_raw(w, h, pixels)
            .ok_or_else(|| "Failed to build RgbaImage from viewport readback".to_string())?;
        img.save(path)
            .map_err(|e| format!("Failed to save viewport PNG {}: {e}", path.display()))?;
        Ok([w, h])
    }

    pub fn texture_id(
        &mut self,
        egui_renderer: &mut egui_wgpu::Renderer,
        desired_size: [u32; 2],
    ) -> egui::TextureId {
        let clamped = [desired_size[0].max(64), desired_size[1].max(64)];
        if clamped != self.size {
            self.size = clamped;
            let (ct, cv, dv) = create_targets(&self.device, clamped);
            self.color_tex = ct;
            self.color_view = cv;
            self.depth_view = dv;
            if let Some(id) = self.egui_tex_id {
                egui_renderer.update_egui_texture_from_wgpu_texture(
                    &self.device,
                    &self.color_view,
                    wgpu::FilterMode::Linear,
                    id,
                );
            }
        }
        if let Some(id) = self.egui_tex_id {
            id
        } else {
            let id = egui_renderer.register_native_texture(
                &self.device,
                &self.color_view,
                wgpu::FilterMode::Linear,
            );
            self.egui_tex_id = Some(id);
            id
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        camera: &OrbitCamera,
        settings: &ViewportSettings,
        height_field: &GpuField,
        color_field: Option<&GpuField>,
        mask_field: Option<&GpuField>,
        dummy_scalar: &GpuField,
        dummy_color: &GpuField,
    ) {
        let aspect = self.size[0] as f32 / self.size[1].max(1) as f32;
        let vp = camera.view_proj(aspect);
        let eye = camera.eye_pos();
        let az = settings.sun_azimuth_deg.to_radians();
        let el = settings.sun_elevation_deg.to_radians();
        let sun = Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin()).normalize();

        let uniforms = RenderUniforms {
            view_proj: vp.to_cols_array_2d(),
            cam_pos: [eye.x, eye.y, eye.z, 1.0],
            sun_dir: [sun.x, sun.y, sun.z, 0.0],
            params0: [
                settings.height_scale,
                settings.water_level,
                height_field.width as f32,
                settings.shading.as_u32() as f32,
            ],
            params1: [
                if color_field.is_some() { 1.0 } else { 0.0 },
                if settings.contours { 1.0 } else { 0.0 },
                if mask_field.is_some() { 1.0 } else { 0.0 },
                if settings.light_mode { 1.0 } else { 0.0 },
            ],
            brush: settings.brush_cursor,
        };
        self.queue.write_buffer(&self.uniform_buf, 0, bytes_of(&uniforms));

        let col_buf = color_field.unwrap_or(dummy_color);
        let msk_buf = mask_field.unwrap_or(dummy_scalar);

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("viewport-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: height_field.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: col_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: msk_buf.buffer.as_entire_binding() },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("viewport-render"),
            });

        let clear_color = if settings.light_mode {
            wgpu::Color {
                r: 0.84,
                g: 0.84,
                b: 0.84,
                a: 1.0,
            }
        } else {
            wgpu::Color {
                r: 0.085,
                g: 0.085,
                b: 0.085,
                a: 1.0,
            }
        };

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("terrain-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            rpass.set_pipeline(&self.terrain_pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.set_vertex_buffer(0, self.grid.vertex_buffer.slice(..));
            rpass.set_index_buffer(self.grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..self.grid.index_count, 0, 0..1);

            if settings.water_enabled {
                rpass.set_pipeline(&self.water_pipeline);
                rpass.set_bind_group(0, &bg, &[]);
                rpass.set_vertex_buffer(0, self.water_quad.vertex_buffer.slice(..));
                rpass.set_index_buffer(self.water_quad.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.water_quad.index_count, 0, 0..1);
            }
        }

        self.queue.submit(Some(encoder.finish()));
    }
}

fn create_targets(
    device: &wgpu::Device,
    size: [u32; 2],
) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
    let extent = wgpu::Extent3d {
        width: size[0],
        height: size[1],
        depth_or_array_layers: 1,
    };
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("viewport-color"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("viewport-depth"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
    (color_tex, color_view, depth_view)
}
