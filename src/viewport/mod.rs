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
use crate::viewport::mesh::{
    create_diorama_skirt_mesh, create_floor_quad, create_grid_mesh, create_water_quad, GridMesh,
    SkirtMesh, SkirtVertex, TerrainVertex,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadingMode {
    LitPbr,
    Clay,
    MaskHeatmap,
    Normals,
    MacroAlbedo,
    Wireframe,
    TopDown2D,
}

impl ShadingMode {
    pub const ALL: [Self; 7] = [
        Self::LitPbr,
        Self::MacroAlbedo,
        Self::Clay,
        Self::Wireframe,
        Self::MaskHeatmap,
        Self::Normals,
        Self::TopDown2D,
    ];

    pub fn as_u32(self) -> u32 {
        match self {
            Self::LitPbr => 0,
            Self::Clay => 1,
            Self::MaskHeatmap => 2,
            Self::Normals => 3,
            Self::MacroAlbedo => 4,
            Self::Wireframe => 5,
            Self::TopDown2D => 6,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::LitPbr => "Lit PBR",
            Self::Clay => "Clay",
            Self::MaskHeatmap => "Mask",
            Self::Normals => "Normals",
            Self::MacroAlbedo => "Albedo",
            Self::Wireframe => "Wireframe",
            Self::TopDown2D => "2D Map",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EnvironmentPreset {
    #[default]
    AlpineSky,
    GoldenHour,
    DesertSun,
    Overcast,
    StudioDark,
    Moonlight,
}

impl EnvironmentPreset {
    pub const ALL: [Self; 6] = [
        Self::AlpineSky,
        Self::GoldenHour,
        Self::DesertSun,
        Self::Overcast,
        Self::StudioDark,
        Self::Moonlight,
    ];

    pub fn as_u32(self) -> u32 {
        match self {
            Self::AlpineSky => 0,
            Self::GoldenHour => 1,
            Self::Overcast => 2,
            Self::StudioDark => 3,
            Self::Moonlight => 4,
            Self::DesertSun => 5,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AlpineSky => "Alpine",
            Self::GoldenHour => "Golden Hour",
            Self::DesertSun => "Desert Sun",
            Self::Overcast => "Overcast",
            Self::StudioDark => "Studio",
            Self::Moonlight => "Moonlight",
        }
    }

    pub fn recommended_sun(self) -> (f32, f32) {
        let (az, el, _, _) = self.recommended_lookdev();
        (az, el)
    }

    /// Returns `(sun_azimuth_deg, sun_elevation_deg, exposure, fog_density)`.
    pub fn recommended_lookdev(self) -> (f32, f32, f32, f32) {
        match self {
            Self::AlpineSky => (42.0, 36.0, 1.12, 0.0),
            Self::GoldenHour => (28.0, 14.0, 1.18, 0.0),
            Self::DesertSun => (58.0, 34.0, 1.16, 0.0),
            Self::Overcast => (60.0, 52.0, 1.08, 0.0),
            Self::StudioDark => (48.0, 42.0, 1.15, 0.0),
            Self::Moonlight => (210.0, 28.0, 1.25, 0.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MeshQuality {
    Draft,
    #[default]
    High,
    Ultra,
}

impl MeshQuality {
    pub const ALL: [Self; 3] = [Self::Draft, Self::High, Self::Ultra];

    pub fn subdivisions(self) -> u32 {
        match self {
            Self::Draft => 256,
            Self::High => 768,
            Self::Ultra => 1024,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Draft => "Draft 256",
            Self::High => "High 768",
            Self::Ultra => "Ultra 1024",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ScaleRefPropKind {
    #[default]
    None,
    Mannequin18m,
    Vehicle45m,
    Building10m,
}

impl ScaleRefPropKind {
    pub const ALL: [Self; 4] = [
        Self::None,
        Self::Mannequin18m,
        Self::Vehicle45m,
        Self::Building10m,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "No Prop",
            Self::Mannequin18m => "1.8m Human",
            Self::Vehicle45m => "4.5m Vehicle",
            Self::Building10m => "10m Building",
        }
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PbrMaterialSlot {
    pub name: String,
    pub albedo_path: String,
    pub normal_path: String,
    pub roughness_path: String,
    pub height_path: String,
    pub ao_path: String,
    pub albedo_tint: [f32; 3],
    pub roughness: f32,
    pub tiling_scale: f32,
    pub triplanar_angle_deg: f32,
    pub height_lerp_contrast: f32,
}

impl PbrMaterialSlot {
    pub fn default_slots() -> [Self; 4] {
        let mk = |name: &str, tint: [f32; 3], rough: f32| Self {
            name: name.to_string(),
            albedo_path: String::new(),
            normal_path: String::new(),
            roughness_path: String::new(),
            height_path: String::new(),
            ao_path: String::new(),
            albedo_tint: tint,
            roughness: rough,
            tiling_scale: 1.0,
            triplanar_angle_deg: 38.0,
            height_lerp_contrast: 0.5,
        };
        [
            mk("Grass", [0.32, 0.50, 0.24], 0.78),
            mk("Dirt", [0.46, 0.35, 0.25], 0.88),
            mk("Cliff Rock", [0.44, 0.42, 0.40], 0.82),
            mk("Alpine Snow", [0.92, 0.94, 0.97], 0.42),
        ]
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
    pub walkability_overlay: bool,
    pub walkable_max_deg: f32,
    pub sightline_active: bool,
    pub sightline_a: [f32; 2],
    pub sightline_b: [f32; 2],
    pub scale_prop: ScaleRefPropKind,
    pub scale_prop_uv: [f32; 2],
    pub pbr_materials: [PbrMaterialSlot; 4],
    pub pbr_tiling_scale: f32,
    pub pbr_triplanar_angle_deg: f32,
    pub pbr_height_contrast: f32,
    pub show_scatter_proxies: bool,
    pub flow_overlay: bool,
    pub seam_grid_overlay: bool,
    pub seam_tiles: u32,
    pub shadows_enabled: bool,
    pub lock_preview: bool,
    pub brush_paint_mode: bool,
    pub light_mode: bool,
    pub compare_active: bool,
    pub compare_split: f32,
    /// [u, v, radius, active (1.0 = show ring)]
    pub brush_cursor: [f32; 4],
    pub env_preset: EnvironmentPreset,
    pub mesh_quality: MeshQuality,
    pub exposure: f32,
    pub fog_density: f32,
    pub ao_strength: f32,
    pub diorama_base: bool,
    pub ground_grid: bool,
    pub turntable: bool,
    pub turntable_speed: f32,
    pub elapsed_sec: f32,
}

impl Default for ViewportSettings {
    fn default() -> Self {
        Self {
            shading: ShadingMode::LitPbr,
            sun_azimuth_deg: 42.0,
            sun_elevation_deg: 38.0,
            height_scale: 0.65,
            water_enabled: false,
            water_level: 0.22,
            contours: false,
            walkability_overlay: false,
            walkable_max_deg: 32.0,
            sightline_active: false,
            sightline_a: [0.28, 0.45],
            sightline_b: [0.72, 0.55],
            scale_prop: ScaleRefPropKind::None,
            scale_prop_uv: [0.5, 0.5],
            pbr_materials: PbrMaterialSlot::default_slots(),
            pbr_tiling_scale: 1.0,
            pbr_triplanar_angle_deg: 38.0,
            pbr_height_contrast: 0.5,
            show_scatter_proxies: true,
            flow_overlay: false,
            seam_grid_overlay: false,
            seam_tiles: 4,
            shadows_enabled: true,
            lock_preview: false,
            brush_paint_mode: true,
            light_mode: false,
            compare_active: false,
            compare_split: 0.5,
            brush_cursor: [0.5, 0.5, 0.08, 0.0],
            env_preset: EnvironmentPreset::AlpineSky,
            mesh_quality: MeshQuality::High,
            exposure: 1.12,
            fog_density: 0.0,
            ao_strength: 0.62,
            diorama_base: true,
            ground_grid: true,
            turntable: false,
            turntable_speed: 0.28,
            elapsed_sec: 0.0,
        }
    }
}

impl ViewportSettings {
    pub fn apply_env_preset(&mut self, preset: EnvironmentPreset) {
        self.env_preset = preset;
        let (az, el, exp, fog) = preset.recommended_lookdev();
        self.sun_azimuth_deg = az;
        self.sun_elevation_deg = el;
        self.exposure = exp;
        self.fog_density = fog;
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct RenderUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    params0: [f32; 4],
    params1: [f32; 4],
    brush: [f32; 4],
    compare: [f32; 4],
    pbr: [f32; 4],
    atmo: [f32; 4],
    extra: [f32; 4],
    water_info: [f32; 4],
}

const MSAA_SAMPLES: u32 = 4;

pub struct ViewportRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    bgl: wgpu::BindGroupLayout,
    sky_pipeline: wgpu::RenderPipeline,
    floor_pipeline: wgpu::RenderPipeline,
    terrain_pipeline: wgpu::RenderPipeline,
    skirt_pipeline: wgpu::RenderPipeline,
    water_pipeline: wgpu::RenderPipeline,
    river_water_pipeline: wgpu::RenderPipeline,
    grid: GridMesh,
    skirt: SkirtMesh,
    floor_quad: GridMesh,
    water_quad: GridMesh,
    mesh_quality: MeshQuality,
    uniform_buf: wgpu::Buffer,
    _msaa_color_tex: wgpu::Texture,
    msaa_color_view: wgpu::TextureView,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    egui_color_view: wgpu::TextureView,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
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

        let multisample = wgpu::MultisampleState {
            count: MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky-render-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: None,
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
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample,
            multiview_mask: None,
            cache: None,
        });

        let floor_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("floor-render-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_floor"),
                buffers: &[Some(vertex_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_floor"),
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
            multisample,
            multiview_mask: None,
            cache: None,
        });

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
            multisample,
            multiview_mask: None,
            cache: None,
        });

        let skirt_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SkirtVertex>() as u64,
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
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        };

        let skirt_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("skirt-render-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_skirt"),
                buffers: &[Some(skirt_vertex_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_skirt"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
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
            multisample,
            multiview_mask: None,
            cache: None,
        });

        let water_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("water-render-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_water"),
                buffers: &[Some(vertex_layout.clone())],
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
            multisample,
            multiview_mask: None,
            cache: None,
        });

        let river_water_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("river-water-render-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_river_water"),
                buffers: &[Some(vertex_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_river_water"),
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
            multisample,
            multiview_mask: None,
            cache: None,
        });

        let mesh_quality = MeshQuality::High;
        let grid = create_grid_mesh(&device, mesh_quality.subdivisions());
        let skirt = create_diorama_skirt_mesh(&device, mesh_quality.subdivisions());
        let floor_quad = create_floor_quad(&device, 24.0);
        let water_quad = create_water_quad(&device);
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewport-uniform"),
            size: std::mem::size_of::<RenderUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let init_size = [800, 480];
        let (msaa_color_tex, msaa_color_view, color_tex, color_view, egui_color_view, depth_view) =
            create_targets(&device, init_size);

        Self {
            device,
            queue,
            bgl,
            sky_pipeline,
            floor_pipeline,
            terrain_pipeline,
            skirt_pipeline,
            water_pipeline,
            river_water_pipeline,
            grid,
            skirt,
            floor_quad,
            water_quad,
            mesh_quality,
            uniform_buf,
            _msaa_color_tex: msaa_color_tex,
            msaa_color_view,
            color_tex,
            color_view,
            egui_color_view,
            depth_view,
            size: init_size,
            egui_tex_id: None,
        }
    }

    pub fn set_mesh_quality(&mut self, quality: MeshQuality) {
        if self.mesh_quality != quality {
            self.mesh_quality = quality;
            let subdiv = quality.subdivisions();
            self.grid = create_grid_mesh(&self.device, subdiv);
            self.skirt = create_diorama_skirt_mesh(&self.device, subdiv);
        }
    }

    pub fn mesh_quality(&self) -> MeshQuality {
        self.mesh_quality
    }

    pub fn size(&self) -> [u32; 2] {
        self.size
    }

    pub fn resize_headless(&mut self, desired_size: [u32; 2]) {
        let clamped = [desired_size[0].max(64), desired_size[1].max(64)];
        if clamped != self.size {
            self.size = clamped;
            let (mt, mv, ct, cv, ecv, dv) = create_targets(&self.device, clamped);
            self._msaa_color_tex = mt;
            self.msaa_color_view = mv;
            self.color_tex = ct;
            self.color_view = cv;
            self.egui_color_view = ecv;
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
            let (mt, mv, ct, cv, ecv, dv) = create_targets(&self.device, clamped);
            self._msaa_color_tex = mt;
            self.msaa_color_view = mv;
            self.color_tex = ct;
            self.color_view = cv;
            self.egui_color_view = ecv;
            self.depth_view = dv;
            if let Some(id) = self.egui_tex_id {
                egui_renderer.update_egui_texture_from_wgpu_texture(
                    &self.device,
                    &self.egui_color_view,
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
                &self.egui_color_view,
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
        self.render_with_compare(
            camera,
            settings,
            height_field,
            color_field,
            mask_field,
            None,
            dummy_scalar,
            dummy_color,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_with_compare(
        &self,
        camera: &OrbitCamera,
        settings: &ViewportSettings,
        height_field: &GpuField,
        color_field: Option<&GpuField>,
        mask_field: Option<&GpuField>,
        compare_field: Option<&GpuField>,
        dummy_scalar: &GpuField,
        dummy_color: &GpuField,
    ) {
        self.render_with_compare_and_hole(
            camera,
            settings,
            height_field,
            color_field,
            mask_field,
            compare_field,
            None,
            dummy_scalar,
            dummy_color,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_with_compare_and_hole(
        &self,
        camera: &OrbitCamera,
        settings: &ViewportSettings,
        height_field: &GpuField,
        color_field: Option<&GpuField>,
        mask_field: Option<&GpuField>,
        compare_field: Option<&GpuField>,
        hole_field: Option<&GpuField>,
        dummy_scalar: &GpuField,
        dummy_color: &GpuField,
    ) {
        self.render_full(
            camera,
            settings,
            height_field,
            color_field,
            mask_field,
            compare_field,
            hole_field,
            None,
            None,
            dummy_scalar,
            dummy_color,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_full(
        &self,
        camera: &OrbitCamera,
        settings: &ViewportSettings,
        height_field: &GpuField,
        color_field: Option<&GpuField>,
        mask_field: Option<&GpuField>,
        compare_field: Option<&GpuField>,
        hole_field: Option<&GpuField>,
        river_water_field: Option<&GpuField>,
        river_flow_field: Option<&GpuField>,
        dummy_scalar: &GpuField,
        dummy_color: &GpuField,
    ) {
        let aspect = self.size[0] as f32 / self.size[1].max(1) as f32;
        let vp = if settings.shading == ShadingMode::TopDown2D {
            camera.view_proj_top_down(aspect)
        } else {
            camera.view_proj(aspect)
        };
        let eye = camera.eye_pos();
        let az = settings.sun_azimuth_deg.to_radians();
        let el = settings.sun_elevation_deg.to_radians();
        let sun = Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin()).normalize();
        let hole_active = hole_field.is_some()
            && mask_field.is_none()
            && settings.shading != ShadingMode::MaskHeatmap;
        let river_res = river_water_field
            .map(|f| f.width as f32)
            .unwrap_or(height_field.width as f32);

        let inv_vp = vp.inverse();
        let uniforms = RenderUniforms {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            cam_pos: [eye.x, eye.y, eye.z, if hole_active { 1.0 } else { 0.0 }],
            sun_dir: [
                sun.x,
                sun.y,
                sun.z,
                if settings.walkability_overlay {
                    settings.walkable_max_deg.clamp(5.0, 75.0)
                } else {
                    0.0
                },
            ],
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
            compare: [
                settings.compare_split.clamp(0.05, 0.95),
                if compare_field.is_some() { 1.0 } else { 0.0 },
                self.size[0] as f32,
                if settings.shadows_enabled { 1.0 } else { 0.0 },
            ],
            pbr: [
                settings.pbr_tiling_scale.clamp(0.2, 8.0),
                settings.pbr_triplanar_angle_deg.clamp(5.0, 80.0),
                settings.pbr_height_contrast.clamp(0.05, 1.0),
                if settings.seam_grid_overlay {
                    settings.seam_tiles.clamp(2, 16) as f32
                } else {
                    0.0
                },
            ],
            atmo: [
                settings.env_preset.as_u32() as f32,
                settings.exposure.clamp(0.3, 2.8),
                settings.fog_density.clamp(0.0, 2.0),
                settings.ao_strength.clamp(0.0, 1.8),
            ],
            extra: [
                settings.elapsed_sec,
                if settings.ground_grid { 1.0 } else { 0.0 },
                if settings.diorama_base { 1.0 } else { 0.0 },
                self.size[1].max(1) as f32,
            ],
            water_info: [
                if river_water_field.is_some() { 1.0 } else { 0.0 },
                if river_flow_field.is_some() { 1.0 } else { 0.0 },
                river_res,
                0.0,
            ],
        };
        self.queue.write_buffer(&self.uniform_buf, 0, bytes_of(&uniforms));

        let col_buf = color_field.unwrap_or(dummy_color);
        let msk_buf = mask_field
            .or(if hole_active { hole_field } else { None })
            .unwrap_or(dummy_scalar);
        let cmp_buf = compare_field.unwrap_or(height_field);
        let r_wat_buf = river_water_field.unwrap_or(dummy_scalar);
        let r_flw_buf = river_flow_field.unwrap_or(dummy_color);

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("viewport-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: height_field.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: col_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: msk_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: cmp_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: r_wat_buf.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: r_flw_buf.buffer.as_entire_binding() },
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
                    view: &self.msaa_color_view,
                    resolve_target: Some(&self.color_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
                        store: wgpu::StoreOp::Discard,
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

            // 1. Procedural Sky / Studio Cyclorama
            rpass.set_pipeline(&self.sky_pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..3, 0..1);

            // 2. High-density smooth Terrain Mesh
            rpass.set_pipeline(&self.terrain_pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.set_vertex_buffer(0, self.grid.vertex_buffer.slice(..));
            rpass.set_index_buffer(self.grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..self.grid.index_count, 0, 0..1);

            // 3. Watertight Diorama Cross-Section Base
            if settings.diorama_base && settings.shading != ShadingMode::TopDown2D {
                rpass.set_pipeline(&self.skirt_pipeline);
                rpass.set_bind_group(0, &bg, &[]);
                rpass.set_vertex_buffer(0, self.skirt.vertex_buffer.slice(..));
                rpass.set_index_buffer(self.skirt.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.skirt.index_count, 0, 0..1);
            }

            // 4. Infinite Fading Studio Ground Grid & Contact Shadow Plane
            if settings.ground_grid && settings.shading != ShadingMode::TopDown2D {
                rpass.set_pipeline(&self.floor_pipeline);
                rpass.set_bind_group(0, &bg, &[]);
                rpass.set_vertex_buffer(0, self.floor_quad.vertex_buffer.slice(..));
                rpass.set_index_buffer(self.floor_quad.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.floor_quad.index_count, 0, 0..1);
            }

            // 5. Realistic Animated Sea-Level Water Plane
            if settings.water_enabled {
                rpass.set_pipeline(&self.water_pipeline);
                rpass.set_bind_group(0, &bg, &[]);
                rpass.set_vertex_buffer(0, self.water_quad.vertex_buffer.slice(..));
                rpass.set_index_buffer(self.water_quad.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.water_quad.index_count, 0, 0..1);
            }

            // 6. Flow-Advected River & Lake Water Surface Overlay
            if river_water_field.is_some()
                && settings.shading != ShadingMode::Wireframe
                && settings.shading != ShadingMode::Normals
                && settings.shading != ShadingMode::MaskHeatmap
            {
                rpass.set_pipeline(&self.river_water_pipeline);
                rpass.set_bind_group(0, &bg, &[]);
                rpass.set_vertex_buffer(0, self.grid.vertex_buffer.slice(..));
                rpass.set_index_buffer(self.grid.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.grid.index_count, 0, 0..1);
            }
        }

        self.queue.submit(Some(encoder.finish()));
    }
}

fn create_targets(
    device: &wgpu::Device,
    size: [u32; 2],
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::TextureView,
) {
    let extent = wgpu::Extent3d {
        width: size[0],
        height: size[1],
        depth_or_array_layers: 1,
    };
    let msaa_color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("viewport-msaa-color"),
        size: extent,
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let msaa_color_view = msaa_color_tex.create_view(&wgpu::TextureViewDescriptor::default());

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
        view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
    // egui_wgpu expects a non-sRGB texture view because egui.wgsl applies linear_from_gamma_rgb itself.
    let egui_color_view = color_tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("viewport-egui-color-unorm"),
        format: Some(wgpu::TextureFormat::Rgba8Unorm),
        ..Default::default()
    });

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("viewport-depth"),
        size: extent,
        mip_level_count: 1,
        sample_count: MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
    (
        msaa_color_tex,
        msaa_color_view,
        color_tex,
        color_view,
        egui_color_view,
        depth_view,
    )
}
