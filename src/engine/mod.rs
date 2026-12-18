pub mod biomes;
pub mod budget;
pub mod buffers;
pub mod cpu_fallback;
pub mod droplet_erosion;
pub mod file_input;
pub mod gameplay;
pub mod hydrology;
pub mod scatter;
pub mod scheduler;
pub mod sculpt;
pub mod splatmap;
pub mod stamps;
pub mod uniforms;

use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use bytemuck::{bytes_of, cast_slice};
use egui_snarl::NodeId;
use glam::Vec2;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::core::{derive_node_seed, derive_node_seed_u32};

use crate::graph::node::{
    ColorBlendMode, CombineMode, CurvatureMode, DistanceMetric, FalloffShape, FractalMode,
    GeoPrimitiveKind, GradientKind, MaskUtilityOp, NoiseBasis, ResampleFilter, SocketType,
    SplatPackMode, TerrainNode, VoronoiMode,
};
use crate::graph::{
    apply_inline_modifiers, expr::resolve_graph_expressions, topo_order, upstream_in_snarl, GraphDoc,
    InlineModifier, MacroDef,
};
use biomes::{
    compute_physmat_id, evaluate_biome_composer, evaluate_channel_packer, evaluate_satellite_color,
    extract_satellite_palette,
};
use buffers::{read_buffer_bytes, read_scalar_field, FieldFormat, GpuField};
use droplet_erosion::{simulate_droplet_erosion_with_hardness, DropletParams};
use file_input::{file_fingerprint, load_external_field};
use gameplay::{
    compute_distance_field_sdf, compute_soil_and_wetness, evaluate_poi_zone, evaluate_spline_node,
};
use hydrology::solve_hydrology;
use scatter::{
    generate_asset_scatter, generate_debris_scatter, AssetScatterParams, ScatterInstance,
    ScatterPoint,
};
use splatmap::{synthesize_splat_stack, SplatLayerInput};
use stamps::{apply_stamp_to_field, generate_builtin_stamp};
use uniforms::NodeUniforms;

#[derive(Clone)]
struct CachedOutput {
    hash: u64,
    resolution: u32,
    field: GpuField,
    last_used_tick: u64,
    frozen: bool,
    heavy: bool,
}

#[derive(Clone)]
struct SpilledEntry {
    hash: u64,
    resolution: u32,
    format: FieldFormat,
    path: PathBuf,
    frozen: bool,
    heavy: bool,
}

pub struct EvalResult {
    pub cache_hits: usize,
    pub nodes_dispatched: usize,
    pub eval_ms: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalProfile {
    Preview,
    Bake,
}

#[derive(Clone, Debug)]
pub struct EvalProgress {
    pub generation: u64,
    pub current_node: String,
    pub completed_nodes: usize,
    pub total_nodes: usize,
    pub percent: f32,
    pub elapsed_ms: f32,
    pub profile: EvalProfile,
    pub cancelled: bool,
}

struct ErosionScratch {
    resolution: u32,
    height_tmp: GpuField,
    water_a: GpuField,
    water_b: GpuField,
    sed_a: Arc<wgpu::Buffer>,
    sed_b: Arc<wgpu::Buffer>,
    wear_dep: Arc<wgpu::Buffer>,
    flux_a: Arc<wgpu::Buffer>,
    flux_b: Arc<wgpu::Buffer>,
    vel: Arc<wgpu::Buffer>,
}

impl ErosionScratch {
    fn new(device: &wgpu::Device, res: u32) -> Self {
        let px = (res as u64) * (res as u64);
        let mk_vec4 = |label| {
            Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (px * 16).max(16),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        };
        let mk_vec2 = |label| {
            Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (px * 8).max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        };
        Self {
            resolution: res,
            height_tmp: GpuField::create_storage(device, res, res, FieldFormat::ScalarF32, "erosion-htmp"),
            water_a: GpuField::create_storage(device, res, res, FieldFormat::ScalarF32, "erosion-wa"),
            water_b: GpuField::create_storage(device, res, res, FieldFormat::ScalarF32, "erosion-wb"),
            sed_a: mk_vec2("erosion-sa"),
            sed_b: mk_vec2("erosion-sb"),
            wear_dep: mk_vec2("erosion-wd"),
            flux_a: mk_vec4("erosion-flux-a"),
            flux_b: mk_vec4("erosion-flux-b"),
            vel: mk_vec2("erosion-vel"),
        }
    }
}

pub struct GpuEngine {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,

    // Bind group layouts
    bgl_prim: wgpu::BindGroupLayout,
    bgl_filter: wgpu::BindGroupLayout,
    bgl_data_color: wgpu::BindGroupLayout,
    bgl_hyd_init: wgpu::BindGroupLayout,
    bgl_hyd_clear: wgpu::BindGroupLayout,
    bgl_hyd_flux: wgpu::BindGroupLayout,
    bgl_hyd_water: wgpu::BindGroupLayout,
    bgl_hyd_erode: wgpu::BindGroupLayout,
    bgl_hyd_advect: wgpu::BindGroupLayout,
    bgl_hyd_unpack: wgpu::BindGroupLayout,
    bgl_thermal: wgpu::BindGroupLayout,
    bgl_sculpt: wgpu::BindGroupLayout,
    #[allow(dead_code)]
    bgl_spline: wgpu::BindGroupLayout,
    bgl_color_advect: wgpu::BindGroupLayout,
    bgl_snow_step: wgpu::BindGroupLayout,
    bgl_snow_compose: wgpu::BindGroupLayout,
    bgl_glacier: wgpu::BindGroupLayout,
    bgl_multi_switch: wgpu::BindGroupLayout,

    // Pipelines
    cs_perlin: wgpu::ComputePipeline,
    cs_ridged: wgpu::ComputePipeline,
    cs_voronoi: wgpu::ComputePipeline,
    cs_noise: wgpu::ComputePipeline,
    cs_geo_primitive: wgpu::ComputePipeline,
    cs_mountain: wgpu::ComputePipeline,
    cs_crater: wgpu::ComputePipeline,
    cs_gradient: wgpu::ComputePipeline,
    cs_tectonic_plates: wgpu::ComputePipeline,

    cs_combine: wgpu::ComputePipeline,
    cs_multi_switch: wgpu::ComputePipeline,
    cs_warp: wgpu::ComputePipeline,
    cs_edge_falloff: wgpu::ComputePipeline,
    cs_terrace: wgpu::ComputePipeline,
    cs_clamp: wgpu::ComputePipeline,
    cs_blur_h: wgpu::ComputePipeline,
    cs_blur_v: wgpu::ComputePipeline,
    cs_transform: wgpu::ComputePipeline,
    cs_mask_utility: wgpu::ComputePipeline,

    cs_hyd_init: wgpu::ComputePipeline,
    cs_hyd_clear: wgpu::ComputePipeline,
    cs_hyd_flux: wgpu::ComputePipeline,
    cs_hyd_water: wgpu::ComputePipeline,
    cs_hyd_erode: wgpu::ComputePipeline,
    cs_hyd_advect: wgpu::ComputePipeline,
    cs_hyd_unpack: wgpu::ComputePipeline,
    cs_thermal: wgpu::ComputePipeline,

    cs_slope_mask: wgpu::ComputePipeline,
    cs_height_mask: wgpu::ComputePipeline,
    cs_curvature_mask: wgpu::ComputePipeline,
    cs_ao: wgpu::ComputePipeline,
    cs_aspect_mask: wgpu::ComputePipeline,
    cs_cavity_mask: wgpu::ComputePipeline,
    cs_roughness_mask: wgpu::ComputePipeline,
    cs_color_ramp: wgpu::ComputePipeline,
    cs_color_blend: wgpu::ComputePipeline,
    cs_splat_pack: wgpu::ComputePipeline,
    cs_normal_map: wgpu::ComputePipeline,
    cs_apply_sculpt: wgpu::ComputePipeline,
    #[allow(dead_code)]
    cs_spline_eval: wgpu::ComputePipeline,
    cs_color_advect: wgpu::ComputePipeline,
    cs_snow_init: wgpu::ComputePipeline,
    cs_snow_relax: wgpu::ComputePipeline,
    cs_snow_compose: wgpu::ComputePipeline,
    cs_glacier_step: wgpu::ComputePipeline,

    dummy_scalar: HashMap<u32, GpuField>,
    dummy_color: HashMap<u32, GpuField>,
    dummy_out_scalar: HashMap<u32, GpuField>,
    dummy_out_packed: HashMap<u32, GpuField>,
    erosion_scratch: Option<ErosionScratch>,
    cache: HashMap<(u64, NodeId, usize), CachedOutput>,
    spilled_cache: HashMap<(u64, NodeId, usize), SpilledEntry>,
    lru_tick: u64,
    cache_budget_bytes: u64,
    disk_spill_dir: Option<PathBuf>,
    node_cook_ms: HashMap<(usize, NodeId), f32>,
    scatter_clouds: HashMap<(u64, NodeId), Vec<ScatterPoint>>,
    scatter_instances: HashMap<(u64, NodeId), Vec<ScatterInstance>>,
}

fn bgl_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_bgl(
    device: &wgpu::Device,
    label: &str,
    storage_rw: &[bool],
) -> wgpu::BindGroupLayout {
    let mut entries = Vec::with_capacity(1 + storage_rw.len());
    entries.push(bgl_uniform(0));
    for (idx, &rw) in storage_rw.iter().enumerate() {
        entries.push(bgl_entry((idx + 1) as u32, !rw));
    }
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn make_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    entry: &str,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

impl GpuEngine {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let prim_src = concat!(
            include_str!("../shaders/common.wgsl"),
            "\n",
            include_str!("../shaders/primitives.wgsl")
        );
        let filt_src = concat!(
            include_str!("../shaders/common.wgsl"),
            "\n",
            include_str!("../shaders/filters.wgsl")
        );
        let ero_src = concat!(
            include_str!("../shaders/common.wgsl"),
            "\n",
            include_str!("../shaders/erosion.wgsl")
        );
        let dc_src = concat!(
            include_str!("../shaders/common.wgsl"),
            "\n",
            include_str!("../shaders/data_color.wgsl")
        );
        let sc_src = concat!(
            include_str!("../shaders/common.wgsl"),
            "\n",
            include_str!("../shaders/sculpt_spline.wgsl")
        );
        let adv_src = concat!(
            include_str!("../shaders/common.wgsl"),
            "\n",
            include_str!("../shaders/adv_sim.wgsl")
        );
        let ms_src = concat!(
            include_str!("../shaders/common.wgsl"),
            "\n",
            include_str!("../shaders/multi_switch.wgsl")
        );

        let mod_prim = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("primitives.wgsl"),
            source: wgpu::ShaderSource::Wgsl(prim_src.into()),
        });
        let mod_filt = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("filters.wgsl"),
            source: wgpu::ShaderSource::Wgsl(filt_src.into()),
        });
        let mod_ero = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("erosion.wgsl"),
            source: wgpu::ShaderSource::Wgsl(ero_src.into()),
        });
        let mod_dc = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("data_color.wgsl"),
            source: wgpu::ShaderSource::Wgsl(dc_src.into()),
        });
        let mod_sc = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sculpt_spline.wgsl"),
            source: wgpu::ShaderSource::Wgsl(sc_src.into()),
        });
        let mod_adv = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("adv_sim.wgsl"),
            source: wgpu::ShaderSource::Wgsl(adv_src.into()),
        });
        let mod_ms = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("multi_switch.wgsl"),
            source: wgpu::ShaderSource::Wgsl(ms_src.into()),
        });

        let bgl_prim = make_bgl(&device, "bgl-prim", &[true]);
        let bgl_filter = make_bgl(&device, "bgl-filter", &[false, false, false, true]);
        let bgl_data_color = make_bgl(
            &device,
            "bgl-data-color",
            &[false, false, false, false, true, true],
        );
        let bgl_hyd_init = make_bgl(
            &device,
            "bgl-hyd-init",
            &[false, true, true, true, true, true],
        );
        let bgl_hyd_clear = make_bgl(&device, "bgl-hyd-clear", &[true]);
        let bgl_hyd_flux = make_bgl(&device, "bgl-hyd-flux", &[false, false, false, false, true]);
        let bgl_hyd_water = make_bgl(&device, "bgl-hyd-water", &[false, false, false, true, true, true]);
        let bgl_hyd_erode = make_bgl(
            &device,
            "bgl-hyd-erode",
            &[false, false, false, false, false, true, true, true],
        );
        let bgl_hyd_advect = make_bgl(&device, "bgl-hyd-advect", &[false, false, false, true, true]);
        let bgl_hyd_unpack = make_bgl(&device, "bgl-hyd-unpack", &[false, true, true]);
        let bgl_thermal = make_bgl(&device, "bgl-thermal", &[false, false, false, true, true, true]);
        let bgl_sculpt = make_bgl(&device, "bgl-sculpt", &[false, false, true]);
        let bgl_spline = make_bgl(&device, "bgl-spline", &[false, false, true, true, true]);
        let bgl_color_advect = make_bgl(&device, "bgl-color-advect", &[false, false, false, true]);
        let bgl_snow_step = make_bgl(&device, "bgl-snow-step", &[false, false, true]);
        let bgl_snow_compose = make_bgl(&device, "bgl-snow-compose", &[false, false, true, true]);
        let bgl_glacier = make_bgl(&device, "bgl-glacier", &[false, false, false, true, true]);
        let bgl_multi_switch = make_bgl(
            &device,
            "bgl-multi-switch",
            &[false, false, false, false, false, true],
        );

        Self {
            cs_perlin: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_perlin"),
            cs_ridged: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_ridged"),
            cs_voronoi: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_voronoi"),
            cs_noise: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_noise"),
            cs_geo_primitive: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_geo_primitive"),
            cs_mountain: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_mountain"),
            cs_crater: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_crater"),
            cs_gradient: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_gradient"),
            cs_tectonic_plates: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_tectonic_plates"),

            cs_combine: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_combine"),
            cs_multi_switch: make_pipeline(&device, &mod_ms, &bgl_multi_switch, "cs_multi_switch"),
            cs_warp: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_warp"),
            cs_edge_falloff: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_edge_falloff"),
            cs_terrace: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_terrace"),
            cs_clamp: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_clamp"),
            cs_blur_h: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_blur_h"),
            cs_blur_v: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_blur_v"),
            cs_transform: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_transform"),
            cs_mask_utility: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_mask_utility"),

            cs_hyd_init: make_pipeline(&device, &mod_ero, &bgl_hyd_init, "cs_hydraulic_init"),
            cs_hyd_clear: make_pipeline(&device, &mod_ero, &bgl_hyd_clear, "cs_hydraulic_clear_flux"),
            cs_hyd_flux: make_pipeline(&device, &mod_ero, &bgl_hyd_flux, "cs_hydraulic_flux"),
            cs_hyd_water: make_pipeline(&device, &mod_ero, &bgl_hyd_water, "cs_hydraulic_water"),
            cs_hyd_erode: make_pipeline(&device, &mod_ero, &bgl_hyd_erode, "cs_hydraulic_erode"),
            cs_hyd_advect: make_pipeline(&device, &mod_ero, &bgl_hyd_advect, "cs_hydraulic_advect"),
            cs_hyd_unpack: make_pipeline(&device, &mod_ero, &bgl_hyd_unpack, "cs_hydraulic_unpack_wd"),
            cs_thermal: make_pipeline(&device, &mod_ero, &bgl_thermal, "cs_thermal_step"),

            cs_slope_mask: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_slope_mask"),
            cs_height_mask: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_height_mask"),
            cs_curvature_mask: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_curvature_mask"),
            cs_ao: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_ambient_occlusion"),
            cs_aspect_mask: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_aspect_mask"),
            cs_cavity_mask: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_cavity_mask"),
            cs_roughness_mask: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_roughness_mask"),
            cs_color_ramp: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_color_ramp"),
            cs_color_blend: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_color_blend"),
            cs_splat_pack: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_splat_pack"),
            cs_normal_map: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_normal_map"),
            cs_apply_sculpt: make_pipeline(&device, &mod_sc, &bgl_sculpt, "cs_apply_sculpt"),
            cs_spline_eval: make_pipeline(&device, &mod_sc, &bgl_spline, "cs_spline_eval"),
            cs_color_advect: make_pipeline(&device, &mod_adv, &bgl_color_advect, "cs_color_advect"),
            cs_snow_init: make_pipeline(&device, &mod_adv, &bgl_snow_step, "cs_snow_init"),
            cs_snow_relax: make_pipeline(&device, &mod_adv, &bgl_snow_step, "cs_snow_relax"),
            cs_snow_compose: make_pipeline(&device, &mod_adv, &bgl_snow_compose, "cs_snow_compose"),
            cs_glacier_step: make_pipeline(&device, &mod_adv, &bgl_glacier, "cs_glacier_step"),

            bgl_prim,
            bgl_filter,
            bgl_data_color,
            bgl_hyd_init,
            bgl_hyd_clear,
            bgl_hyd_flux,
            bgl_hyd_water,
            bgl_hyd_erode,
            bgl_hyd_advect,
            bgl_hyd_unpack,
            bgl_thermal,
            bgl_sculpt,
            bgl_spline,
            bgl_color_advect,
            bgl_snow_step,
            bgl_snow_compose,
            bgl_glacier,
            bgl_multi_switch,
            device,
            queue,
            dummy_scalar: HashMap::new(),
            dummy_color: HashMap::new(),
            dummy_out_scalar: HashMap::new(),
            dummy_out_packed: HashMap::new(),
            erosion_scratch: None,
            cache: HashMap::new(),
            spilled_cache: HashMap::new(),
            lru_tick: 0,
            cache_budget_bytes: 1024 * 1024 * 1024,
            disk_spill_dir: None,
            node_cook_ms: HashMap::new(),
            scatter_clouds: HashMap::new(),
            scatter_instances: HashMap::new(),
        }
    }

    pub fn new_headless() -> Result<Self, String> {
        static HEADLESS_GPU: std::sync::OnceLock<Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>), String>> =
            std::sync::OnceLock::new();
        let res = HEADLESS_GPU.get_or_init(|| {
            let instance = wgpu::Instance::default();
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .map_err(|e| format!("Failed to find wgpu adapter: {e}"))?;

            let adapter_limits = adapter.limits();
            let mut limits = wgpu::Limits::default();
            let cap = 512 * 1024 * 1024;
            limits.max_storage_buffer_binding_size =
                adapter_limits.max_storage_buffer_binding_size.min(cap);
            limits.max_buffer_size = adapter_limits.max_buffer_size.min(cap as u64);
            limits.max_storage_buffers_per_shader_stage =
                adapter_limits.max_storage_buffers_per_shader_stage.min(10);

            let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("matgen-headless"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            }))
            .map_err(|e| format!("Failed to create wgpu device: {e}"))?;

            Ok((Arc::new(device), Arc::new(queue)))
        });

        let (device, queue) = res.as_ref().map_err(|e| e.clone())?;
        Ok(Self::new(device.clone(), queue.clone()))
    }

    pub fn dummy_scalar_field(&mut self, res: u32) -> GpuField {
        self.dummy_scalar
            .entry(res)
            .or_insert_with(|| {
                GpuField::create_storage(&self.device, res, res, FieldFormat::ScalarF32, "dummy-scalar")
            })
            .clone()
    }

    pub fn dummy_color_field(&mut self, res: u32) -> GpuField {
        self.dummy_color
            .entry(res)
            .or_insert_with(|| {
                GpuField::create_storage(&self.device, res, res, FieldFormat::RgbaU8Packed, "dummy-color")
            })
            .clone()
    }

    fn dummy_rw_scalar(&mut self, res: u32) -> GpuField {
        self.dummy_out_scalar
            .entry(res)
            .or_insert_with(|| {
                GpuField::create_storage(&self.device, res, res, FieldFormat::ScalarF32, "dummy-rw-scalar")
            })
            .clone()
    }

    fn dummy_rw_packed(&mut self, res: u32) -> GpuField {
        self.dummy_out_packed
            .entry(res)
            .or_insert_with(|| {
                GpuField::create_storage(&self.device, res, res, FieldFormat::RgbaU8Packed, "dummy-rw-packed")
            })
            .clone()
    }

    fn make_uniform_buf(&self, u: &NodeUniforms) -> wgpu::Buffer {
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("node-uniform"),
            size: std::mem::size_of::<NodeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf, 0, bytes_of(u));
        buf
    }

    fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        res: u32,
    ) {
        let wg = (res + 15) / 16;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(wg, wg, 1);
    }

    fn ensure_erosion_scratch(&mut self, res: u32) {
        let rebuild = self
            .erosion_scratch
            .as_ref()
            .map(|s| s.resolution != res)
            .unwrap_or(true);
        if rebuild {
            self.erosion_scratch = Some(ErosionScratch::new(&self.device, res));
        }
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
        for entry in self.spilled_cache.values() {
            let _ = std::fs::remove_file(&entry.path);
        }
        self.spilled_cache.clear();
        self.node_cook_ms.clear();
        self.scatter_clouds.clear();
        self.scatter_instances.clear();
        self.erosion_scratch = None;
    }

    pub fn cache_bytes(&self) -> u64 {
        self.cache.values().map(|c| c.field.byte_len()).sum()
    }

    pub fn set_cache_budget_bytes(&mut self, bytes: u64) {
        self.cache_budget_bytes = bytes;
    }

    pub fn set_disk_spill_dir(&mut self, dir: Option<PathBuf>) {
        self.disk_spill_dir = dir;
    }

    pub fn spilled_count(&self) -> usize {
        self.spilled_cache.len()
    }

    pub fn node_cook_ms(&self) -> &HashMap<(usize, NodeId), f32> {
        &self.node_cook_ms
    }

    pub fn resolve_compare_height(&self, doc: &GraphDoc) -> Option<GpuField> {
        let (sheet, node_id, pin) = doc.compare_node?;
        let f = self.get_cached_output_in_sheet(sheet, node_id, pin)?;
        if f.format == FieldFormat::ScalarF32 {
            Some(f.clone())
        } else {
            None
        }
    }

    fn is_heavy_node(node: &TerrainNode) -> bool {
        matches!(
            node,
            TerrainNode::HydraulicErosion { .. }
                | TerrainNode::ThermalErosion { .. }
                | TerrainNode::ColorErosion { .. }
                | TerrainNode::RiversLakes { .. }
                | TerrainNode::Snowfield { .. }
                | TerrainNode::Glacier { .. }
                | TerrainNode::AmbientOcclusion { .. }
        )
    }

    fn try_cache_or_spill_hit(
        &mut self,
        key: (u64, NodeId, usize),
        expected_hash: Option<u64>,
        resolution: u32,
        tick: u64,
    ) -> bool {
        if let Some(c) = self.cache.get_mut(&key) {
            let ok = c.resolution == resolution
                && expected_hash.map(|h| c.hash == h).unwrap_or(true);
            if ok {
                c.last_used_tick = tick;
                return true;
            }
        }
        if let Some(sp) = self.spilled_cache.get(&key).cloned() {
            let ok = sp.resolution == resolution
                && expected_hash.map(|h| sp.hash == h).unwrap_or(true);
            if ok {
                if let Ok(bytes) = std::fs::read(&sp.path) {
                    let field = GpuField::create_storage(
                        &self.device,
                        sp.resolution,
                        sp.resolution,
                        sp.format,
                        "spill-restore",
                    );
                    if bytes.len() as u64 == field.byte_len() {
                        self.queue.write_buffer(&field.buffer, 0, &bytes);
                        self.cache.insert(
                            key,
                            CachedOutput {
                                hash: sp.hash,
                                resolution: sp.resolution,
                                field,
                                last_used_tick: tick,
                                frozen: sp.frozen,
                                heavy: sp.heavy,
                            },
                        );
                        return true;
                    }
                }
            }
        }
        false
    }

    fn enforce_cache_budget(&mut self, active_keys: &HashSet<(u64, NodeId, usize)>) {
        while self.cache_bytes() > self.cache_budget_bytes {
            let victim = self
                .cache
                .iter()
                .filter(|(k, _)| !active_keys.contains(k))
                .min_by_key(|(_, v)| (v.frozen as u8, v.last_used_tick))
                .map(|(k, _)| *k)
                .or_else(|| {
                    self.cache
                        .iter()
                        .min_by_key(|(_, v)| (v.frozen as u8, v.last_used_tick))
                        .map(|(k, _)| *k)
                });
            let Some(key) = victim else {
                break;
            };
            let Some(entry) = self.cache.remove(&key) else {
                break;
            };
            if entry.heavy || entry.frozen {
                if let Some(ref spill_dir) = self.disk_spill_dir {
                    let _ = std::fs::create_dir_all(spill_dir);
                    let path = spill_dir.join(format!(
                        "spill_{}_{}_{}_{:016x}.bin",
                        key.0, key.1.0, key.2, entry.hash
                    ));
                    let bytes = read_buffer_bytes(
                        &self.device,
                        &self.queue,
                        &entry.field.buffer,
                        entry.field.byte_len(),
                    );
                    if std::fs::write(&path, bytes).is_ok() {
                        self.spilled_cache.insert(
                            key,
                            SpilledEntry {
                                hash: entry.hash,
                                resolution: entry.resolution,
                                format: entry.field.format,
                                path,
                                frozen: entry.frozen,
                                heavy: entry.heavy,
                            },
                        );
                    }
                }
            }
        }
    }

    pub fn get_scatter_points(&self, sheet: usize, node: NodeId) -> Option<&[ScatterPoint]> {
        self.scatter_clouds
            .get(&(sheet as u64, node))
            .map(|v| v.as_slice())
    }

    pub fn all_scatter_points(&self) -> Vec<ScatterPoint> {
        let mut all = Vec::new();
        for pts in self.scatter_clouds.values() {
            all.extend_from_slice(pts);
        }
        all
    }

    pub fn get_scatter_instances(&self, sheet: usize, node: NodeId) -> Option<&[ScatterInstance]> {
        self.scatter_instances
            .get(&(sheet as u64, node))
            .map(|v| v.as_slice())
    }

    pub fn all_scatter_instances(&self) -> Vec<ScatterInstance> {
        let mut all = Vec::new();
        for pts in self.scatter_instances.values() {
            all.extend_from_slice(pts);
        }
        all
    }

    pub fn get_cached_output(&self, node: NodeId, output_idx: usize) -> Option<&GpuField> {
        self.get_cached_output_in_sheet(0, node, output_idx)
    }

    pub fn get_cached_output_in_sheet(
        &self,
        sheet: usize,
        node: NodeId,
        output_idx: usize,
    ) -> Option<&GpuField> {
        self.cache.get(&(sheet as u64, node, output_idx)).map(|c| &c.field)
    }

    pub fn get_output_node_fields(&self, doc: &GraphDoc) -> (Option<GpuField>, Option<GpuField>, [Option<GpuField>; 4]) {
        let Some((sheet_idx, out_id)) = doc.find_output_node_global() else {
            return (None, None, [None, None, None, None]);
        };
        let Some(snarl) = doc.snarl_at(sheet_idx) else {
            return (None, None, [None, None, None, None]);
        };
        let get = |in_idx: usize| -> Option<GpuField> {
            let upstream = upstream_in_snarl(snarl, out_id, in_idx)?;
            self.get_cached_output_in_sheet(sheet_idx, upstream.node, upstream.output)
                .cloned()
        };
        (get(0), get(1), [get(2), get(3), get(4), get(5)])
    }

    pub fn get_output_hole_mask(&self, doc: &GraphDoc) -> Option<GpuField> {
        let (sheet_idx, out_id) = doc.find_output_node_global()?;
        let snarl = doc.snarl_at(sheet_idx)?;
        let upstream = upstream_in_snarl(snarl, out_id, 6)?;
        self.get_cached_output_in_sheet(sheet_idx, upstream.node, upstream.output)
            .cloned()
    }

    pub fn resolve_inspected_fields(
        &self,
        doc: &GraphDoc,
    ) -> (Option<GpuField>, Option<GpuField>, Option<GpuField>, String) {
        let (out_h, out_c, _) = self.get_output_node_fields(doc);

        if let Some((node_id, pin_idx)) = doc.inspected {
            let sheet_idx = doc.inspected_sheet;
            if let Some(node) = doc.snarl_at(sheet_idx).and_then(|s| s.get_node(node_id)) {
                if matches!(node, TerrainNode::Output) {
                    return (out_h, out_c, None, "Output".to_string());
                }
                let specs = node.output_specs();
                let spec = specs.get(pin_idx).cloned();
                let field = self
                    .get_cached_output_in_sheet(sheet_idx, node_id, pin_idx)
                    .cloned();
                let label = if let Some(s) = spec.as_ref() {
                    if specs.len() > 1 {
                        format!("{}.{}", node.display_title(), s.name)
                    } else {
                        node.display_title()
                    }
                } else {
                    node.display_title()
                };

                if let Some(f) = field {
                    return match f.format {
                        FieldFormat::RgbaU8Packed => (out_h, Some(f), None, label),
                        FieldFormat::ScalarF32 => {
                            let is_mask = matches!(
                                spec.map(|s| s.socket),
                                Some(SocketType::Mask)
                            );
                            if is_mask {
                                let base_h = out_h.or_else(|| Some(f.clone()));
                                (base_h, None, Some(f), label)
                            } else {
                                (Some(f), None, None, label)
                            }
                        }
                    };
                }
            }
        }
        (out_h, out_c, None, "Output".to_string())
    }

    pub fn evaluate(&mut self, doc: &GraphDoc, resolution: u32) -> EvalResult {
        let never_cancel = AtomicBool::new(false);
        self.evaluate_cancellable(
            doc,
            resolution,
            0,
            EvalProfile::Preview,
            &never_cancel,
            &mut |_| {},
        )
        .unwrap_or(EvalResult {
            cache_hits: 0,
            nodes_dispatched: 0,
            eval_ms: 0.0,
        })
    }

    pub fn evaluate_cancellable(
        &mut self,
        doc: &GraphDoc,
        resolution: u32,
        generation: u64,
        profile: EvalProfile,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(EvalProgress),
    ) -> Option<EvalResult> {
        let start = Instant::now();
        let doc_cow: Cow<'_, GraphDoc> = if doc.meta.param_exprs.is_empty() {
            Cow::Borrowed(doc)
        } else {
            Cow::Owned(resolve_graph_expressions(doc))
        };
        let doc = doc_cow.as_ref();
        let order = doc.global_topo_order();
        let total_nodes = order.len().max(1);
        let world_uniform = doc.world_bounds.uniform_world(resolution, resolution);
        self.lru_tick = self.lru_tick.wrapping_add(1);
        let tick = self.lru_tick;

        let sheet_count = doc.sheet_count() as u64;
        self.cache.retain(|&(scope, nid, _), _| {
            if scope < sheet_count {
                doc.snarl_at(scope as usize)
                    .and_then(|s| s.get_node(nid))
                    .is_some()
            } else {
                true
            }
        });
        self.spilled_cache.retain(|&(scope, nid, _), _| {
            if scope < sheet_count {
                doc.snarl_at(scope as usize)
                    .and_then(|s| s.get_node(nid))
                    .is_some()
            } else {
                true
            }
        });

        let mut cache_hits = 0usize;
        let mut nodes_dispatched = 0usize;
        let mut portal_bus: HashMap<String, (u64, GpuField)> = HashMap::new();
        let mut active_keys: HashSet<(u64, NodeId, usize)> = HashSet::new();

        for (idx, (sheet_idx, node_id)) in order.into_iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                on_progress(EvalProgress {
                    generation,
                    current_node: "Cancelled".to_string(),
                    completed_nodes: idx,
                    total_nodes,
                    percent: idx as f32 / total_nodes as f32,
                    elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
                    profile,
                    cancelled: true,
                });
                return None;
            }

            let Some(snarl) = doc.snarl_at(sheet_idx) else {
                continue;
            };
            let Some(node) = snarl.get_node(node_id).cloned() else {
                continue;
            };
            if matches!(node, TerrainNode::Output) {
                on_progress(EvalProgress {
                    generation,
                    current_node: "Output".to_string(),
                    completed_nodes: idx + 1,
                    total_nodes,
                    percent: (idx + 1) as f32 / total_nodes as f32,
                    elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
                    profile,
                    cancelled: false,
                });
                continue;
            }

            let node_start = Instant::now();
            let scope = sheet_idx as u64;
            let flags = doc.node_flags(sheet_idx, node_id);
            let mut hasher = DefaultHasher::new();
            scope.hash(&mut hasher);
            resolution.hash(&mut hasher);
            doc.world_seed.hash(&mut hasher);
            doc.world_bounds.hash_into(&mut hasher);
            flags.bypassed.hash(&mut hasher);
            let active_mods = flags.active_modifiers();
            for m in &active_mods {
                m.hash_into(&mut hasher);
            }
            node.hash_params(&mut hasher);
            if let TerrainNode::FileInput { path, .. } = &node {
                file_fingerprint(path).hash(&mut hasher);
            } else if let TerrainNode::Stamp { custom_path, .. } = &node {
                file_fingerprint(custom_path).hash(&mut hasher);
            }

            let in_count = node.input_specs().len();
            let mut input_fields: Vec<Option<GpuField>> = Vec::with_capacity(in_count);
            let mut input_hashes: Vec<u64> = Vec::with_capacity(in_count);

            for in_idx in 0..in_count {
                if let Some(up) = upstream_in_snarl(snarl, node_id, in_idx) {
                    let up_key = (scope, up.node, up.output);
                    if self.try_cache_or_spill_hit(up_key, None, resolution, tick) {
                        let cached = &self.cache[&up_key];
                        cached.hash.hash(&mut hasher);
                        input_hashes.push(cached.hash);
                        input_fields.push(Some(cached.field.clone()));
                        active_keys.insert(up_key);
                    } else {
                        0u64.hash(&mut hasher);
                        input_hashes.push(0);
                        input_fields.push(None);
                    }
                } else {
                    0u64.hash(&mut hasher);
                    input_hashes.push(0);
                    input_fields.push(None);
                }
            }

            // Include upstream portal hash for PortalIn
            if let TerrainNode::PortalIn { name, .. } = &node {
                if let Some((phash, _)) = portal_bus.get(name) {
                    phash.hash(&mut hasher);
                } else {
                    0u64.hash(&mut hasher);
                }
            }

            let node_hash = hasher.finish();

            let (dispatched, hits, was_cancelled) = self.eval_single_node(
                scope,
                node_id,
                &node,
                node_hash,
                flags.bypassed,
                flags.frozen,
                &active_mods,
                tick,
                &input_fields,
                &input_hashes,
                resolution,
                world_uniform,
                doc.world_seed,
                cancel,
                &mut portal_bus,
                0,
            );
            if was_cancelled {
                on_progress(EvalProgress {
                    generation,
                    current_node: node.display_title(),
                    completed_nodes: idx,
                    total_nodes,
                    percent: idx as f32 / total_nodes as f32,
                    elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
                    profile,
                    cancelled: true,
                });
                return None;
            }
            for o in 0..node.output_specs().len() {
                active_keys.insert((scope, node_id, o));
            }
            self.node_cook_ms.insert(
                (sheet_idx, node_id),
                node_start.elapsed().as_secs_f32() * 1000.0,
            );
            nodes_dispatched += dispatched;
            cache_hits += hits;

            on_progress(EvalProgress {
                generation,
                current_node: node.display_title(),
                completed_nodes: idx + 1,
                total_nodes,
                percent: (idx + 1) as f32 / total_nodes as f32,
                elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
                profile,
                cancelled: false,
            });
        }

        self.enforce_cache_budget(&active_keys);

        Some(EvalResult {
            cache_hits,
            nodes_dispatched,
            eval_ms: start.elapsed().as_secs_f32() * 1000.0,
        })
    }

    /// Evaluates high-resolution heightfields (`> 4096`) via tiled `WorldBounds` chunks
    /// so every single GPU storage buffer remains safely under hardware limits.
    pub fn evaluate_tiled_heightfield(
        &mut self,
        doc: &GraphDoc,
        target_res: u32,
        max_tile_res: u32,
    ) -> Result<Vec<f32>, String> {
        let max_tile = max_tile_res.max(128);
        if target_res <= max_tile {
            self.evaluate(doc, target_res);
            let (out_h, _, _) = self.get_output_node_fields(doc);
            let hf = out_h.ok_or_else(|| "Output node has no connected Height input".to_string())?;
            return Ok(read_scalar_field(&self.device, &self.queue, &hf));
        }

        let tiles = (target_res as f32 / max_tile as f32).ceil() as u32;
        let tile_res = (target_res / tiles).max(64);
        let orig = doc.world_bounds;
        let denom = (target_res.saturating_sub(1)).max(1) as f32;
        let mut stitched = vec![0.0f32; (target_res as usize) * (target_res as usize)];

        for ty in 0..tiles {
            for tx in 0..tiles {
                let x0 = tx * tile_res;
                let y0 = ty * tile_res;
                let w = if tx + 1 == tiles {
                    target_res - x0
                } else {
                    tile_res
                };
                let h = if ty + 1 == tiles {
                    target_res - y0
                } else {
                    tile_res
                };
                let side = w.max(h);
                let mut tile_doc = doc.clone();
                tile_doc.world_bounds.halo_px = 0;
                tile_doc.world_bounds.origin_xz_m = orig.origin_xz_m
                    + Vec2::new(x0 as f32 / denom, y0 as f32 / denom) * orig.size_xz_m;
                tile_doc.world_bounds.size_xz_m =
                    orig.size_xz_m * ((side.saturating_sub(1).max(1) as f32) / denom);

                self.evaluate(&tile_doc, side);
                let (out_h, _, _) = self.get_output_node_fields(&tile_doc);
                let hf = out_h
                    .ok_or_else(|| "Output node has no connected Height input".to_string())?;
                let tile_data = read_scalar_field(&self.device, &self.queue, &hf);
                for ly in 0..h {
                    let dst_row = ((y0 + ly) as usize) * (target_res as usize) + (x0 as usize);
                    let src_row = (ly as usize) * (side as usize);
                    stitched[dst_row..dst_row + (w as usize)]
                        .copy_from_slice(&tile_data[src_row..src_row + (w as usize)]);
                }
            }
        }
        Ok(stitched)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_single_node(
        &mut self,
        scope: u64,
        node_id: NodeId,
        node: &TerrainNode,
        node_hash: u64,
        bypassed: bool,
        frozen: bool,
        modifiers: &[InlineModifier],
        tick: u64,
        input_fields: &[Option<GpuField>],
        input_hashes: &[u64],
        resolution: u32,
        world_uniform: [f32; 4],
        world_seed: u64,
        cancel: &AtomicBool,
        portal_bus: &mut HashMap<String, (u64, GpuField)>,
        depth: u32,
    ) -> (usize, usize, bool) {
        if cancel.load(Ordering::Relaxed) {
            return (0, 0, true);
        }
        let dummy_s = self.dummy_scalar_field(resolution);
        let dummy_c = self.dummy_color_field(resolution);
        let dummy_rw_s = self.dummy_rw_scalar(resolution);
        let dummy_rw_c = self.dummy_rw_packed(resolution);
        let heavy = Self::is_heavy_node(node);

        // PortalOut forwards its input field onto the portal bus even if cached
        if let TerrainNode::PortalOut { name, socket } = node {
            let field = input_fields
                .first()
                .and_then(|f| f.clone())
                .unwrap_or_else(|| match socket {
                    SocketType::Color => dummy_c.clone(),
                    _ => dummy_s.clone(),
                });
            let in_h = input_hashes.first().copied().unwrap_or(0);
            portal_bus.insert(name.clone(), (in_h, field));
            return (0, 1, false);
        }

        if let TerrainNode::PortalIn { name, socket } = node {
            let field = portal_bus
                .get(name)
                .map(|(_, f)| f.clone())
                .unwrap_or_else(|| match socket {
                    SocketType::Color => dummy_c.clone(),
                    _ => dummy_s.clone(),
                });
            self.cache.insert(
                (scope, node_id, 0),
                CachedOutput {
                    hash: node_hash,
                    resolution,
                    field,
                    last_used_tick: tick,
                    frozen,
                    heavy: false,
                },
            );
            return (0, 1, false);
        }

        if let TerrainNode::Reroute { socket } = node {
            let field = input_fields
                .first()
                .and_then(|f| f.clone())
                .unwrap_or_else(|| match socket {
                    SocketType::Color => dummy_c.clone(),
                    _ => dummy_s.clone(),
                });
            self.cache.insert(
                (scope, node_id, 0),
                CachedOutput {
                    hash: node_hash,
                    resolution,
                    field,
                    last_used_tick: tick,
                    frozen,
                    heavy: false,
                },
            );
            return (0, 1, false);
        }

        let out_specs = node.output_specs();
        let out_count = out_specs.len();

        // Bypass / Mute: pass first compatible input directly through without GPU work
        if bypassed && out_count > 0 {
            let in_specs = node.input_specs();
            let first_out_sock = out_specs[0].socket;
            let pass_field = in_specs
                .iter()
                .enumerate()
                .find(|(_, s)| s.socket.is_compatible_with(first_out_sock))
                .and_then(|(idx, _)| input_fields.get(idx).and_then(|f| f.clone()));
            if let Some(pf) = pass_field {
                for (o, spec) in out_specs.iter().enumerate() {
                    let f = if o == 0 {
                        pf.clone()
                    } else if spec.socket == SocketType::Color {
                        dummy_c.clone()
                    } else {
                        dummy_s.clone()
                    };
                    self.cache.insert(
                        (scope, node_id, o),
                        CachedOutput {
                            hash: node_hash,
                            resolution,
                            field: f,
                            last_used_tick: tick,
                            frozen,
                            heavy: false,
                        },
                    );
                }
                return (0, 1, false);
            }
        }

        // Freeze / Cache-Lock: reuse cached/spilled output at matching resolution regardless of hash
        if frozen
            && out_count > 0
            && (0..out_count)
                .all(|o| self.try_cache_or_spill_hit((scope, node_id, o), None, resolution, tick))
        {
            return (0, 1, false);
        }

        let all_cached = out_count > 0
            && (0..out_count).all(|o| {
                self.try_cache_or_spill_hit(
                    (scope, node_id, o),
                    Some(node_hash),
                    resolution,
                    tick,
                )
            });
        if all_cached {
            return (0, 1, false);
        }

        if let TerrainNode::Group { def_json, .. } = node {
            if depth >= 8 {
                return (0, 0, false);
            }
            let Ok(def) = serde_json::from_str::<MacroDef>(def_json) else {
                return (0, 0, false);
            };
            let mut sub_hasher = DefaultHasher::new();
            scope.hash(&mut sub_hasher);
            node_id.hash(&mut sub_hasher);
            let sub_scope = sub_hasher.finish();

            let mut dispatched_acc = 0usize;
            let mut hits_acc = 0usize;
            let order = topo_order(&def.snarl);
            for sub_id in order {
                let Some(sub_node) = def.snarl.get_node(sub_id).cloned() else {
                    continue;
                };
                if matches!(sub_node, TerrainNode::Output) {
                    continue;
                }
                let mut sh = DefaultHasher::new();
                sub_scope.hash(&mut sh);
                resolution.hash(&mut sh);
                world_seed.hash(&mut sh);
                for f in world_uniform {
                    f.to_bits().hash(&mut sh);
                }
                sub_node.hash_params(&mut sh);
                if let TerrainNode::FileInput { path, .. } = &sub_node {
                    file_fingerprint(path).hash(&mut sh);
                }

                let scount = sub_node.input_specs().len();
                let mut s_fields = Vec::with_capacity(scount);
                let mut s_hashes = Vec::with_capacity(scount);

                for in_idx in 0..scount {
                    if let Some(up) = upstream_in_snarl(&def.snarl, sub_id, in_idx) {
                        if let Some(cached) = self.cache.get(&(sub_scope, up.node, up.output)) {
                            cached.hash.hash(&mut sh);
                            s_hashes.push(cached.hash);
                            s_fields.push(Some(cached.field.clone()));
                        } else {
                            0u64.hash(&mut sh);
                            s_hashes.push(0);
                            s_fields.push(None);
                        }
                    } else if let Some((ext_idx, _)) = def
                        .inputs
                        .iter()
                        .enumerate()
                        .find(|(_, b)| b.target_node == sub_id && b.target_input == in_idx)
                    {
                        let eh = input_hashes.get(ext_idx).copied().unwrap_or(0);
                        let ef = input_fields.get(ext_idx).and_then(|f| f.clone());
                        eh.hash(&mut sh);
                        s_hashes.push(eh);
                        s_fields.push(ef);
                    } else {
                        0u64.hash(&mut sh);
                        s_hashes.push(0);
                        s_fields.push(None);
                    }
                }
                let sub_hash = sh.finish();
                let (d, h, cancelled) = self.eval_single_node(
                    sub_scope,
                    sub_id,
                    &sub_node,
                    sub_hash,
                    false,
                    false,
                    &[],
                    tick,
                    &s_fields,
                    &s_hashes,
                    resolution,
                    world_uniform,
                    world_seed,
                    cancel,
                    portal_bus,
                    depth + 1,
                );
                if cancelled {
                    return (dispatched_acc, hits_acc, true);
                }
                dispatched_acc += d;
                hits_acc += h;
            }

            for (out_idx, bind) in def.outputs.iter().enumerate() {
                let field = self
                    .cache
                    .get(&(sub_scope, bind.source_node, bind.source_output))
                    .map(|c| c.field.clone())
                    .unwrap_or_else(|| match bind.socket {
                        SocketType::Color => dummy_c.clone(),
                        _ => dummy_s.clone(),
                    });
                self.cache.insert(
                    (scope, node_id, out_idx),
                    CachedOutput {
                        hash: node_hash,
                        resolution,
                        field,
                        last_used_tick: tick,
                        frozen,
                        heavy: false,
                    },
                );
            }
            return (dispatched_acc, hits_acc, false);
        }

        if let TerrainNode::FileInput {
            path,
            is_color,
            normalize,
            invert,
            r16_size,
        } = node
        {
            let field = load_external_field(
                &self.device,
                &self.queue,
                path,
                resolution,
                *is_color,
                *normalize,
                *invert,
                *r16_size,
            )
            .unwrap_or_else(|_| {
                if *is_color {
                    dummy_c.clone()
                } else {
                    dummy_s.clone()
                }
            });
            self.cache.insert(
                (scope, node_id, 0),
                CachedOutput {
                    hash: node_hash,
                    resolution,
                    field,
                    last_used_tick: tick,
                    frozen,
                    heavy: false,
                },
            );
            return (1, 0, false);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(node.title()),
            });

        let mut outputs: Vec<(usize, GpuField)> = Vec::new();
        let mut uniform = NodeUniforms::default();
        uniform.u[0] = resolution;
        uniform.world = world_uniform;

        match node {
                TerrainNode::Perlin {
                    scale,
                    octaves,
                    persistence,
                    lacunarity,
                    seed,
                    offset,
                } => {
                    uniform.u[1] = *octaves;
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.p0 = [*scale, *persistence, *lacunarity, 0.0];
                    uniform.p1 = [offset[0], offset[1], 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "perlin");
                    self.run_prim(&mut encoder, &self.cs_perlin, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Ridged {
                    scale,
                    octaves,
                    lacunarity,
                    gain,
                    sharpness,
                    seed,
                } => {
                    uniform.u[1] = *octaves;
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.p0 = [*scale, *lacunarity, *gain, *sharpness];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "ridged");
                    self.run_prim(&mut encoder, &self.cs_ridged, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Voronoi {
                    scale,
                    jitter,
                    mode,
                    metric,
                    invert,
                    seed,
                } => {
                    uniform.u[1] = match mode {
                        VoronoiMode::F1 => 0,
                        VoronoiMode::F2 => 1,
                        VoronoiMode::F2MinusF1 => 2,
                        VoronoiMode::SmoothF1 => 3,
                    };
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    let metric_bits = match metric {
                        DistanceMetric::Euclidean => 0,
                        DistanceMetric::Manhattan => 1,
                        DistanceMetric::Chebyshev => 2,
                    };
                    uniform.u[3] = (if *invert { 1 } else { 0 }) | (metric_bits << 1);
                    uniform.p0 = [*scale, *jitter, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "voronoi");
                    self.run_prim(&mut encoder, &self.cs_voronoi, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Noise {
                    basis,
                    fractal,
                    scale_m,
                    octaves,
                    persistence,
                    lacunarity,
                    anisotropy,
                    rotation_deg,
                    offset,
                    seed,
                } => {
                    let freq0 = (crate::core::heightfield::DEFAULT_WORLD_REF_M / scale_m.max(1.0)).clamp(0.05, 64.0);
                    let rot = rotation_deg.to_radians();
                    let basis_u = match basis {
                        NoiseBasis::Perlin => 0,
                        NoiseBasis::Simplex => 1,
                        NoiseBasis::Value => 2,
                        NoiseBasis::Worley => 3,
                        NoiseBasis::Gabor => 4,
                        NoiseBasis::Curl => 5,
                    };
                    let fractal_u = match fractal {
                        FractalMode::Single => 0,
                        FractalMode::Fbm => 1,
                        FractalMode::Ridged => 2,
                        FractalMode::Billow => 3,
                        FractalMode::Hybrid => 4,
                        FractalMode::Swiss => 5,
                        FractalMode::Jordan => 6,
                    };
                    uniform.u[1] = *octaves;
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = basis_u | (fractal_u << 4);
                    uniform.p0 = [freq0, *persistence, *lacunarity, *anisotropy];
                    uniform.p1 = [rot.cos(), rot.sin(), offset[0], offset[1]];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "noise");
                    self.run_prim(&mut encoder, &self.cs_noise, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::PolygonShape {
                    sides,
                    radius,
                    softness,
                    angle_deg,
                    star_ratio,
                } => {
                    let n = (*sides).max(3) as usize;
                    let ang0 = angle_deg.to_radians();
                    let outer_r = (*radius).max(0.02);
                    let inner_r = outer_r * star_ratio.clamp(0.15, 1.0);
                    let soft = (*softness).max(1e-4);
                    let is_star = (*star_ratio - 1.0).abs() > 1e-3;
                    let vcount = if is_star { n * 2 } else { n };
                    let mut verts = Vec::with_capacity(vcount);
                    for i in 0..vcount {
                        let a = ang0 + (i as f32 / vcount as f32) * std::f32::consts::TAU;
                        let r = if is_star && i % 2 == 1 { inner_r } else { outer_r };
                        verts.push([0.5 + a.cos() * r, 0.5 + a.sin() * r]);
                    }
                    let denom = (resolution.saturating_sub(1)).max(1) as f32;
                    let data: Vec<f32> = (0..(resolution as usize * resolution as usize))
                        .into_par_iter()
                        .map(|idx| {
                            let x = (idx % resolution as usize) as f32 / denom;
                            let y = (idx / resolution as usize) as f32 / denom;
                            let mut inside = false;
                            let mut min_d = f32::MAX;
                            for i in 0..vcount {
                                let p0 = verts[i];
                                let p1 = verts[(i + 1) % vcount];
                                if ((p0[1] > y) != (p1[1] > y))
                                    && (x < (p1[0] - p0[0]) * (y - p0[1]) / ((p1[1] - p0[1]) + 1e-8) + p0[0])
                                {
                                    inside = !inside;
                                }
                                let ex = p1[0] - p0[0];
                                let ey = p1[1] - p0[1];
                                let len2 = (ex * ex + ey * ey).max(1e-8);
                                let t = (((x - p0[0]) * ex + (y - p0[1]) * ey) / len2).clamp(0.0, 1.0);
                                let dx = x - (p0[0] + ex * t);
                                let dy = y - (p0[1] + ey * t);
                                min_d = min_d.min((dx * dx + dy * dy).sqrt());
                            }
                            let sd = if inside { min_d } else { -min_d };
                            let u = ((sd / soft) + 0.5).clamp(0.0, 1.0);
                            u * u * (3.0 - 2.0 * u)
                        })
                        .collect();
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "polygon");
                    self.queue.write_buffer(&out.buffer, 0, cast_slice(&data));
                    outputs.push((0, out));
                }
                TerrainNode::TectonicPlates {
                    plates,
                    uplift_height,
                    subduction_depth,
                    ridge_width,
                    seed,
                } => {
                    uniform.u[1] = *plates;
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.p0 = [*uplift_height, *subduction_depth, *ridge_width, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "tectonic");
                    self.run_prim(&mut encoder, &self.cs_tectonic_plates, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Mountain {
                    scale,
                    height,
                    ridge_strength,
                    falloff,
                    seed,
                } => {
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.p0 = [*scale, *height, *ridge_strength, *falloff];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "mountain");
                    self.run_prim(&mut encoder, &self.cs_mountain, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::GeoPrimitive {
                    kind,
                    scale_m,
                    height,
                    sharpness,
                    asymmetry,
                    detail,
                    angle_deg,
                    seed,
                } => {
                    let freq = (crate::core::heightfield::DEFAULT_WORLD_REF_M / scale_m.max(10.0)).clamp(0.2, 24.0);
                    uniform.u[1] = match kind {
                        GeoPrimitiveKind::MountainRange => 0,
                        GeoPrimitiveKind::Volcano => 1,
                        GeoPrimitiveKind::Canyon => 2,
                        GeoPrimitiveKind::Mesa => 3,
                        GeoPrimitiveKind::Island => 4,
                        GeoPrimitiveKind::SandDunes => 5,
                        GeoPrimitiveKind::FaultEscarpment => 6,
                        GeoPrimitiveKind::FoldedRidges => 7,
                        GeoPrimitiveKind::Badlands => 8,
                        GeoPrimitiveKind::GlacialValley => 9,
                    };
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.p0 = [freq, *height, *sharpness, *asymmetry];
                    uniform.p1 = [*detail, *angle_deg, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "geo-prim");
                    self.run_prim(&mut encoder, &self.cs_geo_primitive, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Crater {
                    radius,
                    rim_height,
                    rim_width,
                    floor_depth,
                    breakup,
                    seed,
                } => {
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.p0 = [*radius, *rim_height, *rim_width, *floor_depth];
                    uniform.p1 = [*breakup, 0.0, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "crater");
                    self.run_prim(&mut encoder, &self.cs_crater, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Gradient {
                    kind,
                    angle,
                    falloff,
                    invert,
                } => {
                    uniform.u[1] = match kind {
                        GradientKind::Linear => 0,
                        GradientKind::Radial => 1,
                        GradientKind::Cone => 2,
                        GradientKind::Plateau => 3,
                        GradientKind::Angular => 4,
                    };
                    uniform.u[3] = if *invert { 1 } else { 0 };
                    uniform.p0 = [*angle, *falloff, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "gradient");
                    self.run_prim(&mut encoder, &self.cs_gradient, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Combine {
                    mode,
                    ratio,
                    smoothness,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let b = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[2].is_some();
                    let mask = input_fields[2].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = match mode {
                        CombineMode::Add => 0,
                        CombineMode::Subtract => 1,
                        CombineMode::Multiply => 2,
                        CombineMode::Max => 3,
                        CombineMode::Min => 4,
                        CombineMode::Screen => 5,
                        CombineMode::Overlay => 6,
                        CombineMode::Blend => 7,
                        CombineMode::Divide => 8,
                        CombineMode::Average => 9,
                        CombineMode::SmoothMin => 10,
                        CombineMode::SmoothMax => 11,
                        CombineMode::Difference => 12,
                        CombineMode::HeightBlend => 13,
                    };
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*ratio, *smoothness, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "combine");
                    self.run_filter(&mut encoder, &self.cs_combine, &uniform, a, b, mask, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::MultiSwitch { index, blend } => {
                    let f0 = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let f1 = input_fields[1].as_ref().unwrap_or(f0);
                    let f2 = input_fields[2].as_ref().unwrap_or(f1);
                    let f3 = input_fields[3].as_ref().unwrap_or(f2);
                    let has_sel = input_fields[4].is_some();
                    let sel = input_fields[4].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = *index;
                    uniform.u[3] = if has_sel { 1 } else { 0 };
                    uniform.p0 = [*blend, 0.0, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "multi-switch");
                    let ubuf = self.make_uniform_buf(&uniform);
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.bgl_multi_switch,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: f0.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: f1.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: f2.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: f3.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: sel.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 6, resource: out.buffer.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_multi_switch, &bg, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Warp {
                    strength,
                    frequency,
                    octaves,
                    seed,
                    passes,
                    direction_deg,
                    directional_bias,
                    curl_mode,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_field = input_fields[1].is_some();
                    let field_b = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields.get(2).and_then(|o| o.as_ref()).is_some();
                    let mask = input_fields.get(2).and_then(|o| o.as_ref()).unwrap_or(&dummy_s);
                    let dir = direction_deg.to_radians();
                    uniform.u[1] = *octaves;
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = (if has_field { 1 } else { 0 })
                        | (if has_mask { 2 } else { 0 })
                        | (if *curl_mode { 4 } else { 0 })
                        | ((*passes).clamp(1, 8) << 4);
                    uniform.p0 = [*strength, *frequency, *directional_bias, dir.cos()];
                    uniform.p1 = [dir.sin(), 0.0, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "warp");
                    self.run_filter(&mut encoder, &self.cs_warp, &uniform, a, field_b, mask, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::EdgeFalloff {
                    shape,
                    width,
                    power,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = match shape {
                        FalloffShape::Radial => 0,
                        FalloffShape::Box => 1,
                        FalloffShape::Superellipse => 2,
                        FalloffShape::NoiseWarped => 3,
                    };
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.p0 = [*width, *power, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "edge-falloff");
                    self.run_filter(&mut encoder, &self.cs_edge_falloff, &uniform, a, &dummy_s, &dummy_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Terrace {
                    steps,
                    sharpness,
                    uniformity,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = *steps;
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*sharpness, *uniformity, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "terrace");
                    self.run_filter(&mut encoder, &self.cs_terrace, &uniform, a, &dummy_s, mask, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Clamp {
                    min,
                    max,
                    normalize,
                    invert,
                    bias,
                    gain,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let (mut norm_min, mut norm_max) = (0.0f32, 1.0f32);
                    if *normalize {
                        let vals = read_scalar_field(&self.device, &self.queue, a);
                        norm_min = vals.iter().copied().fold(f32::INFINITY, f32::min);
                        norm_max = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        if !norm_min.is_finite() || !norm_max.is_finite() {
                            norm_min = 0.0;
                            norm_max = 1.0;
                        }
                    }
                    uniform.u[3] = (if *normalize { 1 } else { 0 }) | (if *invert { 2 } else { 0 });
                    uniform.p0 = [*min, *max, *bias, *gain];
                    uniform.p1 = [norm_min, norm_max, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "clamp");
                    self.run_filter(&mut encoder, &self.cs_clamp, &uniform, a, &dummy_s, &dummy_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Blur { radius, iterations } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let tmp = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "blur-tmp");
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "blur");
                    uniform.p0 = [*radius, 0.0, 0.0, 0.0];
                    let iters = (*iterations).clamp(1, 16);
                    for i in 0..iters {
                        let src = if i == 0 { a } else { &out };
                        self.run_filter(&mut encoder, &self.cs_blur_h, &uniform, src, &dummy_s, &dummy_s, &tmp, resolution);
                        self.run_filter(&mut encoder, &self.cs_blur_v, &uniform, &tmp, &dummy_s, &dummy_s, &out, resolution);
                    }
                    outputs.push((0, out));
                }
                TerrainNode::ModifierOp { modifier, mix } => {
                    let total = (resolution * resolution) as usize;
                    let src = input_fields[0]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b))
                        .unwrap_or_else(|| vec![0.0; total]);
                    let mut out_cpu = src.clone();
                    apply_inline_modifiers(&mut out_cpu, resolution as usize, std::slice::from_ref(modifier));
                    let m_val = mix.clamp(0.0, 1.0);
                    let mask_cpu = input_fields[1]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b));
                    if let Some(mask) = mask_cpu {
                        out_cpu
                            .par_iter_mut()
                            .enumerate()
                            .for_each(|(i, dst)| {
                                let w = m_val * mask[i].clamp(0.0, 1.0);
                                *dst = src[i] + (*dst - src[i]) * w;
                            });
                    } else if m_val < 0.9999 {
                        out_cpu
                            .par_iter_mut()
                            .enumerate()
                            .for_each(|(i, dst)| {
                                *dst = src[i] + (*dst - src[i]) * m_val;
                            });
                    }
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "modifier-op");
                    self.queue.write_buffer(&out.buffer, 0, cast_slice(&out_cpu));
                    outputs.push((0, out));
                }
                TerrainNode::Transform {
                    scale,
                    rotation_deg,
                    offset,
                    tile_mode,
                    flip_x,
                    flip_y,
                    crop_min,
                    crop_max,
                    filter,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let filter_bits = match filter {
                        ResampleFilter::Nearest => 0,
                        ResampleFilter::Bilinear => 1,
                        ResampleFilter::Bicubic => 2,
                        ResampleFilter::Lanczos2 => 3,
                    };
                    uniform.u[3] = (if *tile_mode { 1 } else { 0 })
                        | (if *flip_x { 2 } else { 0 })
                        | (if *flip_y { 4 } else { 0 })
                        | (filter_bits << 3);
                    uniform.p0 = [*scale, *rotation_deg, offset[0], offset[1]];
                    uniform.p1 = [crop_min[0], crop_min[1], crop_max[0], crop_max[1]];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "transform");
                    self.run_filter(&mut encoder, &self.cs_transform, &uniform, a, &dummy_s, &dummy_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::DropletErosion {
                    droplets,
                    inertia,
                    sediment_capacity,
                    min_slope,
                    erode_speed,
                    deposit_speed,
                    evaporate_speed,
                    gravity,
                    max_steps,
                    radius,
                    seed,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let heights_cpu = read_scalar_field(&self.device, &self.queue, in_h);
                    let rain_cpu = input_fields[1]
                        .as_ref()
                        .map(|m| read_scalar_field(&self.device, &self.queue, m));
                    let hard_cpu = input_fields[2]
                        .as_ref()
                        .map(|m| read_scalar_field(&self.device, &self.queue, m));
                    let seeded = derive_node_seed(world_seed, 0, 0, *seed);
                    let res = simulate_droplet_erosion_with_hardness(
                        &heights_cpu,
                        rain_cpu.as_deref(),
                        hard_cpu.as_deref(),
                        resolution as usize,
                        DropletParams {
                            droplets: *droplets,
                            inertia: *inertia,
                            sediment_capacity: *sediment_capacity,
                            min_slope: *min_slope,
                            erode_speed: *erode_speed,
                            deposit_speed: *deposit_speed,
                            evaporate_speed: *evaporate_speed,
                            gravity: *gravity,
                            max_steps: *max_steps,
                            radius: *radius,
                            seed: seeded,
                        },
                        Some(cancel),
                    );
                    if cancel.load(Ordering::Relaxed) {
                        return (0, 0, true);
                    }
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "drop-h");
                    let out_flow = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "drop-flow");
                    let out_wear = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "drop-wear");
                    let out_dep = self.alloc_field(scope, node_id, 3, resolution, FieldFormat::ScalarF32, "drop-dep");
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&res.height));
                    self.queue.write_buffer(&out_flow.buffer, 0, cast_slice(&res.flow));
                    self.queue.write_buffer(&out_wear.buffer, 0, cast_slice(&res.wear));
                    self.queue.write_buffer(&out_dep.buffer, 0, cast_slice(&res.deposition));
                    outputs.push((0, out_h));
                    outputs.push((1, out_flow));
                    outputs.push((2, out_wear));
                    outputs.push((3, out_dep));
                }
                TerrainNode::HydraulicErosion {
                    iterations,
                    rain_rate,
                    sediment_capacity,
                    erosion_rate,
                    deposition_rate,
                    evaporation,
                    min_slope,
                    downcutting,
                    lateral_erosion,
                    rock_softness,
                    suspended_ratio,
                    strata_strength,
                    strata_freq,
                    strata_tilt_deg,
                    ..
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s).clone();
                    let has_mask = input_fields[1].is_some();
                    let has_hardness = input_fields[2].is_some();
                    let rain_mask = input_fields[1].as_ref().unwrap_or(&dummy_s).clone();
                    let hardness_mask = input_fields[2].as_ref().unwrap_or(&dummy_s).clone();

                    uniform.u[3] = (if has_mask { 1 } else { 0 }) | (if has_hardness { 2 } else { 0 });
                    uniform.p0 = [*rain_rate, *sediment_capacity, *erosion_rate, *deposition_rate];
                    uniform.p1 = [*evaporation, *min_slope, *downcutting, *lateral_erosion];
                    uniform.p2 = [*rock_softness, *suspended_ratio, *strata_strength, *strata_freq];
                    uniform.stops_pos[0] = [*strata_tilt_deg, 0.0, 0.0, 0.0];

                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "hyd-height");
                    let out_flow = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "hyd-flow");
                    let out_wear = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "hyd-wear");
                    let out_dep = self.alloc_field(scope, node_id, 3, resolution, FieldFormat::ScalarF32, "hyd-dep");

                    self.ensure_erosion_scratch(resolution);
                    let scratch = self.erosion_scratch.as_ref().unwrap();
                    let ubuf = self.make_uniform_buf(&uniform);

                    // Init state buffers
                    let bg_init = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hyd-init"),
                        layout: &self.bgl_hyd_init,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: in_h.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: out_h.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: scratch.water_a.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: out_flow.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 6, resource: scratch.wear_dep.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_hyd_init, &bg_init, resolution);

                    let bg_clear = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hyd-clear"),
                        layout: &self.bgl_hyd_clear,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: scratch.flux_a.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_hyd_clear, &bg_clear, resolution);

                    let iters = (*iterations).clamp(1, 200);
                    let mut h_in_is_out = true;

                    for iter_i in 0..iters {
                        if iter_i % 8 == 7 && cancel.load(Ordering::Relaxed) {
                            return (0, 0, true);
                        }
                        let (h_src, h_dst) = if h_in_is_out {
                            (&out_h, &scratch.height_tmp)
                        } else {
                            (&scratch.height_tmp, &out_h)
                        };

                        let bg_flux = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_hyd_flux,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: h_src.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.water_a.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: rain_mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.flux_a.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: scratch.flux_b.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_flux, &bg_flux, resolution);

                        let bg_water = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_hyd_water,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: scratch.water_a.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: rain_mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.flux_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.water_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: out_flow.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_water, &bg_water, resolution);

                        let bg_erode = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_hyd_erode,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: h_src.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.water_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: hardness_mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: h_dst.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 7, resource: scratch.sed_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 8, resource: scratch.wear_dep.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_erode, &bg_erode, resolution);

                        let bg_adv = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_hyd_advect,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: scratch.sed_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.water_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: scratch.water_a.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_advect, &bg_adv, resolution);

                        // Copy flux_b -> flux_a for next iteration
                        encoder.copy_buffer_to_buffer(
                            &scratch.flux_b,
                            0,
                            &scratch.flux_a,
                            0,
                            (resolution as u64) * (resolution as u64) * 16,
                        );
                        h_in_is_out = !h_in_is_out;
                    }

                    if !h_in_is_out {
                        encoder.copy_buffer_to_buffer(
                            &scratch.height_tmp.buffer,
                            0,
                            &out_h.buffer,
                            0,
                            out_h.byte_len(),
                        );
                    }

                    let bg_unpack = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hyd-unpack"),
                        layout: &self.bgl_hyd_unpack,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: scratch.wear_dep.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: out_wear.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: out_dep.buffer.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_hyd_unpack, &bg_unpack, resolution);

                    outputs.push((0, out_h));
                    outputs.push((1, out_flow));
                    outputs.push((2, out_wear));
                    outputs.push((3, out_dep));
                }
                TerrainNode::ThermalErosion {
                    iterations,
                    talus_angle,
                    strength,
                    hardness_repose_boost,
                    strata_strength,
                    strata_freq,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s).clone();
                    let has_mask = input_fields[1].is_some();
                    let has_hardness = input_fields[2].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s).clone();
                    let hardness = input_fields[2].as_ref().unwrap_or(&dummy_s).clone();
                    uniform.u[3] = (if has_mask { 1 } else { 0 }) | (if has_hardness { 2 } else { 0 });
                    uniform.p0 = [*talus_angle, *strength, *hardness_repose_boost, *strata_strength];
                    uniform.p1 = [*strata_freq, 0.0, 0.0, 0.0];

                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "thm-height");
                    let out_talus = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "thm-talus");
                    let out_bedrock = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "thm-bedrock");
                    let tmp = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "thm-tmp");
                    encoder.clear_buffer(&out_talus.buffer, 0, None);
                    encoder.clear_buffer(&out_bedrock.buffer, 0, None);
                    encoder.copy_buffer_to_buffer(&in_h.buffer, 0, &out_h.buffer, 0, out_h.byte_len());

                    let ubuf = self.make_uniform_buf(&uniform);
                    let iters = (*iterations).clamp(1, 128);
                    let mut h_in_is_out = true;
                    for iter_i in 0..iters {
                        if iter_i % 8 == 7 && cancel.load(Ordering::Relaxed) {
                            return (0, 0, true);
                        }
                        let (src, dst) = if h_in_is_out { (&out_h, &tmp) } else { (&tmp, &out_h) };
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_thermal,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: src.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: hardness.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: dst.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: out_talus.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: out_bedrock.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_thermal, &bg, resolution);
                        h_in_is_out = !h_in_is_out;
                    }
                    if !h_in_is_out {
                        encoder.copy_buffer_to_buffer(&tmp.buffer, 0, &out_h.buffer, 0, out_h.byte_len());
                    }
                    outputs.push((0, out_h));
                    outputs.push((1, out_talus));
                    outputs.push((2, out_bedrock));
                }
                TerrainNode::SlopeMask {
                    min_angle,
                    max_angle,
                    falloff,
                    height_scale,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.p0 = [*min_angle, *max_angle, *falloff, *height_scale];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "slope-mask");
                    self.run_data_color(&mut encoder, &self.cs_slope_mask, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::HeightMask {
                    min_height,
                    max_height,
                    falloff,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.p0 = [*min_height, *max_height, *falloff, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "height-mask");
                    self.run_data_color(&mut encoder, &self.cs_height_mask, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::CurvatureMask {
                    mode,
                    strength,
                    radius,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = match mode {
                        CurvatureMode::All => 0,
                        CurvatureMode::Convex => 1,
                        CurvatureMode::Concave => 2,
                        CurvatureMode::Profile => 3,
                        CurvatureMode::Plan => 4,
                    };
                    uniform.p0 = [*strength, *radius, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "curv-mask");
                    self.run_data_color(&mut encoder, &self.cs_curvature_mask, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::AmbientOcclusion {
                    radius,
                    samples,
                    strength,
                    height_scale,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = *samples;
                    uniform.p0 = [*radius, *strength, *height_scale, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "ao-mask");
                    self.run_data_color(&mut encoder, &self.cs_ao, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::AspectMask {
                    azimuth_deg,
                    spread_deg,
                    min_slope_deg,
                    height_scale,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.p0 = [*azimuth_deg, *spread_deg, *min_slope_deg, *height_scale];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "aspect-mask");
                    self.run_data_color(&mut encoder, &self.cs_aspect_mask, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::CavityMask {
                    radius,
                    strength,
                    bias,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.p0 = [*radius, *strength, *bias, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "cavity-mask");
                    self.run_data_color(&mut encoder, &self.cs_cavity_mask, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::RoughnessMask {
                    radius,
                    gain,
                    normalize,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.u[3] = if *normalize { 1 } else { 0 };
                    uniform.p0 = [*radius, *gain, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "roughness-mask");
                    self.run_data_color(&mut encoder, &self.cs_roughness_mask, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::MaskCurves { points } => {
                    let in_m = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let src = read_scalar_field(&self.device, &self.queue, in_m);
                    let mut pts = points.clone();
                    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
                    if pts.is_empty() {
                        pts = vec![[0.0, 0.0], [1.0, 1.0]];
                    }
                    let mut lut = [0.0f32; 256];
                    for (i, slot) in lut.iter_mut().enumerate() {
                        let x = i as f32 / 255.0;
                        *slot = if x <= pts[0][0] {
                            pts[0][1]
                        } else if x >= pts[pts.len() - 1][0] {
                            pts[pts.len() - 1][1]
                        } else {
                            let mut y = x;
                            for w in pts.windows(2) {
                                if x >= w[0][0] && x <= w[1][0] {
                                    let t = ((x - w[0][0]) / (w[1][0] - w[0][0]).max(1e-5)).clamp(0.0, 1.0);
                                    let s = t * t * (3.0 - 2.0 * t);
                                    y = w[0][1] * (1.0 - s) + w[1][1] * s;
                                    break;
                                }
                            }
                            y.clamp(0.0, 1.0)
                        };
                    }
                    let out_cpu: Vec<f32> = src
                        .par_iter()
                        .map(|&v| {
                            let pos = v.clamp(0.0, 1.0) * 255.0;
                            let i0 = (pos.floor() as usize).min(255);
                            let i1 = (i0 + 1).min(255);
                            let f = pos - i0 as f32;
                            lut[i0] * (1.0 - f) + lut[i1] * f
                        })
                        .collect();
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "mask-curves");
                    self.queue.write_buffer(&out.buffer, 0, cast_slice(&out_cpu));
                    outputs.push((0, out));
                }
                TerrainNode::MaskUtility {
                    op,
                    low,
                    high,
                    strength,
                    radius,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let (mut norm_min, mut norm_max) = (0.0f32, 1.0f32);
                    if matches!(op, MaskUtilityOp::AutoLevel) {
                        let vals = read_scalar_field(&self.device, &self.queue, a);
                        norm_min = vals.iter().copied().fold(f32::INFINITY, f32::min);
                        norm_max = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        if !norm_min.is_finite() || !norm_max.is_finite() {
                            norm_min = 0.0;
                            norm_max = 1.0;
                        }
                    }
                    uniform.u[1] = match op {
                        MaskUtilityOp::Levels => 0,
                        MaskUtilityOp::AutoLevel => 1,
                        MaskUtilityOp::HistogramScan => 2,
                        MaskUtilityOp::Dilate => 3,
                        MaskUtilityOp::Erode => 4,
                        MaskUtilityOp::Sharpen => 5,
                        MaskUtilityOp::NoiseBreakup => 6,
                        MaskUtilityOp::Quantize => 7,
                    };
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = (*radius).clamp(1, 16);
                    uniform.p0 = [*low, *high, *strength, 0.0];
                    uniform.p1 = [norm_min, norm_max, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "mask-util");
                    self.run_filter(&mut encoder, &self.cs_mask_utility, &uniform, a, &dummy_s, &dummy_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::ColorRamp { stops } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let mut sorted = stops.clone();
                    sorted.sort_by(|a, b| a.pos.total_cmp(&b.pos));
                    let count = sorted.len().min(8);
                    uniform.u[1] = count as u32;
                    for (i, st) in sorted.iter().take(8).enumerate() {
                        uniform.stops_color[i] = st.color;
                        uniform.stops_pos[i >> 2][i & 3] = st.pos;
                    }
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::RgbaU8Packed, "color-ramp");
                    self.run_data_color(&mut encoder, &self.cs_color_ramp, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &dummy_rw_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::ColorBlend { opacity, mode } => {
                    let base = input_fields[0].as_ref().unwrap_or(&dummy_c);
                    let over = input_fields[1].as_ref().unwrap_or(&dummy_c);
                    let has_mask = input_fields[2].is_some();
                    let mask = input_fields[2].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = match mode {
                        ColorBlendMode::Normal => 0,
                        ColorBlendMode::Multiply => 1,
                        ColorBlendMode::Overlay => 2,
                    };
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*opacity, 0.0, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::RgbaU8Packed, "color-blend");
                    self.run_data_color(&mut encoder, &self.cs_color_blend, &uniform, base, over, mask, &dummy_s, &dummy_rw_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::SplatStack {
                    pack_mode,
                    layer_count,
                    height_contrast,
                } => {
                    let active = (*layer_count).clamp(1, 16) as usize;
                    let mut mask_vecs: Vec<Vec<f32>> = Vec::with_capacity(active);
                    for i in 0..active {
                        if let Some(f) = input_fields.get(i).and_then(|o| o.as_ref()) {
                            mask_vecs.push(read_scalar_field(&self.device, &self.queue, f));
                        } else {
                            mask_vecs.push(vec![if i == 0 { 1.0 } else { 0.0 }; (resolution as usize) * (resolution as usize)]);
                        }
                    }
                    let hf_cpu = input_fields
                        .get(16)
                        .and_then(|o| o.as_ref())
                        .map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let layer_inputs: Vec<SplatLayerInput<'_>> = mask_vecs
                        .iter()
                        .enumerate()
                        .map(|(i, v)| SplatLayerInput {
                            mask: v.as_slice(),
                            height_bias: (i as f32) * 0.02,
                        })
                        .collect();
                    let res = synthesize_splat_stack(
                        &layer_inputs,
                        hf_cpu.as_deref(),
                        resolution as usize,
                        *height_contrast,
                    );
                    let out_rgba = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::RgbaU8Packed, "splat-rgba4");
                    let out_idw = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::RgbaU8Packed, "splat-idw");
                    let primary = match pack_mode {
                        SplatPackMode::Rgba4 => &res.rgba4_packed,
                        SplatPackMode::Top2IdWeight => &res.id_weight_packed,
                    };
                    self.queue.write_buffer(&out_rgba.buffer, 0, cast_slice(primary));
                    self.queue.write_buffer(&out_idw.buffer, 0, cast_slice(&res.id_weight_packed));
                    outputs.push((0, out_rgba));
                    outputs.push((1, out_idw));
                }
                TerrainNode::Sculpt {
                    grid_res, delta, ..
                } => {
                    let has_base = input_fields[0].is_some();
                    let base = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let d_res = (*grid_res).max(2);
                    let need = (d_res * d_res) as usize;
                    let mut padded = delta.clone();
                    padded.resize(need, 0.0);
                    let delta_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("sculpt-delta"),
                        contents: cast_slice(&padded),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                    uniform.u[1] = d_res;
                    uniform.u[3] = if has_base { 1 } else { 0 };
                    let ubuf = self.make_uniform_buf(&uniform);
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "sculpt-out");
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.bgl_sculpt,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: base.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: delta_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: out.buffer.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_apply_sculpt, &bg, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Stamp {
                    builtin,
                    custom_path,
                    center,
                    scale,
                    rotation_deg,
                    height_scale,
                    falloff_edge,
                    blend_mode,
                } => {
                    let base_cpu = input_fields[0]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b));
                    let stamp_res = 128usize;
                    let stamp_buf = if !custom_path.trim().is_empty() {
                        load_external_field(
                            &self.device,
                            &self.queue,
                            custom_path,
                            stamp_res as u32,
                            false,
                            true,
                            false,
                            stamp_res as u32,
                        )
                        .map(|f| read_scalar_field(&self.device, &self.queue, &f))
                        .unwrap_or_else(|_| generate_builtin_stamp(*builtin, stamp_res))
                    } else {
                        generate_builtin_stamp(*builtin, stamp_res)
                    };
                    let (out_h_cpu, out_m_cpu) = apply_stamp_to_field(
                        base_cpu.as_deref(),
                        resolution as usize,
                        &stamp_buf,
                        stamp_res,
                        *center,
                        *scale,
                        *rotation_deg,
                        *height_scale,
                        *falloff_edge,
                        *blend_mode,
                    );
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "stamp-h");
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "stamp-m");
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&out_h_cpu));
                    self.queue.write_buffer(&out_m.buffer, 0, cast_slice(&out_m_cpu));
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::MaskPaint {
                    grid_res, values, ..
                } => {
                    let has_base = input_fields[0].is_some();
                    let base = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let d_res = (*grid_res).max(2);
                    let need = (d_res * d_res) as usize;
                    let mut padded = values.clone();
                    padded.resize(need, 0.0);
                    let val_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("mask-paint-vals"),
                        contents: cast_slice(&padded),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                    uniform.u[1] = d_res;
                    uniform.u[3] = (if has_base { 1 } else { 0 }) | 2;
                    let ubuf = self.make_uniform_buf(&uniform);
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "mask-paint-out");
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.bgl_sculpt,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: base.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: val_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: out.buffer.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_apply_sculpt, &bg, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Spline {
                    kind,
                    points,
                    width,
                    falloff,
                    depth,
                    smoothness,
                    curve_mode,
                    closed,
                    max_grade_deg,
                    banking_deg,
                    bank_slope,
                    floodplain_width,
                    shoulder_noise,
                    point_attrs,
                } => {
                    let base_cpu = input_fields[0]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b));
                    let ref_m = crate::core::heightfield::DEFAULT_WORLD_REF_M;
                    let mut bounds = crate::core::WorldBounds::default();
                    bounds.origin_xz_m = [world_uniform[0] * ref_m, world_uniform[1] * ref_m].into();
                    bounds.size_xz_m = [
                        (world_uniform[2] * ref_m).max(10.0),
                        (world_uniform[3] * ref_m).max(10.0),
                    ]
                    .into();
                    let sp = evaluate_spline_node(
                        base_cpu.as_deref(),
                        resolution,
                        *kind,
                        *curve_mode,
                        *closed,
                        points,
                        point_attrs,
                        *width,
                        *falloff,
                        *depth,
                        *smoothness,
                        *max_grade_deg,
                        *banking_deg,
                        *bank_slope,
                        *floodplain_width,
                        *shoulder_noise,
                        &bounds,
                    );
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "spline-h");
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "spline-mask");
                    let out_d = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "spline-dist");
                    let out_sw = self.alloc_field(scope, node_id, 3, resolution, FieldFormat::ScalarF32, "spline-shldr");
                    let out_ew = self.alloc_field(scope, node_id, 4, resolution, FieldFormat::ScalarF32, "spline-excl");
                    let out_fl = self.alloc_field(scope, node_id, 5, resolution, FieldFormat::RgbaU8Packed, "spline-flow");
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&sp.height));
                    self.queue.write_buffer(&out_m.buffer, 0, cast_slice(&sp.mask));
                    self.queue.write_buffer(&out_d.buffer, 0, cast_slice(&sp.distance));
                    self.queue.write_buffer(&out_sw.buffer, 0, cast_slice(&sp.shoulder_or_waterfall));
                    self.queue.write_buffer(&out_ew.buffer, 0, cast_slice(&sp.exclusion_or_water_surface));
                    self.queue.write_buffer(&out_fl.buffer, 0, cast_slice(&sp.flow_rgba));
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                    outputs.push((2, out_d));
                    outputs.push((3, out_sw));
                    outputs.push((4, out_ew));
                    outputs.push((5, out_fl));
                }
                TerrainNode::PoiZone {
                    shape_radial,
                    center,
                    radius,
                    vertices,
                    blend_mode,
                    target_height,
                    falloff,
                    noise_breakup,
                    seed,
                } => {
                    let base_cpu = input_fields[0]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b));
                    let seeded = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    let (h_cpu, m_cpu, d_cpu) = evaluate_poi_zone(
                        base_cpu.as_deref(),
                        resolution as usize,
                        *shape_radial,
                        *center,
                        *radius,
                        vertices,
                        *blend_mode,
                        *target_height,
                        *falloff,
                        *noise_breakup,
                        seeded,
                    );
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "poi-h");
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "poi-mask");
                    let out_d = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "poi-dist");
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&h_cpu));
                    self.queue.write_buffer(&out_m.buffer, 0, cast_slice(&m_cpu));
                    self.queue.write_buffer(&out_d.buffer, 0, cast_slice(&d_cpu));
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                    outputs.push((2, out_d));
                }
                TerrainNode::HoleMask {
                    threshold,
                    invert,
                    feather,
                } => {
                    let base_cpu = input_fields[0]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b))
                        .unwrap_or_else(|| vec![0.25; (resolution * resolution) as usize]);
                    let mask_cpu = input_fields[1]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b))
                        .unwrap_or_else(|| vec![0.0; (resolution * resolution) as usize]);
                    let fw = feather.max(0.0);
                    let hole_cpu: Vec<f32> = mask_cpu
                        .par_iter()
                        .map(|&v| {
                            let val = v.clamp(0.0, 1.0);
                            let h = if fw <= 1e-4 {
                                if val >= *threshold { 1.0 } else { 0.0 }
                            } else {
                                let t = ((val - (*threshold - fw)) / (2.0 * fw)).clamp(0.0, 1.0);
                                t * t * (3.0 - 2.0 * t)
                            };
                            if *invert { 1.0 - h } else { h }
                        })
                        .collect();
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "hole-h");
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "hole-mask");
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&base_cpu));
                    self.queue.write_buffer(&out_m.buffer, 0, cast_slice(&hole_cpu));
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::DistanceField {
                    threshold,
                    max_distance_m,
                    signed,
                    invert,
                } => {
                    let mask_cpu = input_fields[0]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b))
                        .unwrap_or_else(|| vec![0.0; (resolution * resolution) as usize]);
                    let extent_m = (world_uniform[2] * crate::core::heightfield::DEFAULT_WORLD_REF_M).max(10.0);
                    let max_px = ((*max_distance_m / extent_m) * resolution as f32).max(1.0);
                    let sdf_cpu = compute_distance_field_sdf(
                        &mask_cpu,
                        resolution as usize,
                        *threshold,
                        max_px,
                        *signed,
                        *invert,
                    );
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "sdf-out");
                    self.queue.write_buffer(&out.buffer, 0, cast_slice(&sdf_cpu));
                    outputs.push((0, out));
                }
                TerrainNode::SoilWetness {
                    max_slope_deg,
                    flow_weight,
                    curvature_weight,
                    water_level,
                } => {
                    let h_cpu = input_fields[0]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b))
                        .unwrap_or_else(|| vec![0.25; (resolution * resolution) as usize]);
                    let flow_cpu = input_fields[1]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b));
                    let dep_cpu = input_fields[2]
                        .as_ref()
                        .map(|b| read_scalar_field(&self.device, &self.queue, b));
                    let (soil_cpu, wet_cpu) = compute_soil_and_wetness(
                        &h_cpu,
                        flow_cpu.as_deref(),
                        dep_cpu.as_deref(),
                        resolution as usize,
                        *max_slope_deg,
                        *flow_weight,
                        *curvature_weight,
                        *water_level,
                    );
                    let out_s = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "soil-depth");
                    let out_w = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "wetness");
                    self.queue.write_buffer(&out_s.buffer, 0, cast_slice(&soil_cpu));
                    self.queue.write_buffer(&out_w.buffer, 0, cast_slice(&wet_cpu));
                    outputs.push((0, out_s));
                    outputs.push((1, out_w));
                }
                TerrainNode::ColorErosion {
                    iterations,
                    rain_rate,
                    sediment_capacity,
                    erosion_rate,
                    deposition_rate,
                    evaporation,
                    color_advect,
                    sediment_tint,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s).clone();
                    let in_c = input_fields[1].as_ref().unwrap_or(&dummy_c).clone();
                    let has_mask = input_fields[2].is_some();
                    let rain_mask = input_fields[2].as_ref().unwrap_or(&dummy_s).clone();

                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*rain_rate, *sediment_capacity, *erosion_rate, *deposition_rate];
                    uniform.p1 = [*evaporation, 0.01, 1.0, 0.25];
                    uniform.p2 = [0.65, 0.65, 0.0, 12.0];

                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "ce-height");
                    let out_c = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::RgbaU8Packed, "ce-color");
                    let out_flow = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "ce-flow");
                    let col_tmp = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::RgbaU8Packed, "ce-col-tmp");

                    let mut adv_uniform = NodeUniforms::default();
                    adv_uniform.u[0] = resolution;
                    adv_uniform.p0 = [*color_advect, 0.0, 0.0, 0.0];
                    adv_uniform.p1 = [sediment_tint[0], sediment_tint[1], sediment_tint[2], 1.0];
                    let adv_ubuf = self.make_uniform_buf(&adv_uniform);

                    self.ensure_erosion_scratch(resolution);
                    let scratch = self.erosion_scratch.as_ref().unwrap();
                    let ubuf = self.make_uniform_buf(&uniform);

                    encoder.copy_buffer_to_buffer(&in_c.buffer, 0, &out_c.buffer, 0, out_c.byte_len());
                    let bg_init = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.bgl_hyd_init,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: in_h.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: out_h.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: scratch.water_a.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: out_flow.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 6, resource: scratch.wear_dep.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_hyd_init, &bg_init, resolution);

                    let bg_clear = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.bgl_hyd_clear,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: scratch.flux_a.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_hyd_clear, &bg_clear, resolution);

                    let iters = (*iterations).clamp(1, 160);
                    let mut h_in_is_out = true;
                    let mut c_in_is_out = true;
                    for iter_i in 0..iters {
                        if iter_i % 8 == 7 && cancel.load(Ordering::Relaxed) {
                            return (0, 0, true);
                        }
                        let (h_src, h_dst) = if h_in_is_out {
                            (&out_h, &scratch.height_tmp)
                        } else {
                            (&scratch.height_tmp, &out_h)
                        };
                        let bg_flux = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_hyd_flux,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: h_src.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.water_a.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: rain_mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.flux_a.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: scratch.flux_b.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_flux, &bg_flux, resolution);

                        let bg_water = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_hyd_water,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: scratch.water_a.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: rain_mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.flux_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.water_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: out_flow.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_water, &bg_water, resolution);

                        let bg_erode = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_hyd_erode,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: h_src.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.water_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: dummy_s.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: h_dst.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 7, resource: scratch.sed_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 8, resource: scratch.wear_dep.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_erode, &bg_erode, resolution);

                        let (c_src, c_dst) = if c_in_is_out { (&out_c, &col_tmp) } else { (&col_tmp, &out_c) };
                        let bg_adv_col = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_color_advect,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: adv_ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: c_src.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.wear_dep.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: c_dst.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_color_advect, &bg_adv_col, resolution);

                        let bg_adv = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_hyd_advect,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: scratch.sed_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.water_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: scratch.water_a.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_advect, &bg_adv, resolution);
                        encoder.copy_buffer_to_buffer(
                            &scratch.flux_b,
                            0,
                            &scratch.flux_a,
                            0,
                            (resolution as u64) * (resolution as u64) * 16,
                        );
                        h_in_is_out = !h_in_is_out;
                        c_in_is_out = !c_in_is_out;
                    }
                    if !h_in_is_out {
                        encoder.copy_buffer_to_buffer(&scratch.height_tmp.buffer, 0, &out_h.buffer, 0, out_h.byte_len());
                    }
                    if !c_in_is_out {
                        encoder.copy_buffer_to_buffer(&col_tmp.buffer, 0, &out_c.buffer, 0, out_c.byte_len());
                    }
                    outputs.push((0, out_h));
                    outputs.push((1, out_c));
                    outputs.push((2, out_flow));
                }
                TerrainNode::RiversLakes {
                    river_threshold,
                    carve_depth,
                    carve_width,
                    lake_min_depth,
                    max_lake_depth,
                    routing,
                    fill_pits,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let heights_cpu = read_scalar_field(&self.device, &self.queue, in_h);
                    let hydro = solve_hydrology(
                        &heights_cpu,
                        resolution,
                        *river_threshold,
                        *carve_depth,
                        *carve_width,
                        *lake_min_depth,
                        *max_lake_depth,
                        *routing,
                        *fill_pits,
                    );
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "rl-height");
                    let out_r = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "rl-river");
                    let out_l = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "rl-lake");
                    let out_ws = self.alloc_field(scope, node_id, 3, resolution, FieldFormat::ScalarF32, "rl-wsurf");
                    let out_sh = self.alloc_field(scope, node_id, 4, resolution, FieldFormat::ScalarF32, "rl-shore");
                    let out_fm = self.alloc_field(scope, node_id, 5, resolution, FieldFormat::RgbaU8Packed, "rl-flowmap");
                    let packed_flow: Vec<u32> = hydro
                        .flow_velocity_rgba
                        .iter()
                        .map(|c| {
                            u32::from_le_bytes([
                                (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (c[3].clamp(0.0, 1.0) * 255.0).round() as u8,
                            ])
                        })
                        .collect();
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&hydro.carved_heights));
                    self.queue.write_buffer(&out_r.buffer, 0, cast_slice(&hydro.river_mask));
                    self.queue.write_buffer(&out_l.buffer, 0, cast_slice(&hydro.lake_depth));
                    self.queue.write_buffer(&out_ws.buffer, 0, cast_slice(&hydro.water_surface_height));
                    self.queue.write_buffer(&out_sh.buffer, 0, cast_slice(&hydro.shoreline_mask));
                    self.queue.write_buffer(&out_fm.buffer, 0, cast_slice(&packed_flow));
                    outputs.push((0, out_h));
                    outputs.push((1, out_r));
                    outputs.push((2, out_l));
                    outputs.push((3, out_ws));
                    outputs.push((4, out_sh));
                    outputs.push((5, out_fm));
                }
                TerrainNode::Snowfield {
                    altitude,
                    max_slope,
                    depth,
                    drift_iters,
                    wind_angle,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);

                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*altitude, *max_slope, *depth, *wind_angle];
                    let ubuf = self.make_uniform_buf(&uniform);

                    let snow_a = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "snow-a");
                    let snow_b = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "snow-b");
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "snow-h");
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "snow-mask");

                    let bg_init = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.bgl_snow_step,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: in_h.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: mask.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: snow_a.buffer.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_snow_init, &bg_init, resolution);

                    let iters = (*drift_iters).clamp(0, 64);
                    let mut snow_in_a = true;
                    for iter_i in 0..iters {
                        if iter_i % 8 == 7 && cancel.load(Ordering::Relaxed) {
                            return (0, 0, true);
                        }
                        let (src, dst) = if snow_in_a { (&snow_a, &snow_b) } else { (&snow_b, &snow_a) };
                        let bg_rel = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_snow_step,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: in_h.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: src.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: dst.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_snow_relax, &bg_rel, resolution);
                        snow_in_a = !snow_in_a;
                    }

                    let final_snow = if snow_in_a { &snow_a } else { &snow_b };
                    let bg_comp = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.bgl_snow_compose,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: in_h.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: final_snow.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: out_h.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: out_m.buffer.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_snow_compose, &bg_comp, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::Glacier {
                    iterations,
                    snowline,
                    flow_rate,
                    carve_strength,
                    ice_thickness,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*snowline, *flow_rate, *carve_strength, *ice_thickness];
                    let ubuf = self.make_uniform_buf(&uniform);

                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "glacier-h");
                    let out_ice = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "glacier-ice");
                    let tmp_h = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "glacier-htmp");
                    let tmp_ice = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "glacier-icetmp");

                    encoder.copy_buffer_to_buffer(&in_h.buffer, 0, &out_h.buffer, 0, out_h.byte_len());
                    encoder.clear_buffer(&out_ice.buffer, 0, None);

                    let iters = (*iterations).clamp(1, 96);
                    let mut in_out = true;
                    for iter_i in 0..iters {
                        if iter_i % 8 == 7 && cancel.load(Ordering::Relaxed) {
                            return (0, 0, true);
                        }
                        let (hs, hd) = if in_out { (&out_h, &tmp_h) } else { (&tmp_h, &out_h) };
                        let (is, id) = if in_out { (&out_ice, &tmp_ice) } else { (&tmp_ice, &out_ice) };
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_glacier,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: hs.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: is.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: hd.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: id.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_glacier_step, &bg, resolution);
                        in_out = !in_out;
                    }
                    if !in_out {
                        encoder.copy_buffer_to_buffer(&tmp_h.buffer, 0, &out_h.buffer, 0, out_h.byte_len());
                        encoder.copy_buffer_to_buffer(&tmp_ice.buffer, 0, &out_ice.buffer, 0, out_ice.byte_len());
                    }
                    outputs.push((0, out_h));
                    outputs.push((1, out_ice));
                }
                TerrainNode::DebrisScatter {
                    min_slope,
                    max_slope,
                    density,
                    min_spacing,
                    rock_scale,
                    embed_strength,
                    seed,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let heights_cpu = read_scalar_field(&self.device, &self.queue, in_h);
                    let mask_cpu = input_fields[1]
                        .as_ref()
                        .map(|m| read_scalar_field(&self.device, &self.queue, m));
                    let (out_heights, density_mask, points) = generate_debris_scatter(
                        &heights_cpu,
                        mask_cpu.as_deref(),
                        resolution,
                        *min_slope,
                        *max_slope,
                        *density,
                        *min_spacing,
                        *rock_scale,
                        *embed_strength,
                        derive_node_seed_u32(world_seed, 0, 0, *seed),
                    );
                    self.scatter_clouds.insert((scope, node_id), points);
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "debris-h");
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "debris-mask");
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&out_heights));
                    self.queue.write_buffer(&out_m.buffer, 0, cast_slice(&density_mask));
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::AssetScatter {
                    asset_id,
                    algorithm,
                    min_spacing_m,
                    density,
                    min_elevation,
                    max_elevation,
                    min_slope_deg,
                    max_slope_deg,
                    normal_align,
                    scale_min,
                    scale_max,
                    ground_sink_m,
                    biome_id,
                    seed,
                } => {
                    let heights_cpu = input_fields[0]
                        .as_ref()
                        .map(|f| read_scalar_field(&self.device, &self.queue, f))
                        .unwrap_or_else(|| vec![0.25; (resolution * resolution) as usize]);
                    let dens_cpu = input_fields[1]
                        .as_ref()
                        .map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let excl_cpu = input_fields[2]
                        .as_ref()
                        .map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let water_cpu = input_fields[3]
                        .as_ref()
                        .map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let ref_m = crate::core::heightfield::DEFAULT_WORLD_REF_M;
                    let mut bounds = crate::core::WorldBounds::default();
                    bounds.origin_xz_m = [world_uniform[0] * ref_m, world_uniform[1] * ref_m].into();
                    bounds.size_xz_m = [
                        (world_uniform[2] * ref_m).max(10.0),
                        (world_uniform[3] * ref_m).max(10.0),
                    ]
                    .into();
                    let (prev_mask, instances) = generate_asset_scatter(
                        &heights_cpu,
                        dens_cpu.as_deref(),
                        excl_cpu.as_deref(),
                        water_cpu.as_deref(),
                        resolution,
                        &bounds,
                        &AssetScatterParams {
                            asset_id: asset_id.clone(),
                            algorithm: *algorithm,
                            min_spacing_m: *min_spacing_m,
                            density: *density,
                            min_elevation: *min_elevation,
                            max_elevation: *max_elevation,
                            min_slope_deg: *min_slope_deg,
                            max_slope_deg: *max_slope_deg,
                            normal_align: *normal_align,
                            scale_min: *scale_min,
                            scale_max: *scale_max,
                            ground_sink_m: *ground_sink_m,
                            biome_id: *biome_id,
                            seed: derive_node_seed_u32(world_seed, 0, 0, *seed),
                        },
                    );
                    self.scatter_instances.insert((scope, node_id), instances);
                    let out_m = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "asset-scatter");
                    self.queue.write_buffer(&out_m.buffer, 0, cast_slice(&prev_mask));
                    outputs.push((0, out_m));
                }
                TerrainNode::ChannelPacker {
                    default_r,
                    default_g,
                    default_b,
                    default_a,
                    invert_a,
                } => {
                    let r = input_fields[0].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let g = input_fields[1].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let b = input_fields[2].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let a = input_fields[3].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let packed = evaluate_channel_packer(
                        r.as_deref(),
                        g.as_deref(),
                        b.as_deref(),
                        a.as_deref(),
                        resolution as usize,
                        [*default_r, *default_g, *default_b, *default_a],
                        *invert_a,
                    );
                    let out_c = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::RgbaU8Packed, "ch-pack");
                    self.queue.write_buffer(&out_c.buffer, 0, cast_slice(&packed));
                    outputs.push((0, out_c));
                }
                TerrainNode::SatelliteColor {
                    ref_image_path,
                    contrast,
                    saturation,
                    slope_tint,
                    ..
                } => {
                    let h = input_fields[0]
                        .as_ref()
                        .map(|f| read_scalar_field(&self.device, &self.queue, f))
                        .unwrap_or_else(|| vec![0.25; (resolution * resolution) as usize]);
                    let s = input_fields[1].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let fl = input_fields[2].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let pal = extract_satellite_palette(ref_image_path);
                    let packed = evaluate_satellite_color(
                        &h,
                        s.as_deref(),
                        fl.as_deref(),
                        resolution as usize,
                        &pal,
                        *contrast,
                        *saturation,
                        *slope_tint,
                    );
                    let out_c = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::RgbaU8Packed, "sat-col");
                    self.queue.write_buffer(&out_c.buffer, 0, cast_slice(&packed));
                    outputs.push((0, out_c));
                }
                TerrainNode::PhysMatId {
                    snow_altitude,
                    rock_slope_deg,
                    sand_altitude,
                    water_level,
                } => {
                    let h = input_fields[0]
                        .as_ref()
                        .map(|f| read_scalar_field(&self.device, &self.queue, f))
                        .unwrap_or_else(|| vec![0.25; (resolution * resolution) as usize]);
                    let wet = input_fields[1].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let snow = input_fields[2].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let road = input_fields[3].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let (_ids, norm) = compute_physmat_id(
                        &h,
                        wet.as_deref(),
                        snow.as_deref(),
                        road.as_deref(),
                        resolution as usize,
                        *snow_altitude,
                        *rock_slope_deg,
                        *sand_altitude,
                        *water_level,
                    );
                    let out_m = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "physmat-id");
                    self.queue.write_buffer(&out_m.buffer, 0, cast_slice(&norm));
                    outputs.push((0, out_m));
                }
                TerrainNode::BiomeComposer {
                    temperature_bias,
                    moisture_bias,
                    transition_softness,
                    snowline,
                    coast_level,
                } => {
                    let h = input_fields[0]
                        .as_ref()
                        .map(|f| read_scalar_field(&self.device, &self.queue, f))
                        .unwrap_or_else(|| vec![0.25; (resolution * resolution) as usize]);
                    let temp = input_fields[1].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let moist = input_fields[2].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let custom = input_fields[3].as_ref().map(|f| read_scalar_field(&self.device, &self.queue, f));
                    let bio = evaluate_biome_composer(
                        &h,
                        temp.as_deref(),
                        moist.as_deref(),
                        custom.as_deref(),
                        resolution as usize,
                        *temperature_bias,
                        *moisture_bias,
                        *transition_softness,
                        *snowline,
                        *coast_level,
                    );
                    let specs = [
                        (0, &bio.biome_id_norm, "bio-id"),
                        (1, &bio.alpine, "bio-alp"),
                        (2, &bio.forest, "bio-for"),
                        (3, &bio.meadow, "bio-med"),
                        (4, &bio.desert, "bio-des"),
                        (5, &bio.wetland, "bio-wet"),
                        (6, &bio.coastal, "bio-cst"),
                    ];
                    for (idx, data, label) in specs {
                        let f = self.alloc_field(scope, node_id, idx, resolution, FieldFormat::ScalarF32, label);
                        self.queue.write_buffer(&f.buffer, 0, cast_slice(data));
                        outputs.push((idx, f));
                    }
                    let out_c = self.alloc_field(scope, node_id, 7, resolution, FieldFormat::RgbaU8Packed, "bio-col");
                    self.queue.write_buffer(&out_c.buffer, 0, cast_slice(&bio.color_rgba));
                    outputs.push((7, out_c));
                }
                TerrainNode::PortalOut { .. }
                | TerrainNode::PortalIn { .. }
                | TerrainNode::Reroute { .. }
                | TerrainNode::Group { .. }
                | TerrainNode::FileInput { .. }
                | TerrainNode::Output => {}
            }

            self.queue.submit(Some(encoder.finish()));

            if !modifiers.is_empty() {
                if let Some((0, primary)) = outputs.first() {
                    if primary.format == FieldFormat::ScalarF32 {
                        let mut vals = read_scalar_field(&self.device, &self.queue, primary);
                        apply_inline_modifiers(&mut vals, resolution as usize, modifiers);
                        self.queue.write_buffer(&primary.buffer, 0, cast_slice(&vals));
                    }
                }
            }

            for (out_idx, field) in outputs {
                self.cache.insert(
                    (scope, node_id, out_idx),
                    CachedOutput {
                        hash: node_hash,
                        resolution,
                        field,
                        last_used_tick: tick,
                        frozen,
                        heavy,
                    },
                );
            }
            (1, 0, false)
    }

    pub fn compute_normal_map(
        &mut self,
        height_field: &GpuField,
        height_scale: f32,
        directx_y_minus: bool,
    ) -> GpuField {
        let res = height_field.width;
        let dummy_s = self.dummy_scalar_field(res);
        let dummy_rw_s = self.dummy_rw_scalar(res);
        let out = GpuField::create_storage(&self.device, res, res, FieldFormat::RgbaU8Packed, "export-normal");
        let mut uniform = NodeUniforms::default();
        uniform.u[0] = res;
        uniform.u[3] = if directx_y_minus { 1 } else { 0 };
        uniform.p0[0] = height_scale;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("normal-map"),
            });
        self.run_data_color(
            &mut encoder,
            &self.cs_normal_map,
            &uniform,
            height_field,
            &dummy_s,
            &dummy_s,
            &dummy_s,
            &dummy_rw_s,
            &out,
            res,
        );
        self.queue.submit(Some(encoder.finish()));
        out
    }

    pub fn pack_splatmap(
        &mut self,
        res: u32,
        masks: [&Option<GpuField>; 4],
        normalize: bool,
    ) -> GpuField {
        let dummy_s = self.dummy_scalar_field(res);
        let dummy_rw_s = self.dummy_rw_scalar(res);
        let out = GpuField::create_storage(&self.device, res, res, FieldFormat::RgbaU8Packed, "export-splat");
        let mut flags = 0u32;
        for (i, m) in masks.iter().enumerate() {
            if m.is_some() {
                flags |= 1 << i;
            }
        }
        if normalize {
            flags |= 16;
        }
        let mut uniform = NodeUniforms::default();
        uniform.u[0] = res;
        uniform.u[3] = flags;

        let f0 = masks[0].as_ref().unwrap_or(&dummy_s);
        let f1 = masks[1].as_ref().unwrap_or(&dummy_s);
        let f2 = masks[2].as_ref().unwrap_or(&dummy_s);
        let f3 = masks[3].as_ref().unwrap_or(&dummy_s);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("splat-pack"),
            });
        self.run_data_color(
            &mut encoder,
            &self.cs_splat_pack,
            &uniform,
            f0,
            f1,
            f2,
            f3,
            &dummy_rw_s,
            &out,
            res,
        );
        self.queue.submit(Some(encoder.finish()));
        out
    }

    fn alloc_field(
        &self,
        scope: u64,
        node_id: NodeId,
        output_idx: usize,
        res: u32,
        format: FieldFormat,
        label: &str,
    ) -> GpuField {
        if let Some(existing) = self.cache.get(&(scope, node_id, output_idx)) {
            if existing.resolution == res
                && existing.field.format == format
                && Arc::strong_count(&existing.field.buffer) == 1
            {
                return existing.field.clone();
            }
        }
        GpuField::create_storage(&self.device, res, res, format, label)
    }

    fn run_prim(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        uniform: &NodeUniforms,
        out: &GpuField,
        res: u32,
    ) {
        let ubuf = self.make_uniform_buf(uniform);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl_prim,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out.buffer.as_entire_binding() },
            ],
        });
        self.dispatch(encoder, pipeline, &bg, res);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_filter(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        uniform: &NodeUniforms,
        in_a: &GpuField,
        in_b: &GpuField,
        in_mask: &GpuField,
        out: &GpuField,
        res: u32,
    ) {
        let ubuf = self.make_uniform_buf(uniform);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl_filter,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: in_a.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: in_b.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: in_mask.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out.buffer.as_entire_binding() },
            ],
        });
        self.dispatch(encoder, pipeline, &bg, res);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_data_color(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        uniform: &NodeUniforms,
        f0: &GpuField,
        f1: &GpuField,
        f2: &GpuField,
        f3: &GpuField,
        out_scalar: &GpuField,
        out_packed: &GpuField,
        res: u32,
    ) {
        let ubuf = self.make_uniform_buf(uniform);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl_data_color,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: f0.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: f1.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: f2.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: f3.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: out_scalar.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: out_packed.buffer.as_entire_binding() },
            ],
        });
        self.dispatch(encoder, pipeline, &bg, res);
    }
}
