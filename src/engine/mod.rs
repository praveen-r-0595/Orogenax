pub mod biomes;
pub mod budget;
pub mod buffers;
pub mod coastal_erosion;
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
pub mod stream_power;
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
    ApertureMode, ColorBlendMode, CombineMode, CompareOp, CurvatureMode, DenoiseMode,
    DistanceMetric, EdgeMode, FalloffShape, FractalMode, GeoPrimitiveKind, GradientKind,
    MaskUtilityOp, NoiseBasis, ResampleFilter, SeamlessMode, ShaperMode, SlopeBlurMode,
    SocketType, SplatPackMode, TerrainNode, VoronoiMode,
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
use coastal_erosion::{simulate_coastal_erosion, CoastalParams};
use droplet_erosion::{simulate_droplet_erosion_with_progress, DropletParams};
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
use stream_power::{simulate_stream_power_with_progress, StreamPowerParams};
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
    #[allow(dead_code)]
    resolution: u32,
    height_tmp: GpuField,
    water_a: GpuField,
    water_b: GpuField,
    sed_a: Arc<wgpu::Buffer>,
    sed_b: Arc<wgpu::Buffer>,
    wear_dep: Arc<wgpu::Buffer>,
    flux_c_a: Arc<wgpu::Buffer>,
    flux_c_b: Arc<wgpu::Buffer>,
    flux_d_a: Arc<wgpu::Buffer>,
    flux_d_b: Arc<wgpu::Buffer>,
    vel: Arc<wgpu::Buffer>,
    sand_a: GpuField,
    sand_b: GpuField,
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
            flux_c_a: mk_vec4("erosion-flux-ca"),
            flux_c_b: mk_vec4("erosion-flux-cb"),
            flux_d_a: mk_vec4("erosion-flux-da"),
            flux_d_b: mk_vec4("erosion-flux-db"),
            vel: mk_vec2("erosion-vel"),
            sand_a: GpuField::create_storage(device, res, res, FieldFormat::ScalarF32, "erosion-sand-a"),
            sand_b: GpuField::create_storage(device, res, res, FieldFormat::ScalarF32, "erosion-sand-b"),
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
    bgl_pyr: wgpu::BindGroupLayout,
    bgl_hyd_init: wgpu::BindGroupLayout,
    bgl_hyd_clear: wgpu::BindGroupLayout,
    bgl_hyd_flux: wgpu::BindGroupLayout,
    bgl_hyd_water: wgpu::BindGroupLayout,
    bgl_hyd_erode: wgpu::BindGroupLayout,
    bgl_hyd_advect: wgpu::BindGroupLayout,
    bgl_hyd_unpack: wgpu::BindGroupLayout,
    bgl_thermal_flux: wgpu::BindGroupLayout,
    bgl_thermal_apply: wgpu::BindGroupLayout,
    bgl_wind_init: wgpu::BindGroupLayout,
    bgl_wind_step: wgpu::BindGroupLayout,
    bgl_wind_finalize: wgpu::BindGroupLayout,
    bgl_sculpt: wgpu::BindGroupLayout,
    #[allow(dead_code)]
    bgl_spline: wgpu::BindGroupLayout,
    bgl_color_conv: wgpu::BindGroupLayout,
    bgl_color_advect: wgpu::BindGroupLayout,
    bgl_snow_init: wgpu::BindGroupLayout,
    bgl_snow_flux: wgpu::BindGroupLayout,
    bgl_snow_apply: wgpu::BindGroupLayout,
    bgl_snow_compose: wgpu::BindGroupLayout,
    bgl_glacier_flux: wgpu::BindGroupLayout,
    bgl_glacier_apply: wgpu::BindGroupLayout,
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
    cs_stratify: wgpu::ComputePipeline,
    cs_fracture: wgpu::ComputePipeline,
    cs_fault: wgpu::ComputePipeline,
    cs_transpose_extract: wgpu::ComputePipeline,
    cs_transpose_apply: wgpu::ComputePipeline,
    cs_clamp: wgpu::ComputePipeline,
    cs_blur_h: wgpu::ComputePipeline,
    cs_blur_v: wgpu::ComputePipeline,
    cs_transform: wgpu::ComputePipeline,
    cs_mask_utility: wgpu::ComputePipeline,
    cs_inline_modifier: wgpu::ComputePipeline,

    cs_field_downsample: wgpu::ComputePipeline,
    cs_field_upsample_delta: wgpu::ComputePipeline,
    cs_field_upsample_blend: wgpu::ComputePipeline,
    cs_mask_tonemap: wgpu::ComputePipeline,
    cs_hyd_init: wgpu::ComputePipeline,
    cs_hyd_clear: wgpu::ComputePipeline,
    cs_hyd_flux: wgpu::ComputePipeline,
    cs_hyd_water: wgpu::ComputePipeline,
    cs_hyd_erode: wgpu::ComputePipeline,
    cs_hyd_advect: wgpu::ComputePipeline,
    cs_hyd_unpack: wgpu::ComputePipeline,
    cs_thermal_flux: wgpu::ComputePipeline,
    cs_thermal_apply: wgpu::ComputePipeline,
    cs_wind_init: wgpu::ComputePipeline,
    cs_wind_step: wgpu::ComputePipeline,
    cs_wind_finalize: wgpu::ComputePipeline,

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
    cs_color_unpack: wgpu::ComputePipeline,
    cs_color_pack: wgpu::ComputePipeline,
    cs_color_advect: wgpu::ComputePipeline,
    cs_snow_init: wgpu::ComputePipeline,
    cs_snow_flux: wgpu::ComputePipeline,
    cs_snow_apply: wgpu::ComputePipeline,
    cs_snow_compose: wgpu::ComputePipeline,
    cs_glacier_flux: wgpu::ComputePipeline,
    cs_glacier_apply: wgpu::ComputePipeline,

    // Gaea 2 surface/modify pipelines (bgl_filter)
    cs_constant: wgpu::ComputePipeline,
    cs_crater_field: wgpu::ComputePipeline,
    cs_outcrops: wgpu::ComputePipeline,
    cs_stones: wgpu::ComputePipeline,
    cs_fractal_terraces: wgpu::ComputePipeline,
    cs_sandstone: wgpu::ComputePipeline,
    cs_shear: wgpu::ComputePipeline,
    cs_swirl: wgpu::ComputePipeline,
    cs_slope_warp: wgpu::ComputePipeline,
    cs_slope_blur: wgpu::ComputePipeline,
    cs_aperture_step: wgpu::ComputePipeline,
    cs_denoise: wgpu::ComputePipeline,
    cs_seamless: wgpu::ComputePipeline,
    cs_shaper: wgpu::ComputePipeline,
    cs_compare: wgpu::ComputePipeline,
    cs_crumble: wgpu::ComputePipeline,
    cs_alluvium: wgpu::ComputePipeline,
    cs_anastomosis: wgpu::ComputePipeline,
    cs_dusting: wgpu::ComputePipeline,

    // Gaea 2 derive/color pipelines (bgl_data_color)
    cs_sat_map: wgpu::ComputePipeline,
    cs_texture_base: wgpu::ComputePipeline,
    cs_hsl: wgpu::ComputePipeline,
    cs_rgb_split: wgpu::ComputePipeline,
    cs_weathering: wgpu::ComputePipeline,
    cs_flow_step: wgpu::ComputePipeline,
    cs_sunlight: wgpu::ComputePipeline,
    cs_peaks: wgpu::ComputePipeline,
    cs_edge: wgpu::ComputePipeline,

    dummy_scalar: HashMap<u32, GpuField>,
    dummy_color: HashMap<u32, GpuField>,
    dummy_out_scalar: HashMap<u32, GpuField>,
    dummy_out_packed: HashMap<u32, GpuField>,
    erosion_scratch: HashMap<u32, ErosionScratch>,
    cache: HashMap<(u64, NodeId, usize, u32), CachedOutput>,
    pre_mod_cache: HashMap<(u64, NodeId, u32), (u64, GpuField)>,
    spilled_cache: HashMap<(u64, NodeId, usize, u32), SpilledEntry>,
    last_eval_res: u32,
    lru_tick: u64,
    cache_budget_bytes: u64,
    disk_spill_dir: Option<PathBuf>,
    node_cook_ms: HashMap<(usize, NodeId), f32>,
    scatter_clouds: HashMap<(u64, NodeId), Vec<ScatterPoint>>,
    scatter_instances: HashMap<(u64, NodeId), Vec<ScatterInstance>>,
}

fn collect_live_scatter_keys(doc: &GraphDoc) -> HashSet<(u64, NodeId)> {
    let mut out = HashSet::new();
    for sheet_idx in 0..doc.sheet_count() {
        if let Some(snarl) = doc.snarl_at(sheet_idx) {
            collect_snarl_scatter_keys(doc, Some(sheet_idx), snarl, sheet_idx as u64, 0, &mut out);
        }
    }
    out
}

fn collect_snarl_scatter_keys(
    doc: &GraphDoc,
    sheet_idx: Option<usize>,
    snarl: &egui_snarl::Snarl<TerrainNode>,
    scope: u64,
    depth: u32,
    out: &mut HashSet<(u64, NodeId)>,
) {
    if depth >= 8 {
        return;
    }
    for (nid, node) in snarl.node_ids() {
        if let Some(s) = sheet_idx {
            if doc.node_flags(s, nid).bypassed {
                continue;
            }
        }
        match node {
            TerrainNode::AssetScatter { .. } | TerrainNode::DebrisScatter { .. } => {
                out.insert((scope, nid));
            }
            TerrainNode::Group { def_json, .. } => {
                if let Ok(def) = serde_json::from_str::<MacroDef>(def_json) {
                    let mut sub_hasher = DefaultHasher::new();
                    scope.hash(&mut sub_hasher);
                    nid.hash(&mut sub_hasher);
                    let sub_scope = sub_hasher.finish();
                    collect_snarl_scatter_keys(doc, None, &def.snarl, sub_scope, depth + 1, out);
                }
            }
            _ => {}
        }
    }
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
        let gsm_src = concat!(
            include_str!("../shaders/common.wgsl"),
            "\n",
            include_str!("../shaders/gaea_surface_modify.wgsl")
        );
        let gdc_src = concat!(
            include_str!("../shaders/common.wgsl"),
            "\n",
            include_str!("../shaders/gaea_derive_color.wgsl")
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
        let mod_gsm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaea_surface_modify.wgsl"),
            source: wgpu::ShaderSource::Wgsl(gsm_src.into()),
        });
        let mod_gdc = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaea_derive_color.wgsl"),
            source: wgpu::ShaderSource::Wgsl(gdc_src.into()),
        });

        let bgl_prim = make_bgl(&device, "bgl-prim", &[true]);
        let bgl_filter = make_bgl(&device, "bgl-filter", &[false, false, false, true]);
        let bgl_data_color = make_bgl(
            &device,
            "bgl-data-color",
            &[false, false, false, false, true, true],
        );
        let bgl_pyr = make_bgl(&device, "bgl-pyr", &[false, false, false, true]);
        let bgl_hyd_init = make_bgl(
            &device,
            "bgl-hyd-init",
            &[false, true, true, true, true, true],
        );
        let bgl_hyd_clear = make_bgl(&device, "bgl-hyd-clear", &[true, true]);
        let bgl_hyd_flux = make_bgl(
            &device,
            "bgl-hyd-flux",
            &[false, false, false, false, false, true, true],
        );
        let bgl_hyd_water = make_bgl(
            &device,
            "bgl-hyd-water",
            &[false, false, false, false, true, true, true],
        );
        let bgl_hyd_erode = make_bgl(
            &device,
            "bgl-hyd-erode",
            &[false, false, false, false, false, true, true, true],
        );
        let bgl_hyd_advect = make_bgl(&device, "bgl-hyd-advect", &[false, false, false, true, true]);
        let bgl_hyd_unpack = make_bgl(&device, "bgl-hyd-unpack", &[false, true, true]);
        let bgl_thermal_flux = make_bgl(
            &device,
            "bgl-thermal-flux",
            &[false, false, false, false, true, true],
        );
        let bgl_thermal_apply = make_bgl(
            &device,
            "bgl-thermal-apply",
            &[false, false, false, true, true, true],
        );
        let bgl_wind_init = make_bgl(&device, "bgl-wind-init", &[false, true, true, true]);
        let bgl_wind_step = make_bgl(
            &device,
            "bgl-wind-step",
            &[false, false, false, false, true, true, true],
        );
        let bgl_wind_finalize = make_bgl(
            &device,
            "bgl-wind-finalize",
            &[false, false, true, true, true],
        );
        let bgl_sculpt = make_bgl(&device, "bgl-sculpt", &[false, false, true]);
        let bgl_spline = make_bgl(&device, "bgl-spline", &[false, false, true, true, true]);
        let bgl_color_conv = make_bgl(&device, "bgl-color-conv", &[false, true]);
        let bgl_color_advect = make_bgl(&device, "bgl-color-advect", &[false, false, false, true]);
        let bgl_snow_init = make_bgl(&device, "bgl-snow-init", &[false, false, true]);
        let bgl_snow_flux = make_bgl(&device, "bgl-snow-flux", &[false, false, true, true]);
        let bgl_snow_apply = make_bgl(&device, "bgl-snow-apply", &[false, false, false, true]);
        let bgl_snow_compose = make_bgl(&device, "bgl-snow-compose", &[false, false, true, true]);
        let bgl_glacier_flux = make_bgl(
            &device,
            "bgl-glacier-flux",
            &[false, false, false, true, true],
        );
        let bgl_glacier_apply = make_bgl(
            &device,
            "bgl-glacier-apply",
            &[false, false, false, false, false, true, true],
        );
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
            cs_stratify: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_stratify"),
            cs_fracture: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_fracture"),
            cs_fault: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_fault"),
            cs_transpose_extract: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_transpose_extract"),
            cs_transpose_apply: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_transpose_apply"),
            cs_clamp: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_clamp"),
            cs_blur_h: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_blur_h"),
            cs_blur_v: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_blur_v"),
            cs_transform: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_transform"),
            cs_mask_utility: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_mask_utility"),
            cs_inline_modifier: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_inline_modifier"),

            cs_field_downsample: make_pipeline(&device, &mod_ero, &bgl_pyr, "cs_field_downsample"),
            cs_field_upsample_delta: make_pipeline(&device, &mod_ero, &bgl_pyr, "cs_field_upsample_delta"),
            cs_field_upsample_blend: make_pipeline(&device, &mod_ero, &bgl_pyr, "cs_field_upsample_blend"),
            cs_mask_tonemap: make_pipeline(&device, &mod_ero, &bgl_pyr, "cs_mask_tonemap"),
            cs_hyd_init: make_pipeline(&device, &mod_ero, &bgl_hyd_init, "cs_hydraulic_init"),
            cs_hyd_clear: make_pipeline(&device, &mod_ero, &bgl_hyd_clear, "cs_hydraulic_clear_flux"),
            cs_hyd_flux: make_pipeline(&device, &mod_ero, &bgl_hyd_flux, "cs_hydraulic_flux"),
            cs_hyd_water: make_pipeline(&device, &mod_ero, &bgl_hyd_water, "cs_hydraulic_water"),
            cs_hyd_erode: make_pipeline(&device, &mod_ero, &bgl_hyd_erode, "cs_hydraulic_erode"),
            cs_hyd_advect: make_pipeline(&device, &mod_ero, &bgl_hyd_advect, "cs_hydraulic_advect"),
            cs_hyd_unpack: make_pipeline(&device, &mod_ero, &bgl_hyd_unpack, "cs_hydraulic_unpack_wd"),
            cs_thermal_flux: make_pipeline(&device, &mod_ero, &bgl_thermal_flux, "cs_thermal_flux"),
            cs_thermal_apply: make_pipeline(&device, &mod_ero, &bgl_thermal_apply, "cs_thermal_apply"),
            cs_wind_init: make_pipeline(&device, &mod_ero, &bgl_wind_init, "cs_wind_init"),
            cs_wind_step: make_pipeline(&device, &mod_ero, &bgl_wind_step, "cs_wind_step"),
            cs_wind_finalize: make_pipeline(&device, &mod_ero, &bgl_wind_finalize, "cs_wind_finalize"),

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
            cs_color_unpack: make_pipeline(&device, &mod_adv, &bgl_color_conv, "cs_color_unpack"),
            cs_color_pack: make_pipeline(&device, &mod_adv, &bgl_color_conv, "cs_color_pack"),
            cs_color_advect: make_pipeline(&device, &mod_adv, &bgl_color_advect, "cs_color_advect"),
            cs_snow_init: make_pipeline(&device, &mod_adv, &bgl_snow_init, "cs_snow_init"),
            cs_snow_flux: make_pipeline(&device, &mod_adv, &bgl_snow_flux, "cs_snow_flux"),
            cs_snow_apply: make_pipeline(&device, &mod_adv, &bgl_snow_apply, "cs_snow_apply"),
            cs_snow_compose: make_pipeline(&device, &mod_adv, &bgl_snow_compose, "cs_snow_compose"),
            cs_glacier_flux: make_pipeline(&device, &mod_adv, &bgl_glacier_flux, "cs_glacier_flux"),
            cs_glacier_apply: make_pipeline(&device, &mod_adv, &bgl_glacier_apply, "cs_glacier_apply"),

            cs_constant: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_constant"),
            cs_crater_field: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_crater_field"),
            cs_outcrops: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_outcrops"),
            cs_stones: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_stones"),
            cs_fractal_terraces: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_fractal_terraces"),
            cs_sandstone: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_sandstone"),
            cs_shear: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_shear"),
            cs_swirl: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_swirl"),
            cs_slope_warp: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_slope_warp"),
            cs_slope_blur: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_slope_blur"),
            cs_aperture_step: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_aperture_step"),
            cs_denoise: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_denoise"),
            cs_seamless: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_seamless"),
            cs_shaper: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_shaper"),
            cs_compare: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_compare"),
            cs_crumble: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_crumble"),
            cs_alluvium: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_alluvium"),
            cs_anastomosis: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_anastomosis"),
            cs_dusting: make_pipeline(&device, &mod_gsm, &bgl_filter, "cs_dusting"),

            cs_sat_map: make_pipeline(&device, &mod_gdc, &bgl_data_color, "cs_sat_map"),
            cs_texture_base: make_pipeline(&device, &mod_gdc, &bgl_data_color, "cs_texture_base"),
            cs_hsl: make_pipeline(&device, &mod_gdc, &bgl_data_color, "cs_hsl"),
            cs_rgb_split: make_pipeline(&device, &mod_gdc, &bgl_data_color, "cs_rgb_split"),
            cs_weathering: make_pipeline(&device, &mod_gdc, &bgl_data_color, "cs_weathering"),
            cs_flow_step: make_pipeline(&device, &mod_gdc, &bgl_data_color, "cs_flow_step"),
            cs_sunlight: make_pipeline(&device, &mod_gdc, &bgl_data_color, "cs_sunlight"),
            cs_peaks: make_pipeline(&device, &mod_gdc, &bgl_data_color, "cs_peaks"),
            cs_edge: make_pipeline(&device, &mod_gdc, &bgl_data_color, "cs_edge"),

            bgl_prim,
            bgl_filter,
            bgl_data_color,
            bgl_pyr,
            bgl_hyd_init,
            bgl_hyd_clear,
            bgl_hyd_flux,
            bgl_hyd_water,
            bgl_hyd_erode,
            bgl_hyd_advect,
            bgl_hyd_unpack,
            bgl_thermal_flux,
            bgl_thermal_apply,
            bgl_wind_init,
            bgl_wind_step,
            bgl_wind_finalize,
            bgl_sculpt,
            bgl_spline,
            bgl_color_conv,
            bgl_color_advect,
            bgl_snow_init,
            bgl_snow_flux,
            bgl_snow_apply,
            bgl_snow_compose,
            bgl_glacier_flux,
            bgl_glacier_apply,
            bgl_multi_switch,
            device,
            queue,
            dummy_scalar: HashMap::new(),
            dummy_color: HashMap::new(),
            dummy_out_scalar: HashMap::new(),
            dummy_out_packed: HashMap::new(),
            erosion_scratch: HashMap::new(),
            cache: HashMap::new(),
            pre_mod_cache: HashMap::new(),
            spilled_cache: HashMap::new(),
            last_eval_res: 0,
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
        if !self.erosion_scratch.contains_key(&res) {
            let s = ErosionScratch::new(&self.device, res);
            self.erosion_scratch.insert(res, s);
        }
    }

    fn clear_erosion_scratch(&mut self) {
        self.erosion_scratch.clear();
    }

    fn dispatch_downsample(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &GpuField,
        src_res: u32,
        dst: &GpuField,
        dst_res: u32,
        dummy: &GpuField,
    ) {
        let mut u = NodeUniforms::default();
        u.u = [dst_res, src_res, 0, 0];
        let ubuf = self.make_uniform_buf(&u);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pyr-downsample"),
            layout: &self.bgl_pyr,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dummy.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dummy.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dst.buffer.as_entire_binding() },
            ],
        });
        self.dispatch(encoder, &self.cs_field_downsample, &bg, dst_res);
    }

    fn dispatch_upsample_delta(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        base_fine: &GpuField,
        coarse_new: &GpuField,
        coarse_orig: &GpuField,
        coarse_res: u32,
        dst_fine: &GpuField,
        dst_res: u32,
        weight: f32,
    ) {
        let mut u = NodeUniforms::default();
        u.u = [dst_res, coarse_res, 0, 0];
        u.p0 = [weight, 0.0, 0.0, 0.0];
        let ubuf = self.make_uniform_buf(&u);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pyr-up-delta"),
            layout: &self.bgl_pyr,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: base_fine.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: coarse_new.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: coarse_orig.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dst_fine.buffer.as_entire_binding() },
            ],
        });
        self.dispatch(encoder, &self.cs_field_upsample_delta, &bg, dst_res);
    }

    fn dispatch_upsample_blend(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        fine_mask: &GpuField,
        coarse_mask: &GpuField,
        coarse_res: u32,
        dst_fine: &GpuField,
        dst_res: u32,
        fine_w: f32,
        coarse_w: f32,
        hi_clamp: f32,
        dummy: &GpuField,
    ) {
        let mut u = NodeUniforms::default();
        u.u = [dst_res, coarse_res, 0, 0];
        u.p0 = [fine_w, coarse_w, hi_clamp, 0.0];
        let ubuf = self.make_uniform_buf(&u);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pyr-up-blend"),
            layout: &self.bgl_pyr,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: fine_mask.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: coarse_mask.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dummy.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dst_fine.buffer.as_entire_binding() },
            ],
        });
        self.dispatch(encoder, &self.cs_field_upsample_blend, &bg, dst_res);
    }

    fn dispatch_mask_tonemap(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &GpuField,
        dst: &GpuField,
        res: u32,
        gain: f32,
        dummy: &GpuField,
    ) {
        let mut u = NodeUniforms::default();
        u.u = [res, 0, 0, 0];
        u.p0 = [gain, 0.0, 0.0, 0.0];
        let ubuf = self.make_uniform_buf(&u);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mask-tonemap"),
            layout: &self.bgl_pyr,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: src.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: dummy.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dummy.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: dst.buffer.as_entire_binding() },
            ],
        });
        self.dispatch(encoder, &self.cs_mask_tonemap, &bg, res);
    }

    fn erosion_pyramid_levels(res: u32) -> Vec<u32> {
        let mut levels = vec![res];
        let mut cur = res;
        while cur >= 256 && levels.len() < 4 {
            let next = cur / 2;
            if next < 128 {
                break;
            }
            levels.push(next);
            cur = next;
        }
        levels.reverse();
        levels
    }

    fn run_thermal_step_pair(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ubuf: &wgpu::Buffer,
        h_src: &GpuField,
        h_dst: &GpuField,
        mask: &GpuField,
        hardness: &GpuField,
        wetness: &GpuField,
        flux_c: &wgpu::Buffer,
        flux_d: &wgpu::Buffer,
        talus_out: &GpuField,
        bedrock_out: &GpuField,
        res: u32,
    ) {
        let bg_f = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl_thermal_flux,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: h_src.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: mask.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: hardness.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wetness.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: flux_c.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: flux_d.as_entire_binding() },
            ],
        });
        self.dispatch(encoder, &self.cs_thermal_flux, &bg_f, res);

        let bg_a = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl_thermal_apply,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: h_src.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: flux_c.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: flux_d.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: h_dst.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: talus_out.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: bedrock_out.buffer.as_entire_binding() },
            ],
        });
        self.dispatch(encoder, &self.cs_thermal_apply, &bg_a, res);
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.pre_mod_cache.clear();
        for entry in self.spilled_cache.values() {
            let _ = std::fs::remove_file(&entry.path);
        }
        self.spilled_cache.clear();
        self.node_cook_ms.clear();
        self.scatter_clouds.clear();
        self.scatter_instances.clear();
        self.clear_erosion_scratch();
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
                | TerrainNode::StreamPowerErosion { .. }
                | TerrainNode::WindErosion { .. }
                | TerrainNode::CoastalErosion { .. }
                | TerrainNode::ColorErosion { .. }
                | TerrainNode::RiversLakes { .. }
                | TerrainNode::Snowfield { .. }
                | TerrainNode::Glacier { .. }
                | TerrainNode::AmbientOcclusion { .. }
                | TerrainNode::FlowMap { .. }
                | TerrainNode::Sunlight { .. }
                | TerrainNode::Crumble { .. }
                | TerrainNode::Alluvium { .. }
        )
    }

    fn try_cache_or_spill_hit(
        &mut self,
        key: (u64, NodeId, usize, u32),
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

    fn enforce_cache_budget(&mut self, active_keys: &HashSet<(u64, NodeId, usize, u32)>) {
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
        let s = sheet as u64;
        if self.last_eval_res > 0 {
            if let Some(c) = self.cache.get(&(s, node, output_idx, self.last_eval_res)) {
                return Some(&c.field);
            }
        }
        self.cache
            .iter()
            .find(|((sc, nid, oi, _), _)| *sc == s && *nid == node && *oi == output_idx)
            .map(|(_, c)| &c.field)
    }

    pub fn get_cached_output_hash_in_sheet(
        &self,
        sheet: usize,
        node: NodeId,
        output_idx: usize,
    ) -> Option<(u64, u32)> {
        let s = sheet as u64;
        if self.last_eval_res > 0 {
            if let Some(c) = self.cache.get(&(s, node, output_idx, self.last_eval_res)) {
                return Some((c.hash, c.resolution));
            }
        }
        self.cache
            .iter()
            .find(|((sc, nid, oi, _), _)| *sc == s && *nid == node && *oi == output_idx)
            .map(|(_, c)| (c.hash, c.resolution))
    }

    /// Returns `true` if the entire modifier stack was executed purely on GPU without CPU readback.
    #[allow(clippy::too_many_arguments)]
    fn apply_modifier_stack_gpu(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src: &GpuField,
        dst: &GpuField,
        mask: Option<&GpuField>,
        mix_val: f32,
        modifiers: &[InlineModifier],
        res: u32,
        dummy_s: &GpuField,
    ) -> bool {
        if modifiers.is_empty() {
            if !Arc::ptr_eq(&src.buffer, &dst.buffer) {
                encoder.copy_buffer_to_buffer(&src.buffer, 0, &dst.buffer, 0, src.byte_len());
            }
            return true;
        }
        if modifiers.iter().any(|m| {
            matches!(
                m,
                InlineModifier::AutoLevel | InlineModifier::DropToFloor | InlineModifier::Equalize { .. }
            )
        }) {
            return false;
        }

        let tmp_a = GpuField::create_storage(&self.device, res, res, FieldFormat::ScalarF32, "mod-tmp-a");
        let tmp_b = if modifiers.len() > 1
            || modifiers.iter().any(|m| matches!(m, InlineModifier::Smooth { .. }))
            || Arc::ptr_eq(&src.buffer, &dst.buffer)
        {
            Some(GpuField::create_storage(&self.device, res, res, FieldFormat::ScalarF32, "mod-tmp-b"))
        } else {
            None
        };
        let mask_buf = mask.unwrap_or(dummy_s);
        let has_mask_bit = if mask.is_some() { 1u32 } else { 0u32 };

        let mut cur_is_src = true;
        let mut cur_is_dst = false;
        let mut cur_is_a = false;

        for (mi, m) in modifiers.iter().enumerate() {
            let is_last = mi + 1 == modifiers.len();
            let in_field: &GpuField = if cur_is_src {
                src
            } else if cur_is_dst {
                dst
            } else if cur_is_a {
                &tmp_a
            } else {
                tmp_b.as_ref().unwrap_or(&tmp_a)
            };
            let out_field: &GpuField = if is_last && !Arc::ptr_eq(&in_field.buffer, &dst.buffer) {
                dst
            } else if !cur_is_a && !Arc::ptr_eq(&in_field.buffer, &tmp_a.buffer) {
                &tmp_a
            } else {
                tmp_b.as_ref().unwrap_or(dst)
            };

            if let InlineModifier::Smooth { radius } = m {
                let mut u = NodeUniforms::default();
                u.u = [res, 0, 0, 0];
                u.p0 = [(*radius).clamp(1, 12) as f32, 0.0, 0.0, 0.0];
                let blur_mid = GpuField::create_storage(&self.device, res, res, FieldFormat::ScalarF32, "mod-blur-mid");
                self.run_filter(encoder, &self.cs_blur_h, &u, in_field, dummy_s, dummy_s, &blur_mid, res);
                self.run_filter(encoder, &self.cs_blur_v, &u, &blur_mid, dummy_s, dummy_s, out_field, res);
            } else {
                let mut u = NodeUniforms::default();
                u.p2[3] = mix_val.clamp(0.0, 1.0);
                let mut lut_field: Option<GpuField> = None;

                let (op, seed, extra_flags, p0, p1) = match m {
                    InlineModifier::Clamp { min, max } => (0u32, 0u32, 0u32, [*min, *max, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::Invert => (1u32, 0u32, 0u32, [0.0; 4], [0.0; 4]),
                    InlineModifier::BiasGain { bias, gain } => (2u32, 0u32, 0u32, [*bias, *gain, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::Terrace { steps, sharpness } => (3u32, *steps, 0u32, [*sharpness, 0.0, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::Sharpen { strength } => (4u32, 0u32, 0u32, [*strength, 0.0, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::Flip { flip_x, flip_y } => (
                        5u32,
                        0u32,
                        (if *flip_x { 2 } else { 0 }) | (if *flip_y { 4 } else { 0 }),
                        [0.0; 4],
                        [0.0; 4],
                    ),
                    InlineModifier::Curve { gamma, strength } => (6u32, 0u32, 0u32, [*gamma, *strength, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::Levels {
                        in_min,
                        in_max,
                        gamma,
                        out_min,
                        out_max,
                    } => (7u32, 0u32, 0u32, [*in_min, *in_max, *gamma, *out_min], [*out_max, 0.0, 0.0, 0.0]),
                    InlineModifier::SplineCurve { points } => {
                        let mut lut = [0.0f32; 256];
                        for (i, slot) in lut.iter_mut().enumerate() {
                            *slot = crate::graph::modifiers::eval_spline_curve(points, i as f32 / 255.0);
                        }
                        let lf = GpuField::create_storage(&self.device, 16, 16, FieldFormat::ScalarF32, "mod-spline-lut");
                        self.queue.write_buffer(&lf.buffer, 0, cast_slice(&lut));
                        lut_field = Some(lf);
                        (8u32, 0u32, 0u32, [0.0; 4], [0.0; 4])
                    }
                    InlineModifier::Contrast { contrast, pivot } => (9u32, 0u32, 0u32, [*contrast, *pivot, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::HeightScale { scale, offset } => (10u32, 0u32, 0u32, [*scale, *offset, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::Fold { threshold, strength } => (11u32, 0u32, 0u32, [*threshold, *strength, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::Abs { pivot, invert } => (12u32, 0u32, if *invert { 2 } else { 0 }, [*pivot, 0.0, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::Quantize { levels, blend } => (13u32, *levels, 0u32, [*blend, 0.0, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::MicroDetail {
                        amplitude,
                        frequency,
                        seed,
                    } => (14u32, *seed, 0u32, [*amplitude, *frequency, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::EdgeFalloff { width, power, radial } => (
                        15u32,
                        0u32,
                        if *radial { 2 } else { 0 },
                        [*width, *power, 0.0, 0.0],
                        [0.0; 4],
                    ),
                    InlineModifier::Inflate { strength, radius } => (16u32, *radius, 0u32, [*strength, 0.0, 0.0, 0.0], [0.0; 4]),
                    InlineModifier::Smooth { .. }
                    | InlineModifier::AutoLevel
                    | InlineModifier::DropToFloor
                    | InlineModifier::Equalize { .. } => unreachable!(),
                };
                u.u = [res, op, seed, has_mask_bit | extra_flags];
                u.p0 = p0;
                u.p1 = p1;
                let in_b = lut_field.as_ref().unwrap_or(dummy_s);
                self.run_filter(encoder, &self.cs_inline_modifier, &u, in_field, in_b, mask_buf, out_field, res);
            }

            cur_is_src = false;
            cur_is_dst = Arc::ptr_eq(&out_field.buffer, &dst.buffer);
            cur_is_a = Arc::ptr_eq(&out_field.buffer, &tmp_a.buffer);
        }

        if !cur_is_dst {
            let final_src = if cur_is_a { &tmp_a } else { tmp_b.as_ref().unwrap_or(&tmp_a) };
            encoder.copy_buffer_to_buffer(&final_src.buffer, 0, &dst.buffer, 0, dst.byte_len());
        }
        true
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
        let out_h = if !doc.node_flags(sheet_idx, out_id).active_modifiers().is_empty() {
            self.get_cached_output_in_sheet(sheet_idx, out_id, 0)
                .cloned()
                .or_else(|| get(0))
        } else {
            get(0)
        };
        (out_h, get(1), [get(2), get(3), get(4), get(5)])
    }

    pub fn get_output_hole_mask(&self, doc: &GraphDoc) -> Option<GpuField> {
        let (sheet_idx, out_id) = doc.find_output_node_global()?;
        let snarl = doc.snarl_at(sheet_idx)?;
        let upstream = upstream_in_snarl(snarl, out_id, 6)?;
        self.get_cached_output_in_sheet(sheet_idx, upstream.node, upstream.output)
            .cloned()
    }

    /// Resolves `(water_surface_height, flow_velocity_rgba)` from an active/inspected or upstream
    /// `RiversLakes` or river `Spline` node for live animated water rendering in the 3D viewport.
    pub fn resolve_river_water_fields(&self, doc: &GraphDoc) -> (Option<GpuField>, Option<GpuField>) {
        let check_node = |sheet: usize, nid: NodeId| -> Option<(GpuField, Option<GpuField>)> {
            let node = doc.snarl_at(sheet)?.get_node(nid)?;
            match node {
                TerrainNode::RiversLakes { .. } => {
                    let wh = self.get_cached_output_in_sheet(sheet, nid, 3)?.clone();
                    let fl = self.get_cached_output_in_sheet(sheet, nid, 5).cloned();
                    Some((wh, fl))
                }
                TerrainNode::Spline {
                    kind: crate::graph::node::SplineKind::River,
                    ..
                } => {
                    let wh = self.get_cached_output_in_sheet(sheet, nid, 4)?.clone();
                    let fl = self.get_cached_output_in_sheet(sheet, nid, 5).cloned();
                    Some((wh, fl))
                }
                _ => None,
            }
        };

        if let Some((nid, _)) = doc.inspected {
            if let Some((wh, fl)) = check_node(doc.inspected_sheet, nid) {
                return (Some(wh), fl);
            }
        }
        if let Some(nid) = doc.selected {
            if let Some((wh, fl)) = check_node(doc.active_sheet, nid) {
                return (Some(wh), fl);
            }
        }
        for (sheet, nid) in doc.global_topo_order().into_iter().rev() {
            if let Some((wh, fl)) = check_node(sheet, nid) {
                return (Some(wh), fl);
            }
        }
        (None, None)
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
        self.last_eval_res = resolution;

        let sheet_count = doc.sheet_count() as u64;
        self.cache.retain(|&(scope, nid, _, _), _| {
            if scope < sheet_count {
                doc.snarl_at(scope as usize)
                    .and_then(|s| s.get_node(nid))
                    .is_some()
            } else {
                true
            }
        });
        self.pre_mod_cache.retain(|&(scope, nid, _), _| {
            if scope < sheet_count {
                doc.snarl_at(scope as usize)
                    .and_then(|s| s.get_node(nid))
                    .is_some()
            } else {
                true
            }
        });
        self.spilled_cache.retain(|&(scope, nid, _, _), _| {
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
        let mut active_keys: HashSet<(u64, NodeId, usize, u32)> = HashSet::new();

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
                let scope = sheet_idx as u64;
                let flags = doc.node_flags(sheet_idx, node_id);
                let active_mods = flags.active_modifiers();
                if !active_mods.is_empty() {
                    if let Some(up) = upstream_in_snarl(snarl, node_id, 0) {
                        let up_key = (scope, up.node, up.output, resolution);
                        if self.try_cache_or_spill_hit(up_key, None, resolution, tick) {
                            let up_hash = self.cache[&up_key].hash;
                            let up_field = self.cache[&up_key].field.clone();
                            active_keys.insert(up_key);
                            if up_field.format == FieldFormat::ScalarF32 {
                                let mut mh = DefaultHasher::new();
                                up_hash.hash(&mut mh);
                                resolution.hash(&mut mh);
                                for m in &active_mods {
                                    m.hash_into(&mut mh);
                                }
                                let out_hash = mh.finish();
                                let out_key = (scope, node_id, 0, resolution);
                                if self.try_cache_or_spill_hit(out_key, Some(out_hash), resolution, tick) {
                                    active_keys.insert(out_key);
                                    cache_hits += 1;
                                } else {
                                    let dummy_s = self.dummy_scalar_field(resolution);
                                    let out_f = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "output-mod");
                                    let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                        label: Some("output-modifiers"),
                                    });
                                    let gpu_ok = self.apply_modifier_stack_gpu(
                                        &mut enc,
                                        &up_field,
                                        &out_f,
                                        None,
                                        1.0,
                                        &active_mods,
                                        resolution,
                                        &dummy_s,
                                    );
                                    if gpu_ok {
                                        self.queue.submit(Some(enc.finish()));
                                    } else {
                                        let mut vals = read_scalar_field(&self.device, &self.queue, &up_field);
                                        apply_inline_modifiers(&mut vals, resolution as usize, &active_mods);
                                        self.queue.write_buffer(&out_f.buffer, 0, cast_slice(&vals));
                                    }
                                    self.cache.insert(
                                        out_key,
                                        CachedOutput {
                                            hash: out_hash,
                                            resolution,
                                            field: out_f,
                                            last_used_tick: tick,
                                            frozen: false,
                                            heavy: false,
                                        },
                                    );
                                    active_keys.insert(out_key);
                                    nodes_dispatched += 1;
                                }
                            }
                        }
                    }
                }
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
                    let up_key = (scope, up.node, up.output, resolution);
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

            let base_hash = hasher.finish();
            for m in &active_mods {
                m.hash_into(&mut hasher);
            }
            let node_hash = hasher.finish();
            let node_title = node.display_title();
            let base_pct = idx as f32 / total_nodes as f32;
            let span_pct = 1.0 / total_nodes as f32;
            let mut last_emit: Option<Instant> = None;
            let mut sub_prog = |frac: f32| {
                let f = frac.clamp(0.0, 1.0);
                let now = Instant::now();
                let should_emit = match last_emit {
                    None => true,
                    Some(prev) => f <= 0.0 || now.duration_since(prev).as_millis() >= 25,
                };
                if should_emit {
                    last_emit = Some(now);
                    on_progress(EvalProgress {
                        generation,
                        current_node: node_title.clone(),
                        completed_nodes: idx,
                        total_nodes,
                        percent: (base_pct + span_pct * f).clamp(0.0, 0.99),
                        elapsed_ms: start.elapsed().as_secs_f32() * 1000.0,
                        profile,
                        cancelled: false,
                    });
                }
            };

            let (dispatched, hits, was_cancelled) = self.eval_single_node(
                scope,
                node_id,
                &node,
                base_hash,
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
                &mut sub_prog,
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
                active_keys.insert((scope, node_id, o, resolution));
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

        let live_scatter = collect_live_scatter_keys(doc);
        self.scatter_instances.retain(|k, _| live_scatter.contains(k));
        self.scatter_clouds.retain(|k, _| live_scatter.contains(k));
        self.node_cook_ms.retain(|&(s, nid), _| {
            doc.snarl_at(s).is_some_and(|sn| sn.get_node(nid).is_some())
        });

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
        base_hash: u64,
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
        on_sub_progress: &mut dyn FnMut(f32),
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
                (scope, node_id, 0, resolution),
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
                (scope, node_id, 0, resolution),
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
                        (scope, node_id, o, resolution),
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
            && (0..out_count).all(|o| {
                self.try_cache_or_spill_hit((scope, node_id, o, resolution), None, resolution, tick)
            })
        {
            return (0, 1, false);
        }

        let all_cached = out_count > 0
            && (0..out_count).all(|o| {
                self.try_cache_or_spill_hit(
                    (scope, node_id, o, resolution),
                    Some(node_hash),
                    resolution,
                    tick,
                )
            });
        if all_cached {
            return (0, 1, false);
        }

        // Report node start immediately before running GPU dispatches or CPU solvers.
        on_sub_progress(0.0);

        // Two-stage pre-modifier fast path: when only inline modifiers changed, skip re-running
        // the expensive base node (e.g. HydraulicErosion / Mountain) and apply modifiers on GPU!
        if !modifiers.is_empty() && out_count > 0 {
            if let Some((saved_base_hash, pre_field)) = self
                .pre_mod_cache
                .get(&(scope, node_id, resolution))
                .cloned()
            {
                if saved_base_hash == base_hash && pre_field.format == FieldFormat::ScalarF32 {
                    let out_f = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "mod-fast-out");
                    let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("inline-mod-fast"),
                    });
                    let gpu_ok = self.apply_modifier_stack_gpu(
                        &mut enc,
                        &pre_field,
                        &out_f,
                        None,
                        1.0,
                        modifiers,
                        resolution,
                        &dummy_s,
                    );
                    if gpu_ok {
                        self.queue.submit(Some(enc.finish()));
                    } else {
                        let mut vals = read_scalar_field(&self.device, &self.queue, &pre_field);
                        apply_inline_modifiers(&mut vals, resolution as usize, modifiers);
                        self.queue.write_buffer(&out_f.buffer, 0, cast_slice(&vals));
                    }
                    self.cache.insert(
                        (scope, node_id, 0, resolution),
                        CachedOutput {
                            hash: node_hash,
                            resolution,
                            field: out_f,
                            last_used_tick: tick,
                            frozen,
                            heavy,
                        },
                    );
                    // Update hash/tick on secondary outputs if present so downstream sees fresh hash.
                    for o in 1..out_count {
                        if let Some(c) = self.cache.get_mut(&(scope, node_id, o, resolution)) {
                            c.hash = node_hash;
                            c.last_used_tick = tick;
                        }
                    }
                    return (1, 0, false);
                }
            }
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
                        if let Some(cached) = self.cache.get(&(sub_scope, up.node, up.output, resolution)) {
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
                    &mut |_| {},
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
                    .get(&(sub_scope, bind.source_node, bind.source_output, resolution))
                    .map(|c| c.field.clone())
                    .unwrap_or_else(|| match bind.socket {
                        SocketType::Color => dummy_c.clone(),
                        _ => dummy_s.clone(),
                    });
                self.cache.insert(
                    (scope, node_id, out_idx, resolution),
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
                (scope, node_id, 0, resolution),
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
                        CombineMode::SignedAdd => 14,
                        CombineMode::SoftLight => 15,
                        CombineMode::HardLight => 16,
                        CombineMode::Exclusion => 17,
                        CombineMode::Dodge => 18,
                        CombineMode::Burn => 19,
                        CombineMode::LinearLight => 20,
                        CombineMode::PinLight => 21,
                        CombineMode::Hypotenuse => 22,
                        CombineMode::Power => 23,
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
                TerrainNode::Stratify {
                    layers,
                    strength,
                    sharpness,
                    tilt_deg,
                    tilt_azimuth,
                    warp_strength,
                    warp_scale,
                    thickness_variation,
                    slope_bias,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let mask_bit = if has_mask { 1u32 } else { 0u32 };
                    uniform.u[1] = (*layers).clamp(3, 48);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = mask_bit;
                    uniform.p0 = [*strength, *sharpness, *tilt_deg, *tilt_azimuth];
                    uniform.p1 = [*warp_strength, *warp_scale, *thickness_variation, *slope_bias];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "stratify-height");
                    self.run_filter(&mut encoder, &self.cs_stratify, &uniform, a, &dummy_s, mask, &out_h, resolution);
                    let mut mask_uniform = uniform;
                    mask_uniform.u[3] = mask_bit | 2u32;
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "stratify-mask");
                    self.run_filter(&mut encoder, &self.cs_stratify, &mask_uniform, a, &dummy_s, mask, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::Fracture {
                    scale,
                    depth,
                    crack_width,
                    sharpness,
                    warp_strength,
                    block_tilt,
                    slope_bias,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let mask_bit = if has_mask { 1u32 } else { 0u32 };
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = mask_bit;
                    uniform.p0 = [*scale, *depth, *crack_width, *sharpness];
                    uniform.p1 = [*warp_strength, *block_tilt, *slope_bias, 0.0];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "fracture-height");
                    self.run_filter(&mut encoder, &self.cs_fracture, &uniform, a, &dummy_s, mask, &out_h, resolution);
                    let mut mask_uniform = uniform;
                    mask_uniform.u[3] = mask_bit | 2u32;
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "fracture-cracks");
                    self.run_filter(&mut encoder, &self.cs_fracture, &mask_uniform, a, &dummy_s, mask, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::Fault {
                    angle_deg,
                    offset,
                    throw,
                    shear,
                    width,
                    curve_amp,
                    curve_freq,
                    count,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let mask_bit = if has_mask { 1u32 } else { 0u32 };
                    uniform.u[1] = (*count).clamp(1, 6);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = mask_bit;
                    uniform.p0 = [*angle_deg, *offset, *throw, *shear];
                    uniform.p1 = [*width, *curve_amp, *curve_freq, 0.0];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "fault-height");
                    self.run_filter(&mut encoder, &self.cs_fault, &uniform, a, &dummy_s, mask, &out_h, resolution);
                    let mut mask_uniform = uniform;
                    mask_uniform.u[3] = mask_bit | 2u32;
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "fault-line");
                    self.run_filter(&mut encoder, &self.cs_fault, &mask_uniform, a, &dummy_s, mask, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::Transpose {
                    detail_radius,
                    strength,
                    slope_adapt,
                    volume_preserve,
                    clamp_detail,
                } => {
                    let target = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let detail = input_fields[1].as_ref().unwrap_or(target);
                    let has_mask = input_fields[2].is_some();
                    let mask = input_fields[2].as_ref().unwrap_or(&dummy_s);
                    let mask_bit = if has_mask { 1u32 } else { 0u32 };

                    // 2-pass separable Gaussian blur to isolate low-frequency macro volume of Detail
                    let mut blur_u = uniform;
                    blur_u.p0 = [detail_radius.clamp(1.0, 12.0), 0.0, 0.0, 0.0];
                    let tmp_b = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "trp-blur-mid");
                    let low_b = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "trp-detail-low");
                    self.run_filter(&mut encoder, &self.cs_blur_h, &blur_u, detail, &dummy_s, &dummy_s, &tmp_b, resolution);
                    self.run_filter(&mut encoder, &self.cs_blur_v, &blur_u, &tmp_b, &dummy_s, &dummy_s, &low_b, resolution);
                    self.run_filter(&mut encoder, &self.cs_blur_h, &blur_u, &low_b, &dummy_s, &dummy_s, &tmp_b, resolution);
                    self.run_filter(&mut encoder, &self.cs_blur_v, &blur_u, &tmp_b, &dummy_s, &dummy_s, &low_b, resolution);

                    let mut ext_u = uniform;
                    ext_u.p0 = [clamp_detail.max(0.01), 0.0, 0.0, 0.0];
                    let detail_hi = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "trp-detail-hi");
                    self.run_filter(&mut encoder, &self.cs_transpose_extract, &ext_u, detail, &low_b, &dummy_s, &detail_hi, resolution);

                    let mut app_u = uniform;
                    app_u.u[3] = mask_bit;
                    app_u.p0 = [*strength, *slope_adapt, *volume_preserve, clamp_detail.max(0.01)];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "transpose-height");
                    self.run_filter(&mut encoder, &self.cs_transpose_apply, &app_u, target, &detail_hi, mask, &out_h, resolution);

                    let mut delta_u = app_u;
                    delta_u.u[3] = mask_bit | 2u32;
                    let out_d = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "transpose-delta");
                    self.run_filter(&mut encoder, &self.cs_transpose_apply, &delta_u, target, &detail_hi, mask, &out_d, resolution);

                    outputs.push((0, out_h));
                    outputs.push((1, out_d));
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
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let mask_f = input_fields[1].as_ref();
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "modifier-op");
                    let gpu_ok = self.apply_modifier_stack_gpu(
                        &mut encoder,
                        in_h,
                        &out,
                        mask_f,
                        *mix,
                        std::slice::from_ref(modifier),
                        resolution,
                        &dummy_s,
                    );
                    if !gpu_ok {
                        on_sub_progress(0.25);
                        let total = (resolution * resolution) as usize;
                        let src = input_fields[0]
                            .as_ref()
                            .map(|b| read_scalar_field(&self.device, &self.queue, b))
                            .unwrap_or_else(|| vec![0.0; total]);
                        let mut out_cpu = src.clone();
                        apply_inline_modifiers(&mut out_cpu, resolution as usize, std::slice::from_ref(modifier));
                        let m_val = mix.clamp(0.0, 1.0);
                        let mask_cpu = mask_f.map(|b| read_scalar_field(&self.device, &self.queue, b));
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
                        on_sub_progress(0.90);
                        self.queue.write_buffer(&out.buffer, 0, cast_slice(&out_cpu));
                    }
                    outputs.push((0, out));
                }
                TerrainNode::Transform {
                    scale,
                    rotation_deg,
                    offset,
                    tile_mode,
                    clamp_edges,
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
                        | (filter_bits << 3)
                        | (if *clamp_edges { 32 } else { 0 });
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
                    let res = simulate_droplet_erosion_with_progress(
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
                        |p| on_sub_progress(p),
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
                    let rain_mask_full = input_fields[1].as_ref().unwrap_or(&dummy_s).clone();
                    let hard_mask_full = input_fields[2].as_ref().unwrap_or(&dummy_s).clone();

                    let levels = Self::erosion_pyramid_levels(resolution);
                    let total_iters = (*iterations).clamp(1, 200);

                    // Pre-create scratch pools and downsampled inputs for each pyramid level.
                    for &lvl in &levels {
                        self.ensure_erosion_scratch(lvl);
                    }
                    let mut lvl_orig: Vec<GpuField> = Vec::with_capacity(levels.len());
                    let mut lvl_rain: Vec<GpuField> = Vec::with_capacity(levels.len());
                    let mut lvl_hard: Vec<GpuField> = Vec::with_capacity(levels.len());
                    for &lvl in &levels {
                        if lvl == resolution {
                            lvl_orig.push(in_h.clone());
                            lvl_rain.push(rain_mask_full.clone());
                            lvl_hard.push(hard_mask_full.clone());
                        } else {
                            let d_lvl = self.dummy_scalar_field(lvl);
                            let h_ds = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-orig-ds");
                            self.dispatch_downsample(&mut encoder, &in_h, resolution, &h_ds, lvl, &d_lvl);
                            lvl_orig.push(h_ds);
                            if has_mask {
                                let r_ds = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-rain-ds");
                                self.dispatch_downsample(&mut encoder, &rain_mask_full, resolution, &r_ds, lvl, &d_lvl);
                                lvl_rain.push(r_ds);
                            } else {
                                lvl_rain.push(d_lvl.clone());
                            }
                            if has_hardness {
                                let hd_ds = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-hard-ds");
                                self.dispatch_downsample(&mut encoder, &hard_mask_full, resolution, &hd_ds, lvl, &d_lvl);
                                lvl_hard.push(hd_ds);
                            } else {
                                lvl_hard.push(d_lvl);
                            }
                        }
                    }

                    let mut prev_h: Option<(u32, GpuField, GpuField)> = None;
                    let mut prev_masks: Option<(u32, GpuField, GpuField, GpuField)> = None;

                    let mut final_h: Option<GpuField> = None;
                    let mut final_flow: Option<GpuField> = None;
                    let mut final_wear: Option<GpuField> = None;
                    let mut final_dep: Option<GpuField> = None;

                    // Wet-bank lateral thermal slumping preserves crisp dry mesa rims while eliminating spikes.
                    let wet_drop = (14.0 + lateral_erosion.clamp(0.0, 2.0) * 14.0).clamp(8.0, 40.0);
                    let thm_str = (0.30 + lateral_erosion.clamp(0.0, 2.0) * 0.28).clamp(0.24, 0.85);

                    for (li, &lvl) in levels.iter().enumerate() {
                        let is_finest = li + 1 == levels.len();
                        let d_lvl = self.dummy_scalar_field(lvl);

                        let (cur_h, cur_flow, cur_wear, cur_dep) = if is_finest {
                            (
                                self.alloc_field(scope, node_id, 0, lvl, FieldFormat::ScalarF32, "hyd-height"),
                                self.alloc_field(scope, node_id, 1, lvl, FieldFormat::ScalarF32, "hyd-flow"),
                                self.alloc_field(scope, node_id, 2, lvl, FieldFormat::ScalarF32, "hyd-wear"),
                                self.alloc_field(scope, node_id, 3, lvl, FieldFormat::ScalarF32, "hyd-dep"),
                            )
                        } else {
                            (
                                GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-h-lvl"),
                                GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-flow-lvl"),
                                GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-wear-lvl"),
                                GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-dep-lvl"),
                            )
                        };

                        let start_h = if let Some((c_res, c_new, c_orig)) = prev_h.take() {
                            let base_buf = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-base-up");
                            self.dispatch_upsample_delta(&mut encoder, &lvl_orig[li], &c_new, &c_orig, c_res, &base_buf, lvl, 1.0);
                            base_buf
                        } else {
                            lvl_orig[li].clone()
                        };

                        let scratch = self.erosion_scratch.get(&lvl).unwrap();

                        let mut lvl_u = uniform;
                        lvl_u.u[0] = lvl;
                        lvl_u.u[3] = (if has_mask { 1 } else { 0 }) | (if has_hardness { 2 } else { 0 });
                        lvl_u.p0 = [*rain_rate, *sediment_capacity, *erosion_rate, *deposition_rate];
                        lvl_u.p1 = [*evaporation, *min_slope, *downcutting, *lateral_erosion];
                        lvl_u.p2 = [*rock_softness, *suspended_ratio, *strata_strength, *strata_freq];
                        lvl_u.stops_pos[0] = [*strata_tilt_deg, 0.0, 0.0, 0.0];
                        let ubuf = self.make_uniform_buf(&lvl_u);

                        let mut thm_u = NodeUniforms::default();
                        thm_u.u = [lvl, 0, 0, (if has_hardness { 2 } else { 0 }) | 4];
                        thm_u.p0 = [43.0, thm_str, 20.0, *strata_strength];
                        thm_u.p1 = [*strata_freq, *strata_tilt_deg, wet_drop, 0.0];
                        let thm_ubuf = self.make_uniform_buf(&thm_u);

                        let bg_init = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hyd-init"),
                            layout: &self.bgl_hyd_init,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: start_h.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: cur_h.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.water_a.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: cur_flow.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: scratch.wear_dep.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_init, &bg_init, lvl);

                        let bg_clear = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hyd-clear"),
                            layout: &self.bgl_hyd_clear,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: scratch.flux_c_a.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.flux_d_a.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_clear, &bg_clear, lvl);

                        let iters_lvl = if levels.len() == 1 {
                            total_iters
                        } else if li == 0 {
                            ((total_iters as f32) * 0.72).ceil().max(8.0) as u32
                        } else if is_finest {
                            ((total_iters as f32) * 0.55).ceil().max(8.0) as u32
                        } else {
                            ((total_iters as f32) * 0.62).ceil().max(8.0) as u32
                        };

                        let mut h_in_is_out = true;
                        let flux_bytes = (lvl as u64) * (lvl as u64) * 16;

                        for iter_i in 0..iters_lvl {
                            if iter_i % 8 == 7 {
                                if cancel.load(Ordering::Relaxed) {
                                    return (0, 0, true);
                                }
                                let lf = (li as f32 + (iter_i + 1) as f32 / iters_lvl.max(1) as f32)
                                    / levels.len().max(1) as f32;
                                on_sub_progress(lf);
                            }
                            let (h_src, h_dst) = if h_in_is_out {
                                (&cur_h, &scratch.height_tmp)
                            } else {
                                (&scratch.height_tmp, &cur_h)
                            };

                            let bg_flux = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: None,
                                layout: &self.bgl_hyd_flux,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: h_src.buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: scratch.water_a.buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 3, resource: lvl_rain[li].buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 4, resource: scratch.flux_c_a.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 5, resource: scratch.flux_d_a.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 6, resource: scratch.flux_c_b.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 7, resource: scratch.flux_d_b.as_entire_binding() },
                                ],
                            });
                            self.dispatch(&mut encoder, &self.cs_hyd_flux, &bg_flux, lvl);

                            let bg_water = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: None,
                                layout: &self.bgl_hyd_water,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: scratch.water_a.buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: lvl_rain[li].buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 3, resource: scratch.flux_c_b.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 4, resource: scratch.flux_d_b.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 5, resource: scratch.water_b.buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 6, resource: scratch.vel.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 7, resource: cur_flow.buffer.as_entire_binding() },
                                ],
                            });
                            self.dispatch(&mut encoder, &self.cs_hyd_water, &bg_water, lvl);

                            let bg_erode = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: None,
                                layout: &self.bgl_hyd_erode,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: h_src.buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: scratch.water_b.buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 3, resource: scratch.vel.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 5, resource: lvl_hard[li].buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 6, resource: h_dst.buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 7, resource: scratch.sed_b.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 8, resource: scratch.wear_dep.as_entire_binding() },
                                ],
                            });
                            self.dispatch(&mut encoder, &self.cs_hyd_erode, &bg_erode, lvl);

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
                            self.dispatch(&mut encoder, &self.cs_hyd_advect, &bg_adv, lvl);

                            encoder.copy_buffer_to_buffer(&scratch.flux_c_b, 0, &scratch.flux_c_a, 0, flux_bytes);
                            encoder.copy_buffer_to_buffer(&scratch.flux_d_b, 0, &scratch.flux_d_a, 0, flux_bytes);
                            h_in_is_out = !h_in_is_out;

                            // Interleave conservative wet-bank thermal slumping every 2 hydraulic steps.
                            if iter_i % 2 == 1 {
                                let (t_src, t_dst) = if h_in_is_out {
                                    (&cur_h, &scratch.height_tmp)
                                } else {
                                    (&scratch.height_tmp, &cur_h)
                                };
                                self.run_thermal_step_pair(
                                    &mut encoder,
                                    &thm_ubuf,
                                    t_src,
                                    t_dst,
                                    &d_lvl,
                                    &lvl_hard[li],
                                    &scratch.water_a,
                                    &scratch.flux_c_b,
                                    &scratch.flux_d_b,
                                    &cur_dep,
                                    &cur_wear,
                                    lvl,
                                );
                                h_in_is_out = !h_in_is_out;
                            }
                        }

                        if !h_in_is_out {
                            encoder.copy_buffer_to_buffer(
                                &scratch.height_tmp.buffer,
                                0,
                                &cur_h.buffer,
                                0,
                                cur_h.byte_len(),
                            );
                        }

                        // Tone-map flow/wear/dep cleanly to [0..1].
                        let flow_tm = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-flow-tm");
                        self.dispatch_mask_tonemap(&mut encoder, &cur_flow, &flow_tm, lvl, 1.4, &d_lvl);
                        let bg_unpack = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("hyd-unpack"),
                            layout: &self.bgl_hyd_unpack,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: scratch.wear_dep.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: cur_wear.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: cur_dep.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_unpack, &bg_unpack, lvl);

                        let (out_flow_l, out_wear_l, out_dep_l) = if let Some((c_res, cf, cw, cd)) = prev_masks.take() {
                            let bf = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-bf");
                            let bw = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-bw");
                            let bd = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "hyd-bd");
                            self.dispatch_upsample_blend(&mut encoder, &flow_tm, &cf, c_res, &bf, lvl, 0.65, 0.35, 1.0, &d_lvl);
                            self.dispatch_upsample_blend(&mut encoder, &cur_wear, &cw, c_res, &bw, lvl, 0.68, 0.32, 1.0, &d_lvl);
                            self.dispatch_upsample_blend(&mut encoder, &cur_dep, &cd, c_res, &bd, lvl, 0.68, 0.32, 1.0, &d_lvl);
                            (bf, bw, bd)
                        } else {
                            (flow_tm, cur_wear.clone(), cur_dep.clone())
                        };

                        if is_finest {
                            encoder.copy_buffer_to_buffer(&out_flow_l.buffer, 0, &cur_flow.buffer, 0, cur_flow.byte_len());
                            if levels.len() > 1 {
                                encoder.copy_buffer_to_buffer(&out_wear_l.buffer, 0, &cur_wear.buffer, 0, cur_wear.byte_len());
                                encoder.copy_buffer_to_buffer(&out_dep_l.buffer, 0, &cur_dep.buffer, 0, cur_dep.byte_len());
                            }
                            final_h = Some(cur_h);
                            final_flow = Some(cur_flow);
                            final_wear = Some(cur_wear);
                            final_dep = Some(cur_dep);
                        } else {
                            prev_h = Some((lvl, cur_h, start_h));
                            prev_masks = Some((lvl, out_flow_l, out_wear_l, out_dep_l));
                        }
                    }

                    outputs.push((0, final_h.unwrap()));
                    outputs.push((1, final_flow.unwrap()));
                    outputs.push((2, final_wear.unwrap()));
                    outputs.push((3, final_dep.unwrap()));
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
                    let mask_full = input_fields[1].as_ref().unwrap_or(&dummy_s).clone();
                    let hard_full = input_fields[2].as_ref().unwrap_or(&dummy_s).clone();

                    let levels = Self::erosion_pyramid_levels(resolution);
                    let total_iters = (*iterations).clamp(1, 128);
                    for &lvl in &levels {
                        self.ensure_erosion_scratch(lvl);
                    }

                    let mut lvl_orig = Vec::with_capacity(levels.len());
                    let mut lvl_mask = Vec::with_capacity(levels.len());
                    let mut lvl_hard = Vec::with_capacity(levels.len());
                    for &lvl in &levels {
                        if lvl == resolution {
                            lvl_orig.push(in_h.clone());
                            lvl_mask.push(mask_full.clone());
                            lvl_hard.push(hard_full.clone());
                        } else {
                            let d_lvl = self.dummy_scalar_field(lvl);
                            let h_ds = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-orig-ds");
                            self.dispatch_downsample(&mut encoder, &in_h, resolution, &h_ds, lvl, &d_lvl);
                            lvl_orig.push(h_ds);
                            if has_mask {
                                let m_ds = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-mask-ds");
                                self.dispatch_downsample(&mut encoder, &mask_full, resolution, &m_ds, lvl, &d_lvl);
                                lvl_mask.push(m_ds);
                            } else {
                                lvl_mask.push(d_lvl.clone());
                            }
                            if has_hardness {
                                let hd_ds = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-hard-ds");
                                self.dispatch_downsample(&mut encoder, &hard_full, resolution, &hd_ds, lvl, &d_lvl);
                                lvl_hard.push(hd_ds);
                            } else {
                                lvl_hard.push(d_lvl);
                            }
                        }
                    }

                    let mut prev_h: Option<(u32, GpuField, GpuField)> = None;
                    let mut prev_masks: Option<(u32, GpuField, GpuField)> = None;
                    let mut out_final = None;

                    for (li, &lvl) in levels.iter().enumerate() {
                        let is_finest = li + 1 == levels.len();
                        let d_lvl = self.dummy_scalar_field(lvl);

                        let (cur_h, cur_talus, cur_bedrock) = if is_finest {
                            (
                                self.alloc_field(scope, node_id, 0, lvl, FieldFormat::ScalarF32, "thm-height"),
                                self.alloc_field(scope, node_id, 1, lvl, FieldFormat::ScalarF32, "thm-talus"),
                                self.alloc_field(scope, node_id, 2, lvl, FieldFormat::ScalarF32, "thm-bedrock"),
                            )
                        } else {
                            (
                                GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-h-lvl"),
                                GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-t-lvl"),
                                GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-b-lvl"),
                            )
                        };

                        let start_h = if let Some((c_res, c_new, c_orig)) = prev_h.take() {
                            let up = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-up");
                            self.dispatch_upsample_delta(&mut encoder, &lvl_orig[li], &c_new, &c_orig, c_res, &up, lvl, 1.0);
                            up
                        } else {
                            lvl_orig[li].clone()
                        };

                        let scratch = self.erosion_scratch.get(&lvl).unwrap();
                        encoder.clear_buffer(&cur_talus.buffer, 0, None);
                        encoder.clear_buffer(&cur_bedrock.buffer, 0, None);
                        encoder.copy_buffer_to_buffer(&start_h.buffer, 0, &cur_h.buffer, 0, cur_h.byte_len());

                        let mut tu = NodeUniforms::default();
                        tu.u = [lvl, 0, 0, (if has_mask { 1 } else { 0 }) | (if has_hardness { 2 } else { 0 })];
                        tu.p0 = [*talus_angle, *strength, *hardness_repose_boost, *strata_strength];
                        tu.p1 = [*strata_freq, 8.0, 0.0, 0.0];
                        let ubuf = self.make_uniform_buf(&tu);

                        let iters_lvl = if levels.len() == 1 {
                            total_iters
                        } else if li == 0 {
                            ((total_iters as f32) * 0.7).ceil().max(6.0) as u32
                        } else {
                            ((total_iters as f32) * 0.55).ceil().max(6.0) as u32
                        };

                        let mut h_in_is_out = true;
                        for iter_i in 0..iters_lvl {
                            if iter_i % 8 == 7 {
                                if cancel.load(Ordering::Relaxed) {
                                    return (0, 0, true);
                                }
                                let lf = (li as f32 + (iter_i + 1) as f32 / iters_lvl.max(1) as f32)
                                    / levels.len().max(1) as f32;
                                on_sub_progress(lf);
                            }
                            let (src, dst) = if h_in_is_out {
                                (&cur_h, &scratch.height_tmp)
                            } else {
                                (&scratch.height_tmp, &cur_h)
                            };
                            self.run_thermal_step_pair(
                                &mut encoder,
                                &ubuf,
                                src,
                                dst,
                                &lvl_mask[li],
                                &lvl_hard[li],
                                &d_lvl,
                                &scratch.flux_c_b,
                                &scratch.flux_d_b,
                                &cur_talus,
                                &cur_bedrock,
                                lvl,
                            );
                            h_in_is_out = !h_in_is_out;
                        }
                        if !h_in_is_out {
                            encoder.copy_buffer_to_buffer(&scratch.height_tmp.buffer, 0, &cur_h.buffer, 0, cur_h.byte_len());
                        }

                        let t_tm = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-t-tm");
                        let b_tm = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-b-tm");
                        self.dispatch_mask_tonemap(&mut encoder, &cur_talus, &t_tm, lvl, 14.0, &d_lvl);
                        self.dispatch_mask_tonemap(&mut encoder, &cur_bedrock, &b_tm, lvl, 16.0, &d_lvl);

                        let (out_t, out_b) = if let Some((c_res, ct, cb)) = prev_masks.take() {
                            let bt = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-bt");
                            let bb = GpuField::create_storage(&self.device, lvl, lvl, FieldFormat::ScalarF32, "thm-bb");
                            self.dispatch_upsample_blend(&mut encoder, &t_tm, &ct, c_res, &bt, lvl, 0.65, 0.35, 1.0, &d_lvl);
                            self.dispatch_upsample_blend(&mut encoder, &b_tm, &cb, c_res, &bb, lvl, 0.65, 0.35, 1.0, &d_lvl);
                            (bt, bb)
                        } else {
                            (t_tm, b_tm)
                        };

                        if is_finest {
                            encoder.copy_buffer_to_buffer(&out_t.buffer, 0, &cur_talus.buffer, 0, cur_talus.byte_len());
                            encoder.copy_buffer_to_buffer(&out_b.buffer, 0, &cur_bedrock.buffer, 0, cur_bedrock.byte_len());
                            out_final = Some((cur_h, cur_talus, cur_bedrock));
                        } else {
                            prev_h = Some((lvl, cur_h, start_h));
                            prev_masks = Some((lvl, out_t, out_b));
                        }
                    }

                    let (out_h, out_talus, out_bedrock) = out_final.unwrap();
                    outputs.push((0, out_h));
                    outputs.push((1, out_talus));
                    outputs.push((2, out_bedrock));
                }
                TerrainNode::StreamPowerErosion {
                    iterations,
                    erodibility,
                    uplift,
                    area_exponent,
                    slope_exponent,
                    talus_angle,
                    strata_strength,
                    strata_freq,
                    alluvial_fill,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let heights_cpu = read_scalar_field(&self.device, &self.queue, in_h);
                    let rain_cpu = input_fields[1]
                        .as_ref()
                        .map(|m| read_scalar_field(&self.device, &self.queue, m));
                    let hard_cpu = input_fields[2]
                        .as_ref()
                        .map(|m| read_scalar_field(&self.device, &self.queue, m));
                    let res = simulate_stream_power_with_progress(
                        &heights_cpu,
                        rain_cpu.as_deref(),
                        hard_cpu.as_deref(),
                        resolution as usize,
                        StreamPowerParams {
                            iterations: *iterations,
                            erodibility: *erodibility,
                            uplift: *uplift,
                            area_exponent: *area_exponent,
                            slope_exponent: *slope_exponent,
                            talus_angle: *talus_angle,
                            strata_strength: *strata_strength,
                            strata_freq: *strata_freq,
                            alluvial_fill: *alluvial_fill,
                        },
                        Some(cancel),
                        |p| on_sub_progress(p),
                    );
                    if cancel.load(Ordering::Relaxed) {
                        return (0, 0, true);
                    }
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "spe-h");
                    let out_d = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "spe-drain");
                    let out_w = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "spe-wear");
                    let out_dep = self.alloc_field(scope, node_id, 3, resolution, FieldFormat::ScalarF32, "spe-dep");
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&res.height));
                    self.queue.write_buffer(&out_d.buffer, 0, cast_slice(&res.drainage));
                    self.queue.write_buffer(&out_w.buffer, 0, cast_slice(&res.wear));
                    self.queue.write_buffer(&out_dep.buffer, 0, cast_slice(&res.deposition));
                    outputs.push((0, out_h));
                    outputs.push((1, out_d));
                    outputs.push((2, out_w));
                    outputs.push((3, out_dep));
                }
                TerrainNode::WindErosion {
                    iterations,
                    wind_angle,
                    wind_strength,
                    abrasion,
                    suspension,
                    deposition,
                    ripple_strength,
                    repose_angle,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s).clone();
                    let has_mask = input_fields[1].is_some();
                    let has_hardness = input_fields[2].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s).clone();
                    let hardness = input_fields[2].as_ref().unwrap_or(&dummy_s).clone();

                    self.ensure_erosion_scratch(resolution);
                    let scratch = self.erosion_scratch.get(&resolution).unwrap();

                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "wind-h");
                    let out_scour = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "wind-scour");
                    let out_sand = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "wind-sand");

                    let mut wu = NodeUniforms::default();
                    wu.u = [
                        resolution,
                        0,
                        0,
                        (if has_mask { 1 } else { 0 }) | (if has_hardness { 2 } else { 0 }),
                    ];
                    wu.p0 = [wind_angle.to_radians(), *wind_strength, *abrasion, *suspension];
                    wu.p1 = [*deposition, *ripple_strength, *repose_angle, 0.0];
                    let w_ubuf = self.make_uniform_buf(&wu);

                    let mut tu = NodeUniforms::default();
                    tu.u = [resolution, 0, 0, if has_hardness { 2 } else { 0 }];
                    tu.p0 = [repose_angle.clamp(18.0, 50.0), 0.55, 8.0, 0.0];
                    tu.p1 = [12.0, 0.0, 0.0, 0.0];
                    let t_ubuf = self.make_uniform_buf(&tu);

                    let bg_init = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("wind-init"),
                        layout: &self.bgl_wind_init,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: w_ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: in_h.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: out_h.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: scratch.sand_a.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: scratch.wear_dep.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_wind_init, &bg_init, resolution);

                    let iters = (*iterations).clamp(1, 128);
                    let mut h_in_out = true;
                    let mut s_in_a = true;
                    for iter_i in 0..iters {
                        if iter_i % 8 == 7 {
                            if cancel.load(Ordering::Relaxed) {
                                return (0, 0, true);
                            }
                            on_sub_progress((iter_i + 1) as f32 / iters.max(1) as f32);
                        }
                        let (hs, hd) = if h_in_out {
                            (&out_h, &scratch.height_tmp)
                        } else {
                            (&scratch.height_tmp, &out_h)
                        };
                        let (ss, sd) = if s_in_a {
                            (&scratch.sand_a, &scratch.sand_b)
                        } else {
                            (&scratch.sand_b, &scratch.sand_a)
                        };
                        let bg_step = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_wind_step,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: w_ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: hs.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: hardness.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: ss.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: hd.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: sd.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 7, resource: scratch.wear_dep.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_wind_step, &bg_step, resolution);
                        h_in_out = !h_in_out;
                        s_in_a = !s_in_a;

                        // Interleave conservative thermal slip-face pass for crisp sand dune faces.
                        if iter_i % 3 == 2 {
                            let (ts, td) = if h_in_out {
                                (&out_h, &scratch.height_tmp)
                            } else {
                                (&scratch.height_tmp, &out_h)
                            };
                            self.run_thermal_step_pair(
                                &mut encoder,
                                &t_ubuf,
                                ts,
                                td,
                                &dummy_s,
                                &hardness,
                                &dummy_s,
                                &scratch.flux_c_b,
                                &scratch.flux_d_b,
                                &out_sand,
                                &out_scour,
                                resolution,
                            );
                            h_in_out = !h_in_out;
                        }
                    }

                    let src_fin = if h_in_out { &out_h } else { &scratch.height_tmp };
                    let dst_fin = if h_in_out { &scratch.height_tmp } else { &out_h };
                    let bg_fin = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("wind-finalize"),
                        layout: &self.bgl_wind_finalize,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: w_ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: src_fin.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: scratch.wear_dep.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: dst_fin.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: out_scour.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: out_sand.buffer.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_wind_finalize, &bg_fin, resolution);
                    if h_in_out {
                        encoder.copy_buffer_to_buffer(
                            &scratch.height_tmp.buffer,
                            0,
                            &out_h.buffer,
                            0,
                            out_h.byte_len(),
                        );
                    }
                    outputs.push((0, out_h));
                    outputs.push((1, out_scour));
                    outputs.push((2, out_sand));
                }
                TerrainNode::CoastalErosion {
                    water_level,
                    wave_strength,
                    cliff_height,
                    beach_width,
                    shelf_depth,
                    erosion_passes,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let heights_cpu = read_scalar_field(&self.device, &self.queue, in_h);
                    let mask_cpu = input_fields[1]
                        .as_ref()
                        .map(|m| read_scalar_field(&self.device, &self.queue, m));
                    on_sub_progress(0.15);
                    let res = simulate_coastal_erosion(
                        &heights_cpu,
                        mask_cpu.as_deref(),
                        resolution as usize,
                        CoastalParams {
                            water_level: *water_level,
                            wave_strength: *wave_strength,
                            cliff_height: *cliff_height,
                            beach_width: *beach_width,
                            shelf_depth: *shelf_depth,
                            erosion_passes: *erosion_passes,
                        },
                    );
                    on_sub_progress(0.90);
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "coast-h");
                    let out_b = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "coast-beach");
                    let out_c = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "coast-cliff");
                    let out_s = self.alloc_field(scope, node_id, 3, resolution, FieldFormat::ScalarF32, "coast-shoal");
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&res.height));
                    self.queue.write_buffer(&out_b.buffer, 0, cast_slice(&res.beach_mask));
                    self.queue.write_buffer(&out_c.buffer, 0, cast_slice(&res.sea_cliff_mask));
                    self.queue.write_buffer(&out_s.buffer, 0, cast_slice(&res.shoal_mask));
                    outputs.push((0, out_h));
                    outputs.push((1, out_b));
                    outputs.push((2, out_c));
                    outputs.push((3, out_s));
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
                        ColorBlendMode::Screen => 3,
                        ColorBlendMode::SoftLight => 4,
                        ColorBlendMode::HardLight => 5,
                        ColorBlendMode::Darken => 6,
                        ColorBlendMode::Lighten => 7,
                        ColorBlendMode::Add => 8,
                        ColorBlendMode::Difference => 9,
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
                    uniform.p1 = [*evaporation, 0.01, 1.0, 0.30];
                    uniform.p2 = [0.65, 0.55, 0.0, 12.0];

                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "ce-height");
                    let out_c = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::RgbaU8Packed, "ce-color");
                    let out_flow = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "ce-flow");

                    // High-precision float RGBA ping-pong buffers eliminate 8-bit muddying across iterations.
                    let col_bytes = ((resolution as u64) * (resolution as u64) * 16).max(16);
                    let col_f32_a = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("ce-col-f32-a"),
                        size: col_bytes,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    });
                    let col_f32_b = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("ce-col-f32-b"),
                        size: col_bytes,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    });

                    let mut adv_uniform = NodeUniforms::default();
                    adv_uniform.u[0] = resolution;
                    adv_uniform.p0 = [*color_advect, 0.0, 0.0, 0.0];
                    adv_uniform.p1 = [sediment_tint[0], sediment_tint[1], sediment_tint[2], 1.0];
                    let adv_ubuf = self.make_uniform_buf(&adv_uniform);

                    let mut thm_u = NodeUniforms::default();
                    thm_u.u = [resolution, 0, 0, 4];
                    thm_u.p0 = [40.0, 0.45, 18.0, 0.0];
                    thm_u.p1 = [12.0, 8.0, 18.0, 0.0];
                    let thm_ubuf = self.make_uniform_buf(&thm_u);

                    self.ensure_erosion_scratch(resolution);
                    let scratch = self.erosion_scratch.get(&resolution).unwrap();
                    let ubuf = self.make_uniform_buf(&uniform);

                    let bg_unpack_c = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ce-unpack"),
                        layout: &self.bgl_color_conv,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: adv_ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: in_c.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: col_f32_a.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_color_unpack, &bg_unpack_c, resolution);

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
                            wgpu::BindGroupEntry { binding: 1, resource: scratch.flux_c_a.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: scratch.flux_d_a.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_hyd_clear, &bg_clear, resolution);

                    let flux_bytes = (resolution as u64) * (resolution as u64) * 16;
                    let iters = (*iterations).clamp(1, 160);
                    let mut h_in_is_out = true;
                    let mut c_in_a = true;
                    let dummy_talus = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "ce-t-dummy");
                    let dummy_bed = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "ce-b-dummy");

                    for iter_i in 0..iters {
                        if iter_i % 8 == 7 {
                            if cancel.load(Ordering::Relaxed) {
                                return (0, 0, true);
                            }
                            on_sub_progress((iter_i + 1) as f32 / iters.max(1) as f32);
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
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.flux_c_a.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: scratch.flux_d_a.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: scratch.flux_c_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 7, resource: scratch.flux_d_b.as_entire_binding() },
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
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.flux_c_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.flux_d_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: scratch.water_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 7, resource: out_flow.buffer.as_entire_binding() },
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

                        let (c_src, c_dst) = if c_in_a { (&col_f32_a, &col_f32_b) } else { (&col_f32_b, &col_f32_a) };
                        let bg_adv_col = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_color_advect,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: adv_ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: c_src.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.wear_dep.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: c_dst.as_entire_binding() },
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
                        encoder.copy_buffer_to_buffer(&scratch.flux_c_b, 0, &scratch.flux_c_a, 0, flux_bytes);
                        encoder.copy_buffer_to_buffer(&scratch.flux_d_b, 0, &scratch.flux_d_a, 0, flux_bytes);
                        h_in_is_out = !h_in_is_out;
                        c_in_a = !c_in_a;

                        if iter_i % 2 == 1 {
                            let (ts, td) = if h_in_is_out {
                                (&out_h, &scratch.height_tmp)
                            } else {
                                (&scratch.height_tmp, &out_h)
                            };
                            self.run_thermal_step_pair(
                                &mut encoder,
                                &thm_ubuf,
                                ts,
                                td,
                                &dummy_s,
                                &dummy_s,
                                &scratch.water_a,
                                &scratch.flux_c_b,
                                &scratch.flux_d_b,
                                &dummy_talus,
                                &dummy_bed,
                                resolution,
                            );
                            h_in_is_out = !h_in_is_out;
                        }
                    }
                    if !h_in_is_out {
                        encoder.copy_buffer_to_buffer(&scratch.height_tmp.buffer, 0, &out_h.buffer, 0, out_h.byte_len());
                    }

                    let final_col_f32 = if c_in_a { &col_f32_a } else { &col_f32_b };
                    let bg_pack_c = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("ce-pack"),
                        layout: &self.bgl_color_conv,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: adv_ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: final_col_f32.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: out_c.buffer.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_color_pack, &bg_pack_c, resolution);

                    let flow_tm = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "ce-flow-tm");
                    self.dispatch_mask_tonemap(&mut encoder, &out_flow, &flow_tm, resolution, 1.4, &dummy_s);
                    encoder.copy_buffer_to_buffer(&flow_tm.buffer, 0, &out_flow.buffer, 0, out_flow.byte_len());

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
                    on_sub_progress(0.15);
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
                    on_sub_progress(0.90);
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
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s).clone();
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s).clone();

                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*altitude, *max_slope, *depth, *wind_angle];
                    let ubuf = self.make_uniform_buf(&uniform);

                    self.ensure_erosion_scratch(resolution);
                    let scratch = self.erosion_scratch.get(&resolution).unwrap();

                    let snow_a = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "snow-a");
                    let snow_b = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "snow-b");
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "snow-h");
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "snow-mask");

                    let bg_init = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.bgl_snow_init,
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
                        if iter_i % 8 == 7 {
                            if cancel.load(Ordering::Relaxed) {
                                return (0, 0, true);
                            }
                            on_sub_progress((iter_i + 1) as f32 / iters.max(1) as f32);
                        }
                        let (src, dst) = if snow_in_a { (&snow_a, &snow_b) } else { (&snow_b, &snow_a) };
                        let bg_flux = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_snow_flux,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: in_h.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: src.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.flux_c_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.flux_d_b.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_snow_flux, &bg_flux, resolution);

                        let bg_apply = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_snow_apply,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: src.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.flux_c_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.flux_d_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: dst.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_snow_apply, &bg_apply, resolution);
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
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s).clone();
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s).clone();
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*snowline, *flow_rate, *carve_strength, *ice_thickness];
                    let ubuf = self.make_uniform_buf(&uniform);

                    self.ensure_erosion_scratch(resolution);
                    let scratch = self.erosion_scratch.get(&resolution).unwrap();

                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "glacier-h");
                    let out_ice = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "glacier-ice");
                    let tmp_h = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "glacier-htmp");
                    let tmp_ice = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "glacier-icetmp");

                    encoder.copy_buffer_to_buffer(&in_h.buffer, 0, &out_h.buffer, 0, out_h.byte_len());
                    encoder.clear_buffer(&out_ice.buffer, 0, None);

                    let iters = (*iterations).clamp(1, 96);
                    let mut in_out = true;
                    for iter_i in 0..iters {
                        if iter_i % 8 == 7 {
                            if cancel.load(Ordering::Relaxed) {
                                return (0, 0, true);
                            }
                            on_sub_progress((iter_i + 1) as f32 / iters.max(1) as f32);
                        }
                        let (hs, hd) = if in_out { (&out_h, &tmp_h) } else { (&tmp_h, &out_h) };
                        let (is, id) = if in_out { (&out_ice, &tmp_ice) } else { (&tmp_ice, &out_ice) };
                        let bg_flux = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_glacier_flux,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: hs.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: is.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.flux_c_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: scratch.flux_d_b.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_glacier_flux, &bg_flux, resolution);

                        let bg_apply = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_glacier_apply,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: hs.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: is.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.flux_c_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: scratch.flux_d_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: hd.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 7, resource: id.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_glacier_apply, &bg_apply, resolution);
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
                TerrainNode::Constant { value } => {
                    uniform.p0 = [*value, 0.0, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "constant");
                    self.run_filter(&mut encoder, &self.cs_constant, &uniform, &dummy_s, &dummy_s, &dummy_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::CraterField {
                    count,
                    min_radius,
                    max_radius,
                    depth,
                    rim_height,
                    age_soften,
                    seed,
                } => {
                    let has_base = input_fields[0].is_some();
                    let base = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let base_bit = if has_base { 1u32 } else { 0u32 };
                    uniform.u[1] = (*count).clamp(1, 64);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = base_bit;
                    uniform.p0 = [*min_radius, *max_radius, *depth, *rim_height];
                    uniform.p1 = [*age_soften, 0.0, 0.0, 0.0];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "craterfield-h");
                    self.run_filter(&mut encoder, &self.cs_crater_field, &uniform, base, &dummy_s, &dummy_s, &out_h, resolution);
                    let mut mask_u = uniform;
                    mask_u.u[3] = base_bit | 2u32;
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "craterfield-mask");
                    self.run_filter(&mut encoder, &self.cs_crater_field, &mask_u, base, &dummy_s, &dummy_s, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::Outcrops {
                    scale,
                    strength,
                    min_slope_deg,
                    sharpness,
                    octaves,
                    strata_bias,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let mbit = if has_mask { 1u32 } else { 0u32 };
                    uniform.u[1] = (*octaves).clamp(1, 6);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = mbit;
                    uniform.p0 = [*scale, *strength, *min_slope_deg, *sharpness];
                    uniform.p1 = [*strata_bias, 0.0, 0.0, 0.0];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "outcrops-h");
                    self.run_filter(&mut encoder, &self.cs_outcrops, &uniform, a, &dummy_s, mask, &out_h, resolution);
                    let mut mu = uniform;
                    mu.u[3] = mbit | 2u32;
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "outcrops-m");
                    self.run_filter(&mut encoder, &self.cs_outcrops, &mu, a, &dummy_s, mask, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::Stones {
                    scale,
                    density,
                    height,
                    min_slope_deg,
                    max_slope_deg,
                    angularity,
                    embed,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let mbit = if has_mask { 1u32 } else { 0u32 };
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = mbit;
                    uniform.p0 = [*scale, *density, *height, *min_slope_deg];
                    uniform.p1 = [*max_slope_deg, *angularity, *embed, 0.0];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "stones-h");
                    self.run_filter(&mut encoder, &self.cs_stones, &uniform, a, &dummy_s, mask, &out_h, resolution);
                    let mut mu = uniform;
                    mu.u[3] = mbit | 2u32;
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "stones-m");
                    self.run_filter(&mut encoder, &self.cs_stones, &mu, a, &dummy_s, mask, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::FractalTerraces {
                    steps,
                    strength,
                    sharpness,
                    warp_strength,
                    warp_scale,
                    jitter,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let mbit = if has_mask { 1u32 } else { 0u32 };
                    uniform.u[1] = (*steps).clamp(2, 48);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = mbit;
                    uniform.p0 = [*strength, *sharpness, *warp_strength, *warp_scale];
                    uniform.p1 = [*jitter, 0.0, 0.0, 0.0];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "fterr-h");
                    self.run_filter(&mut encoder, &self.cs_fractal_terraces, &uniform, a, &dummy_s, mask, &out_h, resolution);
                    let mut mu = uniform;
                    mu.u[3] = mbit | 2u32;
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "fterr-m");
                    self.run_filter(&mut encoder, &self.cs_fractal_terraces, &mu, a, &dummy_s, mask, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::Sandstone {
                    layers,
                    strength,
                    fluting,
                    weathering,
                    tilt_deg,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let mbit = if has_mask { 1u32 } else { 0u32 };
                    uniform.u[1] = (*layers).clamp(4, 64);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = mbit;
                    uniform.p0 = [*strength, *fluting, *weathering, *tilt_deg];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "sandstone-h");
                    self.run_filter(&mut encoder, &self.cs_sandstone, &uniform, a, &dummy_s, mask, &out_h, resolution);
                    let mut mu = uniform;
                    mu.u[3] = mbit | 2u32;
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "sandstone-m");
                    self.run_filter(&mut encoder, &self.cs_sandstone, &mu, a, &dummy_s, mask, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::Shear {
                    angle_deg,
                    strength,
                    height_power,
                    curve,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*angle_deg, *strength, *height_power, *curve];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "shear");
                    self.run_filter(&mut encoder, &self.cs_shear, &uniform, a, &dummy_s, mask, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Swirl {
                    center,
                    radius,
                    angle_deg,
                    falloff,
                    multi_vortex,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = (*multi_vortex).clamp(1, 6);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [center[0], center[1], *radius, *angle_deg];
                    uniform.p1 = [*falloff, 0.0, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "swirl");
                    self.run_filter(&mut encoder, &self.cs_swirl, &uniform, a, &dummy_s, mask, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::SlopeWarp {
                    strength,
                    slope_power,
                    smooth_radius,
                    uphill,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_guide = input_fields[1].is_some();
                    let guide = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[2].is_some();
                    let mask = input_fields[2].as_ref().unwrap_or(&dummy_s);
                    uniform.u[3] = (if has_guide { 1 } else { 0 })
                        | (if has_mask { 2 } else { 0 })
                        | (if *uphill { 4 } else { 0 });
                    uniform.p0 = [*strength, *slope_power, *smooth_radius, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "slopewarp");
                    self.run_filter(&mut encoder, &self.cs_slope_warp, &uniform, a, guide, mask, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::SlopeBlur {
                    mode,
                    samples,
                    radius,
                    strength,
                    slope_scale,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_guide = input_fields[1].is_some();
                    let guide = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[2].is_some();
                    let mask = input_fields[2].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = match mode {
                        SlopeBlurMode::Downhill => 0,
                        SlopeBlurMode::Uphill => 1,
                        SlopeBlurMode::Both => 2,
                    };
                    uniform.u[2] = (*samples).clamp(2, 16);
                    uniform.u[3] = (if has_guide { 1 } else { 0 }) | (if has_mask { 2 } else { 0 });
                    uniform.p0 = [*radius, *strength, *slope_scale, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "slopeblur");
                    self.run_filter(&mut encoder, &self.cs_slope_blur, &uniform, a, guide, mask, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Aperture {
                    mode,
                    radius,
                    strength,
                    iterations,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let r = (*radius).clamp(1, 6);
                    let iters = (*iterations).clamp(1, 6);
                    let buf_a = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "ap-a");
                    let buf_b = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "ap-b");
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "aperture");
                    encoder.copy_buffer_to_buffer(&a.buffer, 0, &buf_a.buffer, 0, a.byte_len());
                    let mut in_a = true;
                    let run_morph = |enc: &mut wgpu::CommandEncoder, op: u32, src: &GpuField, dst: &GpuField| {
                        let mut mu = uniform;
                        mu.u[1] = op;
                        mu.u[2] = r;
                        self.run_filter(enc, &self.cs_aperture_step, &mu, src, &dummy_s, &dummy_s, dst, resolution);
                    };
                    for _ in 0..iters {
                        let (src, dst) = if in_a { (&buf_a, &buf_b) } else { (&buf_b, &buf_a) };
                        match mode {
                            ApertureMode::Open => {
                                run_morph(&mut encoder, 1, src, dst);
                                run_morph(&mut encoder, 0, dst, src);
                            }
                            ApertureMode::Close => {
                                run_morph(&mut encoder, 0, src, dst);
                                run_morph(&mut encoder, 1, dst, src);
                            }
                            ApertureMode::Expand => {
                                run_morph(&mut encoder, 0, src, dst);
                                in_a = !in_a;
                            }
                            ApertureMode::Shrink => {
                                run_morph(&mut encoder, 1, src, dst);
                                in_a = !in_a;
                            }
                        }
                    }
                    let res_buf = if in_a { &buf_a } else { &buf_b };
                    let mut bu = uniform;
                    bu.u[1] = 2;
                    bu.u[3] = if has_mask { 1 } else { 0 };
                    bu.p0 = [*strength, 0.0, 0.0, 0.0];
                    self.run_filter(&mut encoder, &self.cs_aperture_step, &bu, a, res_buf, mask, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Denoise {
                    mode,
                    radius,
                    edge_preserve,
                    strength,
                    iterations,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let iters = (*iterations).clamp(1, 6);
                    uniform.u[1] = match mode {
                        DenoiseMode::Bilateral => 0,
                        DenoiseMode::Median => 1,
                        DenoiseMode::Heal => 2,
                    };
                    uniform.u[2] = (*radius).clamp(1, 4);
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*edge_preserve, *strength, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "denoise");
                    if iters == 1 {
                        self.run_filter(&mut encoder, &self.cs_denoise, &uniform, a, &dummy_s, mask, &out, resolution);
                    } else {
                        let tmp = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "denoise-tmp");
                        let mut cur_src = a;
                        for i in 0..iters {
                            let is_last = i + 1 == iters;
                            let dst = if is_last {
                                &out
                            } else if i % 2 == 0 {
                                &tmp
                            } else {
                                &out
                            };
                            self.run_filter(&mut encoder, &self.cs_denoise, &uniform, cur_src, &dummy_s, mask, dst, resolution);
                            cur_src = dst;
                        }
                    }
                    outputs.push((0, out));
                }
                TerrainNode::Seamless {
                    mode,
                    margin,
                    noise_breakup,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = match mode {
                        SeamlessMode::MirrorBlend => 0,
                        SeamlessMode::OffsetCrossfade => 1,
                        SeamlessMode::EdgeMargin => 2,
                    };
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.p0 = [*margin, *noise_breakup, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "seamless");
                    self.run_filter(&mut encoder, &self.cs_seamless, &uniform, a, &dummy_s, &dummy_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Shaper {
                    mode,
                    strength,
                    exponent,
                    midpoint,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = match mode {
                        ShaperMode::ConcavePeaks => 0,
                        ShaperMode::ConvexDomes => 1,
                        ShaperMode::ThermalProfile => 2,
                        ShaperMode::PlateauLift => 3,
                        ShaperMode::SCurve => 4,
                    };
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*strength, *exponent, *midpoint, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "shaper");
                    self.run_filter(&mut encoder, &self.cs_shaper, &uniform, a, &dummy_s, mask, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::MultiCombine {
                    mode,
                    ratio,
                    smoothness,
                    equal_weight,
                } => {
                    let base = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "multi-combine");
                    let tmp = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "multi-combine-tmp");
                    encoder.copy_buffer_to_buffer(&base.buffer, 0, &out.buffer, 0, base.byte_len());
                    let mode_id = Self::combine_mode_shader_id(*mode);
                    let mut cur_in_out = true;
                    let mut k = 0usize;
                    for i in 1..8usize {
                        if let Some(layer_f) = input_fields.get(i).and_then(|o| o.as_ref()) {
                            k += 1;
                            let mut cu = uniform;
                            if *equal_weight && matches!(mode, CombineMode::Average | CombineMode::Blend) {
                                cu.u[1] = 7; // Blend
                                let step_ratio = if matches!(mode, CombineMode::Average) {
                                    1.0 / (k as f32 + 1.0)
                                } else {
                                    (*ratio / (k as f32 + 1.0)).clamp(0.0, 1.0)
                                };
                                cu.p0 = [step_ratio, *smoothness, 0.0, 0.0];
                            } else {
                                cu.u[1] = mode_id;
                                cu.p0 = [*ratio, *smoothness, 0.0, 0.0];
                            }
                            cu.u[3] = 0;
                            let (src, dst) = if cur_in_out { (&out, &tmp) } else { (&tmp, &out) };
                            self.run_filter(&mut encoder, &self.cs_combine, &cu, src, layer_f, &dummy_s, dst, resolution);
                            cur_in_out = !cur_in_out;
                        }
                    }
                    if let Some(mask_f) = input_fields.get(8).and_then(|o| o.as_ref()) {
                        let (src, dst) = if cur_in_out { (&out, &tmp) } else { (&tmp, &out) };
                        let mut cu = uniform;
                        cu.u[1] = 7; // Blend base -> combined by Mask
                        cu.u[3] = 1;
                        cu.p0 = [1.0, *smoothness, 0.0, 0.0];
                        self.run_filter(&mut encoder, &self.cs_combine, &cu, base, src, mask_f, dst, resolution);
                        cur_in_out = !cur_in_out;
                    }
                    if !cur_in_out {
                        encoder.copy_buffer_to_buffer(&tmp.buffer, 0, &out.buffer, 0, out.byte_len());
                    }
                    outputs.push((0, out));
                }
                TerrainNode::Layers {
                    mode1,
                    opacity1,
                    mode2,
                    opacity2,
                    mode3,
                    opacity3,
                    smoothness,
                } => {
                    let base = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "layers");
                    let tmp = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "layers-tmp");
                    encoder.copy_buffer_to_buffer(&base.buffer, 0, &out.buffer, 0, base.byte_len());
                    let specs = [
                        (1usize, 2usize, *mode1, *opacity1),
                        (3usize, 4usize, *mode2, *opacity2),
                        (5usize, 6usize, *mode3, *opacity3),
                    ];
                    let mut cur_in_out = true;
                    for (li, mi, mode, op) in specs {
                        if let Some(layer_f) = input_fields.get(li).and_then(|o| o.as_ref()) {
                            let has_m = input_fields.get(mi).and_then(|o| o.as_ref()).is_some();
                            let mask_f = input_fields.get(mi).and_then(|o| o.as_ref()).unwrap_or(&dummy_s);
                            let mut cu = uniform;
                            cu.u[1] = Self::combine_mode_shader_id(mode);
                            cu.u[3] = if has_m { 1 } else { 0 };
                            cu.p0 = [op, *smoothness, 0.0, 0.0];
                            let (src, dst) = if cur_in_out { (&out, &tmp) } else { (&tmp, &out) };
                            self.run_filter(&mut encoder, &self.cs_combine, &cu, src, layer_f, mask_f, dst, resolution);
                            cur_in_out = !cur_in_out;
                        }
                    }
                    if !cur_in_out {
                        encoder.copy_buffer_to_buffer(&tmp.buffer, 0, &out.buffer, 0, out.byte_len());
                    }
                    outputs.push((0, out));
                }
                TerrainNode::Compare {
                    op,
                    tolerance,
                    gain,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let b = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = match op {
                        CompareOp::DiffAbs => 0,
                        CompareOp::DiffSigned => 1,
                        CompareOp::GreaterThan => 2,
                        CompareOp::LessThan => 3,
                        CompareOp::Equal => 4,
                        CompareOp::Min => 5,
                        CompareOp::Max => 6,
                        CompareOp::Ratio => 7,
                    };
                    uniform.p0 = [*tolerance, *gain, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "compare");
                    self.run_filter(&mut encoder, &self.cs_compare, &uniform, a, b, &dummy_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Crumble {
                    iterations,
                    threshold_deg,
                    strength,
                    roughness,
                    talus_spread,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let iters = (*iterations).clamp(1, 64);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*threshold_deg, *strength, *roughness, *talus_spread];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "crumble-h");
                    let out_d = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "crumble-debris");
                    let tmp = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "crumble-tmp");
                    encoder.copy_buffer_to_buffer(&a.buffer, 0, &out_h.buffer, 0, a.byte_len());
                    let mut in_out = true;
                    for _ in 0..iters {
                        let (src, dst) = if in_out { (&out_h, &tmp) } else { (&tmp, &out_h) };
                        self.run_filter(&mut encoder, &self.cs_crumble, &uniform, src, &dummy_s, mask, dst, resolution);
                        in_out = !in_out;
                    }
                    if !in_out {
                        encoder.copy_buffer_to_buffer(&tmp.buffer, 0, &out_h.buffer, 0, out_h.byte_len());
                    }
                    let mut cu = uniform;
                    cu.u[1] = 0; // DiffAbs
                    cu.p0 = [0.001, 14.0, 0.0, 0.0];
                    self.run_filter(&mut encoder, &self.cs_compare, &cu, &out_h, a, &dummy_s, &out_d, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_d));
                }
                TerrainNode::Alluvium {
                    iterations,
                    strength,
                    min_slope_deg,
                    smoothing,
                    leveling,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_flow = input_fields[1].is_some();
                    let flow = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[2].is_some();
                    let mask = input_fields[2].as_ref().unwrap_or(&dummy_s);
                    let iters = (*iterations).clamp(1, 64);
                    uniform.u[3] = (if has_flow { 1 } else { 0 }) | (if has_mask { 2 } else { 0 });
                    uniform.p0 = [*strength, *min_slope_deg, *smoothing, *leveling];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "alluvium-h");
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "alluvium-m");
                    let tmp = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "alluvium-tmp");
                    encoder.copy_buffer_to_buffer(&a.buffer, 0, &out_h.buffer, 0, a.byte_len());
                    let mut in_out = true;
                    for _ in 0..iters {
                        let (src, dst) = if in_out { (&out_h, &tmp) } else { (&tmp, &out_h) };
                        self.run_filter(&mut encoder, &self.cs_alluvium, &uniform, src, flow, mask, dst, resolution);
                        in_out = !in_out;
                    }
                    if !in_out {
                        encoder.copy_buffer_to_buffer(&tmp.buffer, 0, &out_h.buffer, 0, out_h.byte_len());
                    }
                    let mut cu = uniform;
                    cu.u[1] = 0;
                    cu.p0 = [0.001, 16.0, 0.0, 0.0];
                    self.run_filter(&mut encoder, &self.cs_compare, &cu, &out_h, a, &dummy_s, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::Anastomosis {
                    channels,
                    braid_freq,
                    depth,
                    width,
                    angle_deg,
                    spread,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let mbit = if has_mask { 1u32 } else { 0u32 };
                    uniform.u[1] = (*channels).clamp(2, 10);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = mbit;
                    uniform.p0 = [*braid_freq, *depth, *width, *angle_deg];
                    uniform.p1 = [*spread, 0.0, 0.0, 0.0];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "anasto-h");
                    self.run_filter(&mut encoder, &self.cs_anastomosis, &uniform, a, &dummy_s, mask, &out_h, resolution);
                    let mut mu = uniform;
                    mu.u[3] = mbit | 2u32;
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "anasto-m");
                    self.run_filter(&mut encoder, &self.cs_anastomosis, &mu, a, &dummy_s, mask, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::Dusting {
                    wind_angle,
                    amount,
                    max_slope_deg,
                    crevice_bias,
                    smoothing,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let mbit = if has_mask { 1u32 } else { 0u32 };
                    uniform.u[3] = mbit;
                    uniform.p0 = [*wind_angle, *amount, *max_slope_deg, *crevice_bias];
                    uniform.p1 = [*smoothing, 0.0, 0.0, 0.0];
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "dust-h");
                    self.run_filter(&mut encoder, &self.cs_dusting, &uniform, a, &dummy_s, mask, &out_h, resolution);
                    let mut mu = uniform;
                    mu.u[3] = mbit | 2u32;
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "dust-m");
                    self.run_filter(&mut encoder, &self.cs_dusting, &mu, a, &dummy_s, mask, &out_m, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::TextureBase {
                    slope_weight,
                    curvature_weight,
                    height_weight,
                    detail_scale,
                    detail_strength,
                    contrast,
                    seed,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.p0 = [*slope_weight, *curvature_weight, *height_weight, *detail_scale];
                    uniform.p1 = [*detail_strength, *contrast, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "texbase");
                    self.run_data_color(&mut encoder, &self.cs_texture_base, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::FlowMap {
                    iterations,
                    rain,
                    decay,
                    contrast,
                    min_slope,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let iters = (*iterations).clamp(4, 128);
                    let flow_a = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "fm-a");
                    let flow_b = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "fm-b");
                    encoder.clear_buffer(&flow_a.buffer, 0, None);
                    let mut su = uniform;
                    su.u[1] = 0;
                    su.p0 = [*rain, *decay, *contrast, *min_slope];
                    let mut in_a = true;
                    for _ in 0..iters {
                        let (src, dst) = if in_a { (&flow_a, &flow_b) } else { (&flow_b, &flow_a) };
                        self.run_data_color(&mut encoder, &self.cs_flow_step, &su, h, src, &dummy_s, &dummy_s, dst, &dummy_rw_c, resolution);
                        in_a = !in_a;
                    }
                    let final_flow = if in_a { &flow_a } else { &flow_b };
                    let out_flow = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "flowmap-all");
                    let out_prim = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "flowmap-prim");
                    let mut fu = su;
                    fu.u[1] = 1;
                    self.run_data_color(&mut encoder, &self.cs_flow_step, &fu, h, final_flow, &dummy_s, &dummy_s, &out_flow, &dummy_rw_c, resolution);
                    let mut pu = su;
                    pu.u[1] = 2;
                    self.run_data_color(&mut encoder, &self.cs_flow_step, &pu, h, final_flow, &dummy_s, &dummy_s, &out_prim, &dummy_rw_c, resolution);
                    outputs.push((0, out_flow));
                    outputs.push((1, out_prim));
                }
                TerrainNode::Sunlight {
                    azimuth_deg,
                    elevation_deg,
                    height_scale,
                    softness,
                    shadow_steps,
                    ambient,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.u[2] = (*shadow_steps).clamp(8, 48);
                    uniform.p0 = [*azimuth_deg, *elevation_deg, *height_scale, *softness];
                    uniform.p1 = [*ambient, 0.0, 0.0, 0.0];
                    let out_lit = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "sun-lit");
                    let out_shd = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "sun-shd");
                    uniform.u[1] = 0;
                    self.run_data_color(&mut encoder, &self.cs_sunlight, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &out_lit, &dummy_rw_c, resolution);
                    let mut su = uniform;
                    su.u[1] = 1;
                    self.run_data_color(&mut encoder, &self.cs_sunlight, &su, h, &dummy_s, &dummy_s, &dummy_s, &out_shd, &dummy_rw_c, resolution);
                    outputs.push((0, out_lit));
                    outputs.push((1, out_shd));
                }
                TerrainNode::Peaks {
                    radius,
                    prominence,
                    sharpness,
                    min_height,
                    ridge_mix,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.p0 = [*radius, *prominence, *sharpness, *min_height];
                    uniform.p1 = [*ridge_mix, 0.0, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "peaks");
                    self.run_data_color(&mut encoder, &self.cs_peaks, &uniform, h, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Edge {
                    threshold,
                    width,
                    mode,
                    feather,
                } => {
                    let m = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = match mode {
                        EdgeMode::Both => 0,
                        EdgeMode::Outer => 1,
                        EdgeMode::Inner => 2,
                    };
                    uniform.p0 = [*threshold, *width, *feather, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "edge");
                    self.run_data_color(&mut encoder, &self.cs_edge, &uniform, m, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::SatMap {
                    preset,
                    range_min,
                    range_max,
                    bias,
                    jitter,
                    reverse,
                    seed,
                } => {
                    let h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let stops = preset.stops();
                    let count = stops.len().min(8);
                    uniform.u[1] = count as u32;
                    uniform.u[2] = derive_node_seed_u32(world_seed, 0, 0, *seed);
                    uniform.u[3] = (if has_mask { 1 } else { 0 }) | (if *reverse { 2 } else { 0 });
                    uniform.p0 = [*range_min, *range_max, *bias, *jitter];
                    for (i, st) in stops.iter().take(8).enumerate() {
                        uniform.stops_color[i] = st.color;
                        uniform.stops_pos[i >> 2][i & 3] = st.pos;
                    }
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::RgbaU8Packed, "satmap");
                    self.run_data_color(&mut encoder, &self.cs_sat_map, &uniform, h, mask, &dummy_s, &dummy_s, &dummy_rw_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::HSL {
                    hue_deg,
                    saturation,
                    lightness,
                    contrast,
                    gamma,
                    tint,
                    tint_strength,
                } => {
                    let col = input_fields[0].as_ref().unwrap_or(&dummy_c);
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*hue_deg, *saturation, *lightness, *contrast];
                    uniform.p1 = [*gamma, tint[0], tint[1], tint[2]];
                    uniform.p2 = [*tint_strength, 0.0, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::RgbaU8Packed, "hsl");
                    self.run_data_color(&mut encoder, &self.cs_hsl, &uniform, col, mask, &dummy_s, &dummy_s, &dummy_rw_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::RGBSplit { .. } => {
                    let col = input_fields[0].as_ref().unwrap_or(&dummy_c);
                    for ch in 0..4usize {
                        let mut cu = uniform;
                        cu.u[1] = ch as u32;
                        let out = self.alloc_field(scope, node_id, ch, resolution, FieldFormat::ScalarF32, "rgbsplit");
                        self.run_data_color(&mut encoder, &self.cs_rgb_split, &cu, col, &dummy_s, &dummy_s, &dummy_s, &out, &dummy_rw_c, resolution);
                        outputs.push((ch, out));
                    }
                }
                TerrainNode::Weathering {
                    grime_strength,
                    moss_strength,
                    dust_strength,
                    streak_strength,
                    slope_max_deg,
                    grime_color,
                    moss_color,
                    dust_color,
                } => {
                    let col = input_fields[0].as_ref().unwrap_or(&dummy_c);
                    let has_h = input_fields[1].is_some();
                    let h = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    let has_fl = input_fields[2].is_some();
                    let fl = input_fields[2].as_ref().unwrap_or(&dummy_s);
                    let has_m = input_fields[3].is_some();
                    let m = input_fields[3].as_ref().unwrap_or(&dummy_s);
                    uniform.u[3] = (if has_h { 1 } else { 0 })
                        | (if has_fl { 2 } else { 0 })
                        | (if has_m { 4 } else { 0 });
                    uniform.p0 = [*grime_strength, *moss_strength, *dust_strength, *streak_strength];
                    uniform.p1 = [*slope_max_deg, grime_color[0], grime_color[1], grime_color[2]];
                    uniform.p2 = [moss_color[0], moss_color[1], moss_color[2], 0.0];
                    uniform.stops_color[0] = [dust_color[0], dust_color[1], dust_color[2], 1.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::RgbaU8Packed, "weathering");
                    self.run_data_color(&mut encoder, &self.cs_weathering, &uniform, col, h, fl, m, &dummy_rw_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::PortalOut { .. }
                | TerrainNode::PortalIn { .. }
                | TerrainNode::Reroute { .. }
                | TerrainNode::Group { .. }
                | TerrainNode::FileInput { .. }
                | TerrainNode::Output => {}
            }

            if !modifiers.is_empty() {
                if let Some((0, primary)) = outputs.first().cloned() {
                    if primary.format == FieldFormat::ScalarF32 {
                        // Save pre-modifier primary output so tweaking modifiers later is instant!
                        let pre_copy = GpuField::create_storage(
                            &self.device,
                            resolution,
                            resolution,
                            FieldFormat::ScalarF32,
                            "pre-mod-save",
                        );
                        encoder.copy_buffer_to_buffer(
                            &primary.buffer,
                            0,
                            &pre_copy.buffer,
                            0,
                            primary.byte_len(),
                        );
                        let gpu_ok = self.apply_modifier_stack_gpu(
                            &mut encoder,
                            &pre_copy,
                            &primary,
                            None,
                            1.0,
                            modifiers,
                            resolution,
                            &dummy_s,
                        );
                        self.queue.submit(Some(encoder.finish()));
                        if !gpu_ok {
                            let mut vals = read_scalar_field(&self.device, &self.queue, &pre_copy);
                            let m_len = modifiers.len().max(1) as f32;
                            for (mi, m) in modifiers.iter().enumerate() {
                                on_sub_progress(0.55 + 0.35 * (mi as f32 / m_len));
                                apply_inline_modifiers(&mut vals, resolution as usize, std::slice::from_ref(m));
                            }
                            on_sub_progress(0.92);
                            self.queue.write_buffer(&primary.buffer, 0, cast_slice(&vals));
                        }
                        self.pre_mod_cache
                            .insert((scope, node_id, resolution), (base_hash, pre_copy));
                    } else {
                        self.queue.submit(Some(encoder.finish()));
                    }
                } else {
                    self.queue.submit(Some(encoder.finish()));
                }
            } else {
                self.queue.submit(Some(encoder.finish()));
            }

            for (out_idx, field) in outputs {
                self.cache.insert(
                    (scope, node_id, out_idx, resolution),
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
        if let Some(existing) = self.cache.get(&(scope, node_id, output_idx, res)) {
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
    fn combine_mode_shader_id(mode: CombineMode) -> u32 {
        match mode {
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
            CombineMode::SignedAdd => 14,
            CombineMode::SoftLight => 15,
            CombineMode::HardLight => 16,
            CombineMode::Exclusion => 17,
            CombineMode::Dodge => 18,
            CombineMode::Burn => 19,
            CombineMode::LinearLight => 20,
            CombineMode::PinLight => 21,
            CombineMode::Hypotenuse => 22,
            CombineMode::Power => 23,
        }
    }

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
