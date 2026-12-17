pub mod buffers;
pub mod file_input;
pub mod hydrology;
pub mod scatter;
pub mod sculpt;
pub mod uniforms;

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use bytemuck::{bytes_of, cast_slice};
use egui_snarl::NodeId;
use wgpu::util::DeviceExt;

use crate::graph::node::{
    ColorBlendMode, CombineMode, CurvatureMode, GradientKind, SocketType, SplineKind, TerrainNode,
    VoronoiMode,
};
use crate::graph::{topo_order, upstream_in_snarl, GraphDoc, MacroDef};
use buffers::{read_scalar_field, FieldFormat, GpuField};
use file_input::{file_fingerprint, load_external_field};
use hydrology::solve_rivers_and_lakes;
use scatter::{generate_debris_scatter, ScatterPoint};
use sculpt::{build_spline_segments, SplineSegment};
use uniforms::NodeUniforms;

#[derive(Clone)]
struct CachedOutput {
    hash: u64,
    resolution: u32,
    field: GpuField,
}

pub struct EvalResult {
    pub cache_hits: usize,
    pub nodes_dispatched: usize,
    pub eval_ms: f32,
}

struct ErosionScratch {
    resolution: u32,
    height_tmp: GpuField,
    water_a: GpuField,
    water_b: GpuField,
    sed_a: GpuField,
    sed_b: GpuField,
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
        let vel = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("erosion-vel"),
            size: (px * 8).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        Self {
            resolution: res,
            height_tmp: GpuField::create_storage(device, res, res, FieldFormat::ScalarF32, "erosion-htmp"),
            water_a: GpuField::create_storage(device, res, res, FieldFormat::ScalarF32, "erosion-wa"),
            water_b: GpuField::create_storage(device, res, res, FieldFormat::ScalarF32, "erosion-wb"),
            sed_a: GpuField::create_storage(device, res, res, FieldFormat::ScalarF32, "erosion-sa"),
            sed_b: GpuField::create_storage(device, res, res, FieldFormat::ScalarF32, "erosion-sb"),
            flux_a: mk_vec4("erosion-flux-a"),
            flux_b: mk_vec4("erosion-flux-b"),
            vel,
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
    bgl_thermal: wgpu::BindGroupLayout,
    bgl_sculpt: wgpu::BindGroupLayout,
    bgl_spline: wgpu::BindGroupLayout,
    bgl_color_advect: wgpu::BindGroupLayout,
    bgl_snow_step: wgpu::BindGroupLayout,
    bgl_snow_compose: wgpu::BindGroupLayout,
    bgl_glacier: wgpu::BindGroupLayout,

    // Pipelines
    cs_perlin: wgpu::ComputePipeline,
    cs_ridged: wgpu::ComputePipeline,
    cs_voronoi: wgpu::ComputePipeline,
    cs_mountain: wgpu::ComputePipeline,
    cs_crater: wgpu::ComputePipeline,
    cs_gradient: wgpu::ComputePipeline,

    cs_combine: wgpu::ComputePipeline,
    cs_warp: wgpu::ComputePipeline,
    cs_terrace: wgpu::ComputePipeline,
    cs_clamp: wgpu::ComputePipeline,
    cs_blur_h: wgpu::ComputePipeline,
    cs_blur_v: wgpu::ComputePipeline,
    cs_transform: wgpu::ComputePipeline,

    cs_hyd_init: wgpu::ComputePipeline,
    cs_hyd_clear: wgpu::ComputePipeline,
    cs_hyd_flux: wgpu::ComputePipeline,
    cs_hyd_water: wgpu::ComputePipeline,
    cs_hyd_erode: wgpu::ComputePipeline,
    cs_hyd_advect: wgpu::ComputePipeline,
    cs_thermal: wgpu::ComputePipeline,

    cs_slope_mask: wgpu::ComputePipeline,
    cs_height_mask: wgpu::ComputePipeline,
    cs_curvature_mask: wgpu::ComputePipeline,
    cs_ao: wgpu::ComputePipeline,
    cs_color_ramp: wgpu::ComputePipeline,
    cs_color_blend: wgpu::ComputePipeline,
    cs_splat_pack: wgpu::ComputePipeline,
    cs_normal_map: wgpu::ComputePipeline,
    cs_apply_sculpt: wgpu::ComputePipeline,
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
    scatter_clouds: HashMap<(u64, NodeId), Vec<ScatterPoint>>,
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
            &[false, true, true, true, true, true, true],
        );
        let bgl_hyd_clear = make_bgl(&device, "bgl-hyd-clear", &[true]);
        let bgl_hyd_flux = make_bgl(&device, "bgl-hyd-flux", &[false, false, false, false, true]);
        let bgl_hyd_water = make_bgl(&device, "bgl-hyd-water", &[false, false, false, true, true, true]);
        let bgl_hyd_erode = make_bgl(
            &device,
            "bgl-hyd-erode",
            &[false, false, false, false, true, true, true, true],
        );
        let bgl_hyd_advect = make_bgl(&device, "bgl-hyd-advect", &[false, false, false, true, true]);
        let bgl_thermal = make_bgl(&device, "bgl-thermal", &[false, false, true, true]);
        let bgl_sculpt = make_bgl(&device, "bgl-sculpt", &[false, false, true]);
        let bgl_spline = make_bgl(&device, "bgl-spline", &[false, false, true, true, true]);
        let bgl_color_advect = make_bgl(&device, "bgl-color-advect", &[false, false, false, true]);
        let bgl_snow_step = make_bgl(&device, "bgl-snow-step", &[false, false, true]);
        let bgl_snow_compose = make_bgl(&device, "bgl-snow-compose", &[false, false, true, true]);
        let bgl_glacier = make_bgl(&device, "bgl-glacier", &[false, false, false, true, true]);

        Self {
            cs_perlin: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_perlin"),
            cs_ridged: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_ridged"),
            cs_voronoi: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_voronoi"),
            cs_mountain: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_mountain"),
            cs_crater: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_crater"),
            cs_gradient: make_pipeline(&device, &mod_prim, &bgl_prim, "cs_gradient"),

            cs_combine: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_combine"),
            cs_warp: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_warp"),
            cs_terrace: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_terrace"),
            cs_clamp: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_clamp"),
            cs_blur_h: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_blur_h"),
            cs_blur_v: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_blur_v"),
            cs_transform: make_pipeline(&device, &mod_filt, &bgl_filter, "cs_transform"),

            cs_hyd_init: make_pipeline(&device, &mod_ero, &bgl_hyd_init, "cs_hydraulic_init"),
            cs_hyd_clear: make_pipeline(&device, &mod_ero, &bgl_hyd_clear, "cs_hydraulic_clear_flux"),
            cs_hyd_flux: make_pipeline(&device, &mod_ero, &bgl_hyd_flux, "cs_hydraulic_flux"),
            cs_hyd_water: make_pipeline(&device, &mod_ero, &bgl_hyd_water, "cs_hydraulic_water"),
            cs_hyd_erode: make_pipeline(&device, &mod_ero, &bgl_hyd_erode, "cs_hydraulic_erode"),
            cs_hyd_advect: make_pipeline(&device, &mod_ero, &bgl_hyd_advect, "cs_hydraulic_advect"),
            cs_thermal: make_pipeline(&device, &mod_ero, &bgl_thermal, "cs_thermal_step"),

            cs_slope_mask: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_slope_mask"),
            cs_height_mask: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_height_mask"),
            cs_curvature_mask: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_curvature_mask"),
            cs_ao: make_pipeline(&device, &mod_dc, &bgl_data_color, "cs_ambient_occlusion"),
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
            bgl_thermal,
            bgl_sculpt,
            bgl_spline,
            bgl_color_advect,
            bgl_snow_step,
            bgl_snow_compose,
            bgl_glacier,
            device,
            queue,
            dummy_scalar: HashMap::new(),
            dummy_color: HashMap::new(),
            dummy_out_scalar: HashMap::new(),
            dummy_out_packed: HashMap::new(),
            erosion_scratch: None,
            cache: HashMap::new(),
            scatter_clouds: HashMap::new(),
        }
    }

    pub fn new_headless() -> Result<Self, String> {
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

        Ok(Self::new(Arc::new(device), Arc::new(queue)))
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
        self.scatter_clouds.clear();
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
        let start = Instant::now();
        let order = doc.global_topo_order();

        let mut cache_hits = 0usize;
        let mut nodes_dispatched = 0usize;
        let mut portal_bus: HashMap<String, (u64, GpuField)> = HashMap::new();

        for (sheet_idx, node_id) in order {
            let Some(snarl) = doc.snarl_at(sheet_idx) else {
                continue;
            };
            let Some(node) = snarl.get_node(node_id).cloned() else {
                continue;
            };
            if matches!(node, TerrainNode::Output) {
                continue;
            }

            let scope = sheet_idx as u64;
            let mut hasher = DefaultHasher::new();
            scope.hash(&mut hasher);
            resolution.hash(&mut hasher);
            node.hash_params(&mut hasher);
            if let TerrainNode::FileInput { path, .. } = &node {
                file_fingerprint(path).hash(&mut hasher);
            }

            let in_count = node.input_specs().len();
            let mut input_fields: Vec<Option<GpuField>> = Vec::with_capacity(in_count);
            let mut input_hashes: Vec<u64> = Vec::with_capacity(in_count);

            for in_idx in 0..in_count {
                if let Some(up) = upstream_in_snarl(snarl, node_id, in_idx) {
                    if let Some(cached) = self.cache.get(&(scope, up.node, up.output)) {
                        cached.hash.hash(&mut hasher);
                        input_hashes.push(cached.hash);
                        input_fields.push(Some(cached.field.clone()));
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

            let (dispatched, hits) = self.eval_single_node(
                scope,
                node_id,
                &node,
                node_hash,
                &input_fields,
                &input_hashes,
                resolution,
                &mut portal_bus,
                0,
            );
            nodes_dispatched += dispatched;
            cache_hits += hits;
        }

        EvalResult {
            cache_hits,
            nodes_dispatched,
            eval_ms: start.elapsed().as_secs_f32() * 1000.0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_single_node(
        &mut self,
        scope: u64,
        node_id: NodeId,
        node: &TerrainNode,
        node_hash: u64,
        input_fields: &[Option<GpuField>],
        input_hashes: &[u64],
        resolution: u32,
        portal_bus: &mut HashMap<String, (u64, GpuField)>,
        depth: u32,
    ) -> (usize, usize) {
        let dummy_s = self.dummy_scalar_field(resolution);
        let dummy_c = self.dummy_color_field(resolution);
        let dummy_rw_s = self.dummy_rw_scalar(resolution);
        let dummy_rw_c = self.dummy_rw_packed(resolution);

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
            return (0, 1);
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
                },
            );
            return (0, 1);
        }

        let out_count = node.output_specs().len();
        let all_cached = out_count > 0
            && (0..out_count).all(|o| {
                self.cache
                    .get(&(scope, node_id, o))
                    .map(|c| c.hash == node_hash && c.resolution == resolution)
                    .unwrap_or(false)
            });
        if all_cached {
            return (0, 1);
        }

        if let TerrainNode::Group { def_json, .. } = node {
            if depth >= 8 {
                return (0, 0);
            }
            let Ok(def) = serde_json::from_str::<MacroDef>(def_json) else {
                return (0, 0);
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
                let (d, h) = self.eval_single_node(
                    sub_scope,
                    sub_id,
                    &sub_node,
                    sub_hash,
                    &s_fields,
                    &s_hashes,
                    resolution,
                    portal_bus,
                    depth + 1,
                );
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
                    },
                );
            }
            return (dispatched_acc, hits_acc);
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
                },
            );
            return (1, 0);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(node.title()),
            });

        let mut outputs: Vec<(usize, GpuField)> = Vec::new();
        let mut uniform = NodeUniforms::default();
        uniform.u[0] = resolution;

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
                    uniform.u[2] = *seed;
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
                    uniform.u[2] = *seed;
                    uniform.p0 = [*scale, *lacunarity, *gain, *sharpness];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "ridged");
                    self.run_prim(&mut encoder, &self.cs_ridged, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Voronoi {
                    scale,
                    jitter,
                    mode,
                    invert,
                    seed,
                } => {
                    uniform.u[1] = match mode {
                        VoronoiMode::F1 => 0,
                        VoronoiMode::F2MinusF1 => 1,
                        VoronoiMode::SmoothF1 => 2,
                    };
                    uniform.u[2] = *seed;
                    uniform.u[3] = if *invert { 1 } else { 0 };
                    uniform.p0 = [*scale, *jitter, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "voronoi");
                    self.run_prim(&mut encoder, &self.cs_voronoi, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Mountain {
                    scale,
                    height,
                    ridge_strength,
                    falloff,
                    seed,
                } => {
                    uniform.u[2] = *seed;
                    uniform.p0 = [*scale, *height, *ridge_strength, *falloff];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "mountain");
                    self.run_prim(&mut encoder, &self.cs_mountain, &uniform, &out, resolution);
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
                    uniform.u[2] = *seed;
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
                    };
                    uniform.u[3] = if *invert { 1 } else { 0 };
                    uniform.p0 = [*angle, *falloff, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "gradient");
                    self.run_prim(&mut encoder, &self.cs_gradient, &uniform, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Combine { mode, ratio } => {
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
                    };
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*ratio, 0.0, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "combine");
                    self.run_filter(&mut encoder, &self.cs_combine, &uniform, a, b, mask, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::Warp {
                    strength,
                    frequency,
                    octaves,
                    seed,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let has_field = input_fields[1].is_some();
                    let field_b = input_fields[1].as_ref().unwrap_or(&dummy_s);
                    uniform.u[1] = *octaves;
                    uniform.u[2] = *seed;
                    uniform.u[3] = if has_field { 1 } else { 0 };
                    uniform.p0 = [*strength, *frequency, 0.0, 0.0];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "warp");
                    self.run_filter(&mut encoder, &self.cs_warp, &uniform, a, field_b, &dummy_s, &out, resolution);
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
                TerrainNode::Transform {
                    scale,
                    rotation_deg,
                    offset,
                    tile_mode,
                } => {
                    let a = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    uniform.u[3] = if *tile_mode { 1 } else { 0 };
                    uniform.p0 = [*scale, *rotation_deg, offset[0], offset[1]];
                    let out = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "transform");
                    self.run_filter(&mut encoder, &self.cs_transform, &uniform, a, &dummy_s, &dummy_s, &out, resolution);
                    outputs.push((0, out));
                }
                TerrainNode::HydraulicErosion {
                    iterations,
                    rain_rate,
                    sediment_capacity,
                    erosion_rate,
                    deposition_rate,
                    evaporation,
                    min_slope,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s).clone();
                    let has_mask = input_fields[1].is_some();
                    let rain_mask = input_fields[1].as_ref().unwrap_or(&dummy_s).clone();

                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*rain_rate, *sediment_capacity, *erosion_rate, *deposition_rate];
                    uniform.p1 = [*evaporation, *min_slope, 0.0, 0.0];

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
                            wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: out_flow.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 6, resource: out_wear.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 7, resource: out_dep.buffer.as_entire_binding() },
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

                    for _ in 0..iters {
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
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: h_dst.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: scratch.sed_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 7, resource: out_wear.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 8, resource: out_dep.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_hyd_erode, &bg_erode, resolution);

                        let bg_adv = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_hyd_advect,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: scratch.sed_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.water_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.buffer.as_entire_binding() },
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

                    outputs.push((0, out_h));
                    outputs.push((1, out_flow));
                    outputs.push((2, out_wear));
                    outputs.push((3, out_dep));
                }
                TerrainNode::ThermalErosion {
                    iterations,
                    talus_angle,
                    strength,
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s).clone();
                    let has_mask = input_fields[1].is_some();
                    let mask = input_fields[1].as_ref().unwrap_or(&dummy_s).clone();
                    uniform.u[3] = if has_mask { 1 } else { 0 };
                    uniform.p0 = [*talus_angle, *strength, 0.0, 0.0];

                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "thm-height");
                    let out_talus = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "thm-talus");
                    let tmp = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "thm-tmp");
                    encoder.clear_buffer(&out_talus.buffer, 0, None);
                    encoder.copy_buffer_to_buffer(&in_h.buffer, 0, &out_h.buffer, 0, out_h.byte_len());

                    let ubuf = self.make_uniform_buf(&uniform);
                    let iters = (*iterations).clamp(1, 128);
                    let mut h_in_is_out = true;
                    for _ in 0..iters {
                        let (src, dst) = if h_in_is_out { (&out_h, &tmp) } else { (&tmp, &out_h) };
                        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_thermal,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: src.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: mask.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: dst.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: out_talus.buffer.as_entire_binding() },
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
                } => {
                    let has_in = input_fields[0].is_some();
                    let base = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let base_cpu = if matches!(kind, SplineKind::Road) && has_in {
                        Some(read_scalar_field(&self.device, &self.queue, base))
                    } else {
                        None
                    };
                    let segs = build_spline_segments(
                        points,
                        *smoothness,
                        base_cpu.as_deref().map(|g| (g, resolution)),
                    );
                    let seg_count = segs.len() as u32;
                    let seg_slice: &[SplineSegment] = if segs.is_empty() {
                        &[SplineSegment {
                            a: [0.0, 0.0],
                            b: [0.0, 0.0],
                            ha: 0.0,
                            hb: 0.0,
                            _pad: [0.0, 0.0],
                        }]
                    } else {
                        &segs
                    };
                    let seg_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spline-segments"),
                        contents: cast_slice(seg_slice),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                    uniform.u[1] = seg_count;
                    uniform.u[2] = match kind {
                        SplineKind::Road => 0,
                        SplineKind::River => 1,
                    };
                    uniform.u[3] = if has_in { 1 } else { 0 };
                    uniform.p0 = [*width, *falloff, *depth, 0.0];
                    let ubuf = self.make_uniform_buf(&uniform);

                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "spline-h");
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "spline-mask");
                    let out_d = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "spline-dist");

                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.bgl_spline,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: base.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: seg_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: out_h.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: out_m.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: out_d.buffer.as_entire_binding() },
                        ],
                    });
                    self.dispatch(&mut encoder, &self.cs_spline_eval, &bg, resolution);
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                    outputs.push((2, out_d));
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
                    uniform.p1 = [*evaporation, 0.01, 0.0, 0.0];

                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "ce-height");
                    let out_c = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::RgbaU8Packed, "ce-color");
                    let out_flow = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "ce-flow");
                    let tmp_wear = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "ce-wear");
                    let tmp_dep = GpuField::create_storage(&self.device, resolution, resolution, FieldFormat::ScalarF32, "ce-dep");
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
                            wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: out_flow.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 6, resource: tmp_wear.buffer.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 7, resource: tmp_dep.buffer.as_entire_binding() },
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
                    for _ in 0..iters {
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
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 5, resource: h_dst.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 6, resource: scratch.sed_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 7, resource: tmp_wear.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 8, resource: tmp_dep.buffer.as_entire_binding() },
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
                                wgpu::BindGroupEntry { binding: 3, resource: tmp_dep.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: c_dst.buffer.as_entire_binding() },
                            ],
                        });
                        self.dispatch(&mut encoder, &self.cs_color_advect, &bg_adv_col, resolution);

                        let bg_adv = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.bgl_hyd_advect,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: scratch.sed_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: scratch.vel.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: scratch.water_b.buffer.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 4, resource: scratch.sed_a.buffer.as_entire_binding() },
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
                } => {
                    let in_h = input_fields[0].as_ref().unwrap_or(&dummy_s);
                    let heights_cpu = read_scalar_field(&self.device, &self.queue, in_h);
                    let (carved, river_mask, lake_depth) = solve_rivers_and_lakes(
                        &heights_cpu,
                        resolution,
                        *river_threshold,
                        *carve_depth,
                        *carve_width,
                        *lake_min_depth,
                        *max_lake_depth,
                    );
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "rl-height");
                    let out_r = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "rl-river");
                    let out_l = self.alloc_field(scope, node_id, 2, resolution, FieldFormat::ScalarF32, "rl-lake");
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&carved));
                    self.queue.write_buffer(&out_r.buffer, 0, cast_slice(&river_mask));
                    self.queue.write_buffer(&out_l.buffer, 0, cast_slice(&lake_depth));
                    outputs.push((0, out_h));
                    outputs.push((1, out_r));
                    outputs.push((2, out_l));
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
                    for _ in 0..iters {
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
                    for _ in 0..iters {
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
                        *seed,
                    );
                    self.scatter_clouds.insert((scope, node_id), points);
                    let out_h = self.alloc_field(scope, node_id, 0, resolution, FieldFormat::ScalarF32, "debris-h");
                    let out_m = self.alloc_field(scope, node_id, 1, resolution, FieldFormat::ScalarF32, "debris-mask");
                    self.queue.write_buffer(&out_h.buffer, 0, cast_slice(&out_heights));
                    self.queue.write_buffer(&out_m.buffer, 0, cast_slice(&density_mask));
                    outputs.push((0, out_h));
                    outputs.push((1, out_m));
                }
                TerrainNode::PortalOut { .. }
                | TerrainNode::PortalIn { .. }
                | TerrainNode::Group { .. }
                | TerrainNode::FileInput { .. }
                | TerrainNode::Output => {}
            }

            self.queue.submit(Some(encoder.finish()));

            for (out_idx, field) in outputs {
                self.cache.insert(
                    (scope, node_id, out_idx),
                    CachedOutput {
                        hash: node_hash,
                        resolution,
                        field,
                    },
                );
            }
            (1, 0)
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
            if existing.resolution == res && existing.field.format == format {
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
