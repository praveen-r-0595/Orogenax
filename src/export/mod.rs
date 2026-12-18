pub mod heightmap;
pub mod mesh_export;
pub mod minimap;
pub mod presets;
pub mod water_mesh;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::engine::buffers::{read_color_field, read_scalar_field};
use crate::engine::GpuEngine;
use crate::graph::node::TerrainNode;
use crate::graph::GraphDoc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormalConvention {
    OpenGL,
    DirectX,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportSettings {
    pub resolution: u32,
    pub world_size_meters: f32,
    pub height_scale_meters: f32,
    pub normal_convention: NormalConvention,
    pub r16_endian: heightmap::ByteOrder,
    pub normalize_heightmap: bool,
    pub normalize_splatmap: bool,
    pub export_png16: bool,
    pub export_r16: bool,
    pub export_exr32: bool,
    pub export_tiff32: bool,
    pub export_normal: bool,
    pub export_world_normal: bool,
    pub export_albedo: bool,
    pub export_splatmap: bool,
    pub export_splat_tga: bool,
    pub export_splat_raw: bool,
    pub export_extra_masks: bool,
    pub export_cavity: bool,
    pub export_curvature: bool,
    pub export_flow_rg: bool,
    pub export_biome_id: bool,
    #[serde(default)]
    pub export_physmat_id: bool,
    #[serde(default = "default_true_exp")]
    pub export_scatter: bool,
    pub export_obj: bool,
    pub export_glb: bool,
    pub mesh_lod: u32,
    #[serde(default)]
    pub engine_preset: presets::EnginePreset,
    #[serde(default)]
    pub mesh_mode: mesh_export::MeshExportMode,
    #[serde(default = "default_mesh_error")]
    pub mesh_error_threshold: f32,
    #[serde(default = "default_skirt_depth")]
    pub mesh_skirt_depth_m: f32,
    #[serde(default)]
    pub export_mesh_lods: bool,
    #[serde(default)]
    pub export_collision_mesh: bool,
    #[serde(default)]
    pub bake_vertex_colors: bool,
    #[serde(default)]
    pub export_water_meshes: bool,
    #[serde(default)]
    pub export_minimap: bool,
    #[serde(default = "default_minimap_tiles")]
    pub minimap_tile_levels: u32,
}

fn default_true_exp() -> bool {
    true
}

fn default_mesh_error() -> f32 {
    0.35
}

fn default_skirt_depth() -> f32 {
    8.0
}

fn default_minimap_tiles() -> u32 {
    2
}

impl Default for ExportSettings {
    fn default() -> Self {
        Self {
            resolution: 2048,
            world_size_meters: 2048.0,
            height_scale_meters: 420.0,
            normal_convention: NormalConvention::OpenGL,
            r16_endian: heightmap::ByteOrder::LittleEndian,
            normalize_heightmap: true,
            normalize_splatmap: true,
            export_png16: true,
            export_r16: true,
            export_exr32: false,
            export_tiff32: false,
            export_normal: true,
            export_world_normal: false,
            export_albedo: true,
            export_splatmap: true,
            export_splat_tga: false,
            export_splat_raw: false,
            export_extra_masks: true,
            export_cavity: false,
            export_curvature: false,
            export_flow_rg: false,
            export_biome_id: false,
            export_physmat_id: false,
            export_scatter: true,
            export_obj: true,
            export_glb: true,
            mesh_lod: 256,
            engine_preset: presets::EnginePreset::Custom,
            mesh_mode: mesh_export::MeshExportMode::UniformGrid,
            mesh_error_threshold: 0.35,
            mesh_skirt_depth_m: 8.0,
            export_mesh_lods: false,
            export_collision_mesh: false,
            bake_vertex_colors: false,
            export_water_meshes: false,
            export_minimap: false,
            minimap_tile_levels: 2,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ExportMetadata {
    pub resolution: u32,
    pub world_size_meters: f32,
    pub height_scale_meters: f32,
    pub normal_convention: NormalConvention,
    pub engine_preset: presets::EnginePreset,
    pub ue5_z_scale: f32,
    pub min_height_raw: f32,
    pub max_height_raw: f32,
    pub mesh_lod: u32,
    pub files: Vec<String>,
}

pub struct ExportReport {
    pub output_dir: PathBuf,
    pub files_written: Vec<String>,
    pub eval_ms: f32,
}

pub fn export_game_pack(
    engine: &mut GpuEngine,
    doc: &GraphDoc,
    output_dir: &Path,
    settings: &ExportSettings,
) -> Result<ExportReport, String> {
    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("Failed to create output folder {}: {e}", output_dir.display()))?;

    let res = settings.resolution;
    let tiled_bake = res > 4096;
    let ancillary_res = res.min(4096);
    let (heights, eval_ms, height_opt, color_opt, masks_opt) = if tiled_bake {
        let start = std::time::Instant::now();
        let h_tiled = engine.evaluate_tiled_heightfield(doc, res, 2048)?;
        let _eval = engine.evaluate(doc, ancillary_res);
        let (_, col_opt, m_opt) = engine.get_output_node_fields(doc);
        (
            h_tiled,
            start.elapsed().as_secs_f32() * 1000.0,
            None,
            col_opt,
            m_opt,
        )
    } else {
        let eval = engine.evaluate(doc, res);
        let (h_opt, col_opt, m_opt) = engine.get_output_node_fields(doc);
        let hf = h_opt.ok_or_else(|| {
            "Output node must have a connected Height input to export".to_string()
        })?;
        let h_vec = read_scalar_field(&engine.device, &engine.queue, &hf);
        (h_vec, eval.eval_ms, Some(hf), col_opt, m_opt)
    };
    let (min_raw, max_raw) = heightmap::compute_min_max(&heights);

    let mut files_written = Vec::new();
    let ratio_scale = settings.height_scale_meters / settings.world_size_meters.max(1.0);
    let dx_y = matches!(settings.normal_convention, NormalConvention::DirectX);

    if settings.export_png16 {
        let p = output_dir.join("heightmap.png");
        heightmap::save_heightmap_png16(&p, &heights, res, res, settings.normalize_heightmap)?;
        files_written.push("heightmap.png".to_string());
    }

    if settings.export_r16 {
        let p = output_dir.join("heightmap.r16");
        heightmap::save_heightmap_r16_endian(
            &p,
            &heights,
            settings.normalize_heightmap,
            settings.r16_endian,
        )?;
        files_written.push("heightmap.r16".to_string());
    }

    if settings.export_exr32 {
        let p = output_dir.join("heightmap.exr");
        heightmap::save_heightmap_exr32(&p, &heights, res, res)?;
        files_written.push("heightmap.exr".to_string());
    }

    if settings.export_tiff32 {
        let p = output_dir.join("heightmap.tiff");
        heightmap::save_heightmap_tiff32(&p, &heights, res, res)?;
        files_written.push("heightmap.tiff".to_string());
    }

    if settings.export_normal {
        let rgba = if let Some(ref hf) = height_opt {
            let nrm_field = engine.compute_normal_map(hf, ratio_scale, dx_y);
            read_color_field(&engine.device, &engine.queue, &nrm_field)
        } else {
            heightmap::compute_tangent_normal_rgba(&heights, res, ratio_scale, dx_y)
        };
        let p = output_dir.join("normal.png");
        heightmap::save_rgba_png(&p, &rgba, res, res)?;
        files_written.push("normal.png".to_string());
    }

    if settings.export_world_normal {
        let rgba = heightmap::compute_world_normal_rgba(&heights, res, ratio_scale, dx_y);
        let p = output_dir.join("normal_world.png");
        heightmap::save_rgba_png(&p, &rgba, res, res)?;
        files_written.push("normal_world.png".to_string());
    }

    if settings.export_albedo {
        if let Some(col_field) = color_opt {
            let rgba = read_color_field(&engine.device, &engine.queue, &col_field);
            let p = output_dir.join("albedo.png");
            heightmap::save_rgba_png(&p, &rgba, ancillary_res, ancillary_res)?;
            files_written.push("albedo.png".to_string());
        }
    }

    let need_splat_rgba = settings.export_splatmap
        || settings.export_splat_tga
        || settings.export_splat_raw
        || settings.engine_preset != presets::EnginePreset::Custom;
    let splat_rgba_cached: Option<(Vec<u8>, u32)> = if need_splat_rgba
        && masks_opt.iter().any(|m| m.is_some())
    {
        let splat_field = engine.pack_splatmap(
            ancillary_res,
            [&masks_opt[0], &masks_opt[1], &masks_opt[2], &masks_opt[3]],
            settings.normalize_splatmap,
        );
        let rgba = read_color_field(&engine.device, &engine.queue, &splat_field);
        if settings.export_splatmap {
            let p = output_dir.join("splatmap.png");
            heightmap::save_rgba_png(&p, &rgba, ancillary_res, ancillary_res)?;
            files_written.push("splatmap.png".to_string());
        }
        if settings.export_splat_tga {
            let p = output_dir.join("splatmap.tga");
            heightmap::save_rgba_tga(&p, &rgba, ancillary_res, ancillary_res)?;
            files_written.push("splatmap.tga".to_string());
        }
        if settings.export_splat_raw {
            let p = output_dir.join("splatmap.raw");
            heightmap::save_rgba_raw(&p, &rgba)?;
            files_written.push("splatmap.raw".to_string());
        }
        Some((rgba, ancillary_res))
    } else {
        None
    };

    if settings.export_cavity || settings.export_curvature {
        let masks_dir = output_dir.join("masks");
        std::fs::create_dir_all(&masks_dir).map_err(|e| e.to_string())?;
        if settings.export_cavity {
            let cav = heightmap::compute_cavity_map(&heights, res);
            let p = masks_dir.join("cavity.png");
            heightmap::save_mask_png8(&p, &cav, res, res)?;
            files_written.push("masks/cavity.png".to_string());
        }
        if settings.export_curvature {
            let curv = heightmap::compute_curvature_map(&heights, res);
            let p = masks_dir.join("curvature.png");
            heightmap::save_mask_png8(&p, &curv, res, res)?;
            files_written.push("masks/curvature.png".to_string());
        }
    }

    if settings.export_flow_rg {
        let flow_rgba = heightmap::compute_flow_rg_rgba(&heights, res);
        let p = output_dir.join("flow_rg.png");
        heightmap::save_rgba_png(&p, &flow_rgba, res, res)?;
        files_written.push("flow_rg.png".to_string());
    }

    if settings.export_biome_id {
        let biome = heightmap::compute_biome_id_png8(&heights, res, ratio_scale);
        let p = output_dir.join("biome_id.png");
        heightmap::save_mask_png8(&p, &biome, res, res)?;
        files_written.push("biome_id.png".to_string());
    }

    let has_physmat_node = doc
        .snarl
        .node_ids()
        .any(|(_, n)| matches!(n, TerrainNode::PhysMatId { .. }));
    if settings.export_physmat_id || has_physmat_node {
        let (pm_ids, _) = crate::engine::biomes::compute_physmat_id(
            &heights, None, None, None, res as usize, 0.72, 34.0, 0.18, 0.10,
        );
        let png_p = output_dir.join("physmat_id.png");
        image::save_buffer(
            &png_p,
            &pm_ids,
            res,
            res,
            image::ColorType::L8,
        )
        .map_err(|e| format!("Failed saving physmat_id.png: {e}"))?;
        let raw_p = output_dir.join("physmat_id.raw");
        std::fs::write(&raw_p, &pm_ids).map_err(|e| format!("Failed saving physmat_id.raw: {e}"))?;
        let leg_p = output_dir.join("physmat_legend.json");
        std::fs::write(&leg_p, crate::engine::biomes::physmat_legend_json())
            .map_err(|e| format!("Failed saving physmat_legend.json: {e}"))?;
        files_written.push("physmat_id.png".to_string());
        files_written.push("physmat_id.raw".to_string());
        files_written.push("physmat_legend.json".to_string());
    }

    let scatter_insts = engine.all_scatter_instances();
    if settings.export_scatter && !scatter_insts.is_empty() {
        let sc_dir = output_dir.join("scatter");
        crate::engine::scatter::save_scatter_json(&sc_dir.join("instances.json"), &scatter_insts)?;
        crate::engine::scatter::save_scatter_csv(&sc_dir.join("instances.csv"), &scatter_insts)?;
        crate::engine::scatter::save_scatter_binary(&sc_dir.join("instances.bin"), &scatter_insts)?;
        files_written.push("scatter/instances.json".to_string());
        files_written.push("scatter/instances.csv".to_string());
        files_written.push("scatter/instances.bin".to_string());
    }

    if let Some(hole_field) = engine.get_output_hole_mask(doc) {
        let holes = read_scalar_field(&engine.device, &engine.queue, &hole_field);
        let p = output_dir.join("hole_mask.png");
        heightmap::save_mask_png8(&p, &holes, hole_field.width, hole_field.height)?;
        files_written.push("hole_mask.png".to_string());
    }

    if settings.export_extra_masks {
        let masks_dir = output_dir.join("masks");
        let mut extra_targets: Vec<(&str, &crate::engine::buffers::GpuField)> = Vec::new();
        for (id, node) in doc.snarl.node_ids() {
            match node {
                TerrainNode::HydraulicErosion { .. } | TerrainNode::DropletErosion { .. } => {
                    if let Some(f) = engine.get_cached_output(id, 1) {
                        extra_targets.push(("flow.png", f));
                    }
                    if let Some(f) = engine.get_cached_output(id, 2) {
                        extra_targets.push(("wear.png", f));
                    }
                    if let Some(f) = engine.get_cached_output(id, 3) {
                        extra_targets.push(("deposition.png", f));
                    }
                }
                TerrainNode::ThermalErosion { .. } => {
                    if let Some(f) = engine.get_cached_output(id, 1) {
                        extra_targets.push(("talus.png", f));
                    }
                }
                TerrainNode::StreamPowerErosion { .. } => {
                    if let Some(f) = engine.get_cached_output(id, 1) {
                        extra_targets.push(("drainage.png", f));
                    }
                    if let Some(f) = engine.get_cached_output(id, 2) {
                        extra_targets.push(("wear.png", f));
                    }
                    if let Some(f) = engine.get_cached_output(id, 3) {
                        extra_targets.push(("deposition.png", f));
                    }
                }
                TerrainNode::WindErosion { .. } => {
                    if let Some(f) = engine.get_cached_output(id, 1) {
                        extra_targets.push(("wind_scour.png", f));
                    }
                    if let Some(f) = engine.get_cached_output(id, 2) {
                        extra_targets.push(("wind_sand.png", f));
                    }
                }
                TerrainNode::CoastalErosion { .. } => {
                    if let Some(f) = engine.get_cached_output(id, 1) {
                        extra_targets.push(("beach.png", f));
                    }
                    if let Some(f) = engine.get_cached_output(id, 2) {
                        extra_targets.push(("sea_cliff.png", f));
                    }
                }
                TerrainNode::AmbientOcclusion { .. } => {
                    if let Some(f) = engine.get_cached_output(id, 0) {
                        extra_targets.push(("ao.png", f));
                    }
                }
                TerrainNode::Stratify { .. } => {
                    if let Some(f) = engine.get_cached_output(id, 1) {
                        extra_targets.push(("strata.png", f));
                    }
                }
                _ => {}
            }
        }
        if !extra_targets.is_empty() {
            std::fs::create_dir_all(&masks_dir).map_err(|e| e.to_string())?;
            for (fname, field) in extra_targets {
                let vals = read_scalar_field(&engine.device, &engine.queue, field);
                let p = masks_dir.join(fname);
                heightmap::save_mask_png8(&p, &vals, ancillary_res, ancillary_res)?;
                files_written.push(format!("masks/{fname}"));
            }
        }
    }

    let mesh_opts = mesh_export::MeshExportOptions {
        mode: settings.mesh_mode,
        max_grid_res: settings.mesh_lod,
        error_threshold: settings.mesh_error_threshold,
        skirt_depth_m: settings.mesh_skirt_depth_m,
        bake_vertex_colors: settings.bake_vertex_colors,
        export_lods: settings.export_mesh_lods,
        export_collision: settings.export_collision_mesh,
    };

    if settings.export_obj {
        let p = output_dir.join("terrain.obj");
        match settings.mesh_mode {
            mesh_export::MeshExportMode::UniformGrid => mesh_export::save_obj(
                &p,
                &heights,
                res,
                res,
                settings.mesh_lod,
                settings.world_size_meters,
                settings.height_scale_meters,
            )?,
            mesh_export::MeshExportMode::AdaptiveQuadtree => {
                let mesh = mesh_export::build_adaptive_terrain_mesh(
                    &heights,
                    res,
                    res,
                    &mesh_opts,
                    settings.world_size_meters,
                    settings.height_scale_meters,
                );
                mesh_export::save_mesh_buffers_obj(&p, &mesh)?;
            }
        }
        files_written.push("terrain.obj".to_string());
    }

    if settings.export_glb {
        let p = output_dir.join("terrain.glb");
        match settings.mesh_mode {
            mesh_export::MeshExportMode::UniformGrid => mesh_export::save_glb(
                &p,
                &heights,
                res,
                res,
                settings.mesh_lod,
                settings.world_size_meters,
                settings.height_scale_meters,
            )?,
            mesh_export::MeshExportMode::AdaptiveQuadtree => {
                let mesh = mesh_export::build_adaptive_terrain_mesh(
                    &heights,
                    res,
                    res,
                    &mesh_opts,
                    settings.world_size_meters,
                    settings.height_scale_meters,
                );
                mesh_export::save_mesh_buffers_glb(&p, &mesh)?;
            }
        }
        files_written.push("terrain.glb".to_string());
    }

    if settings.export_mesh_lods || settings.export_collision_mesh {
        let lod_files = mesh_export::export_lod_chain_and_collision(
            output_dir,
            &heights,
            res,
            res,
            settings.world_size_meters,
            settings.height_scale_meters,
            &mesh_opts,
        )?;
        files_written.extend(lod_files);
    }

    if settings.engine_preset != presets::EnginePreset::Custom {
        let splat_ref = splat_rgba_cached
            .as_ref()
            .map(|(v, w)| (v.as_slice(), *w));
        let preset_files = presets::export_engine_preset_extras(
            settings.engine_preset,
            output_dir,
            &heights,
            res,
            splat_ref,
            &scatter_insts,
            settings,
        )?;
        files_written.extend(preset_files);
    }

    if settings.export_water_meshes {
        let water_files = water_mesh::export_water_meshes(
            output_dir,
            doc,
            &heights,
            res,
            settings.world_size_meters,
            settings.height_scale_meters,
        )?;
        files_written.extend(water_files);
    }

    if settings.export_minimap {
        let mut hydro_river: Option<Vec<f32>> = None;
        for (id, node) in doc.snarl.node_ids() {
            if matches!(node, TerrainNode::RiversLakes { .. }) {
                if let Some(f) = engine.get_cached_output(id, 1) {
                    let vals = read_scalar_field(&engine.device, &engine.queue, f);
                    hydro_river = Some(if f.width != res {
                        heightmap::resample_scalar_bilinear(&vals, f.width, f.height, res, res)
                    } else {
                        vals
                    });
                    break;
                }
            }
        }
        let mm_opts = minimap::MinimapOptions {
            size: res.min(1024).max(256),
            tile_zoom_levels: settings.minimap_tile_levels,
            ..Default::default()
        };
        let mm_files = minimap::export_minimap_pack(
            output_dir,
            &heights,
            res,
            settings.world_size_meters,
            settings.height_scale_meters,
            hydro_river.as_deref(),
            doc,
            &mm_opts,
        )?;
        files_written.extend(mm_files);
    }

    // Export any nodes explicitly tagged with Mark for Export (E)
    let mut marked_items = Vec::new();
    for sheet in 0..doc.sheet_count() {
        let Some(snarl) = doc.snarl_at(sheet) else {
            continue;
        };
        for (id, node) in snarl.node_ids() {
            if doc.node_flags(sheet, id).mark_export {
                if let Some(field) = engine.get_cached_output_in_sheet(sheet, id, 0).cloned() {
                    marked_items.push((sheet, id, node.title().to_lowercase(), field));
                }
            }
        }
    }
    if !marked_items.is_empty() {
        let marked_dir = output_dir.join("marked");
        std::fs::create_dir_all(&marked_dir).map_err(|e| e.to_string())?;
        for (sheet, id, title, field) in marked_items {
            let fname = if sheet == 0 {
                format!("{title}_{}.png", id.0)
            } else {
                format!("s{sheet}_{title}_{}.png", id.0)
            };
            let out_p = marked_dir.join(&fname);
            match field.format {
                crate::engine::buffers::FieldFormat::ScalarF32 => {
                    let vals = read_scalar_field(&engine.device, &engine.queue, &field);
                    heightmap::save_heightmap_png16(&out_p, &vals, field.width, field.height, true)?;
                }
                crate::engine::buffers::FieldFormat::RgbaU8Packed => {
                    let rgba = read_color_field(&engine.device, &engine.queue, &field);
                    heightmap::save_rgba_png(&out_p, &rgba, field.width, field.height)?;
                }
            }
            files_written.push(format!("marked/{fname}"));
        }
    }

    let meta = ExportMetadata {
        resolution: res,
        world_size_meters: settings.world_size_meters,
        height_scale_meters: settings.height_scale_meters,
        normal_convention: settings.normal_convention,
        engine_preset: settings.engine_preset,
        ue5_z_scale: presets::compute_ue5_z_scale(settings.height_scale_meters),
        min_height_raw: min_raw,
        max_height_raw: max_raw,
        mesh_lod: settings.mesh_lod,
        files: files_written.clone(),
    };
    let meta_json = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
    std::fs::write(output_dir.join("metadata.json"), meta_json)
        .map_err(|e| format!("Failed to write metadata.json: {e}"))?;
    files_written.push("metadata.json".to_string());

    Ok(ExportReport {
        output_dir: output_dir.to_path_buf(),
        files_written,
        eval_ms,
    })
}
