pub mod heightmap;
pub mod mesh_export;

use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::engine::buffers::{read_color_field, read_scalar_field};
use crate::engine::GpuEngine;
use crate::graph::node::TerrainNode;
use crate::graph::GraphDoc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum NormalConvention {
    OpenGL,
    DirectX,
}

#[derive(Clone, Debug)]
pub struct ExportSettings {
    pub resolution: u32,
    pub world_size_meters: f32,
    pub height_scale_meters: f32,
    pub normal_convention: NormalConvention,
    pub normalize_heightmap: bool,
    pub normalize_splatmap: bool,
    pub export_png16: bool,
    pub export_r16: bool,
    pub export_normal: bool,
    pub export_albedo: bool,
    pub export_splatmap: bool,
    pub export_extra_masks: bool,
    pub export_obj: bool,
    pub export_glb: bool,
    pub mesh_lod: u32,
}

impl Default for ExportSettings {
    fn default() -> Self {
        Self {
            resolution: 2048,
            world_size_meters: 2048.0,
            height_scale_meters: 420.0,
            normal_convention: NormalConvention::OpenGL,
            normalize_heightmap: true,
            normalize_splatmap: true,
            export_png16: true,
            export_r16: true,
            export_normal: true,
            export_albedo: true,
            export_splatmap: true,
            export_extra_masks: true,
            export_obj: true,
            export_glb: true,
            mesh_lod: 256,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ExportMetadata {
    pub resolution: u32,
    pub world_size_meters: f32,
    pub height_scale_meters: f32,
    pub normal_convention: NormalConvention,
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

    let eval = engine.evaluate(doc, settings.resolution);
    let (height_opt, color_opt, masks_opt) = engine.get_output_node_fields(doc);

    let height_field = height_opt.ok_or_else(|| {
        "Output node must have a connected Height input to export".to_string()
    })?;
    let heights = read_scalar_field(&engine.device, &engine.queue, &height_field);
    let (min_raw, max_raw) = heightmap::compute_min_max(&heights);

    let res = settings.resolution;
    let mut files_written = Vec::new();

    if settings.export_png16 {
        let p = output_dir.join("heightmap.png");
        heightmap::save_heightmap_png16(&p, &heights, res, res, settings.normalize_heightmap)?;
        files_written.push("heightmap.png".to_string());
    }

    if settings.export_r16 {
        let p = output_dir.join("heightmap.r16");
        heightmap::save_heightmap_r16(&p, &heights, settings.normalize_heightmap)?;
        files_written.push("heightmap.r16".to_string());
    }

    if settings.export_normal {
        let dx_y = matches!(settings.normal_convention, NormalConvention::DirectX);
        let ratio_scale = settings.height_scale_meters / settings.world_size_meters.max(1.0);
        let nrm_field = engine.compute_normal_map(&height_field, ratio_scale, dx_y);
        let rgba = read_color_field(&engine.device, &engine.queue, &nrm_field);
        let p = output_dir.join("normal.png");
        heightmap::save_rgba_png(&p, &rgba, res, res)?;
        files_written.push("normal.png".to_string());
    }

    if settings.export_albedo {
        if let Some(col_field) = color_opt {
            let rgba = read_color_field(&engine.device, &engine.queue, &col_field);
            let p = output_dir.join("albedo.png");
            heightmap::save_rgba_png(&p, &rgba, res, res)?;
            files_written.push("albedo.png".to_string());
        }
    }

    if settings.export_splatmap && masks_opt.iter().any(|m| m.is_some()) {
        let splat_field = engine.pack_splatmap(
            res,
            [&masks_opt[0], &masks_opt[1], &masks_opt[2], &masks_opt[3]],
            settings.normalize_splatmap,
        );
        let rgba = read_color_field(&engine.device, &engine.queue, &splat_field);
        let p = output_dir.join("splatmap.png");
        heightmap::save_rgba_png(&p, &rgba, res, res)?;
        files_written.push("splatmap.png".to_string());
    }

    if settings.export_extra_masks {
        let masks_dir = output_dir.join("masks");
        let mut extra_targets: Vec<(&str, &crate::engine::buffers::GpuField)> = Vec::new();
        for (id, node) in doc.snarl.node_ids() {
            match node {
                TerrainNode::HydraulicErosion { .. } => {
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
                TerrainNode::AmbientOcclusion { .. } => {
                    if let Some(f) = engine.get_cached_output(id, 0) {
                        extra_targets.push(("ao.png", f));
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
                heightmap::save_mask_png8(&p, &vals, res, res)?;
                files_written.push(format!("masks/{fname}"));
            }
        }
    }

    if settings.export_obj {
        let p = output_dir.join("terrain.obj");
        mesh_export::save_obj(
            &p,
            &heights,
            res,
            res,
            settings.mesh_lod,
            settings.world_size_meters,
            settings.height_scale_meters,
        )?;
        files_written.push("terrain.obj".to_string());
    }

    if settings.export_glb {
        let p = output_dir.join("terrain.glb");
        mesh_export::save_glb(
            &p,
            &heights,
            res,
            res,
            settings.mesh_lod,
            settings.world_size_meters,
            settings.height_scale_meters,
        )?;
        files_written.push("terrain.glb".to_string());
    }

    let meta = ExportMetadata {
        resolution: res,
        world_size_meters: settings.world_size_meters,
        height_scale_meters: settings.height_scale_meters,
        normal_convention: settings.normal_convention,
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
        eval_ms: eval.eval_ms,
    })
}
