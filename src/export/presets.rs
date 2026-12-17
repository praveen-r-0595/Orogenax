use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::engine::scatter::{save_scatter_csv, save_scatter_json, ScatterInstance};
use crate::export::heightmap::{
    self, resample_rgba_bilinear, resample_scalar_bilinear, ByteOrder,
};
use crate::export::mesh_export::MeshExportMode;
use crate::export::{ExportSettings, NormalConvention};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum EnginePreset {
    #[default]
    Custom,
    UnrealEngine5,
    Unity,
    GodotTerrain3D,
    BevyRust,
}

impl EnginePreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Custom => "Custom",
            Self::UnrealEngine5 => "Unreal Engine 5",
            Self::Unity => "Unity",
            Self::GodotTerrain3D => "Godot Terrain3D",
            Self::BevyRust => "Bevy / Rust",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Custom => "Custom",
            Self::UnrealEngine5 => "UE5",
            Self::Unity => "Unity",
            Self::GodotTerrain3D => "Godot",
            Self::BevyRust => "Bevy",
        }
    }

    pub fn all() -> &'static [Self] {
        &[
            Self::Custom,
            Self::UnrealEngine5,
            Self::Unity,
            Self::GodotTerrain3D,
            Self::BevyRust,
        ]
    }
}

/// Epic Games valid UE5 Landscape component grid resolutions.
pub fn snap_ue5_resolution(res: u32) -> u32 {
    const VALID: [u32; 5] = [505, 1009, 2017, 4033, 8129];
    *VALID
        .iter()
        .min_by_key(|&&v| (v as i64 - res as i64).abs())
        .unwrap_or(&2017)
}

/// Unity Terrain 2^N + 1 valid heightmap resolutions.
pub fn snap_unity_resolution(res: u32) -> u32 {
    const VALID: [u32; 4] = [513, 1025, 2049, 4097];
    *VALID
        .iter()
        .min_by_key(|&&v| (v as i64 - res as i64).abs())
        .unwrap_or(&2049)
}

/// Unreal Engine 5 Landscape Z-Scale (%) where 100% represents 512m total [-256m, +256m].
pub fn compute_ue5_z_scale(height_scale_meters: f32) -> f32 {
    height_scale_meters * 100.0 / 512.0
}

pub fn apply_preset_to_settings(preset: EnginePreset, settings: &mut ExportSettings) {
    settings.engine_preset = preset;
    match preset {
        EnginePreset::Custom => {}
        EnginePreset::UnrealEngine5 => {
            settings.normal_convention = NormalConvention::DirectX;
            settings.r16_endian = ByteOrder::LittleEndian;
            settings.export_r16 = true;
            settings.export_png16 = true;
            settings.export_normal = true;
            settings.export_splatmap = true;
            settings.export_scatter = true;
        }
        EnginePreset::Unity => {
            settings.normal_convention = NormalConvention::OpenGL;
            settings.r16_endian = ByteOrder::LittleEndian;
            settings.export_r16 = true;
            settings.export_normal = true;
            settings.export_splatmap = true;
            settings.export_scatter = true;
        }
        EnginePreset::GodotTerrain3D => {
            settings.normal_convention = NormalConvention::OpenGL;
            settings.export_exr32 = true;
            settings.export_normal = true;
            settings.export_splatmap = true;
            settings.export_albedo = true;
            settings.export_glb = true;
        }
        EnginePreset::BevyRust => {
            settings.normal_convention = NormalConvention::OpenGL;
            settings.export_glb = true;
            settings.export_mesh_lods = true;
            settings.mesh_mode = MeshExportMode::AdaptiveQuadtree;
            settings.export_scatter = true;
            settings.export_splatmap = true;
        }
    }
}

pub fn export_engine_preset_extras(
    preset: EnginePreset,
    output_dir: &Path,
    heights: &[f32],
    res: u32,
    splat_rgba: Option<(&[u8], u32)>,
    scatter_insts: &[ScatterInstance],
    settings: &ExportSettings,
) -> Result<Vec<String>, String> {
    let mut written = Vec::new();
    match preset {
        EnginePreset::Custom => {}
        EnginePreset::UnrealEngine5 => {
            let ue_dir = output_dir.join("ue5");
            std::fs::create_dir_all(&ue_dir).map_err(|e| e.to_string())?;
            let ue_res = snap_ue5_resolution(res);
            let h_ue = resample_scalar_bilinear(heights, res, res, ue_res, ue_res);
            let r16_path = ue_dir.join("Heightmap_x0_y0.r16");
            heightmap::save_heightmap_r16_endian(
                &r16_path,
                &h_ue,
                settings.normalize_heightmap,
                ByteOrder::LittleEndian,
            )?;
            written.push("ue5/Heightmap_x0_y0.r16".to_string());

            let ratio = settings.height_scale_meters / settings.world_size_meters.max(1.0);
            let nrm_dx = heightmap::compute_tangent_normal_rgba(&h_ue, ue_res, ratio, true);
            heightmap::save_rgba_png(&ue_dir.join("normal_dx.png"), &nrm_dx, ue_res, ue_res)?;
            written.push("ue5/normal_dx.png".to_string());

            let mut layer_files = Vec::new();
            if let Some((rgba, sw)) = splat_rgba {
                let resampled = resample_rgba_bilinear(rgba, sw, sw, ue_res, ue_res);
                let names = [
                    "layer_0_grass.png",
                    "layer_1_dirt.png",
                    "layer_2_rock.png",
                    "layer_3_snow.png",
                ];
                let px_count = (ue_res * ue_res) as usize;
                for (ch, name) in names.into_iter().enumerate() {
                    let mut chan = Vec::with_capacity(px_count);
                    for i in 0..px_count {
                        chan.push(resampled[i * 4 + ch]);
                    }
                    heightmap::save_mask_u8_slice(&ue_dir.join(name), &chan, ue_res, ue_res)?;
                    written.push(format!("ue5/{name}"));
                    layer_files.push(name);
                }
            }

            if !scatter_insts.is_empty() {
                save_scatter_csv(&ue_dir.join("pcg_scatter.csv"), scatter_insts)?;
                written.push("ue5/pcg_scatter.csv".to_string());
            }

            let xy_scale_cm = settings.world_size_meters * 100.0 / (ue_res - 1) as f32;
            let z_scale = compute_ue5_z_scale(settings.height_scale_meters);
            let manifest = json!({
                "engine": "Unreal Engine 5",
                "heightmap": "Heightmap_x0_y0.r16",
                "resolution": ue_res,
                "ue5_z_scale": z_scale,
                "xy_scale_cm": xy_scale_cm,
                "world_size_meters": settings.world_size_meters,
                "height_scale_meters": settings.height_scale_meters,
                "normal_convention": "DirectX",
                "weight_layers": layer_files,
                "scatter_count": scatter_insts.len()
            });
            std::fs::write(
                ue_dir.join("ue5_import_manifest.json"),
                serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            written.push("ue5/ue5_import_manifest.json".to_string());
        }
        EnginePreset::Unity => {
            let u_dir = output_dir.join("unity");
            std::fs::create_dir_all(&u_dir).map_err(|e| e.to_string())?;
            let u_res = snap_unity_resolution(res);
            let h_u = resample_scalar_bilinear(heights, res, res, u_res, u_res);
            heightmap::save_heightmap_r16_endian(
                &u_dir.join("heightmap.raw"),
                &h_u,
                settings.normalize_heightmap,
                ByteOrder::LittleEndian,
            )?;
            written.push("unity/heightmap.raw".to_string());

            let ratio = settings.height_scale_meters / settings.world_size_meters.max(1.0);
            let nrm_gl = heightmap::compute_tangent_normal_rgba(&h_u, u_res, ratio, false);
            heightmap::save_rgba_png(&u_dir.join("normal_gl.png"), &nrm_gl, u_res, u_res)?;
            written.push("unity/normal_gl.png".to_string());

            if let Some((rgba, sw)) = splat_rgba {
                let resampled = resample_rgba_bilinear(rgba, sw, sw, u_res, u_res);
                heightmap::save_rgba_png(&u_dir.join("alphamap_0.png"), &resampled, u_res, u_res)?;
                written.push("unity/alphamap_0.png".to_string());
            }

            if !scatter_insts.is_empty() {
                save_scatter_json(&u_dir.join("scatter_manifest.json"), scatter_insts)?;
                written.push("unity/scatter_manifest.json".to_string());
            }

            let manifest = json!({
                "engine": "Unity Terrain",
                "heightmap": "heightmap.raw",
                "resolution": u_res,
                "byte_order": "Windows (LittleEndian 16-bit)",
                "terrain_size": [settings.world_size_meters, settings.height_scale_meters, settings.world_size_meters],
                "normal_convention": "OpenGL",
                "scatter_count": scatter_insts.len()
            });
            std::fs::write(
                u_dir.join("unity_terrain_manifest.json"),
                serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            written.push("unity/unity_terrain_manifest.json".to_string());
        }
        EnginePreset::GodotTerrain3D => {
            let g_dir = output_dir.join("godot");
            std::fs::create_dir_all(&g_dir).map_err(|e| e.to_string())?;
            heightmap::save_heightmap_exr32(&g_dir.join("heightmap.exr"), heights, res, res)?;
            written.push("godot/heightmap.exr".to_string());

            if let Some((rgba, sw)) = splat_rgba {
                heightmap::save_rgba_png(&g_dir.join("control_map.png"), rgba, sw, sw)?;
                written.push("godot/control_map.png".to_string());
            }

            let manifest = json!({
                "engine": "Godot Terrain3D",
                "heightmap_exr": "heightmap.exr",
                "resolution": res,
                "vertex_spacing": settings.world_size_meters / (res - 1).max(1) as f32,
                "height_scale_meters": settings.height_scale_meters,
                "normal_convention": "OpenGL"
            });
            std::fs::write(
                g_dir.join("region_manifest.json"),
                serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            written.push("godot/region_manifest.json".to_string());
        }
        EnginePreset::BevyRust => {
            let b_dir = output_dir.join("bevy");
            std::fs::create_dir_all(&b_dir).map_err(|e| e.to_string())?;
            let f32_bytes: &[u8] = bytemuck::cast_slice(heights);
            std::fs::write(b_dir.join("heightmap.f32.bin"), f32_bytes)
                .map_err(|e| e.to_string())?;
            written.push("bevy/heightmap.f32.bin".to_string());

            heightmap::save_heightmap_r16_endian(
                &b_dir.join("heightmap.u16.bin"),
                heights,
                settings.normalize_heightmap,
                ByteOrder::LittleEndian,
            )?;
            written.push("bevy/heightmap.u16.bin".to_string());

            let (min_h, max_h) = heightmap::compute_min_max(heights);
            let manifest = json!({
                "engine": "Bevy / Custom Rust",
                "resolution": res,
                "tile_matrix": [1, 1],
                "world_bounds_meters": [
                    [-settings.world_size_meters * 0.5, min_h * settings.height_scale_meters, -settings.world_size_meters * 0.5],
                    [settings.world_size_meters * 0.5, max_h * settings.height_scale_meters, settings.world_size_meters * 0.5]
                ],
                "height_scale_meters": settings.height_scale_meters,
                "min_height_norm": min_h,
                "max_height_norm": max_h,
                "heightmap_f32": "heightmap.f32.bin",
                "heightmap_u16": "heightmap.u16.bin",
                "scatter_count": scatter_insts.len()
            });
            std::fs::write(
                b_dir.join("world_manifest.json"),
                serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            written.push("bevy/world_manifest.json".to_string());
        }
    }
    Ok(written)
}

