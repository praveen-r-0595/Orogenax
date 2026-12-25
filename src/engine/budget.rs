use crate::export::ExportSettings;
use crate::graph::node::TerrainNode;
use crate::graph::GraphDoc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetRiskLevel {
    Safe,
    Caution,
    High,
}

#[derive(Clone, Debug)]
pub struct BakeBudgetEstimate {
    pub node_count: usize,
    pub resolution: u32,
    pub tile_grid: u32,
    pub peak_vram_mb: f32,
    pub peak_ram_mb: f32,
    pub disk_mb: f32,
    pub risk: BudgetRiskLevel,
    pub warning: Option<String>,
    pub suggested_safe_res: u32,
}

pub fn estimate_bake_budget(
    node_count: usize,
    heavy_sim_nodes: usize,
    settings: &ExportSettings,
) -> BakeBudgetEstimate {
    let res = settings.resolution.max(64);
    let tile_grid = if res > 4096 {
        res.div_ceil(2048).max(2)
    } else {
        1
    };
    let tile_res = if res > 4096 { 2048 } else { res };
    let tile_px = (tile_res as f64) * (tile_res as f64);
    let scalar_mb = (tile_px * 4.0) / (1024.0 * 1024.0);

    // Active GPU storage buffers (height + cached outputs + erosion/hydrology scratch ping-pong)
    let gpu_slots = (4.0 + (node_count.min(32) as f64) * 1.4 + (heavy_sim_nodes as f64) * 8.0).max(6.0);
    let peak_vram_mb = (scalar_mb * gpu_slots) as f32;

    // System RAM holds full stitched heightfield f32 + readback + ancillary RGBA maps
    let full_px = (res as f64) * (res as f64);
    let full_scalar_mb = (full_px * 4.0) / (1024.0 * 1024.0);
    let ram_mult = 2.0
        + f64::from(settings.export_normal) * 1.0
        + f64::from(settings.export_world_normal) * 1.0
        + f64::from(settings.export_albedo) * 1.0
        + f64::from(settings.export_splatmap || settings.export_splat_tga || settings.export_splat_raw) * 1.0
        + f64::from(settings.export_exr32 || settings.export_tiff32) * 1.0;
    let peak_ram_mb = (full_scalar_mb * ram_mult + scalar_mb * 4.0) as f32;

    // Estimated disk footprint across enabled outputs
    let ancillary_px = ((res.min(4096)) as f64).powi(2);
    let ancillary_mb = ancillary_px / (1024.0 * 1024.0);
    let full_raw_16_mb = (full_px * 2.0) / (1024.0 * 1024.0);
    let mut disk_mb = 0.0f64;
    if settings.export_png16 {
        disk_mb += full_raw_16_mb * 0.65;
    }
    if settings.export_r16 {
        disk_mb += full_raw_16_mb;
    }
    if settings.export_exr32 {
        disk_mb += full_scalar_mb * 0.85;
    }
    if settings.export_tiff32 {
        disk_mb += full_scalar_mb;
    }
    if settings.export_normal {
        disk_mb += full_raw_16_mb * 1.4;
    }
    if settings.export_world_normal {
        disk_mb += full_raw_16_mb * 1.4;
    }
    if settings.export_albedo {
        disk_mb += ancillary_mb * 2.2;
    }
    if settings.export_splatmap {
        disk_mb += ancillary_mb * 1.2;
    }
    if settings.export_splat_raw {
        disk_mb += ancillary_mb * 4.0;
    }
    if settings.export_obj || settings.export_glb {
        let lod = settings.mesh_lod as f64;
        disk_mb += (lod * lod * 48.0) / (1024.0 * 1024.0);
    }

    let (risk, suggested_safe_res, warning) = if peak_ram_mb > 1800.0 || peak_vram_mb > 1200.0 {
        (
            BudgetRiskLevel::High,
            if res > 4096 { 4096 } else { 2048 },
            Some(format!(
                "High memory demand (~{:.0} MB RAM / {:.0} MB VRAM). Consider {}² or disabling 32-bit float layers.",
                peak_ram_mb,
                peak_vram_mb,
                if res > 4096 { 4096 } else { 2048 }
            )),
        )
    } else if peak_ram_mb > 650.0 || peak_vram_mb > 450.0 {
        (
            BudgetRiskLevel::Caution,
            2048,
            Some(format!(
                "Elevated bake footprint (~{:.0} MB RAM). Use Preview ≤1024² before baking.",
                peak_ram_mb
            )),
        )
    } else {
        (BudgetRiskLevel::Safe, res, None)
    };

    BakeBudgetEstimate {
        node_count,
        resolution: res,
        tile_grid,
        peak_vram_mb,
        peak_ram_mb,
        disk_mb: disk_mb as f32,
        risk,
        warning,
        suggested_safe_res,
    }
}

pub fn estimate_graph_bake_budget(doc: &GraphDoc, settings: &ExportSettings) -> BakeBudgetEstimate {
    let mut node_count = 0usize;
    let mut heavy_sims = 0usize;
    for sheet in 0..doc.sheet_count() {
        let Some(snarl) = doc.snarl_at(sheet) else {
            continue;
        };
        for (_, n) in snarl.node_ids() {
            node_count += 1;
            if matches!(
                n,
                TerrainNode::HydraulicErosion { .. }
                    | TerrainNode::ThermalErosion { .. }
                    | TerrainNode::DropletErosion { .. }
                    | TerrainNode::StreamPowerErosion { .. }
                    | TerrainNode::WindErosion { .. }
                    | TerrainNode::CoastalErosion { .. }
                    | TerrainNode::ColorErosion { .. }
                    | TerrainNode::RiversLakes { .. }
                    | TerrainNode::AmbientOcclusion { .. }
                    | TerrainNode::FlowMap { .. }
                    | TerrainNode::Sunlight { .. }
                    | TerrainNode::Crumble { .. }
                    | TerrainNode::Alluvium { .. }
            ) {
                heavy_sims += 1;
            }
        }
    }
    estimate_bake_budget(node_count, heavy_sims, settings)
}
