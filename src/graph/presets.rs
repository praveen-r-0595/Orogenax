use eframe::egui::pos2;
use egui_snarl::{InPinId, OutPinId, Snarl};

use super::node::{BiomePreset, CombineMode, TerrainNode};
use super::GraphDoc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresetKind {
    AlpinePeaks,
    ErodedCanyon,
    VolcanicCrater,
}

impl PresetKind {
    pub fn all() -> &'static [Self] {
        &[Self::AlpinePeaks, Self::ErodedCanyon, Self::VolcanicCrater]
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AlpinePeaks => "Alpine Peaks",
            Self::ErodedCanyon => "Eroded Canyon",
            Self::VolcanicCrater => "Volcanic Crater",
        }
    }
}

pub fn build_preset(kind: PresetKind) -> GraphDoc {
    let mut snarl = Snarl::new();

    match kind {
        PresetKind::AlpinePeaks => {
            let mountain = snarl.insert_node(
                pos2(20.0, 20.0),
                TerrainNode::Mountain {
                    scale: 2.2,
                    height: 0.95,
                    ridge_strength: 0.68,
                    falloff: 1.35,
                    seed: 42,
                },
            );
            let ridged = snarl.insert_node(
                pos2(20.0, 165.0),
                TerrainNode::Ridged {
                    scale: 3.1,
                    octaves: 5,
                    lacunarity: 2.1,
                    gain: 0.52,
                    sharpness: 1.5,
                    seed: 73,
                },
            );
            let combine = snarl.insert_node(
                pos2(240.0, 75.0),
                TerrainNode::Combine {
                    mode: CombineMode::Add,
                    ratio: 0.40,
                },
            );
            let warp = snarl.insert_node(
                pos2(450.0, 75.0),
                TerrainNode::Warp {
                    strength: 0.11,
                    frequency: 2.8,
                    octaves: 3,
                    seed: 101,
                },
            );
            let erosion = snarl.insert_node(
                pos2(660.0, 45.0),
                TerrainNode::HydraulicErosion {
                    iterations: 48,
                    rain_rate: 0.015,
                    sediment_capacity: 4.0,
                    erosion_rate: 0.35,
                    deposition_rate: 0.25,
                    evaporation: 0.025,
                    min_slope: 0.01,
                },
            );
            let thermal = snarl.insert_node(
                pos2(890.0, 35.0),
                TerrainNode::ThermalErosion {
                    iterations: 16,
                    talus_angle: 35.0,
                    strength: 0.35,
                },
            );
            let slope = snarl.insert_node(
                pos2(890.0, 195.0),
                TerrainNode::SlopeMask {
                    min_angle: 26.0,
                    max_angle: 68.0,
                    falloff: 0.25,
                    height_scale: 0.65,
                },
            );
            let height_mask = snarl.insert_node(
                pos2(890.0, 315.0),
                TerrainNode::HeightMask {
                    min_height: 0.62,
                    max_height: 1.0,
                    falloff: 0.14,
                },
            );
            let ramp = snarl.insert_node(
                pos2(1120.0, 140.0),
                TerrainNode::ColorRamp {
                    stops: BiomePreset::Alpine.stops(),
                },
            );
            let output = snarl.insert_node(pos2(1340.0, 65.0), TerrainNode::Output);

            snarl.connect(
                OutPinId { node: mountain, output: 0 },
                InPinId { node: combine, input: 0 },
            );
            snarl.connect(
                OutPinId { node: ridged, output: 0 },
                InPinId { node: combine, input: 1 },
            );
            snarl.connect(
                OutPinId { node: combine, output: 0 },
                InPinId { node: warp, input: 0 },
            );
            snarl.connect(
                OutPinId { node: warp, output: 0 },
                InPinId { node: erosion, input: 0 },
            );
            snarl.connect(
                OutPinId { node: erosion, output: 0 },
                InPinId { node: thermal, input: 0 },
            );
            snarl.connect(
                OutPinId { node: thermal, output: 0 },
                InPinId { node: slope, input: 0 },
            );
            snarl.connect(
                OutPinId { node: thermal, output: 0 },
                InPinId { node: height_mask, input: 0 },
            );
            snarl.connect(
                OutPinId { node: thermal, output: 0 },
                InPinId { node: ramp, input: 0 },
            );
            snarl.connect(
                OutPinId { node: thermal, output: 0 },
                InPinId { node: output, input: 0 },
            );
            snarl.connect(
                OutPinId { node: ramp, output: 0 },
                InPinId { node: output, input: 1 },
            );
            // MaskR = Slope, MaskG = Height (snow), MaskB = Flow
            snarl.connect(
                OutPinId { node: slope, output: 0 },
                InPinId { node: output, input: 2 },
            );
            snarl.connect(
                OutPinId { node: height_mask, output: 0 },
                InPinId { node: output, input: 3 },
            );
            snarl.connect(
                OutPinId { node: erosion, output: 1 },
                InPinId { node: output, input: 4 },
            );

            GraphDoc {
                snarl,
                selected: Some(erosion),
                inspected: Some((output, 0)),
                preview_res: 512,
                build_res: 2048,
                extra_sheets: Vec::new(),
                active_sheet: 0,
                inspected_sheet: 0,
            }
        }
        PresetKind::ErodedCanyon => {
            let perlin = snarl.insert_node(
                pos2(20.0, 65.0),
                TerrainNode::Perlin {
                    scale: 2.5,
                    octaves: 5,
                    persistence: 0.52,
                    lacunarity: 2.05,
                    seed: 14,
                    offset: [0.3, 0.1],
                },
            );
            let terrace = snarl.insert_node(
                pos2(240.0, 65.0),
                TerrainNode::Terrace {
                    steps: 10,
                    sharpness: 0.78,
                    uniformity: 0.85,
                },
            );
            let warp = snarl.insert_node(
                pos2(460.0, 65.0),
                TerrainNode::Warp {
                    strength: 0.18,
                    frequency: 3.0,
                    octaves: 3,
                    seed: 21,
                },
            );
            let erosion = snarl.insert_node(
                pos2(680.0, 45.0),
                TerrainNode::HydraulicErosion {
                    iterations: 60,
                    rain_rate: 0.02,
                    sediment_capacity: 5.0,
                    erosion_rate: 0.42,
                    deposition_rate: 0.25,
                    evaporation: 0.02,
                    min_slope: 0.01,
                },
            );
            let curvature = snarl.insert_node(
                pos2(910.0, 195.0),
                TerrainNode::default_curvature_mask(),
            );
            let ramp = snarl.insert_node(
                pos2(910.0, 60.0),
                TerrainNode::ColorRamp {
                    stops: BiomePreset::DesertCanyon.stops(),
                },
            );
            let output = snarl.insert_node(pos2(1140.0, 65.0), TerrainNode::Output);

            snarl.connect(OutPinId { node: perlin, output: 0 }, InPinId { node: terrace, input: 0 });
            snarl.connect(OutPinId { node: terrace, output: 0 }, InPinId { node: warp, input: 0 });
            snarl.connect(OutPinId { node: warp, output: 0 }, InPinId { node: erosion, input: 0 });
            snarl.connect(OutPinId { node: erosion, output: 0 }, InPinId { node: curvature, input: 0 });
            snarl.connect(OutPinId { node: erosion, output: 0 }, InPinId { node: ramp, input: 0 });
            snarl.connect(OutPinId { node: erosion, output: 0 }, InPinId { node: output, input: 0 });
            snarl.connect(OutPinId { node: ramp, output: 0 }, InPinId { node: output, input: 1 });
            snarl.connect(OutPinId { node: curvature, output: 0 }, InPinId { node: output, input: 2 });
            snarl.connect(OutPinId { node: erosion, output: 1 }, InPinId { node: output, input: 3 });

            GraphDoc {
                snarl,
                selected: Some(terrace),
                inspected: Some((output, 0)),
                preview_res: 512,
                build_res: 2048,
                extra_sheets: Vec::new(),
                active_sheet: 0,
                inspected_sheet: 0,
            }
        }
        PresetKind::VolcanicCrater => {
            let crater = snarl.insert_node(
                pos2(20.0, 25.0),
                TerrainNode::default_crater(),
            );
            let voronoi = snarl.insert_node(
                pos2(20.0, 175.0),
                TerrainNode::default_voronoi(),
            );
            let combine = snarl.insert_node(
                pos2(240.0, 75.0),
                TerrainNode::Combine {
                    mode: CombineMode::Add,
                    ratio: 0.24,
                },
            );
            let thermal = snarl.insert_node(
                pos2(460.0, 55.0),
                TerrainNode::ThermalErosion {
                    iterations: 28,
                    talus_angle: 32.0,
                    strength: 0.55,
                },
            );
            let ramp = snarl.insert_node(
                pos2(700.0, 125.0),
                TerrainNode::ColorRamp {
                    stops: BiomePreset::Volcanic.stops(),
                },
            );
            let output = snarl.insert_node(pos2(940.0, 65.0), TerrainNode::Output);

            snarl.connect(OutPinId { node: crater, output: 0 }, InPinId { node: combine, input: 0 });
            snarl.connect(OutPinId { node: voronoi, output: 0 }, InPinId { node: combine, input: 1 });
            snarl.connect(OutPinId { node: combine, output: 0 }, InPinId { node: thermal, input: 0 });
            snarl.connect(OutPinId { node: thermal, output: 0 }, InPinId { node: ramp, input: 0 });
            snarl.connect(OutPinId { node: thermal, output: 0 }, InPinId { node: output, input: 0 });
            snarl.connect(OutPinId { node: ramp, output: 0 }, InPinId { node: output, input: 1 });
            snarl.connect(OutPinId { node: thermal, output: 1 }, InPinId { node: output, input: 2 });

            GraphDoc {
                snarl,
                selected: Some(crater),
                inspected: Some((output, 0)),
                preview_res: 512,
                build_res: 2048,
                extra_sheets: Vec::new(),
                active_sheet: 0,
                inspected_sheet: 0,
            }
        }
    }
}
