use eframe::egui::pos2;
use egui_snarl::{InPinId, OutPinId, Snarl};

use super::node::{BiomePreset, CombineMode, FalloffShape, SplineKind, TerrainNode};
use super::GraphDoc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresetKind {
    AlpinePeaks,
    ErodedCanyon,
    VolcanicCrater,
    RiverDelta,
    Archipelago,
    ImpactCrater,
    OpenWorldRoadTown,
}

impl PresetKind {
    pub fn all() -> &'static [Self] {
        &[
            Self::AlpinePeaks,
            Self::ErodedCanyon,
            Self::VolcanicCrater,
            Self::RiverDelta,
            Self::Archipelago,
            Self::ImpactCrater,
            Self::OpenWorldRoadTown,
        ]
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AlpinePeaks => "Alpine Peaks",
            Self::ErodedCanyon => "Eroded Canyon",
            Self::VolcanicCrater => "Volcanic Crater",
            Self::RiverDelta => "River Delta",
            Self::Archipelago => "Archipelago",
            Self::ImpactCrater => "Impact Crater",
            Self::OpenWorldRoadTown => "Open-World Road & Town",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::AlpinePeaks => "Steep alpine massif with ridged crests and hydraulic gullies",
            Self::ErodedCanyon => "Terraced sandstone strata warped and carved by flash-flood runoff",
            Self::VolcanicCrater => "Caldera cone blended with Voronoi fracture and thermal talus",
            Self::RiverDelta => "Sloped alluvial basin fed into branched drainage rivers & lakes",
            Self::Archipelago => "Multi-island sea basin sculpted with warped edge falloff",
            Self::ImpactCrater => "Double-basin meteorite impact with radial ejecta breakup",
            Self::OpenWorldRoadTown => "Playable highland valley with graded spline road and river pass",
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
                    smoothness: 0.15,
                },
            );
            let warp = snarl.insert_node(
                pos2(450.0, 75.0),
                TerrainNode::Warp {
                    strength: 0.11,
                    frequency: 2.8,
                    octaves: 3,
                    seed: 101,
                    passes: 1,
                    direction_deg: 0.0,
                    directional_bias: 0.0,
                    curl_mode: false,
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
                    downcutting: 1.25,
                    lateral_erosion: 0.3,
                    rock_softness: 0.6,
                    suspended_ratio: 0.45,
                    strata_strength: 0.0,
                    strata_freq: 12.0,
                    strata_tilt_deg: 8.0,
                    preset: crate::graph::node::ErosionPreset::Alpine,
                },
            );
            let thermal = snarl.insert_node(
                pos2(890.0, 35.0),
                TerrainNode::ThermalErosion {
                    iterations: 16,
                    talus_angle: 35.0,
                    strength: 0.35,
                    hardness_repose_boost: 25.0,
                    strata_strength: 0.0,
                    strata_freq: 12.0,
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
                world_bounds: crate::core::WorldBounds::default(),
                world_seed: crate::core::DEFAULT_WORLD_SEED,
                node_flags: std::collections::BTreeMap::new(),
                compare_node: None,
                backdrops: Vec::new(),
                meta: Default::default(),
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
                    passes: 1,
                    direction_deg: 0.0,
                    directional_bias: 0.0,
                    curl_mode: false,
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
                    downcutting: 1.65,
                    lateral_erosion: 0.22,
                    rock_softness: 0.7,
                    suspended_ratio: 0.4,
                    strata_strength: 0.55,
                    strata_freq: 14.0,
                    strata_tilt_deg: 6.0,
                    preset: crate::graph::node::ErosionPreset::Canyon,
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
                world_bounds: crate::core::WorldBounds::default(),
                world_seed: crate::core::DEFAULT_WORLD_SEED,
                node_flags: std::collections::BTreeMap::new(),
                compare_node: None,
                backdrops: Vec::new(),
                meta: Default::default(),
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
                    smoothness: 0.15,
                },
            );
            let thermal = snarl.insert_node(
                pos2(460.0, 55.0),
                TerrainNode::ThermalErosion {
                    iterations: 28,
                    talus_angle: 32.0,
                    strength: 0.55,
                    hardness_repose_boost: 25.0,
                    strata_strength: 0.0,
                    strata_freq: 12.0,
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
                world_bounds: crate::core::WorldBounds::default(),
                world_seed: crate::core::DEFAULT_WORLD_SEED,
                node_flags: std::collections::BTreeMap::new(),
                compare_node: None,
                backdrops: Vec::new(),
                meta: Default::default(),
            }
        }
        PresetKind::RiverDelta => {
            let grad = snarl.insert_node(pos2(20.0, 40.0), TerrainNode::Gradient {
                kind: super::node::GradientKind::Linear,
                angle: 25.0,
                falloff: 1.1,
                invert: false,
            });
            let perlin = snarl.insert_node(pos2(20.0, 175.0), TerrainNode::default_perlin());
            let combine = snarl.insert_node(pos2(230.0, 75.0), TerrainNode::Combine {
                mode: CombineMode::Add,
                ratio: 0.35,
                smoothness: 0.15,
            });
            let rivers = snarl.insert_node(pos2(450.0, 55.0), TerrainNode::default_rivers_lakes());
            let ramp = snarl.insert_node(pos2(690.0, 125.0), TerrainNode::ColorRamp {
                stops: BiomePreset::Coastal.stops(),
            });
            let output = snarl.insert_node(pos2(930.0, 65.0), TerrainNode::Output);

            snarl.connect(OutPinId { node: grad, output: 0 }, InPinId { node: combine, input: 0 });
            snarl.connect(OutPinId { node: perlin, output: 0 }, InPinId { node: combine, input: 1 });
            snarl.connect(OutPinId { node: combine, output: 0 }, InPinId { node: rivers, input: 0 });
            snarl.connect(OutPinId { node: rivers, output: 0 }, InPinId { node: ramp, input: 0 });
            snarl.connect(OutPinId { node: rivers, output: 0 }, InPinId { node: output, input: 0 });
            snarl.connect(OutPinId { node: ramp, output: 0 }, InPinId { node: output, input: 1 });
            snarl.connect(OutPinId { node: rivers, output: 1 }, InPinId { node: output, input: 2 });

            GraphDoc {
                snarl,
                selected: Some(rivers),
                inspected: Some((output, 0)),
                preview_res: 512,
                build_res: 2048,
                extra_sheets: Vec::new(),
                active_sheet: 0,
                inspected_sheet: 0,
                world_bounds: crate::core::WorldBounds::default(),
                world_seed: crate::core::DEFAULT_WORLD_SEED,
                node_flags: std::collections::BTreeMap::new(),
                compare_node: None,
                backdrops: Vec::new(),
                meta: Default::default(),
            }
        }
        PresetKind::Archipelago => {
            let base = snarl.insert_node(pos2(20.0, 50.0), TerrainNode::Perlin {
                scale: 3.4,
                octaves: 6,
                persistence: 0.54,
                lacunarity: 2.05,
                seed: 67,
                offset: [0.4, -0.2],
            });
            let edge = snarl.insert_node(pos2(230.0, 50.0), TerrainNode::EdgeFalloff {
                shape: FalloffShape::NoiseWarped,
                width: 0.24,
                power: 1.4,
                seed: 12,
            });
            let coastal_blur = snarl.insert_node(pos2(450.0, 50.0), TerrainNode::default_blur());
            let ramp = snarl.insert_node(pos2(680.0, 120.0), TerrainNode::ColorRamp {
                stops: BiomePreset::Coastal.stops(),
            });
            let output = snarl.insert_node(pos2(910.0, 65.0), TerrainNode::Output);

            snarl.connect(OutPinId { node: base, output: 0 }, InPinId { node: edge, input: 0 });
            snarl.connect(OutPinId { node: edge, output: 0 }, InPinId { node: coastal_blur, input: 0 });
            snarl.connect(OutPinId { node: coastal_blur, output: 0 }, InPinId { node: ramp, input: 0 });
            snarl.connect(OutPinId { node: coastal_blur, output: 0 }, InPinId { node: output, input: 0 });
            snarl.connect(OutPinId { node: ramp, output: 0 }, InPinId { node: output, input: 1 });

            GraphDoc {
                snarl,
                selected: Some(edge),
                inspected: Some((output, 0)),
                preview_res: 512,
                build_res: 2048,
                extra_sheets: Vec::new(),
                active_sheet: 0,
                inspected_sheet: 0,
                world_bounds: crate::core::WorldBounds::default(),
                world_seed: crate::core::DEFAULT_WORLD_SEED,
                node_flags: std::collections::BTreeMap::new(),
                compare_node: None,
                backdrops: Vec::new(),
                meta: Default::default(),
            }
        }
        PresetKind::ImpactCrater => {
            let main_crater = snarl.insert_node(pos2(20.0, 35.0), TerrainNode::Crater {
                radius: 0.42,
                rim_height: 0.85,
                rim_width: 0.12,
                floor_depth: 0.42,
                breakup: 0.55,
                seed: 204,
            });
            let ridged = snarl.insert_node(pos2(20.0, 185.0), TerrainNode::default_ridged());
            let combine = snarl.insert_node(pos2(240.0, 75.0), TerrainNode::Combine {
                mode: CombineMode::Add,
                ratio: 0.18,
                smoothness: 0.15,
            });
            let ramp = snarl.insert_node(pos2(480.0, 130.0), TerrainNode::ColorRamp {
                stops: BiomePreset::Volcanic.stops(),
            });
            let output = snarl.insert_node(pos2(720.0, 65.0), TerrainNode::Output);

            snarl.connect(OutPinId { node: main_crater, output: 0 }, InPinId { node: combine, input: 0 });
            snarl.connect(OutPinId { node: ridged, output: 0 }, InPinId { node: combine, input: 1 });
            snarl.connect(OutPinId { node: combine, output: 0 }, InPinId { node: ramp, input: 0 });
            snarl.connect(OutPinId { node: combine, output: 0 }, InPinId { node: output, input: 0 });
            snarl.connect(OutPinId { node: ramp, output: 0 }, InPinId { node: output, input: 1 });

            GraphDoc {
                snarl,
                selected: Some(main_crater),
                inspected: Some((output, 0)),
                preview_res: 512,
                build_res: 2048,
                extra_sheets: Vec::new(),
                active_sheet: 0,
                inspected_sheet: 0,
                world_bounds: crate::core::WorldBounds::default(),
                world_seed: crate::core::DEFAULT_WORLD_SEED,
                node_flags: std::collections::BTreeMap::new(),
                compare_node: None,
                backdrops: Vec::new(),
                meta: Default::default(),
            }
        }
        PresetKind::OpenWorldRoadTown => {
            let hills = snarl.insert_node(pos2(20.0, 50.0), TerrainNode::Perlin {
                scale: 2.2,
                octaves: 5,
                persistence: 0.48,
                lacunarity: 2.0,
                seed: 88,
                offset: [0.0, 0.0],
            });
            let plateau = snarl.insert_node(pos2(220.0, 50.0), TerrainNode::Spline {
                kind: SplineKind::Road,
                points: vec![[0.10, 0.48], [0.35, 0.50], [0.65, 0.49], [0.90, 0.52]],
                width: 0.045,
                falloff: 0.08,
                depth: 0.0,
                smoothness: 12,
                curve_mode: crate::graph::node::SplineCurveMode::CatmullRom,
                closed: false,
                max_grade_deg: 12.0,
                banking_deg: 6.0,
                bank_slope: 1.2,
                floodplain_width: 0.02,
                shoulder_noise: 0.25,
                point_attrs: Vec::new(),
            });
            let ramp = snarl.insert_node(pos2(450.0, 120.0), TerrainNode::ColorRamp {
                stops: BiomePreset::Alpine.stops(),
            });
            let output = snarl.insert_node(pos2(680.0, 65.0), TerrainNode::Output);

            snarl.connect(OutPinId { node: hills, output: 0 }, InPinId { node: plateau, input: 0 });
            snarl.connect(OutPinId { node: plateau, output: 0 }, InPinId { node: ramp, input: 0 });
            snarl.connect(OutPinId { node: plateau, output: 0 }, InPinId { node: output, input: 0 });
            snarl.connect(OutPinId { node: ramp, output: 0 }, InPinId { node: output, input: 1 });
            snarl.connect(OutPinId { node: plateau, output: 1 }, InPinId { node: output, input: 2 });

            GraphDoc {
                snarl,
                selected: Some(plateau),
                inspected: Some((output, 0)),
                preview_res: 512,
                build_res: 2048,
                extra_sheets: Vec::new(),
                active_sheet: 0,
                inspected_sheet: 0,
                world_bounds: crate::core::WorldBounds::default(),
                world_seed: crate::core::DEFAULT_WORLD_SEED,
                node_flags: std::collections::BTreeMap::new(),
                compare_node: None,
                backdrops: Vec::new(),
                meta: Default::default(),
            }
        }
    }
}
