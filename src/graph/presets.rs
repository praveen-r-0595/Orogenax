use eframe::egui::pos2;
use egui_snarl::{InPinId, NodeId, OutPinId, Snarl};

use super::node::{
    ApertureMode, BiomePreset, CombineMode, DenoiseMode, ErosionPreset, FalloffShape, FractalMode,
    GeoPrimitiveKind, GradientKind, NoiseBasis, SatMapPreset, SeamlessMode, ShaperMode,
    SlopeBlurMode, SplineCurveMode, SplineKind, TerrainNode,
};
use super::GraphDoc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PresetCategory {
    MountainsAlpine,
    CanyonsDeserts,
    VolcanicSciFi,
    CoastalRivers,
    BiomesGameWorlds,
    StudioTechniques,
}

impl PresetCategory {
    pub const ALL: &'static [Self] = &[
        Self::MountainsAlpine,
        Self::CanyonsDeserts,
        Self::VolcanicSciFi,
        Self::CoastalRivers,
        Self::BiomesGameWorlds,
        Self::StudioTechniques,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MountainsAlpine => "Mountains & Alpine",
            Self::CanyonsDeserts => "Canyons & Deserts",
            Self::VolcanicSciFi => "Volcanic & Sci-Fi",
            Self::CoastalRivers => "Coastal & Rivers",
            Self::BiomesGameWorlds => "Biomes & Game Worlds",
            Self::StudioTechniques => "Studio & Techniques",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PresetKind {
    // Mountains & Alpine (5)
    AlpinePeaks,
    GlacialFjord,
    TectonicFoldRange,
    NordicHighlands,
    SnowyMatterhorn,
    // Canyons & Deserts (5)
    ErodedCanyon,
    RedRockMesas,
    SaharaDuneSea,
    PaintedBadlands,
    FracturedBasaltGorge,
    // Volcanic & Sci-Fi (4)
    VolcanicCrater,
    ImpactCrater,
    MartianCraterHighlands,
    StratovolcanoCaldera,
    // Coastal & Rivers (4)
    RiverDelta,
    Archipelago,
    SeaCliffsAndCove,
    BraidedEstuary,
    // Biomes & Game Worlds (4)
    OpenWorldRoadTown,
    FortressPlateau,
    TropicalRainforestBasin,
    AlpineForestScatter,
    // Studio & Techniques (2)
    TileableRockyStamp,
    DetailTransposeStudy,
}

impl PresetKind {
    pub fn all() -> &'static [Self] {
        &[
            Self::AlpinePeaks,
            Self::GlacialFjord,
            Self::TectonicFoldRange,
            Self::NordicHighlands,
            Self::SnowyMatterhorn,
            Self::ErodedCanyon,
            Self::RedRockMesas,
            Self::SaharaDuneSea,
            Self::PaintedBadlands,
            Self::FracturedBasaltGorge,
            Self::VolcanicCrater,
            Self::ImpactCrater,
            Self::MartianCraterHighlands,
            Self::StratovolcanoCaldera,
            Self::RiverDelta,
            Self::Archipelago,
            Self::SeaCliffsAndCove,
            Self::BraidedEstuary,
            Self::OpenWorldRoadTown,
            Self::FortressPlateau,
            Self::TropicalRainforestBasin,
            Self::AlpineForestScatter,
            Self::TileableRockyStamp,
            Self::DetailTransposeStudy,
        ]
    }

    pub fn category(self) -> PresetCategory {
        match self {
            Self::AlpinePeaks
            | Self::GlacialFjord
            | Self::TectonicFoldRange
            | Self::NordicHighlands
            | Self::SnowyMatterhorn => PresetCategory::MountainsAlpine,

            Self::ErodedCanyon
            | Self::RedRockMesas
            | Self::SaharaDuneSea
            | Self::PaintedBadlands
            | Self::FracturedBasaltGorge => PresetCategory::CanyonsDeserts,

            Self::VolcanicCrater
            | Self::ImpactCrater
            | Self::MartianCraterHighlands
            | Self::StratovolcanoCaldera => PresetCategory::VolcanicSciFi,

            Self::RiverDelta
            | Self::Archipelago
            | Self::SeaCliffsAndCove
            | Self::BraidedEstuary => PresetCategory::CoastalRivers,

            Self::OpenWorldRoadTown
            | Self::FortressPlateau
            | Self::TropicalRainforestBasin
            | Self::AlpineForestScatter => PresetCategory::BiomesGameWorlds,

            Self::TileableRockyStamp | Self::DetailTransposeStudy => {
                PresetCategory::StudioTechniques
            }
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AlpinePeaks => "Alpine Peaks",
            Self::GlacialFjord => "Glacial Fjord",
            Self::TectonicFoldRange => "Tectonic Fold Range",
            Self::NordicHighlands => "Nordic Highlands",
            Self::SnowyMatterhorn => "Snowy Matterhorn",
            Self::ErodedCanyon => "Eroded Canyon",
            Self::RedRockMesas => "Red Rock Mesas",
            Self::SaharaDuneSea => "Sahara Dune Sea",
            Self::PaintedBadlands => "Painted Badlands",
            Self::FracturedBasaltGorge => "Fractured Basalt Gorge",
            Self::VolcanicCrater => "Volcanic Crater",
            Self::ImpactCrater => "Impact Crater",
            Self::MartianCraterHighlands => "Martian Crater Highlands",
            Self::StratovolcanoCaldera => "Stratovolcano Caldera",
            Self::RiverDelta => "River Delta",
            Self::Archipelago => "Archipelago",
            Self::SeaCliffsAndCove => "Sea Cliffs & Cove",
            Self::BraidedEstuary => "Braided Estuary",
            Self::OpenWorldRoadTown => "Open-World Road & Town",
            Self::FortressPlateau => "Fortress Plateau",
            Self::TropicalRainforestBasin => "Tropical Rainforest Basin",
            Self::AlpineForestScatter => "Alpine Forest Scatter",
            Self::TileableRockyStamp => "Tileable Rocky Stamp",
            Self::DetailTransposeStudy => "Detail Transpose Study",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::AlpinePeaks => "Steep alpine massif with ridged crests and hydraulic gullies",
            Self::GlacialFjord => "Carved U-shaped glacial valley with flowing ice, snowfield, and sunlit masks",
            Self::TectonicFoldRange => "Colliding continental plates folded by faults, outcrops, and alpine erosion",
            Self::NordicHighlands => "Swiss-noise domes weathered with crumbling cliffs, alluvium, stones, and dusting",
            Self::SnowyMatterhorn => "Sharp concave summit horn sculpted by downhill slope blur and arctic palette",
            Self::ErodedCanyon => "Terraced sandstone strata warped and carved by flash-flood runoff",
            Self::RedRockMesas => "Desert flat-top mesas with fluted sandstone, fractal terraces, and talus basins",
            Self::SaharaDuneSea => "Asymmetric wind-blown dune ridges layered with Gabor ripples and soft dust",
            Self::PaintedBadlands => "Arid stratified ridges incised by stream power and advected mineral color",
            Self::FracturedBasaltGorge => "Sheared volcanic canyon walls with Voronoi rock cracks and river bed",
            Self::VolcanicCrater => "Caldera cone blended with Voronoi fracture and thermal talus",
            Self::ImpactCrater => "Double-basin meteorite impact with radial ejecta breakup",
            Self::MartianCraterHighlands => "Multi-scale crater field dusted by Martian winds with raymarched sun mask",
            Self::StratovolcanoCaldera => "Swirled volcanic cone with fractured ribs, canyon erosion, and crumbling scree",
            Self::RiverDelta => "Sloped alluvial basin fed into branched drainage rivers & lakes",
            Self::Archipelago => "Multi-island sea basin sculpted with warped edge falloff",
            Self::SeaCliffsAndCove => "Stratified island mass carved by wave-cut coastal erosion and shore boulders",
            Self::BraidedEstuary => "Low-gradient basin shaped by alluvium and multi-strand braided river channels",
            Self::OpenWorldRoadTown => "Playable highland valley with graded spline road and river pass",
            Self::FortressPlateau => "Defensive mesa citadel pad flattened via PoiZone with climbing spline road",
            Self::TropicalRainforestBasin => "Hybrid-noise river basin driving Whittaker biomes and weathered canopy albedo",
            Self::AlpineForestScatter => "Eroded alpine valley populated with Poisson-disk trees and slope boulders",
            Self::TileableRockyStamp => "Seamless 4-way tileable rock formation combining outcrops, stones, and denoise",
            Self::DetailTransposeStudy => "Transfers fractured sandstone micro-detail onto a smooth domed mountain form",
        }
    }

    pub fn highlights(self) -> &'static str {
        match self {
            Self::AlpinePeaks => "Mountain · HydraulicErosion · ThermalErosion · ColorRamp",
            Self::GlacialFjord => "GlacialValley · StreamPower · Glacier · Snowfield · SatMap",
            Self::TectonicFoldRange => "TectonicPlates · MultiCombine · Fault · Outcrops · Weathering",
            Self::NordicHighlands => "Swiss Noise · Shaper · Crumble · Alluvium · Stones · SatMap",
            Self::SnowyMatterhorn => "Shaper · SlopeBlur · Outcrops · Snowfield · FlowMap · HSL",
            Self::ErodedCanyon => "Terrace · Warp · HydraulicErosion · CurvatureMask",
            Self::RedRockMesas => "Mesa · Sandstone · FractalTerraces · Crumble · SatMap",
            Self::SaharaDuneSea => "SandDunes · Gabor Noise · WindErosion · Dusting · HSL",
            Self::PaintedBadlands => "Badlands · Stratify · StreamPower · ColorErosion · Weathering",
            Self::FracturedBasaltGorge => "Canyon · Fracture · Shear · Outcrops · RiversLakes",
            Self::VolcanicCrater => "Crater · Voronoi · ThermalErosion · ColorRamp",
            Self::ImpactCrater => "Crater · Ridged · Combine · ColorRamp",
            Self::MartianCraterHighlands => "CraterField · WindErosion · Dusting · SatMap · Sunlight",
            Self::StratovolcanoCaldera => "Volcano · Swirl · Fracture · HydraulicErosion · Crumble",
            Self::RiverDelta => "Gradient · Perlin · RiversLakes · ColorRamp",
            Self::Archipelago => "Perlin · EdgeFalloff · Blur · ColorRamp",
            Self::SeaCliffsAndCove => "Island · Stratify · CoastalErosion · Stones · Weathering",
            Self::BraidedEstuary => "Alluvium · Anastomosis · RiversLakes · SatMap · Weathering",
            Self::OpenWorldRoadTown => "Perlin · Spline Road · ColorRamp",
            Self::FortressPlateau => "Mesa · HydraulicErosion · PoiZone · Spline Road · SatMap",
            Self::TropicalRainforestBasin => "Hybrid Noise · RiversLakes · BiomeComposer · Weathering",
            Self::AlpineForestScatter => "HydraulicErosion · Alluvium · AssetScatter · DebrisScatter",
            Self::TileableRockyStamp => "MultiCombine · Outcrops · SlopeBlur · Denoise · Seamless",
            Self::DetailTransposeStudy => "Shaper · Sandstone · Fracture · Transpose · Aperture",
        }
    }
}

fn conn(snarl: &mut Snarl<TerrainNode>, from: NodeId, fo: usize, to: NodeId, ti: usize) {
    snarl.connect(
        OutPinId { node: from, output: fo },
        InPinId { node: to, input: ti },
    );
}

fn make_doc(snarl: Snarl<TerrainNode>, selected: NodeId, output: NodeId) -> GraphDoc {
    GraphDoc {
        snarl,
        selected: Some(selected),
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
                    preset: ErosionPreset::Alpine,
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

            conn(&mut snarl, mountain, 0, combine, 0);
            conn(&mut snarl, ridged, 0, combine, 1);
            conn(&mut snarl, combine, 0, warp, 0);
            conn(&mut snarl, warp, 0, erosion, 0);
            conn(&mut snarl, erosion, 0, thermal, 0);
            conn(&mut snarl, thermal, 0, slope, 0);
            conn(&mut snarl, thermal, 0, height_mask, 0);
            conn(&mut snarl, thermal, 0, ramp, 0);
            conn(&mut snarl, thermal, 0, output, 0);
            conn(&mut snarl, ramp, 0, output, 1);
            conn(&mut snarl, slope, 0, output, 2);
            conn(&mut snarl, height_mask, 0, output, 3);
            conn(&mut snarl, erosion, 1, output, 4);

            make_doc(snarl, erosion, output)
        }
        PresetKind::GlacialFjord => {
            let valley = snarl.insert_node(
                pos2(20.0, 40.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::GlacialValley),
            );
            let ridged = snarl.insert_node(pos2(20.0, 200.0), TerrainNode::default_ridged());
            let combine = snarl.insert_node(
                pos2(230.0, 80.0),
                TerrainNode::Combine {
                    mode: CombineMode::Add,
                    ratio: 0.35,
                    smoothness: 0.15,
                },
            );
            let sp = snarl.insert_node(pos2(440.0, 60.0), TerrainNode::default_stream_power_erosion());
            let glacier = snarl.insert_node(pos2(660.0, 60.0), TerrainNode::default_glacier());
            let snow = snarl.insert_node(pos2(880.0, 60.0), TerrainNode::default_snowfield());
            let tb = snarl.insert_node(pos2(1090.0, 140.0), TerrainNode::default_texture_base());
            let sun = snarl.insert_node(pos2(1090.0, 260.0), TerrainNode::default_sunlight());
            let peaks = snarl.insert_node(pos2(1090.0, 360.0), TerrainNode::default_peaks());
            let sat = snarl.insert_node(
                pos2(1300.0, 140.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Glacial,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.5,
                    jitter: 0.06,
                    reverse: false,
                    seed: 112,
                },
            );
            let wth = snarl.insert_node(pos2(1510.0, 140.0), TerrainNode::default_weathering());
            let output = snarl.insert_node(pos2(1730.0, 75.0), TerrainNode::Output);

            conn(&mut snarl, valley, 0, combine, 0);
            conn(&mut snarl, ridged, 0, combine, 1);
            conn(&mut snarl, combine, 0, sp, 0);
            conn(&mut snarl, sp, 0, glacier, 0);
            conn(&mut snarl, glacier, 0, snow, 0);
            conn(&mut snarl, snow, 0, tb, 0);
            conn(&mut snarl, snow, 0, sun, 0);
            conn(&mut snarl, snow, 0, peaks, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, wth, 0);
            conn(&mut snarl, snow, 0, wth, 1);
            conn(&mut snarl, sp, 1, wth, 2);
            conn(&mut snarl, snow, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, glacier, 1, output, 2);
            conn(&mut snarl, snow, 1, output, 3);
            conn(&mut snarl, peaks, 0, output, 4);
            conn(&mut snarl, sun, 0, output, 5);

            make_doc(snarl, glacier, output)
        }
        PresetKind::TectonicFoldRange => {
            let tec = snarl.insert_node(pos2(20.0, 20.0), TerrainNode::default_tectonic_plates());
            let fold = snarl.insert_node(
                pos2(20.0, 160.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::FoldedRidges),
            );
            let ridged = snarl.insert_node(pos2(20.0, 300.0), TerrainNode::default_ridged());
            let mc = snarl.insert_node(
                pos2(240.0, 110.0),
                TerrainNode::MultiCombine {
                    mode: CombineMode::Average,
                    ratio: 1.0,
                    smoothness: 0.15,
                    equal_weight: true,
                },
            );
            let fault = snarl.insert_node(pos2(460.0, 100.0), TerrainNode::default_fault());
            let outcrops = snarl.insert_node(pos2(680.0, 100.0), TerrainNode::default_outcrops());
            let hyd = snarl.insert_node(
                pos2(900.0, 70.0),
                TerrainNode::HydraulicErosion {
                    iterations: 36,
                    rain_rate: 0.018,
                    sediment_capacity: 3.8,
                    erosion_rate: 0.42,
                    deposition_rate: 0.28,
                    evaporation: 0.022,
                    min_slope: 0.01,
                    downcutting: 1.25,
                    lateral_erosion: 0.30,
                    rock_softness: 0.62,
                    suspended_ratio: 0.42,
                    strata_strength: 0.2,
                    strata_freq: 14.0,
                    strata_tilt_deg: 10.0,
                    preset: ErosionPreset::Alpine,
                },
            );
            let tb = snarl.insert_node(pos2(1120.0, 150.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(pos2(1330.0, 150.0), TerrainNode::default_sat_map());
            let wth = snarl.insert_node(pos2(1540.0, 150.0), TerrainNode::default_weathering());
            let output = snarl.insert_node(pos2(1760.0, 80.0), TerrainNode::Output);

            conn(&mut snarl, tec, 0, mc, 0);
            conn(&mut snarl, fold, 0, mc, 1);
            conn(&mut snarl, ridged, 0, mc, 2);
            conn(&mut snarl, mc, 0, fault, 0);
            conn(&mut snarl, fault, 0, outcrops, 0);
            conn(&mut snarl, outcrops, 0, hyd, 0);
            conn(&mut snarl, hyd, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, wth, 0);
            conn(&mut snarl, hyd, 0, wth, 1);
            conn(&mut snarl, hyd, 1, wth, 2);
            conn(&mut snarl, hyd, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, outcrops, 1, output, 2);
            conn(&mut snarl, fault, 1, output, 3);
            conn(&mut snarl, hyd, 1, output, 4);

            make_doc(snarl, fault, output)
        }
        PresetKind::NordicHighlands => {
            let noise = snarl.insert_node(
                pos2(20.0, 60.0),
                TerrainNode::Noise {
                    basis: NoiseBasis::Simplex,
                    fractal: FractalMode::Swiss,
                    scale_m: 1100.0,
                    octaves: 6,
                    persistence: 0.52,
                    lacunarity: 2.05,
                    anisotropy: 1.0,
                    rotation_deg: 20.0,
                    offset: [0.2, 0.1],
                    seed: 311,
                },
            );
            let shaper = snarl.insert_node(
                pos2(230.0, 60.0),
                TerrainNode::Shaper {
                    mode: ShaperMode::ConvexDomes,
                    strength: 0.55,
                    exponent: 1.45,
                    midpoint: 0.5,
                },
            );
            let crumble = snarl.insert_node(pos2(440.0, 60.0), TerrainNode::default_crumble());
            let alluvium = snarl.insert_node(pos2(660.0, 60.0), TerrainNode::default_alluvium());
            let dusting = snarl.insert_node(pos2(880.0, 60.0), TerrainNode::default_dusting());
            let stones = snarl.insert_node(pos2(1100.0, 60.0), TerrainNode::default_stones());
            let tb = snarl.insert_node(pos2(1310.0, 140.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(1520.0, 140.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Tundra,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.48,
                    jitter: 0.08,
                    reverse: false,
                    seed: 444,
                },
            );
            let wth = snarl.insert_node(pos2(1730.0, 140.0), TerrainNode::default_weathering());
            let output = snarl.insert_node(pos2(1950.0, 70.0), TerrainNode::Output);

            conn(&mut snarl, noise, 0, shaper, 0);
            conn(&mut snarl, shaper, 0, crumble, 0);
            conn(&mut snarl, crumble, 0, alluvium, 0);
            conn(&mut snarl, alluvium, 0, dusting, 0);
            conn(&mut snarl, dusting, 0, stones, 0);
            conn(&mut snarl, stones, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, wth, 0);
            conn(&mut snarl, stones, 0, wth, 1);
            conn(&mut snarl, stones, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, crumble, 1, output, 2);
            conn(&mut snarl, alluvium, 1, output, 3);
            conn(&mut snarl, stones, 1, output, 4);

            make_doc(snarl, crumble, output)
        }
        PresetKind::SnowyMatterhorn => {
            let mtn = snarl.insert_node(pos2(20.0, 30.0), TerrainNode::default_mountain());
            let range = snarl.insert_node(
                pos2(20.0, 180.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::MountainRange),
            );
            let combine = snarl.insert_node(
                pos2(230.0, 80.0),
                TerrainNode::Combine {
                    mode: CombineMode::SmoothMax,
                    ratio: 0.65,
                    smoothness: 0.16,
                },
            );
            let shaper = snarl.insert_node(
                pos2(440.0, 80.0),
                TerrainNode::Shaper {
                    mode: ShaperMode::ConcavePeaks,
                    strength: 0.72,
                    exponent: 1.75,
                    midpoint: 0.5,
                },
            );
            let sblur = snarl.insert_node(
                pos2(650.0, 80.0),
                TerrainNode::SlopeBlur {
                    mode: SlopeBlurMode::Downhill,
                    samples: 8,
                    radius: 7.0,
                    strength: 0.6,
                    slope_scale: 1.3,
                },
            );
            let outcrops = snarl.insert_node(pos2(860.0, 80.0), TerrainNode::default_outcrops());
            let snow = snarl.insert_node(pos2(1070.0, 80.0), TerrainNode::default_snowfield());
            let fm = snarl.insert_node(pos2(1280.0, 220.0), TerrainNode::default_flow_map());
            let tb = snarl.insert_node(pos2(1280.0, 120.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(1490.0, 120.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Arctic,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.5,
                    jitter: 0.06,
                    reverse: false,
                    seed: 551,
                },
            );
            let hsl = snarl.insert_node(
                pos2(1700.0, 120.0),
                TerrainNode::HSL {
                    hue_deg: -6.0,
                    saturation: 1.15,
                    lightness: 0.03,
                    contrast: 1.12,
                    gamma: 1.0,
                    tint: [0.92, 0.96, 1.0],
                    tint_strength: 0.1,
                },
            );
            let output = snarl.insert_node(pos2(1910.0, 75.0), TerrainNode::Output);

            conn(&mut snarl, mtn, 0, combine, 0);
            conn(&mut snarl, range, 0, combine, 1);
            conn(&mut snarl, combine, 0, shaper, 0);
            conn(&mut snarl, shaper, 0, sblur, 0);
            conn(&mut snarl, sblur, 0, outcrops, 0);
            conn(&mut snarl, outcrops, 0, snow, 0);
            conn(&mut snarl, snow, 0, tb, 0);
            conn(&mut snarl, snow, 0, fm, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, hsl, 0);
            conn(&mut snarl, snow, 0, output, 0);
            conn(&mut snarl, hsl, 0, output, 1);
            conn(&mut snarl, snow, 1, output, 2);
            conn(&mut snarl, fm, 0, output, 3);
            conn(&mut snarl, outcrops, 1, output, 4);

            make_doc(snarl, sblur, output)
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
                    preset: ErosionPreset::Canyon,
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

            conn(&mut snarl, perlin, 0, terrace, 0);
            conn(&mut snarl, terrace, 0, warp, 0);
            conn(&mut snarl, warp, 0, erosion, 0);
            conn(&mut snarl, erosion, 0, curvature, 0);
            conn(&mut snarl, erosion, 0, ramp, 0);
            conn(&mut snarl, erosion, 0, output, 0);
            conn(&mut snarl, ramp, 0, output, 1);
            conn(&mut snarl, curvature, 0, output, 2);
            conn(&mut snarl, erosion, 1, output, 3);

            make_doc(snarl, terrace, output)
        }
        PresetKind::RedRockMesas => {
            let mesa = snarl.insert_node(
                pos2(20.0, 30.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::Mesa),
            );
            let perlin = snarl.insert_node(pos2(20.0, 180.0), TerrainNode::default_perlin());
            let combine = snarl.insert_node(
                pos2(230.0, 80.0),
                TerrainNode::Combine {
                    mode: CombineMode::Add,
                    ratio: 0.25,
                    smoothness: 0.15,
                },
            );
            let sandstone = snarl.insert_node(pos2(440.0, 80.0), TerrainNode::default_sandstone());
            let fterr = snarl.insert_node(pos2(660.0, 80.0), TerrainNode::default_fractal_terraces());
            let crumble = snarl.insert_node(pos2(880.0, 80.0), TerrainNode::default_crumble());
            let alluvium = snarl.insert_node(pos2(1100.0, 80.0), TerrainNode::default_alluvium());
            let tb = snarl.insert_node(pos2(1310.0, 150.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(1520.0, 150.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Canyon,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.5,
                    jitter: 0.06,
                    reverse: false,
                    seed: 604,
                },
            );
            let wth = snarl.insert_node(
                pos2(1730.0, 150.0),
                TerrainNode::Weathering {
                    grime_strength: 0.42,
                    moss_strength: 0.0,
                    dust_strength: 0.35,
                    streak_strength: 0.25,
                    slope_max_deg: 28.0,
                    grime_color: [0.22, 0.12, 0.09],
                    moss_color: [0.24, 0.32, 0.16],
                    dust_color: [0.80, 0.58, 0.40],
                },
            );
            let output = snarl.insert_node(pos2(1950.0, 80.0), TerrainNode::Output);

            conn(&mut snarl, mesa, 0, combine, 0);
            conn(&mut snarl, perlin, 0, combine, 1);
            conn(&mut snarl, combine, 0, sandstone, 0);
            conn(&mut snarl, sandstone, 0, fterr, 0);
            conn(&mut snarl, fterr, 0, crumble, 0);
            conn(&mut snarl, crumble, 0, alluvium, 0);
            conn(&mut snarl, alluvium, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, wth, 0);
            conn(&mut snarl, alluvium, 0, wth, 1);
            conn(&mut snarl, alluvium, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, sandstone, 1, output, 2);
            conn(&mut snarl, crumble, 1, output, 3);
            conn(&mut snarl, alluvium, 1, output, 4);

            make_doc(snarl, sandstone, output)
        }
        PresetKind::SaharaDuneSea => {
            let dunes = snarl.insert_node(
                pos2(20.0, 30.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::SandDunes),
            );
            let gabor = snarl.insert_node(
                pos2(20.0, 180.0),
                TerrainNode::Noise {
                    basis: NoiseBasis::Gabor,
                    fractal: FractalMode::Fbm,
                    scale_m: 420.0,
                    octaves: 3,
                    persistence: 0.45,
                    lacunarity: 2.0,
                    anisotropy: 2.8,
                    rotation_deg: 35.0,
                    offset: [0.0, 0.0],
                    seed: 707,
                },
            );
            let combine = snarl.insert_node(
                pos2(240.0, 80.0),
                TerrainNode::Combine {
                    mode: CombineMode::Add,
                    ratio: 0.16,
                    smoothness: 0.15,
                },
            );
            let wind = snarl.insert_node(pos2(450.0, 60.0), TerrainNode::default_wind_erosion());
            let dust = snarl.insert_node(pos2(670.0, 60.0), TerrainNode::default_dusting());
            let tb = snarl.insert_node(pos2(880.0, 140.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(1090.0, 140.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Desert,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.5,
                    jitter: 0.04,
                    reverse: false,
                    seed: 717,
                },
            );
            let hsl = snarl.insert_node(
                pos2(1300.0, 140.0),
                TerrainNode::HSL {
                    hue_deg: 4.0,
                    saturation: 1.12,
                    lightness: 0.02,
                    contrast: 1.08,
                    gamma: 1.0,
                    tint: [1.0, 0.9, 0.72],
                    tint_strength: 0.08,
                },
            );
            let output = snarl.insert_node(pos2(1520.0, 75.0), TerrainNode::Output);

            conn(&mut snarl, dunes, 0, combine, 0);
            conn(&mut snarl, gabor, 0, combine, 1);
            conn(&mut snarl, combine, 0, wind, 0);
            conn(&mut snarl, wind, 0, dust, 0);
            conn(&mut snarl, dust, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, hsl, 0);
            conn(&mut snarl, dust, 0, output, 0);
            conn(&mut snarl, hsl, 0, output, 1);
            conn(&mut snarl, wind, 1, output, 2);
            conn(&mut snarl, dust, 1, output, 3);

            make_doc(snarl, wind, output)
        }
        PresetKind::PaintedBadlands => {
            let bad = snarl.insert_node(
                pos2(20.0, 60.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::Badlands),
            );
            let stratify = snarl.insert_node(pos2(230.0, 60.0), TerrainNode::default_stratify());
            let sp = snarl.insert_node(pos2(450.0, 60.0), TerrainNode::default_stream_power_erosion());
            let tb = snarl.insert_node(pos2(670.0, 160.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(880.0, 160.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Badlands,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.5,
                    jitter: 0.05,
                    reverse: false,
                    seed: 808,
                },
            );
            let cero = snarl.insert_node(pos2(1100.0, 60.0), TerrainNode::default_color_erosion());
            let wth = snarl.insert_node(
                pos2(1320.0, 110.0),
                TerrainNode::Weathering {
                    grime_strength: 0.30,
                    moss_strength: 0.0,
                    dust_strength: 0.25,
                    streak_strength: 0.45,
                    slope_max_deg: 30.0,
                    grime_color: [0.24, 0.16, 0.12],
                    moss_color: [0.25, 0.33, 0.18],
                    dust_color: [0.80, 0.68, 0.54],
                },
            );
            let output = snarl.insert_node(pos2(1540.0, 70.0), TerrainNode::Output);

            conn(&mut snarl, bad, 0, stratify, 0);
            conn(&mut snarl, stratify, 0, sp, 0);
            conn(&mut snarl, sp, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sp, 0, cero, 0);
            conn(&mut snarl, sat, 0, cero, 1);
            conn(&mut snarl, cero, 1, wth, 0);
            conn(&mut snarl, cero, 0, wth, 1);
            conn(&mut snarl, cero, 2, wth, 2);
            conn(&mut snarl, cero, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, stratify, 1, output, 2);
            conn(&mut snarl, cero, 2, output, 3);

            make_doc(snarl, cero, output)
        }
        PresetKind::FracturedBasaltGorge => {
            let canyon = snarl.insert_node(
                pos2(20.0, 60.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::Canyon),
            );
            let frac = snarl.insert_node(pos2(230.0, 60.0), TerrainNode::default_fracture());
            let shear = snarl.insert_node(pos2(440.0, 60.0), TerrainNode::default_shear());
            let outcrops = snarl.insert_node(pos2(650.0, 60.0), TerrainNode::default_outcrops());
            let rivers = snarl.insert_node(pos2(870.0, 60.0), TerrainNode::default_rivers_lakes());
            let tb = snarl.insert_node(pos2(1090.0, 160.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(1300.0, 160.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Volcanic,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.45,
                    jitter: 0.06,
                    reverse: false,
                    seed: 912,
                },
            );
            let wth = snarl.insert_node(pos2(1510.0, 160.0), TerrainNode::default_weathering());
            let output = snarl.insert_node(pos2(1730.0, 75.0), TerrainNode::Output);

            conn(&mut snarl, canyon, 0, frac, 0);
            conn(&mut snarl, frac, 0, shear, 0);
            conn(&mut snarl, shear, 0, outcrops, 0);
            conn(&mut snarl, outcrops, 0, rivers, 0);
            conn(&mut snarl, rivers, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, wth, 0);
            conn(&mut snarl, rivers, 0, wth, 1);
            conn(&mut snarl, rivers, 1, wth, 2);
            conn(&mut snarl, rivers, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, frac, 1, output, 2);
            conn(&mut snarl, rivers, 1, output, 3);
            conn(&mut snarl, outcrops, 1, output, 4);

            make_doc(snarl, frac, output)
        }
        PresetKind::VolcanicCrater => {
            let crater = snarl.insert_node(pos2(20.0, 25.0), TerrainNode::default_crater());
            let voronoi = snarl.insert_node(pos2(20.0, 175.0), TerrainNode::default_voronoi());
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

            conn(&mut snarl, crater, 0, combine, 0);
            conn(&mut snarl, voronoi, 0, combine, 1);
            conn(&mut snarl, combine, 0, thermal, 0);
            conn(&mut snarl, thermal, 0, ramp, 0);
            conn(&mut snarl, thermal, 0, output, 0);
            conn(&mut snarl, ramp, 0, output, 1);
            conn(&mut snarl, thermal, 1, output, 2);

            make_doc(snarl, crater, output)
        }
        PresetKind::ImpactCrater => {
            let main_crater = snarl.insert_node(
                pos2(20.0, 35.0),
                TerrainNode::Crater {
                    radius: 0.42,
                    rim_height: 0.85,
                    rim_width: 0.12,
                    floor_depth: 0.42,
                    breakup: 0.55,
                    seed: 204,
                },
            );
            let ridged = snarl.insert_node(pos2(20.0, 185.0), TerrainNode::default_ridged());
            let combine = snarl.insert_node(
                pos2(240.0, 75.0),
                TerrainNode::Combine {
                    mode: CombineMode::Add,
                    ratio: 0.18,
                    smoothness: 0.15,
                },
            );
            let ramp = snarl.insert_node(
                pos2(480.0, 130.0),
                TerrainNode::ColorRamp {
                    stops: BiomePreset::Volcanic.stops(),
                },
            );
            let output = snarl.insert_node(pos2(720.0, 65.0), TerrainNode::Output);

            conn(&mut snarl, main_crater, 0, combine, 0);
            conn(&mut snarl, ridged, 0, combine, 1);
            conn(&mut snarl, combine, 0, ramp, 0);
            conn(&mut snarl, combine, 0, output, 0);
            conn(&mut snarl, ramp, 0, output, 1);

            make_doc(snarl, main_crater, output)
        }
        PresetKind::MartianCraterHighlands => {
            let base = snarl.insert_node(
                pos2(20.0, 60.0),
                TerrainNode::Perlin {
                    scale: 2.6,
                    octaves: 6,
                    persistence: 0.52,
                    lacunarity: 2.05,
                    seed: 1999,
                    offset: [0.1, 0.2],
                },
            );
            let craters = snarl.insert_node(
                pos2(230.0, 60.0),
                TerrainNode::CraterField {
                    count: 18,
                    min_radius: 0.04,
                    max_radius: 0.15,
                    depth: 0.20,
                    rim_height: 0.12,
                    age_soften: 0.30,
                    seed: 2029,
                },
            );
            let wind = snarl.insert_node(pos2(450.0, 60.0), TerrainNode::default_wind_erosion());
            let dust = snarl.insert_node(pos2(670.0, 60.0), TerrainNode::default_dusting());
            let stones = snarl.insert_node(pos2(890.0, 60.0), TerrainNode::default_stones());
            let tb = snarl.insert_node(pos2(1100.0, 140.0), TerrainNode::default_texture_base());
            let sun = snarl.insert_node(pos2(1100.0, 260.0), TerrainNode::default_sunlight());
            let sat = snarl.insert_node(
                pos2(1310.0, 140.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Mars,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.5,
                    jitter: 0.05,
                    reverse: false,
                    seed: 2033,
                },
            );
            let output = snarl.insert_node(pos2(1530.0, 75.0), TerrainNode::Output);

            conn(&mut snarl, base, 0, craters, 0);
            conn(&mut snarl, craters, 0, wind, 0);
            conn(&mut snarl, wind, 0, dust, 0);
            conn(&mut snarl, dust, 0, stones, 0);
            conn(&mut snarl, stones, 0, tb, 0);
            conn(&mut snarl, stones, 0, sun, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, stones, 0, output, 0);
            conn(&mut snarl, sat, 0, output, 1);
            conn(&mut snarl, craters, 1, output, 2);
            conn(&mut snarl, sun, 0, output, 3);
            conn(&mut snarl, stones, 1, output, 4);

            make_doc(snarl, craters, output)
        }
        PresetKind::StratovolcanoCaldera => {
            let volc = snarl.insert_node(
                pos2(20.0, 60.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::Volcano),
            );
            let swirl = snarl.insert_node(
                pos2(230.0, 60.0),
                TerrainNode::Swirl {
                    center: [0.5, 0.5],
                    radius: 0.45,
                    angle_deg: 42.0,
                    falloff: 1.8,
                    multi_vortex: 1,
                    seed: 101,
                },
            );
            let frac = snarl.insert_node(pos2(440.0, 60.0), TerrainNode::default_fracture());
            let hyd = snarl.insert_node(
                pos2(660.0, 45.0),
                TerrainNode::HydraulicErosion {
                    iterations: 38,
                    rain_rate: 0.02,
                    sediment_capacity: 4.2,
                    erosion_rate: 0.48,
                    deposition_rate: 0.25,
                    evaporation: 0.02,
                    min_slope: 0.01,
                    downcutting: 1.45,
                    lateral_erosion: 0.25,
                    rock_softness: 0.65,
                    suspended_ratio: 0.42,
                    strata_strength: 0.25,
                    strata_freq: 10.0,
                    strata_tilt_deg: 4.0,
                    preset: ErosionPreset::Canyon,
                },
            );
            let crumble = snarl.insert_node(pos2(880.0, 55.0), TerrainNode::default_crumble());
            let tb = snarl.insert_node(pos2(1090.0, 140.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(1300.0, 140.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Volcanic,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.48,
                    jitter: 0.06,
                    reverse: false,
                    seed: 404,
                },
            );
            let hsl = snarl.insert_node(
                pos2(1510.0, 140.0),
                TerrainNode::HSL {
                    hue_deg: -4.0,
                    saturation: 1.25,
                    lightness: 0.02,
                    contrast: 1.15,
                    gamma: 1.0,
                    tint: [1.0, 0.72, 0.56],
                    tint_strength: 0.08,
                },
            );
            let output = snarl.insert_node(pos2(1730.0, 75.0), TerrainNode::Output);

            conn(&mut snarl, volc, 0, swirl, 0);
            conn(&mut snarl, swirl, 0, frac, 0);
            conn(&mut snarl, frac, 0, hyd, 0);
            conn(&mut snarl, hyd, 0, crumble, 0);
            conn(&mut snarl, crumble, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, hsl, 0);
            conn(&mut snarl, crumble, 0, output, 0);
            conn(&mut snarl, hsl, 0, output, 1);
            conn(&mut snarl, frac, 1, output, 2);
            conn(&mut snarl, crumble, 1, output, 3);
            conn(&mut snarl, hyd, 1, output, 4);

            make_doc(snarl, volc, output)
        }
        PresetKind::RiverDelta => {
            let grad = snarl.insert_node(
                pos2(20.0, 40.0),
                TerrainNode::Gradient {
                    kind: GradientKind::Linear,
                    angle: 25.0,
                    falloff: 1.1,
                    invert: false,
                },
            );
            let perlin = snarl.insert_node(pos2(20.0, 175.0), TerrainNode::default_perlin());
            let combine = snarl.insert_node(
                pos2(230.0, 75.0),
                TerrainNode::Combine {
                    mode: CombineMode::Add,
                    ratio: 0.35,
                    smoothness: 0.15,
                },
            );
            let rivers = snarl.insert_node(pos2(450.0, 55.0), TerrainNode::default_rivers_lakes());
            let ramp = snarl.insert_node(
                pos2(690.0, 125.0),
                TerrainNode::ColorRamp {
                    stops: BiomePreset::Coastal.stops(),
                },
            );
            let output = snarl.insert_node(pos2(930.0, 65.0), TerrainNode::Output);

            conn(&mut snarl, grad, 0, combine, 0);
            conn(&mut snarl, perlin, 0, combine, 1);
            conn(&mut snarl, combine, 0, rivers, 0);
            conn(&mut snarl, rivers, 0, ramp, 0);
            conn(&mut snarl, rivers, 0, output, 0);
            conn(&mut snarl, ramp, 0, output, 1);
            conn(&mut snarl, rivers, 1, output, 2);

            make_doc(snarl, rivers, output)
        }
        PresetKind::Archipelago => {
            let base = snarl.insert_node(
                pos2(20.0, 50.0),
                TerrainNode::Perlin {
                    scale: 3.4,
                    octaves: 6,
                    persistence: 0.54,
                    lacunarity: 2.05,
                    seed: 67,
                    offset: [0.4, -0.2],
                },
            );
            let edge = snarl.insert_node(
                pos2(230.0, 50.0),
                TerrainNode::EdgeFalloff {
                    shape: FalloffShape::NoiseWarped,
                    width: 0.24,
                    power: 1.4,
                    seed: 12,
                },
            );
            let coastal_blur = snarl.insert_node(pos2(450.0, 50.0), TerrainNode::default_blur());
            let ramp = snarl.insert_node(
                pos2(680.0, 120.0),
                TerrainNode::ColorRamp {
                    stops: BiomePreset::Coastal.stops(),
                },
            );
            let output = snarl.insert_node(pos2(910.0, 65.0), TerrainNode::Output);

            conn(&mut snarl, base, 0, edge, 0);
            conn(&mut snarl, edge, 0, coastal_blur, 0);
            conn(&mut snarl, coastal_blur, 0, ramp, 0);
            conn(&mut snarl, coastal_blur, 0, output, 0);
            conn(&mut snarl, ramp, 0, output, 1);

            make_doc(snarl, edge, output)
        }
        PresetKind::SeaCliffsAndCove => {
            let island = snarl.insert_node(
                pos2(20.0, 30.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::Island),
            );
            let ridged = snarl.insert_node(pos2(20.0, 180.0), TerrainNode::default_ridged());
            let combine = snarl.insert_node(
                pos2(230.0, 80.0),
                TerrainNode::Combine {
                    mode: CombineMode::Add,
                    ratio: 0.28,
                    smoothness: 0.15,
                },
            );
            let stratify = snarl.insert_node(pos2(440.0, 80.0), TerrainNode::default_stratify());
            let coast = snarl.insert_node(pos2(660.0, 60.0), TerrainNode::default_coastal_erosion());
            let stones = snarl.insert_node(pos2(880.0, 60.0), TerrainNode::default_stones());
            let tb = snarl.insert_node(pos2(1090.0, 150.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(1300.0, 150.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Coastal,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.5,
                    jitter: 0.05,
                    reverse: false,
                    seed: 909,
                },
            );
            let wth = snarl.insert_node(pos2(1510.0, 150.0), TerrainNode::default_weathering());
            let output = snarl.insert_node(pos2(1730.0, 75.0), TerrainNode::Output);

            conn(&mut snarl, island, 0, combine, 0);
            conn(&mut snarl, ridged, 0, combine, 1);
            conn(&mut snarl, combine, 0, stratify, 0);
            conn(&mut snarl, stratify, 0, coast, 0);
            conn(&mut snarl, coast, 0, stones, 0);
            conn(&mut snarl, stones, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, wth, 0);
            conn(&mut snarl, stones, 0, wth, 1);
            conn(&mut snarl, stones, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, coast, 1, output, 2);
            conn(&mut snarl, coast, 2, output, 3);
            conn(&mut snarl, stones, 1, output, 4);

            make_doc(snarl, coast, output)
        }
        PresetKind::BraidedEstuary => {
            let grad = snarl.insert_node(
                pos2(20.0, 30.0),
                TerrainNode::Gradient {
                    kind: GradientKind::Linear,
                    angle: 18.0,
                    falloff: 1.0,
                    invert: false,
                },
            );
            let perlin = snarl.insert_node(pos2(20.0, 170.0), TerrainNode::default_perlin());
            let combine = snarl.insert_node(
                pos2(230.0, 80.0),
                TerrainNode::Combine {
                    mode: CombineMode::Add,
                    ratio: 0.30,
                    smoothness: 0.15,
                },
            );
            let alluvium = snarl.insert_node(pos2(440.0, 70.0), TerrainNode::default_alluvium());
            let anasto = snarl.insert_node(pos2(660.0, 70.0), TerrainNode::default_anastomosis());
            let rivers = snarl.insert_node(pos2(880.0, 55.0), TerrainNode::default_rivers_lakes());
            let tb = snarl.insert_node(pos2(1100.0, 160.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(1310.0, 160.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Coastal,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.52,
                    jitter: 0.04,
                    reverse: false,
                    seed: 1202,
                },
            );
            let wth = snarl.insert_node(pos2(1520.0, 160.0), TerrainNode::default_weathering());
            let output = snarl.insert_node(pos2(1740.0, 75.0), TerrainNode::Output);

            conn(&mut snarl, grad, 0, combine, 0);
            conn(&mut snarl, perlin, 0, combine, 1);
            conn(&mut snarl, combine, 0, alluvium, 0);
            conn(&mut snarl, alluvium, 0, anasto, 0);
            conn(&mut snarl, anasto, 0, rivers, 0);
            conn(&mut snarl, rivers, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, wth, 0);
            conn(&mut snarl, rivers, 0, wth, 1);
            conn(&mut snarl, anasto, 1, wth, 2);
            conn(&mut snarl, rivers, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, anasto, 1, output, 2);
            conn(&mut snarl, rivers, 1, output, 3);
            conn(&mut snarl, alluvium, 1, output, 4);

            make_doc(snarl, anasto, output)
        }
        PresetKind::OpenWorldRoadTown => {
            let hills = snarl.insert_node(
                pos2(20.0, 50.0),
                TerrainNode::Perlin {
                    scale: 2.2,
                    octaves: 5,
                    persistence: 0.48,
                    lacunarity: 2.0,
                    seed: 88,
                    offset: [0.0, 0.0],
                },
            );
            let plateau = snarl.insert_node(
                pos2(220.0, 50.0),
                TerrainNode::Spline {
                    kind: SplineKind::Road,
                    points: vec![[0.10, 0.48], [0.35, 0.50], [0.65, 0.49], [0.90, 0.52]],
                    width: 0.045,
                    falloff: 0.08,
                    depth: 0.0,
                    smoothness: 12,
                    curve_mode: SplineCurveMode::CatmullRom,
                    closed: false,
                    max_grade_deg: 12.0,
                    banking_deg: 6.0,
                    bank_slope: 1.2,
                    floodplain_width: 0.02,
                    shoulder_noise: 0.25,
                    point_attrs: Vec::new(),
                },
            );
            let ramp = snarl.insert_node(
                pos2(450.0, 120.0),
                TerrainNode::ColorRamp {
                    stops: BiomePreset::Alpine.stops(),
                },
            );
            let output = snarl.insert_node(pos2(680.0, 65.0), TerrainNode::Output);

            conn(&mut snarl, hills, 0, plateau, 0);
            conn(&mut snarl, plateau, 0, ramp, 0);
            conn(&mut snarl, plateau, 0, output, 0);
            conn(&mut snarl, ramp, 0, output, 1);
            conn(&mut snarl, plateau, 1, output, 2);

            make_doc(snarl, plateau, output)
        }
        PresetKind::FortressPlateau => {
            let mtn = snarl.insert_node(pos2(20.0, 30.0), TerrainNode::default_mountain());
            let mesa = snarl.insert_node(
                pos2(20.0, 180.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::Mesa),
            );
            let combine = snarl.insert_node(
                pos2(230.0, 80.0),
                TerrainNode::Combine {
                    mode: CombineMode::SmoothMax,
                    ratio: 0.72,
                    smoothness: 0.14,
                },
            );
            let hyd = snarl.insert_node(
                pos2(440.0, 50.0),
                TerrainNode::HydraulicErosion {
                    iterations: 32,
                    rain_rate: 0.016,
                    sediment_capacity: 3.6,
                    erosion_rate: 0.38,
                    deposition_rate: 0.30,
                    evaporation: 0.024,
                    min_slope: 0.01,
                    downcutting: 1.15,
                    lateral_erosion: 0.35,
                    rock_softness: 0.60,
                    suspended_ratio: 0.45,
                    strata_strength: 0.15,
                    strata_freq: 12.0,
                    strata_tilt_deg: 5.0,
                    preset: ErosionPreset::Alpine,
                },
            );
            let poi = snarl.insert_node(pos2(660.0, 60.0), TerrainNode::default_poi_zone());
            let road = snarl.insert_node(
                pos2(880.0, 60.0),
                TerrainNode::Spline {
                    kind: SplineKind::Road,
                    points: vec![[0.08, 0.78], [0.28, 0.66], [0.42, 0.56], [0.50, 0.50]],
                    width: 0.036,
                    falloff: 0.06,
                    depth: 0.0,
                    smoothness: 12,
                    curve_mode: SplineCurveMode::CatmullRom,
                    closed: false,
                    max_grade_deg: 14.0,
                    banking_deg: 4.0,
                    bank_slope: 1.3,
                    floodplain_width: 0.02,
                    shoulder_noise: 0.2,
                    point_attrs: Vec::new(),
                },
            );
            let tb = snarl.insert_node(pos2(1100.0, 150.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(1310.0, 150.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Steppe,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.5,
                    jitter: 0.05,
                    reverse: false,
                    seed: 1444,
                },
            );
            let wth = snarl.insert_node(pos2(1520.0, 150.0), TerrainNode::default_weathering());
            let output = snarl.insert_node(pos2(1740.0, 75.0), TerrainNode::Output);

            conn(&mut snarl, mtn, 0, combine, 0);
            conn(&mut snarl, mesa, 0, combine, 1);
            conn(&mut snarl, combine, 0, hyd, 0);
            conn(&mut snarl, hyd, 0, poi, 0);
            conn(&mut snarl, poi, 0, road, 0);
            conn(&mut snarl, road, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, wth, 0);
            conn(&mut snarl, road, 0, wth, 1);
            conn(&mut snarl, hyd, 1, wth, 2);
            conn(&mut snarl, road, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, poi, 1, output, 2);
            conn(&mut snarl, road, 1, output, 3);
            conn(&mut snarl, hyd, 1, output, 4);

            make_doc(snarl, poi, output)
        }
        PresetKind::TropicalRainforestBasin => {
            let noise = snarl.insert_node(
                pos2(20.0, 60.0),
                TerrainNode::Noise {
                    basis: NoiseBasis::Perlin,
                    fractal: FractalMode::Hybrid,
                    scale_m: 1300.0,
                    octaves: 6,
                    persistence: 0.52,
                    lacunarity: 2.08,
                    anisotropy: 1.0,
                    rotation_deg: 0.0,
                    offset: [0.1, -0.1],
                    seed: 1551,
                },
            );
            let hyd = snarl.insert_node(
                pos2(240.0, 50.0),
                TerrainNode::HydraulicErosion {
                    iterations: 36,
                    rain_rate: 0.022,
                    sediment_capacity: 2.8,
                    erosion_rate: 0.36,
                    deposition_rate: 0.44,
                    evaporation: 0.02,
                    min_slope: 0.008,
                    downcutting: 0.85,
                    lateral_erosion: 0.65,
                    rock_softness: 0.72,
                    suspended_ratio: 0.68,
                    strata_strength: 0.0,
                    strata_freq: 12.0,
                    strata_tilt_deg: 4.0,
                    preset: ErosionPreset::GentleRolling,
                },
            );
            let rivers = snarl.insert_node(pos2(460.0, 50.0), TerrainNode::default_rivers_lakes());
            let bio = snarl.insert_node(
                pos2(690.0, 90.0),
                TerrainNode::BiomeComposer {
                    temperature_bias: 0.32,
                    moisture_bias: 0.42,
                    transition_softness: 0.35,
                    snowline: 0.92,
                    coast_level: 0.14,
                },
            );
            let wth = snarl.insert_node(pos2(920.0, 140.0), TerrainNode::default_weathering());
            let output = snarl.insert_node(pos2(1150.0, 65.0), TerrainNode::Output);

            conn(&mut snarl, noise, 0, hyd, 0);
            conn(&mut snarl, hyd, 0, rivers, 0);
            conn(&mut snarl, rivers, 0, bio, 0);
            conn(&mut snarl, bio, 7, wth, 0);
            conn(&mut snarl, rivers, 0, wth, 1);
            conn(&mut snarl, rivers, 1, wth, 2);
            conn(&mut snarl, rivers, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, bio, 2, output, 2);
            conn(&mut snarl, bio, 5, output, 3);
            conn(&mut snarl, rivers, 1, output, 4);

            make_doc(snarl, bio, output)
        }
        PresetKind::AlpineForestScatter => {
            let mtn = snarl.insert_node(pos2(20.0, 30.0), TerrainNode::default_mountain());
            let perlin = snarl.insert_node(pos2(20.0, 180.0), TerrainNode::default_perlin());
            let combine = snarl.insert_node(
                pos2(230.0, 80.0),
                TerrainNode::Combine {
                    mode: CombineMode::Add,
                    ratio: 0.35,
                    smoothness: 0.15,
                },
            );
            let hyd = snarl.insert_node(
                pos2(440.0, 50.0),
                TerrainNode::HydraulicErosion {
                    iterations: 36,
                    rain_rate: 0.018,
                    sediment_capacity: 3.6,
                    erosion_rate: 0.42,
                    deposition_rate: 0.30,
                    evaporation: 0.022,
                    min_slope: 0.01,
                    downcutting: 1.15,
                    lateral_erosion: 0.32,
                    rock_softness: 0.62,
                    suspended_ratio: 0.45,
                    strata_strength: 0.0,
                    strata_freq: 12.0,
                    strata_tilt_deg: 6.0,
                    preset: ErosionPreset::Alpine,
                },
            );
            let alluvium = snarl.insert_node(pos2(660.0, 60.0), TerrainNode::default_alluvium());
            let asset = snarl.insert_node(pos2(890.0, 240.0), TerrainNode::default_asset_scatter());
            let debris = snarl.insert_node(pos2(890.0, 360.0), TerrainNode::default_debris_scatter());
            let tb = snarl.insert_node(pos2(890.0, 110.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(pos2(1100.0, 110.0), TerrainNode::default_sat_map());
            let output = snarl.insert_node(pos2(1320.0, 65.0), TerrainNode::Output);

            conn(&mut snarl, mtn, 0, combine, 0);
            conn(&mut snarl, perlin, 0, combine, 1);
            conn(&mut snarl, combine, 0, hyd, 0);
            conn(&mut snarl, hyd, 0, alluvium, 0);
            conn(&mut snarl, alluvium, 0, asset, 0);
            conn(&mut snarl, alluvium, 0, debris, 0);
            conn(&mut snarl, alluvium, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, alluvium, 0, output, 0);
            conn(&mut snarl, sat, 0, output, 1);
            conn(&mut snarl, asset, 0, output, 2);
            conn(&mut snarl, debris, 1, output, 3);
            conn(&mut snarl, alluvium, 1, output, 4);

            make_doc(snarl, asset, output)
        }
        PresetKind::TileableRockyStamp => {
            let ridged = snarl.insert_node(pos2(20.0, 20.0), TerrainNode::default_ridged());
            let vor = snarl.insert_node(pos2(20.0, 160.0), TerrainNode::default_voronoi());
            let perlin = snarl.insert_node(pos2(20.0, 300.0), TerrainNode::default_perlin());
            let mc = snarl.insert_node(
                pos2(240.0, 110.0),
                TerrainNode::MultiCombine {
                    mode: CombineMode::Average,
                    ratio: 1.0,
                    smoothness: 0.15,
                    equal_weight: true,
                },
            );
            let outcrops = snarl.insert_node(pos2(450.0, 110.0), TerrainNode::default_outcrops());
            let stones = snarl.insert_node(pos2(660.0, 110.0), TerrainNode::default_stones());
            let sblur = snarl.insert_node(
                pos2(870.0, 110.0),
                TerrainNode::SlopeBlur {
                    mode: SlopeBlurMode::Downhill,
                    samples: 6,
                    radius: 5.0,
                    strength: 0.45,
                    slope_scale: 1.1,
                },
            );
            let denoise = snarl.insert_node(
                pos2(1080.0, 110.0),
                TerrainNode::Denoise {
                    mode: DenoiseMode::Bilateral,
                    radius: 2,
                    edge_preserve: 0.06,
                    strength: 0.7,
                    iterations: 1,
                },
            );
            let seamless = snarl.insert_node(
                pos2(1290.0, 110.0),
                TerrainNode::Seamless {
                    mode: SeamlessMode::OffsetCrossfade,
                    margin: 0.25,
                    noise_breakup: 0.35,
                    seed: 1717,
                },
            );
            let tb = snarl.insert_node(pos2(1500.0, 160.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(
                pos2(1710.0, 160.0),
                TerrainNode::SatMap {
                    preset: SatMapPreset::Steppe,
                    range_min: 0.0,
                    range_max: 1.0,
                    bias: 0.5,
                    jitter: 0.05,
                    reverse: false,
                    seed: 1719,
                },
            );
            let output = snarl.insert_node(pos2(1930.0, 95.0), TerrainNode::Output);

            conn(&mut snarl, ridged, 0, mc, 0);
            conn(&mut snarl, vor, 0, mc, 1);
            conn(&mut snarl, perlin, 0, mc, 2);
            conn(&mut snarl, mc, 0, outcrops, 0);
            conn(&mut snarl, outcrops, 0, stones, 0);
            conn(&mut snarl, stones, 0, sblur, 0);
            conn(&mut snarl, sblur, 0, denoise, 0);
            conn(&mut snarl, denoise, 0, seamless, 0);
            conn(&mut snarl, seamless, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, seamless, 0, output, 0);
            conn(&mut snarl, sat, 0, output, 1);
            conn(&mut snarl, outcrops, 1, output, 2);
            conn(&mut snarl, stones, 1, output, 3);

            make_doc(snarl, seamless, output)
        }
        PresetKind::DetailTransposeStudy => {
            let mtn = snarl.insert_node(pos2(20.0, 30.0), TerrainNode::default_mountain());
            let shaper = snarl.insert_node(
                pos2(230.0, 30.0),
                TerrainNode::Shaper {
                    mode: ShaperMode::ConvexDomes,
                    strength: 0.65,
                    exponent: 1.5,
                    midpoint: 0.5,
                },
            );
            let bad = snarl.insert_node(
                pos2(20.0, 210.0),
                TerrainNode::default_geo_primitive(GeoPrimitiveKind::Badlands),
            );
            let sandstone = snarl.insert_node(pos2(230.0, 210.0), TerrainNode::default_sandstone());
            let frac = snarl.insert_node(pos2(440.0, 210.0), TerrainNode::default_fracture());
            let trp = snarl.insert_node(pos2(660.0, 80.0), TerrainNode::default_transpose());
            let ap = snarl.insert_node(
                pos2(880.0, 80.0),
                TerrainNode::Aperture {
                    mode: ApertureMode::Open,
                    radius: 1,
                    strength: 0.55,
                    iterations: 1,
                },
            );
            let tb = snarl.insert_node(pos2(1090.0, 140.0), TerrainNode::default_texture_base());
            let sat = snarl.insert_node(pos2(1300.0, 140.0), TerrainNode::default_sat_map());
            let wth = snarl.insert_node(pos2(1510.0, 140.0), TerrainNode::default_weathering());
            let output = snarl.insert_node(pos2(1730.0, 75.0), TerrainNode::Output);

            conn(&mut snarl, mtn, 0, shaper, 0);
            conn(&mut snarl, bad, 0, sandstone, 0);
            conn(&mut snarl, sandstone, 0, frac, 0);
            conn(&mut snarl, shaper, 0, trp, 0);
            conn(&mut snarl, frac, 0, trp, 1);
            conn(&mut snarl, trp, 0, ap, 0);
            conn(&mut snarl, ap, 0, tb, 0);
            conn(&mut snarl, tb, 0, sat, 0);
            conn(&mut snarl, sat, 0, wth, 0);
            conn(&mut snarl, ap, 0, wth, 1);
            conn(&mut snarl, ap, 0, output, 0);
            conn(&mut snarl, wth, 0, output, 1);
            conn(&mut snarl, trp, 1, output, 2);
            conn(&mut snarl, frac, 1, output, 3);

            make_doc(snarl, trp, output)
        }
    }
}
