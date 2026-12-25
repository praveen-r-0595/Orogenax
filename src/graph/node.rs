use std::hash::{Hash, Hasher};

use eframe::egui::Color32;
use serde::{Deserialize, Serialize};

use crate::graph::modifiers::InlineModifier;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SocketType {
    Heightfield,
    Mask,
    Color,
}

impl SocketType {
    pub fn is_compatible_with(self, other: Self) -> bool {
        match (self, other) {
            (Self::Color, Self::Color) => true,
            (Self::Heightfield | Self::Mask, Self::Heightfield | Self::Mask) => true,
            _ => false,
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            Self::Heightfield => Color32::from_rgb(34, 211, 238), // Cyan
            Self::Mask => Color32::from_rgb(245, 158, 11),        // Amber
            Self::Color => Color32::from_rgb(251, 113, 133),      // Rose
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NodeCategory {
    Primitive, // Base noises, patterns & inputs
    Landform,  // Parametric geological landforms
    Surface,   // Structural geology, warp & surface transforms
    Modifier,  // Combine, curves, levels, tonal & filter ops
    Erosion,   // Hydraulic, thermal, wind, coastal, hydrology, snow & glacier sims
    Sculpt,    // Interactive 3D viewport sculpt, stamp, spline & gameplay tools
    Mask,      // Topographic, proximity & utility masks
    Biome,     // Biomes & procedural asset/debris scattering
    Color,     // Colorization, splatmaps & channel packing
    Workflow,  // Portals, reroutes & groups
    Output,    // Final outputs
}

impl NodeCategory {
    pub const ALL: &'static [NodeCategory] = &[
        Self::Primitive,
        Self::Landform,
        Self::Surface,
        Self::Modifier,
        Self::Erosion,
        Self::Sculpt,
        Self::Mask,
        Self::Biome,
        Self::Color,
        Self::Workflow,
        Self::Output,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Primitive => "Primitives",
            Self::Landform => "Landforms",
            Self::Surface => "Geology & Surface",
            Self::Modifier => "Adjust & Combine",
            Self::Erosion => "Simulation",
            Self::Sculpt => "Sculpt & Level",
            Self::Mask => "Selectors & Masks",
            Self::Biome => "Biomes & Scatter",
            Self::Color => "Color & Texturing",
            Self::Workflow => "Workflow",
            Self::Output => "Output",
        }
    }

    pub fn header_color(self) -> Color32 {
        match self {
            Self::Primitive => Color32::from_rgb(76, 139, 245),
            Self::Landform => Color32::from_rgb(99, 122, 245),
            Self::Surface => Color32::from_rgb(56, 163, 184),
            Self::Modifier => Color32::from_rgb(56, 178, 172),
            Self::Erosion => Color32::from_rgb(232, 121, 63),
            Self::Sculpt => Color32::from_rgb(46, 184, 134),
            Self::Mask => Color32::from_rgb(217, 165, 58),
            Self::Biome => Color32::from_rgb(78, 168, 100),
            Self::Color => Color32::from_rgb(219, 92, 126),
            Self::Workflow => Color32::from_rgb(138, 128, 232),
            Self::Output => Color32::from_rgb(62, 184, 132),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PinSpec {
    pub name: String,
    pub socket: SocketType,
    pub optional: bool,
}

impl PinSpec {
    pub fn new(name: impl Into<String>, socket: SocketType, optional: bool) -> Self {
        Self {
            name: name.into(),
            socket,
            optional,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoronoiMode {
    F1,
    F2,
    F2MinusF1,
    SmoothF1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DistanceMetric {
    #[default]
    Euclidean,
    Manhattan,
    Chebyshev,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum NoiseBasis {
    #[default]
    Perlin,
    Simplex,
    Value,
    Worley,
    Gabor,
    Curl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum FractalMode {
    Single,
    #[default]
    Fbm,
    Ridged,
    Billow,
    Hybrid,
    Swiss,
    Jordan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ResampleFilter {
    Nearest,
    #[default]
    Bilinear,
    Bicubic,
    Lanczos2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum FalloffShape {
    Radial,
    Box,
    #[default]
    Superellipse,
    NoiseWarped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum MaskUtilityOp {
    #[default]
    Levels,
    AutoLevel,
    HistogramScan,
    Dilate,
    Erode,
    Sharpen,
    NoiseBreakup,
    Quantize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SplatPackMode {
    #[default]
    Rgba4,
    Top2IdWeight,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum GeoPrimitiveKind {
    #[default]
    MountainRange,
    Volcano,
    Canyon,
    Mesa,
    Island,
    SandDunes,
    FaultEscarpment,
    FoldedRidges,
    Badlands,
    GlacialValley,
}

impl GeoPrimitiveKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::MountainRange => "MountainRange",
            Self::Volcano => "Volcano",
            Self::Canyon => "Canyon",
            Self::Mesa => "Mesa",
            Self::Island => "Island",
            Self::SandDunes => "SandDunes",
            Self::FaultEscarpment => "FaultEscarpment",
            Self::FoldedRidges => "FoldedRidges",
            Self::Badlands => "Badlands",
            Self::GlacialValley => "GlacialValley",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BuiltinStamp {
    #[default]
    AlpinePeak,
    Caldera,
    CanyonGorge,
    MesaButte,
    CraterRim,
    DuneField,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum StampBlendMode {
    #[default]
    Add,
    Max,
    Blend,
    Subtract,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SplineCurveMode {
    #[default]
    CatmullRom,
    CubicBezier,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplinePointAttr {
    pub width_mul: f32,
    pub falloff_mul: f32,
    pub height_offset: f32,
    pub banking_deg: f32,
    pub layer_tag: u8,
}

impl Default for SplinePointAttr {
    fn default() -> Self {
        Self {
            width_mul: 1.0,
            falloff_mul: 1.0,
            height_offset: 0.0,
            banking_deg: 0.0,
            layer_tag: 0,
        }
    }
}

impl Hash for SplinePointAttr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.width_mul.to_bits().hash(state);
        self.falloff_mul.to_bits().hash(state);
        self.height_offset.to_bits().hash(state);
        self.banking_deg.to_bits().hash(state);
        self.layer_tag.hash(state);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ScatterAlgorithm {
    #[default]
    PoissonDisk,
    JitteredGrid,
    ClusteredPatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum PoiBlendMode {
    #[default]
    FlattenAverage,
    FlattenMin,
    FlattenMax,
    FlattenExplicit,
    RaisePlateau,
    LowerPlateau,
    SmoothInterior,
}

fn default_spline_max_grade() -> f32 {
    12.0
}

fn default_spline_banking() -> f32 {
    6.0
}

fn default_spline_bank_slope() -> f32 {
    1.2
}

fn default_spline_floodplain() -> f32 {
    0.02
}

fn default_spline_shoulder_noise() -> f32 {
    0.25
}

fn default_modifier_mix() -> f32 {
    1.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ErosionPreset {
    #[default]
    Custom,
    Alpine,
    Canyon,
    Badlands,
    GentleRolling,
    Coastal,
}

impl ErosionPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Custom => "Custom",
            Self::Alpine => "Alpine",
            Self::Canyon => "Canyon",
            Self::Badlands => "Badlands",
            Self::GentleRolling => "GentleRolling",
            Self::Coastal => "Coastal",
        }
    }

    /// Returns `(iterations, rain_rate, sediment_capacity, erosion_rate, deposition_rate,
    /// evaporation, min_slope, downcutting, lateral_erosion, rock_softness, suspended_ratio)`.
    pub fn params(self) -> Option<(u32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32)> {
        match self {
            Self::Custom => None,
            Self::Alpine => Some((48, 0.022, 3.8, 0.50, 0.30, 0.020, 0.010, 1.25, 0.30, 0.60, 0.38)),
            Self::Canyon => Some((56, 0.020, 4.4, 0.55, 0.24, 0.016, 0.008, 1.60, 0.25, 0.72, 0.42)),
            Self::Badlands => Some((48, 0.026, 3.4, 0.62, 0.34, 0.022, 0.015, 1.35, 0.55, 0.85, 0.48)),
            Self::GentleRolling => Some((40, 0.018, 2.6, 0.35, 0.48, 0.025, 0.008, 0.70, 0.70, 0.65, 0.75)),
            Self::Coastal => Some((44, 0.020, 2.8, 0.42, 0.52, 0.020, 0.006, 0.65, 0.85, 0.72, 0.82)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum FlowRoutingMode {
    D8,
    #[default]
    DInfinity,
}

fn default_downcutting() -> f32 {
    1.0
}

fn default_lateral_erosion() -> f32 {
    0.35
}

fn default_rock_softness() -> f32 {
    0.65
}

fn default_suspended_ratio() -> f32 {
    0.55
}

fn default_strata_freq() -> f32 {
    12.0
}

fn default_strata_tilt() -> f32 {
    8.0
}

fn default_repose_boost() -> f32 {
    25.0
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum BrushSymmetry {
    #[default]
    None,
    MirrorX,
    MirrorZ,
    MirrorXZ,
    Radial4,
}

fn default_max_h_lock() -> f32 {
    1.5
}

fn default_max_slope_lock() -> f32 {
    90.0
}

fn default_one_u32() -> u32 {
    1
}

fn default_crop_max() -> [f32; 2] {
    [1.0, 1.0]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GradientKind {
    Linear,
    Radial,
    Cone,
    Plateau,
    Angular,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CombineMode {
    Add,
    Subtract,
    Multiply,
    Divide,
    Average,
    Max,
    Min,
    SmoothMin,
    SmoothMax,
    Screen,
    Overlay,
    Difference,
    Blend,
    HeightBlend,
    SignedAdd,
    SoftLight,
    HardLight,
    Exclusion,
    Dodge,
    Burn,
    LinearLight,
    PinLight,
    Hypotenuse,
    Power,
}

fn default_combine_smoothness() -> f32 {
    0.15
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CurvatureMode {
    All,
    Convex,
    Concave,
    Profile,
    Plan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorBlendMode {
    Normal,
    Multiply,
    Overlay,
    Screen,
    SoftLight,
    HardLight,
    Darken,
    Lighten,
    Add,
    Difference,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BrushKind {
    Raise,
    Lower,
    Smooth,
    Flatten,
    Pinch,
    Erase,
    SetHeight,
    Ramp,
    Terrace,
    Noise,
    Stamp,
    LiveErosion,
}

impl BrushKind {
    pub fn all() -> &'static [Self] {
        &[
            Self::Raise,
            Self::Lower,
            Self::Smooth,
            Self::Flatten,
            Self::Pinch,
            Self::Erase,
            Self::SetHeight,
            Self::Ramp,
            Self::Terrace,
            Self::Noise,
            Self::Stamp,
            Self::LiveErosion,
        ]
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Raise => "Raise",
            Self::Lower => "Lower",
            Self::Smooth => "Smooth",
            Self::Flatten => "Flatten",
            Self::Pinch => "Pinch",
            Self::Erase => "Erase",
            Self::SetHeight => "Set Height",
            Self::Ramp => "Ramp (2-Click)",
            Self::Terrace => "Terrace",
            Self::Noise => "Noise",
            Self::Stamp => "Stamp",
            Self::LiveErosion => "Live Erosion",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SplineKind {
    Road,
    River,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorStop {
    pub pos: f32,
    pub color: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiomePreset {
    Alpine,
    DesertCanyon,
    Volcanic,
    Tundra,
    Coastal,
}

impl BiomePreset {
    pub fn all() -> &'static [Self] {
        &[
            Self::Alpine,
            Self::DesertCanyon,
            Self::Volcanic,
            Self::Tundra,
            Self::Coastal,
        ]
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Alpine => "Alpine",
            Self::DesertCanyon => "Desert Canyon",
            Self::Volcanic => "Volcanic",
            Self::Tundra => "Tundra",
            Self::Coastal => "Coastal",
        }
    }

    pub fn stops(self) -> Vec<ColorStop> {
        let s = |p: f32, r: u8, g: u8, b: u8| ColorStop {
            pos: p,
            color: [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0],
        };
        match self {
            Self::Alpine => vec![
                s(0.00, 42, 68, 44),
                s(0.25, 76, 102, 62),
                s(0.52, 118, 114, 105),
                s(0.75, 150, 148, 146),
                s(0.88, 238, 243, 248),
            ],
            Self::DesertCanyon => vec![
                s(0.00, 118, 74, 48),
                s(0.30, 176, 112, 66),
                s(0.58, 209, 148, 92),
                s(0.82, 186, 122, 82),
                s(1.00, 224, 184, 134),
            ],
            Self::Volcanic => vec![
                s(0.00, 28, 26, 28),
                s(0.35, 54, 48, 46),
                s(0.65, 94, 72, 62),
                s(0.85, 172, 68, 32),
                s(1.00, 235, 118, 44),
            ],
            Self::Tundra => vec![
                s(0.00, 58, 74, 68),
                s(0.32, 96, 106, 94),
                s(0.62, 142, 146, 140),
                s(0.82, 215, 224, 232),
                s(1.00, 242, 246, 250),
            ],
            Self::Coastal => vec![
                s(0.00, 196, 182, 138),
                s(0.18, 112, 142, 78),
                s(0.48, 74, 114, 64),
                s(0.78, 126, 122, 114),
                s(1.00, 216, 220, 222),
            ],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TerrainNode {
    // Primitives (6)
    Perlin {
        scale: f32,
        octaves: u32,
        persistence: f32,
        lacunarity: f32,
        seed: u32,
        offset: [f32; 2],
    },
    Ridged {
        scale: f32,
        octaves: u32,
        lacunarity: f32,
        gain: f32,
        sharpness: f32,
        seed: u32,
    },
    Voronoi {
        scale: f32,
        jitter: f32,
        mode: VoronoiMode,
        #[serde(default)]
        metric: DistanceMetric,
        invert: bool,
        seed: u32,
    },
    GeoPrimitive {
        kind: GeoPrimitiveKind,
        scale_m: f32,
        height: f32,
        sharpness: f32,
        asymmetry: f32,
        detail: f32,
        angle_deg: f32,
        seed: u32,
    },
    Noise {
        basis: NoiseBasis,
        fractal: FractalMode,
        scale_m: f32,
        octaves: u32,
        persistence: f32,
        lacunarity: f32,
        anisotropy: f32,
        rotation_deg: f32,
        offset: [f32; 2],
        seed: u32,
    },
    PolygonShape {
        sides: u32,
        radius: f32,
        softness: f32,
        angle_deg: f32,
        star_ratio: f32,
    },
    TectonicPlates {
        plates: u32,
        uplift_height: f32,
        subduction_depth: f32,
        ridge_width: f32,
        seed: u32,
    },
    Mountain {
        scale: f32,
        height: f32,
        ridge_strength: f32,
        falloff: f32,
        seed: u32,
    },
    Crater {
        radius: f32,
        rim_height: f32,
        rim_width: f32,
        floor_depth: f32,
        breakup: f32,
        seed: u32,
    },
    Gradient {
        kind: GradientKind,
        angle: f32,
        falloff: f32,
        invert: bool,
    },

    // Modifiers & Warps (7)
    Combine {
        mode: CombineMode,
        ratio: f32,
        #[serde(default = "default_combine_smoothness")]
        smoothness: f32,
    },
    MultiSwitch {
        index: u32,
        blend: f32,
    },
    Warp {
        strength: f32,
        frequency: f32,
        octaves: u32,
        seed: u32,
        #[serde(default = "default_one_u32")]
        passes: u32,
        #[serde(default)]
        direction_deg: f32,
        #[serde(default)]
        directional_bias: f32,
        #[serde(default)]
        curl_mode: bool,
    },
    EdgeFalloff {
        shape: FalloffShape,
        width: f32,
        power: f32,
        seed: u32,
    },
    Terrace {
        steps: u32,
        sharpness: f32,
        uniformity: f32,
    },
    Stratify {
        layers: u32,
        strength: f32,
        sharpness: f32,
        tilt_deg: f32,
        tilt_azimuth: f32,
        warp_strength: f32,
        warp_scale: f32,
        thickness_variation: f32,
        slope_bias: f32,
        seed: u32,
    },
    Fracture {
        scale: f32,
        depth: f32,
        crack_width: f32,
        sharpness: f32,
        warp_strength: f32,
        block_tilt: f32,
        slope_bias: f32,
        seed: u32,
    },
    Fault {
        angle_deg: f32,
        offset: f32,
        throw: f32,
        shear: f32,
        width: f32,
        curve_amp: f32,
        curve_freq: f32,
        count: u32,
        seed: u32,
    },
    Transpose {
        detail_radius: f32,
        strength: f32,
        slope_adapt: f32,
        volume_preserve: f32,
        clamp_detail: f32,
    },
    Clamp {
        min: f32,
        max: f32,
        normalize: bool,
        invert: bool,
        bias: f32,
        gain: f32,
    },
    Blur {
        radius: f32,
        iterations: u32,
    },
    Transform {
        scale: f32,
        rotation_deg: f32,
        offset: [f32; 2],
        tile_mode: bool,
        #[serde(default)]
        flip_x: bool,
        #[serde(default)]
        flip_y: bool,
        #[serde(default)]
        crop_min: [f32; 2],
        #[serde(default = "default_crop_max")]
        crop_max: [f32; 2],
        #[serde(default)]
        filter: ResampleFilter,
    },
    ModifierOp {
        modifier: InlineModifier,
        #[serde(default = "default_modifier_mix")]
        mix: f32,
    },

    // Erosion Simulations (3)
    HydraulicErosion {
        iterations: u32,
        rain_rate: f32,
        sediment_capacity: f32,
        erosion_rate: f32,
        deposition_rate: f32,
        evaporation: f32,
        min_slope: f32,
        #[serde(default = "default_downcutting")]
        downcutting: f32,
        #[serde(default = "default_lateral_erosion")]
        lateral_erosion: f32,
        #[serde(default = "default_rock_softness")]
        rock_softness: f32,
        #[serde(default = "default_suspended_ratio")]
        suspended_ratio: f32,
        #[serde(default)]
        strata_strength: f32,
        #[serde(default = "default_strata_freq")]
        strata_freq: f32,
        #[serde(default = "default_strata_tilt")]
        strata_tilt_deg: f32,
        #[serde(default)]
        preset: ErosionPreset,
    },
    DropletErosion {
        droplets: u32,
        inertia: f32,
        sediment_capacity: f32,
        min_slope: f32,
        erode_speed: f32,
        deposit_speed: f32,
        evaporate_speed: f32,
        gravity: f32,
        max_steps: u32,
        radius: u32,
        seed: u32,
    },
    ThermalErosion {
        iterations: u32,
        talus_angle: f32,
        strength: f32,
        #[serde(default = "default_repose_boost")]
        hardness_repose_boost: f32,
        #[serde(default)]
        strata_strength: f32,
        #[serde(default = "default_strata_freq")]
        strata_freq: f32,
    },
    StreamPowerErosion {
        iterations: u32,
        erodibility: f32,
        uplift: f32,
        area_exponent: f32,
        slope_exponent: f32,
        talus_angle: f32,
        strata_strength: f32,
        strata_freq: f32,
        alluvial_fill: f32,
    },
    WindErosion {
        iterations: u32,
        wind_angle: f32,
        wind_strength: f32,
        abrasion: f32,
        suspension: f32,
        deposition: f32,
        ripple_strength: f32,
        repose_angle: f32,
    },
    CoastalErosion {
        water_level: f32,
        wave_strength: f32,
        cliff_height: f32,
        beach_width: f32,
        shelf_depth: f32,
        erosion_passes: u32,
    },

    // Data & Masks (9)
    SlopeMask {
        min_angle: f32,
        max_angle: f32,
        falloff: f32,
        height_scale: f32,
    },
    HeightMask {
        min_height: f32,
        max_height: f32,
        falloff: f32,
    },
    CurvatureMask {
        mode: CurvatureMode,
        strength: f32,
        radius: f32,
    },
    AmbientOcclusion {
        radius: f32,
        samples: u32,
        strength: f32,
        height_scale: f32,
    },
    AspectMask {
        azimuth_deg: f32,
        spread_deg: f32,
        min_slope_deg: f32,
        height_scale: f32,
    },
    CavityMask {
        radius: f32,
        strength: f32,
        bias: f32,
    },
    RoughnessMask {
        radius: f32,
        gain: f32,
        normalize: bool,
    },
    MaskCurves {
        points: Vec<[f32; 2]>,
    },
    MaskUtility {
        op: MaskUtilityOp,
        low: f32,
        high: f32,
        strength: f32,
        radius: u32,
        seed: u32,
    },

    // Color & Texturing (3)
    ColorRamp {
        stops: Vec<ColorStop>,
    },
    ColorBlend {
        opacity: f32,
        mode: ColorBlendMode,
    },
    SplatStack {
        pack_mode: SplatPackMode,
        layer_count: u32,
        height_contrast: f32,
    },

    // Phase 2: Workflow & External Import (4)
    PortalOut {
        name: String,
        socket: SocketType,
    },
    PortalIn {
        name: String,
        socket: SocketType,
    },
    Reroute {
        socket: SocketType,
    },
    Group {
        name: String,
        def_json: String,
        inputs: Vec<(String, SocketType)>,
        outputs: Vec<(String, SocketType)>,
    },
    FileInput {
        path: String,
        is_color: bool,
        normalize: bool,
        invert: bool,
        r16_size: u32,
    },

    // Phase 3: Interactive Sculpting, Stamps & Splines (4)
    Sculpt {
        grid_res: u32,
        delta: Vec<f32>,
        revision: u64,
        strength: f32,
        brush: BrushKind,
        radius: f32,
        falloff: f32,
        #[serde(default)]
        symmetry: BrushSymmetry,
        #[serde(default)]
        target_height: f32,
        #[serde(default)]
        min_height_lock: f32,
        #[serde(default = "default_max_h_lock")]
        max_height_lock: f32,
        #[serde(default = "default_max_slope_lock")]
        max_slope_lock_deg: f32,
    },
    Stamp {
        builtin: BuiltinStamp,
        custom_path: String,
        center: [f32; 2],
        scale: f32,
        rotation_deg: f32,
        height_scale: f32,
        falloff_edge: f32,
        blend_mode: StampBlendMode,
    },
    MaskPaint {
        grid_res: u32,
        values: Vec<f32>,
        revision: u64,
        brush: BrushKind,
        radius: f32,
        falloff: f32,
        strength: f32,
    },
    Spline {
        kind: SplineKind,
        points: Vec<[f32; 2]>,
        width: f32,
        falloff: f32,
        depth: f32,
        smoothness: u32,
        #[serde(default)]
        curve_mode: SplineCurveMode,
        #[serde(default)]
        closed: bool,
        #[serde(default = "default_spline_max_grade")]
        max_grade_deg: f32,
        #[serde(default = "default_spline_banking")]
        banking_deg: f32,
        #[serde(default = "default_spline_bank_slope")]
        bank_slope: f32,
        #[serde(default = "default_spline_floodplain")]
        floodplain_width: f32,
        #[serde(default = "default_spline_shoulder_noise")]
        shoulder_noise: f32,
        #[serde(default)]
        point_attrs: Vec<SplinePointAttr>,
    },
    PoiZone {
        shape_radial: bool,
        center: [f32; 2],
        radius: f32,
        vertices: Vec<[f32; 2]>,
        blend_mode: PoiBlendMode,
        target_height: f32,
        falloff: f32,
        noise_breakup: f32,
        seed: u32,
    },
    HoleMask {
        threshold: f32,
        invert: bool,
        feather: f32,
    },
    DistanceField {
        threshold: f32,
        max_distance_m: f32,
        signed: bool,
        invert: bool,
    },
    SoilWetness {
        max_slope_deg: f32,
        flow_weight: f32,
        curvature_weight: f32,
        water_level: f32,
    },

    // Phase 4: Advanced Natural Simulations & Scatter (5)
    ColorErosion {
        iterations: u32,
        rain_rate: f32,
        sediment_capacity: f32,
        erosion_rate: f32,
        deposition_rate: f32,
        evaporation: f32,
        color_advect: f32,
        sediment_tint: [f32; 3],
    },
    RiversLakes {
        river_threshold: f32,
        carve_depth: f32,
        carve_width: u32,
        lake_min_depth: f32,
        max_lake_depth: f32,
        #[serde(default)]
        routing: FlowRoutingMode,
        #[serde(default = "default_true")]
        fill_pits: bool,
    },
    Snowfield {
        altitude: f32,
        max_slope: f32,
        depth: f32,
        drift_iters: u32,
        wind_angle: f32,
    },
    Glacier {
        iterations: u32,
        snowline: f32,
        flow_rate: f32,
        carve_strength: f32,
        ice_thickness: f32,
    },
    DebrisScatter {
        min_slope: f32,
        max_slope: f32,
        density: f32,
        min_spacing: f32,
        rock_scale: f32,
        embed_strength: f32,
        seed: u32,
    },
    AssetScatter {
        asset_id: String,
        algorithm: ScatterAlgorithm,
        min_spacing_m: f32,
        density: f32,
        min_elevation: f32,
        max_elevation: f32,
        min_slope_deg: f32,
        max_slope_deg: f32,
        normal_align: f32,
        scale_min: f32,
        scale_max: f32,
        ground_sink_m: f32,
        biome_id: u32,
        seed: u32,
    },
    ChannelPacker {
        default_r: f32,
        default_g: f32,
        default_b: f32,
        default_a: f32,
        invert_a: bool,
    },
    SatelliteColor {
        ref_image_path: String,
        contrast: f32,
        saturation: f32,
        slope_tint: f32,
        seed: u32,
    },
    PhysMatId {
        snow_altitude: f32,
        rock_slope_deg: f32,
        sand_altitude: f32,
        water_level: f32,
    },
    BiomeComposer {
        temperature_bias: f32,
        moisture_bias: f32,
        transition_softness: f32,
        snowline: f32,
        coast_level: f32,
    },

    // Output (1)
    Output,
}

#[derive(Clone, Copy, Debug)]
pub struct NodeCatalogEntry {
    pub name: &'static str,
    pub shortcode: &'static str,
    pub category: NodeCategory,
    pub description: &'static str,
    pub make: fn() -> TerrainNode,
}

impl TerrainNode {
    pub fn title(&self) -> &'static str {
        match self {
            Self::Perlin { .. } => "Perlin",
            Self::Ridged { .. } => "Ridged",
            Self::Voronoi { .. } => "Voronoi",
            Self::Noise { .. } => "Noise",
            Self::GeoPrimitive { .. } => "GeoPrimitive",
            Self::Mountain { .. } => "Mountain",
            Self::Crater { .. } => "Crater",
            Self::Gradient { .. } => "Gradient",
            Self::PolygonShape { .. } => "PolygonShape",
            Self::TectonicPlates { .. } => "TectonicPlates",
            Self::Combine { .. } => "Combine",
            Self::MultiSwitch { .. } => "MultiSwitch",
            Self::Warp { .. } => "Warp",
            Self::EdgeFalloff { .. } => "EdgeFalloff",
            Self::Terrace { .. } => "Terrace",
            Self::Stratify { .. } => "Stratify",
            Self::Fracture { .. } => "Fracture",
            Self::Fault { .. } => "Fault",
            Self::Transpose { .. } => "Transpose",
            Self::Clamp { .. } => "Clamp",
            Self::Blur { .. } => "Blur",
            Self::Transform { .. } => "Transform",
            Self::ModifierOp { modifier, .. } => modifier.label(),
            Self::HydraulicErosion { .. } => "HydraulicErosion",
            Self::DropletErosion { .. } => "DropletErosion",
            Self::ThermalErosion { .. } => "ThermalErosion",
            Self::StreamPowerErosion { .. } => "StreamPowerErosion",
            Self::WindErosion { .. } => "WindErosion",
            Self::CoastalErosion { .. } => "CoastalErosion",
            Self::SlopeMask { .. } => "SlopeMask",
            Self::HeightMask { .. } => "HeightMask",
            Self::CurvatureMask { .. } => "CurvatureMask",
            Self::AmbientOcclusion { .. } => "AmbientOcclusion",
            Self::AspectMask { .. } => "AspectMask",
            Self::CavityMask { .. } => "CavityMask",
            Self::RoughnessMask { .. } => "RoughnessMask",
            Self::MaskCurves { .. } => "MaskCurves",
            Self::MaskUtility { .. } => "MaskUtility",
            Self::ColorRamp { .. } => "ColorRamp",
            Self::ColorBlend { .. } => "ColorBlend",
            Self::SplatStack { .. } => "SplatStack",
            Self::PortalOut { .. } => "PortalOut",
            Self::PortalIn { .. } => "PortalIn",
            Self::Reroute { .. } => "Reroute",
            Self::Group { .. } => "Group",
            Self::FileInput { .. } => "FileInput",
            Self::Sculpt { .. } => "Sculpt",
            Self::Stamp { .. } => "Stamp",
            Self::MaskPaint { .. } => "MaskPaint",
            Self::Spline { .. } => "Spline",
            Self::PoiZone { .. } => "PoiZone",
            Self::HoleMask { .. } => "HoleMask",
            Self::DistanceField { .. } => "DistanceField",
            Self::SoilWetness { .. } => "SoilWetness",
            Self::ColorErosion { .. } => "ColorErosion",
            Self::RiversLakes { .. } => "RiversLakes",
            Self::Snowfield { .. } => "Snowfield",
            Self::Glacier { .. } => "Glacier",
            Self::DebrisScatter { .. } => "DebrisScatter",
            Self::AssetScatter { .. } => "AssetScatter",
            Self::ChannelPacker { .. } => "ChannelPacker",
            Self::SatelliteColor { .. } => "SatelliteColor",
            Self::PhysMatId { .. } => "PhysMatId",
            Self::BiomeComposer { .. } => "BiomeComposer",
            Self::Output => "Output",
        }
    }

    pub fn display_title(&self) -> String {
        match self {
            Self::GeoPrimitive { kind, .. } => kind.label().to_string(),
            Self::PortalOut { name, .. } => format!("PortalOut: {name}"),
            Self::PortalIn { name, .. } => format!("PortalIn: {name}"),
            Self::Group { name, .. } => format!("Group: {name}"),
            _ => self.title().to_string(),
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            // Primitives
            Self::Perlin { .. } => "Generates smooth fractal Perlin noise for rolling hills, base heightfields, and organic masks.",
            Self::Ridged { .. } => "Generates sharp ridged multifractal noise ideal for alpine peaks, crests, and mountain spines.",
            Self::Voronoi { .. } => "Creates cellular Worley/Voronoi patterns (F1, F2, edges) for rock plates, cracks, and crags.",
            Self::Noise { .. } => "Multi-basis world-meter noise generator (Perlin, Simplex, Value, Worley, Gabor, Curl) with fractal modes.",
            Self::Gradient { .. } => "Creates linear, radial, angular, or conical ramps for masking, sloping, and macro layout shaping.",
            Self::PolygonShape { .. } => "Rasterizes a crisp or feathered regular polygon/star shape for plateaus, pads, and masks.",
            Self::TectonicPlates { .. } => "Simulates continental Voronoi plate boundaries with uplift ridges and subduction trenches.",
            Self::FileInput { .. } => "Imports an external heightmap or image (16-bit PNG, .r16 RAW, 8-bit image) into the graph.",

            // Landforms
            Self::Mountain { .. } => "Generates a classic isolated mountain massif with configurable ridge sharpness and falloff.",
            Self::GeoPrimitive { kind, .. } => match kind {
                GeoPrimitiveKind::MountainRange => "Sculpts a directional mountain range with main ridge line, peaks, and rugged flanks.",
                GeoPrimitiveKind::Volcano => "Creates a volcanic cone with caldera rim, crater basin, and radial erosion gullies.",
                GeoPrimitiveKind::Canyon => "Carves a meandering gorge with steep stepped canyon walls and a flat floor.",
                GeoPrimitiveKind::Mesa => "Forms a flat-topped desert plateau with sharp caprock cliffs and a sloped talus skirt.",
                GeoPrimitiveKind::Island => "Generates a natural island mass with irregular coastline and gentle coastal shelf falloff.",
                GeoPrimitiveKind::SandDunes => "Builds wind-shaped dune ridges with asymmetric windward and slip faces.",
                GeoPrimitiveKind::FaultEscarpment => "Forms a tilted tectonic fault scarp with a steep cliff drop along the strike line.",
                GeoPrimitiveKind::FoldedRidges => "Creates repeating folded geological ridges and parallel syncline valleys.",
                GeoPrimitiveKind::Badlands => "Generates sharply eroded arid ridges, tight gullies, and layered badlands crests.",
                GeoPrimitiveKind::GlacialValley => "Carves a wide U-shaped glacial trough with steep flanking cirque walls.",
            },
            Self::Crater { .. } => "Generates an impact crater bowl with raised ejecta rim and organic breakup noise.",

            // Geology & Surface
            Self::Warp { .. } => "Distorts terrain coordinates using multi-pass directional or curl domain warping for organic flow.",
            Self::Stratify { .. } => "Applies tilted, folded sedimentary rock strata shelves with per-layer hardness and a Strata mask.",
            Self::Terrace { .. } => "Shapes heightfields into stepped elevation ledges or agricultural/geological terraces.",
            Self::Fracture { .. } => "Carves warped Voronoi rock fissures and block plate offsets, outputting a Cracks mask.",
            Self::Fault { .. } => "Applies curved tectonic fault lines with vertical uplift throw, lateral shear, and a FaultLine mask.",
            Self::Transpose { .. } => "Transfers high-frequency surface detail from one terrain onto another while preserving macro shape.",
            Self::EdgeFalloff { .. } => "Smoothly fades terrain height toward zero at the world borders for islands or stamps.",
            Self::Transform { .. } => "Scales, rotates, pans, flips, crops, tiles, or resamples a heightfield or mask.",

            // Adjust & Combine
            Self::Combine { .. } => "Blends two heightfields or masks using Add, Subtract, Multiply, Min/Max, SmoothMin/Max, or HeightBlend.",
            Self::MultiSwitch { .. } => "Selects or smoothly blends across up to four input terrains using an index or selector mask.",
            Self::Clamp { .. } => "Clamps, normalizes, inverts, or adjusts bias/gain range of a heightfield or mask.",
            Self::Blur { .. } => "Applies fast separable Gaussian smoothing to soften harsh edges, ridges, or masks.",
            Self::ModifierOp { modifier, .. } => match modifier {
                InlineModifier::Clamp { .. } => "Clamps values strictly between a minimum and maximum range.",
                InlineModifier::Invert => "Flips heightfield or mask values upside down (1 - value).",
                InlineModifier::BiasGain { .. } => "Reshapes midtone distribution and S-curve contrast using Schlick bias and gain.",
                InlineModifier::AutoLevel => "Stretches the input's actual min/max range to fill 0..1.",
                InlineModifier::Terrace { .. } => "Steps continuous slopes into discrete terrace shelves.",
                InlineModifier::Smooth { .. } => "Softens fine surface noise and sharp transitions.",
                InlineModifier::Sharpen { .. } => "Boosts high-frequency ridge crests and local elevation detail.",
                InlineModifier::Flip { .. } => "Mirrors the field horizontally and/or vertically.",
                InlineModifier::DropToFloor => "Shifts the lowest point of the terrain down to zero elevation.",
                InlineModifier::Curve { .. } => "Applies a smooth power gamma curve to raise or lower midtones.",
                InlineModifier::Levels { .. } => "Remaps black point, white point, midtone gamma, and output bounds interactively.",
                InlineModifier::SplineCurve { .. } => "Remaps elevations through a custom multi-point spline transfer curve.",
                InlineModifier::Equalize { .. } => "Redistributes heights by histogram equalization to maximize relief across all elevations.",
                InlineModifier::Contrast { .. } => "Expands or compresses elevation contrast around a pivot height.",
                InlineModifier::HeightScale { .. } => "Multiplies height amplitude and adds a vertical offset.",
                InlineModifier::Fold { .. } => "Reflects peaks above a threshold back downward to form ridges and plateaus.",
                InlineModifier::Inflate { .. } => "Expands high areas (inflate) or tightens crests (pinch) via morphological min/max.",
                InlineModifier::Abs { .. } => "Folds elevations around a pivot to carve sharp ridge creases or valleys.",
                InlineModifier::Quantize { .. } => "Posterizes continuous heights into a fixed number of discrete bands.",
                InlineModifier::MicroDetail { .. } => "Adds subtle bounded high-frequency rock/soil surface detail without shifting macro shape.",
                InlineModifier::EdgeFalloff { .. } => "Fades elevations gently down toward zero along the world perimeter.",
            },

            // Simulation
            Self::HydraulicErosion { .. } => "Runs shallow-water dual-load hydraulic erosion carving gullies, fans, flow, wear, and deposition masks.",
            Self::StreamPowerErosion { .. } => "Carves fast tectonic drainage networks using the stream-power law with optional rock strata resistance.",
            Self::DropletErosion { .. } => "Simulates deterministic raindrop particles rolling downhill to carve natural channels and masks.",
            Self::ThermalErosion { .. } => "Relaxes slopes steeper than the angle of repose, producing talus scree cones and exposed bedrock.",
            Self::WindErosion { .. } => "Simulates directional aeolian wind scouring and drifted sand ripple accumulation.",
            Self::CoastalErosion { .. } => "Shapes sea-level coastlines with wave-cut beaches, sea cliffs, and shallow underwater shoals.",
            Self::ColorErosion { .. } => "Advects color/albedo maps downhill along water erosion channels for natural mineral staining.",
            Self::RiversLakes { .. } => "Fills sinks, routes drainage (D8/D-Inf), carves rivers/lakes, and outputs WaterSurface and FlowMap.",
            Self::Snowfield { .. } => "Accumulates altitude/slope snow with wind drift transport and outputs a snow depth mask.",
            Self::Glacier { .. } => "Simulates slow glacial ice flow widening U-shaped valleys and depositing moraines.",

            // Sculpt & Level
            Self::Sculpt { .. } => "Interactive 3D terrain brush layer for raising, lowering, smoothing, flattening, ramps, and symmetry.",
            Self::MaskPaint { .. } => "Interactive 3D brush layer for hand-painting grayscale masks directly on the terrain mesh.",
            Self::Stamp { .. } => "Places built-in or custom heightmap stamps interactively in the 3D viewport with move/scale/rotate gizmo.",
            Self::Spline { .. } => "Draws interactive 3D Bezier/Catmull-Rom road or river splines with cut/fill grading and flow maps.",
            Self::PoiZone { .. } => "Flattens or raises radial/polygon pads for towns, arenas, or landing zones with soft noise breakup.",
            Self::HoleMask { .. } => "Cuts visibility holes in terrain for cave entrances, tunnels, and underground structures.",

            // Selectors & Masks
            Self::SlopeMask { .. } => "Selects terrain areas between a minimum and maximum slope angle in degrees.",
            Self::HeightMask { .. } => "Selects terrain areas within a target elevation range with smooth feathering.",
            Self::CurvatureMask { .. } => "Isolates convex ridges, concave valleys, or mean surface curvature.",
            Self::AmbientOcclusion { .. } => "Computes heightfield horizon-based ambient occlusion to highlight sheltered crevices and valleys.",
            Self::AspectMask { .. } => "Selects slopes facing a specific compass azimuth (great for north-facing snow or moss).",
            Self::CavityMask { .. } => "Highlights fine local dips, cracks, and recessed rock pockets.",
            Self::RoughnessMask { .. } => "Measures local elevation variance to isolate jagged rocky areas from smooth plains.",
            Self::DistanceField { .. } => "Computes exact Euclidean distance (SDF) outward from any thresholded mask, river, or coastline.",
            Self::SoilWetness { .. } => "Synthesizes soil regolith depth and moisture wetness masks from slope, flow, and water level.",
            Self::MaskCurves { .. } => "Shapes any mask using an interactive multi-point spline curve editor.",
            Self::MaskUtility { .. } => "Applies mask ops: Levels, AutoLevel, HistogramScan, Dilate, Erode, Sharpen, NoiseBreakup, or Quantize.",
            Self::PhysMatId { .. } => "Builds discrete physical surface IDs (Grass, Dirt, Rock, Sand, Mud, Snow, Gravel, Water) for audio/VFX.",

            // Biomes & Scatter
            Self::BiomeComposer { .. } => "Combines elevation, slope, temperature, and moisture into normalized biome weights and BiomeID map.",
            Self::AssetScatter { .. } => "Places vegetation/prop instances using Poisson-Disk, jittered, or clustered sampling with rule filters.",
            Self::DebrisScatter { .. } => "Generates scattered rock/boulder points along steep slopes and embeds subtle surface bumps.",

            // Color & Texturing
            Self::ColorRamp { .. } => "Maps heightfield or mask values to a multi-stop gradient color map with biome presets.",
            Self::ColorBlend { .. } => "Composites two color maps using blend modes and optional opacity/mask weighting.",
            Self::SplatStack { .. } => "Combines procedural masks into normalized RGBA splatmaps or texture-ID/weight layers for game engines.",
            Self::ChannelPacker { .. } => "Packs up to four grayscale masks into the R, G, B, and A channels of a single texture.",
            Self::SatelliteColor { .. } => "Matches real-world reference photo colors onto terrain elevation, slope, and flow maps.",

            // Workflow
            Self::PortalOut { .. } => "Sends a named Height, Mask, or Color signal wirelessly to matching PortalIn nodes across sheets.",
            Self::PortalIn { .. } => "Receives a named signal broadcast by a PortalOut node to keep complex graphs tidy.",
            Self::Reroute { .. } => "Creates a clean spline waypoint knot along any wire; double-click a wire to insert one.",
            Self::Group { .. } => "Reusable sub-graph macro — double-click to edit inside or expose parameters in the Inspector.",

            // Output
            Self::Output => "Final graph sink routing Height, Color, RGBA splat masks, and HoleMask to the 3D viewport and exporter.",
        }
    }

    pub fn category(&self) -> NodeCategory {
        match self {
            Self::Perlin { .. }
            | Self::Ridged { .. }
            | Self::Voronoi { .. }
            | Self::Noise { .. }
            | Self::Gradient { .. }
            | Self::PolygonShape { .. }
            | Self::TectonicPlates { .. }
            | Self::FileInput { .. } => NodeCategory::Primitive,

            Self::GeoPrimitive { .. }
            | Self::Mountain { .. }
            | Self::Crater { .. } => NodeCategory::Landform,

            Self::Warp { .. }
            | Self::EdgeFalloff { .. }
            | Self::Terrace { .. }
            | Self::Stratify { .. }
            | Self::Fracture { .. }
            | Self::Fault { .. }
            | Self::Transpose { .. }
            | Self::Transform { .. }
            | Self::ModifierOp {
                modifier: InlineModifier::MicroDetail { .. },
                ..
            } => NodeCategory::Surface,

            Self::Combine { .. }
            | Self::MultiSwitch { .. }
            | Self::Clamp { .. }
            | Self::Blur { .. }
            | Self::ModifierOp { .. } => NodeCategory::Modifier,

            Self::HydraulicErosion { .. }
            | Self::DropletErosion { .. }
            | Self::ThermalErosion { .. }
            | Self::StreamPowerErosion { .. }
            | Self::WindErosion { .. }
            | Self::CoastalErosion { .. }
            | Self::ColorErosion { .. }
            | Self::RiversLakes { .. }
            | Self::Snowfield { .. }
            | Self::Glacier { .. } => NodeCategory::Erosion,

            Self::Sculpt { .. }
            | Self::MaskPaint { .. }
            | Self::Stamp { .. }
            | Self::Spline { .. }
            | Self::PoiZone { .. }
            | Self::HoleMask { .. } => NodeCategory::Sculpt,

            Self::SlopeMask { .. }
            | Self::HeightMask { .. }
            | Self::CurvatureMask { .. }
            | Self::AmbientOcclusion { .. }
            | Self::AspectMask { .. }
            | Self::CavityMask { .. }
            | Self::RoughnessMask { .. }
            | Self::MaskCurves { .. }
            | Self::MaskUtility { .. }
            | Self::DistanceField { .. }
            | Self::SoilWetness { .. }
            | Self::PhysMatId { .. } => NodeCategory::Mask,

            Self::BiomeComposer { .. }
            | Self::AssetScatter { .. }
            | Self::DebrisScatter { .. } => NodeCategory::Biome,

            Self::ColorRamp { .. }
            | Self::ColorBlend { .. }
            | Self::SplatStack { .. }
            | Self::ChannelPacker { .. }
            | Self::SatelliteColor { .. } => NodeCategory::Color,

            Self::PortalOut { .. }
            | Self::PortalIn { .. }
            | Self::Group { .. }
            | Self::Reroute { .. } => NodeCategory::Workflow,

            Self::Output => NodeCategory::Output,
        }
    }

    pub fn input_specs(&self) -> Vec<PinSpec> {
        let p = PinSpec::new;
        match self {
            Self::Perlin { .. }
            | Self::Ridged { .. }
            | Self::Voronoi { .. }
            | Self::Noise { .. }
            | Self::GeoPrimitive { .. }
            | Self::Mountain { .. }
            | Self::Crater { .. }
            | Self::Gradient { .. }
            | Self::PolygonShape { .. }
            | Self::TectonicPlates { .. }
            | Self::FileInput { .. }
            | Self::PortalIn { .. } => Vec::new(),
            Self::Combine { .. } => vec![
                p("A", SocketType::Heightfield, false),
                p("B", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::MultiSwitch { .. } => vec![
                p("In0", SocketType::Heightfield, false),
                p("In1", SocketType::Heightfield, true),
                p("In2", SocketType::Heightfield, true),
                p("In3", SocketType::Heightfield, true),
                p("Selector", SocketType::Mask, true),
            ],
            Self::Warp { .. } => vec![
                p("In", SocketType::Heightfield, false),
                p("WarpField", SocketType::Heightfield, true),
                p("Mask", SocketType::Mask, true),
            ],
            Self::Terrace { .. }
            | Self::Stratify { .. }
            | Self::Fracture { .. }
            | Self::Fault { .. }
            | Self::ModifierOp { .. } => vec![
                p("In", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::Transpose { .. } => vec![
                p("Target", SocketType::Heightfield, false),
                p("Detail", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::EdgeFalloff { .. }
            | Self::Clamp { .. }
            | Self::Blur { .. }
            | Self::Transform { .. } => {
                vec![p("In", SocketType::Heightfield, false)]
            }
            Self::Sculpt { .. } => vec![p("In", SocketType::Heightfield, true)],
            Self::Stamp { .. } => vec![p("In", SocketType::Heightfield, true)],
            Self::MaskPaint { .. } => vec![p("BaseMask", SocketType::Mask, true)],
            Self::Spline { .. } => vec![p("Height", SocketType::Heightfield, true)],
            Self::PoiZone { .. } => vec![p("Height", SocketType::Heightfield, true)],
            Self::HoleMask { .. } => vec![
                p("Height", SocketType::Heightfield, true),
                p("CutoutMask", SocketType::Mask, false),
            ],
            Self::DistanceField { .. } => vec![p("Mask", SocketType::Mask, false)],
            Self::SoilWetness { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Flow", SocketType::Mask, true),
                p("Deposition", SocketType::Mask, true),
            ],
            Self::HydraulicErosion { .. }
            | Self::DropletErosion { .. }
            | Self::StreamPowerErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("RainMask", SocketType::Mask, true),
                p("Hardness", SocketType::Mask, true),
            ],
            Self::ThermalErosion { .. } | Self::WindErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, true),
                p("Hardness", SocketType::Mask, true),
            ],
            Self::CoastalErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::ColorErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Color", SocketType::Color, false),
                p("RainMask", SocketType::Mask, true),
            ],
            Self::RiversLakes { .. } => vec![p("Height", SocketType::Heightfield, false)],
            Self::Snowfield { .. } | Self::Glacier { .. } | Self::DebrisScatter { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::AssetScatter { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("DensityMask", SocketType::Mask, true),
                p("Exclusion", SocketType::Mask, true),
                p("WaterDepth", SocketType::Mask, true),
            ],
            Self::ChannelPacker { .. } => vec![
                p("R", SocketType::Mask, true),
                p("G", SocketType::Mask, true),
                p("B", SocketType::Mask, true),
                p("A", SocketType::Mask, true),
            ],
            Self::SatelliteColor { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Slope", SocketType::Mask, true),
                p("Flow", SocketType::Mask, true),
            ],
            Self::PhysMatId { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Wetness", SocketType::Mask, true),
                p("Snow", SocketType::Mask, true),
                p("RoadMask", SocketType::Mask, true),
            ],
            Self::BiomeComposer { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Temperature", SocketType::Mask, true),
                p("Moisture", SocketType::Mask, true),
                p("CustomMask", SocketType::Mask, true),
            ],
            Self::SlopeMask { .. }
            | Self::HeightMask { .. }
            | Self::CurvatureMask { .. }
            | Self::AmbientOcclusion { .. }
            | Self::AspectMask { .. }
            | Self::CavityMask { .. }
            | Self::RoughnessMask { .. } => vec![p("Height", SocketType::Heightfield, false)],
            Self::MaskCurves { .. } | Self::MaskUtility { .. } => {
                vec![p("In", SocketType::Mask, false)]
            }
            Self::ColorRamp { .. } => vec![p("In", SocketType::Heightfield, false)],
            Self::ColorBlend { .. } => vec![
                p("BaseColor", SocketType::Color, false),
                p("OverlayColor", SocketType::Color, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::SplatStack { .. } => vec![
                p("L0", SocketType::Mask, false),
                p("L1", SocketType::Mask, true),
                p("L2", SocketType::Mask, true),
                p("L3", SocketType::Mask, true),
                p("L4", SocketType::Mask, true),
                p("L5", SocketType::Mask, true),
                p("L6", SocketType::Mask, true),
                p("L7", SocketType::Mask, true),
                p("L8", SocketType::Mask, true),
                p("L9", SocketType::Mask, true),
                p("L10", SocketType::Mask, true),
                p("L11", SocketType::Mask, true),
                p("L12", SocketType::Mask, true),
                p("L13", SocketType::Mask, true),
                p("L14", SocketType::Mask, true),
                p("L15", SocketType::Mask, true),
                p("Height", SocketType::Heightfield, true),
            ],
            Self::PortalOut { socket, .. } => vec![p("In", *socket, false)],
            Self::Reroute { socket } => vec![p("In", *socket, true)],
            Self::Group { inputs, .. } => inputs
                .iter()
                .map(|(n, s)| PinSpec::new(n, *s, false))
                .collect(),
            Self::Output => vec![
                p("Height", SocketType::Heightfield, false),
                p("Color", SocketType::Color, true),
                p("MaskR", SocketType::Mask, true),
                p("MaskG", SocketType::Mask, true),
                p("MaskB", SocketType::Mask, true),
                p("MaskA", SocketType::Mask, true),
                p("HoleMask", SocketType::Mask, true),
            ],
        }
    }

    pub fn output_specs(&self) -> Vec<PinSpec> {
        let p = PinSpec::new;
        match self {
            Self::Perlin { .. }
            | Self::Ridged { .. }
            | Self::Voronoi { .. }
            | Self::Noise { .. }
            | Self::GeoPrimitive { .. }
            | Self::Mountain { .. }
            | Self::Crater { .. }
            | Self::Gradient { .. }
            | Self::PolygonShape { .. }
            | Self::TectonicPlates { .. }
            | Self::Combine { .. }
            | Self::MultiSwitch { .. }
            | Self::Warp { .. }
            | Self::EdgeFalloff { .. }
            | Self::Terrace { .. }
            | Self::Clamp { .. }
            | Self::Blur { .. }
            | Self::Transform { .. }
            | Self::ModifierOp { .. }
            | Self::Sculpt { .. } => vec![p("Height", SocketType::Heightfield, false)],
            Self::Stratify { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Strata", SocketType::Mask, false),
            ],
            Self::Fracture { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Cracks", SocketType::Mask, false),
            ],
            Self::Fault { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("FaultLine", SocketType::Mask, false),
            ],
            Self::Transpose { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("DetailDelta", SocketType::Mask, false),
            ],
            Self::Stamp { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, false),
            ],
            Self::Spline { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, false),
                p("Distance", SocketType::Mask, false),
                p("Shoulder", SocketType::Mask, false),
                p("Exclusion", SocketType::Mask, false),
                p("FlowMap", SocketType::Color, false),
            ],
            Self::PoiZone { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("PadMask", SocketType::Mask, false),
                p("Distance", SocketType::Mask, false),
            ],
            Self::HoleMask { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("HoleMask", SocketType::Mask, false),
            ],
            Self::HydraulicErosion { .. } | Self::DropletErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Flow", SocketType::Mask, false),
                p("Wear", SocketType::Mask, false),
                p("Deposition", SocketType::Mask, false),
            ],
            Self::ThermalErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Talus", SocketType::Mask, false),
                p("ExposedBedrock", SocketType::Mask, false),
            ],
            Self::StreamPowerErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Drainage", SocketType::Mask, false),
                p("Wear", SocketType::Mask, false),
                p("Deposition", SocketType::Mask, false),
            ],
            Self::WindErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Scour", SocketType::Mask, false),
                p("Sand", SocketType::Mask, false),
            ],
            Self::CoastalErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Beach", SocketType::Mask, false),
                p("SeaCliff", SocketType::Mask, false),
                p("Shoal", SocketType::Mask, false),
            ],
            Self::ColorErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Color", SocketType::Color, false),
                p("Flow", SocketType::Mask, false),
            ],
            Self::RiversLakes { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("RiverMask", SocketType::Mask, false),
                p("LakeDepth", SocketType::Mask, false),
                p("WaterSurface", SocketType::Heightfield, false),
                p("Shoreline", SocketType::Mask, false),
                p("FlowMap", SocketType::Color, false),
            ],
            Self::Snowfield { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("SnowDepth", SocketType::Mask, false),
            ],
            Self::Glacier { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("IceMask", SocketType::Mask, false),
            ],
            Self::DebrisScatter { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("DensityMask", SocketType::Mask, false),
            ],
            Self::AssetScatter { .. } => vec![p("DensityPreview", SocketType::Mask, false)],
            Self::PhysMatId { .. } => vec![p("PhysMatID", SocketType::Mask, false)],
            Self::BiomeComposer { .. } => vec![
                p("BiomeID", SocketType::Mask, false),
                p("Alpine", SocketType::Mask, false),
                p("Forest", SocketType::Mask, false),
                p("Meadow", SocketType::Mask, false),
                p("Desert", SocketType::Mask, false),
                p("Wetland", SocketType::Mask, false),
                p("Coastal", SocketType::Mask, false),
                p("BiomeColor", SocketType::Color, false),
            ],
            Self::ChannelPacker { .. } | Self::SatelliteColor { .. } => {
                vec![p("Color", SocketType::Color, false)]
            }
            Self::SlopeMask { .. }
            | Self::HeightMask { .. }
            | Self::CurvatureMask { .. }
            | Self::AmbientOcclusion { .. }
            | Self::AspectMask { .. }
            | Self::CavityMask { .. }
            | Self::RoughnessMask { .. }
            | Self::MaskCurves { .. }
            | Self::MaskUtility { .. }
            | Self::MaskPaint { .. }
            | Self::DistanceField { .. } => vec![p("Mask", SocketType::Mask, false)],
            Self::SoilWetness { .. } => vec![
                p("SoilDepth", SocketType::Mask, false),
                p("Wetness", SocketType::Mask, false),
            ],
            Self::ColorRamp { .. } | Self::ColorBlend { .. } => {
                vec![p("Color", SocketType::Color, false)]
            }
            Self::SplatStack { .. } => vec![
                p("SplatRGBA", SocketType::Color, false),
                p("IdWeight", SocketType::Color, false),
            ],
            Self::PortalOut { .. } | Self::Output => Vec::new(),
            Self::PortalIn { socket, .. } | Self::Reroute { socket } => {
                vec![p("Out", *socket, false)]
            }
            Self::Group { outputs, .. } => outputs
                .iter()
                .map(|(n, s)| PinSpec::new(n, *s, false))
                .collect(),
            Self::FileInput { is_color, .. } => {
                if *is_color {
                    vec![p("Color", SocketType::Color, false)]
                } else {
                    vec![p("Height", SocketType::Heightfield, false)]
                }
            }
        }
    }

    pub fn hash_params<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Perlin {
                scale,
                octaves,
                persistence,
                lacunarity,
                seed,
                offset,
            } => {
                scale.to_bits().hash(state);
                octaves.hash(state);
                persistence.to_bits().hash(state);
                lacunarity.to_bits().hash(state);
                seed.hash(state);
                offset[0].to_bits().hash(state);
                offset[1].to_bits().hash(state);
            }
            Self::Ridged {
                scale,
                octaves,
                lacunarity,
                gain,
                sharpness,
                seed,
            } => {
                scale.to_bits().hash(state);
                octaves.hash(state);
                lacunarity.to_bits().hash(state);
                gain.to_bits().hash(state);
                sharpness.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Voronoi {
                scale,
                jitter,
                mode,
                metric,
                invert,
                seed,
            } => {
                scale.to_bits().hash(state);
                jitter.to_bits().hash(state);
                mode.hash(state);
                metric.hash(state);
                invert.hash(state);
                seed.hash(state);
            }
            Self::Noise {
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
                basis.hash(state);
                fractal.hash(state);
                scale_m.to_bits().hash(state);
                octaves.hash(state);
                persistence.to_bits().hash(state);
                lacunarity.to_bits().hash(state);
                anisotropy.to_bits().hash(state);
                rotation_deg.to_bits().hash(state);
                offset[0].to_bits().hash(state);
                offset[1].to_bits().hash(state);
                seed.hash(state);
            }
            Self::PolygonShape {
                sides,
                radius,
                softness,
                angle_deg,
                star_ratio,
            } => {
                sides.hash(state);
                radius.to_bits().hash(state);
                softness.to_bits().hash(state);
                angle_deg.to_bits().hash(state);
                star_ratio.to_bits().hash(state);
            }
            Self::TectonicPlates {
                plates,
                uplift_height,
                subduction_depth,
                ridge_width,
                seed,
            } => {
                plates.hash(state);
                uplift_height.to_bits().hash(state);
                subduction_depth.to_bits().hash(state);
                ridge_width.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Mountain {
                scale,
                height,
                ridge_strength,
                falloff,
                seed,
            } => {
                scale.to_bits().hash(state);
                height.to_bits().hash(state);
                ridge_strength.to_bits().hash(state);
                falloff.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Crater {
                radius,
                rim_height,
                rim_width,
                floor_depth,
                breakup,
                seed,
            } => {
                radius.to_bits().hash(state);
                rim_height.to_bits().hash(state);
                rim_width.to_bits().hash(state);
                floor_depth.to_bits().hash(state);
                breakup.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Gradient {
                kind,
                angle,
                falloff,
                invert,
            } => {
                kind.hash(state);
                angle.to_bits().hash(state);
                falloff.to_bits().hash(state);
                invert.hash(state);
            }
            Self::Combine {
                mode,
                ratio,
                smoothness,
            } => {
                mode.hash(state);
                ratio.to_bits().hash(state);
                smoothness.to_bits().hash(state);
            }
            Self::MultiSwitch { index, blend } => {
                index.hash(state);
                blend.to_bits().hash(state);
            }
            Self::Warp {
                strength,
                frequency,
                octaves,
                seed,
                passes,
                direction_deg,
                directional_bias,
                curl_mode,
            } => {
                strength.to_bits().hash(state);
                frequency.to_bits().hash(state);
                octaves.hash(state);
                seed.hash(state);
                passes.hash(state);
                direction_deg.to_bits().hash(state);
                directional_bias.to_bits().hash(state);
                curl_mode.hash(state);
            }
            Self::EdgeFalloff {
                shape,
                width,
                power,
                seed,
            } => {
                shape.hash(state);
                width.to_bits().hash(state);
                power.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Terrace {
                steps,
                sharpness,
                uniformity,
            } => {
                steps.hash(state);
                sharpness.to_bits().hash(state);
                uniformity.to_bits().hash(state);
            }
            Self::Stratify {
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
                layers.hash(state);
                strength.to_bits().hash(state);
                sharpness.to_bits().hash(state);
                tilt_deg.to_bits().hash(state);
                tilt_azimuth.to_bits().hash(state);
                warp_strength.to_bits().hash(state);
                warp_scale.to_bits().hash(state);
                thickness_variation.to_bits().hash(state);
                slope_bias.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Fracture {
                scale,
                depth,
                crack_width,
                sharpness,
                warp_strength,
                block_tilt,
                slope_bias,
                seed,
            } => {
                scale.to_bits().hash(state);
                depth.to_bits().hash(state);
                crack_width.to_bits().hash(state);
                sharpness.to_bits().hash(state);
                warp_strength.to_bits().hash(state);
                block_tilt.to_bits().hash(state);
                slope_bias.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Fault {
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
                angle_deg.to_bits().hash(state);
                offset.to_bits().hash(state);
                throw.to_bits().hash(state);
                shear.to_bits().hash(state);
                width.to_bits().hash(state);
                curve_amp.to_bits().hash(state);
                curve_freq.to_bits().hash(state);
                count.hash(state);
                seed.hash(state);
            }
            Self::Transpose {
                detail_radius,
                strength,
                slope_adapt,
                volume_preserve,
                clamp_detail,
            } => {
                detail_radius.to_bits().hash(state);
                strength.to_bits().hash(state);
                slope_adapt.to_bits().hash(state);
                volume_preserve.to_bits().hash(state);
                clamp_detail.to_bits().hash(state);
            }
            Self::Clamp {
                min,
                max,
                normalize,
                invert,
                bias,
                gain,
            } => {
                min.to_bits().hash(state);
                max.to_bits().hash(state);
                normalize.hash(state);
                invert.hash(state);
                bias.to_bits().hash(state);
                gain.to_bits().hash(state);
            }
            Self::Blur { radius, iterations } => {
                radius.to_bits().hash(state);
                iterations.hash(state);
            }
            Self::Transform {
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
                scale.to_bits().hash(state);
                rotation_deg.to_bits().hash(state);
                offset[0].to_bits().hash(state);
                offset[1].to_bits().hash(state);
                tile_mode.hash(state);
                flip_x.hash(state);
                flip_y.hash(state);
                crop_min[0].to_bits().hash(state);
                crop_min[1].to_bits().hash(state);
                crop_max[0].to_bits().hash(state);
                crop_max[1].to_bits().hash(state);
                filter.hash(state);
            }
            Self::ModifierOp { modifier, mix } => {
                modifier.hash_into(state);
                mix.to_bits().hash(state);
            }
            Self::HydraulicErosion {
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
                preset,
            } => {
                iterations.hash(state);
                rain_rate.to_bits().hash(state);
                sediment_capacity.to_bits().hash(state);
                erosion_rate.to_bits().hash(state);
                deposition_rate.to_bits().hash(state);
                evaporation.to_bits().hash(state);
                min_slope.to_bits().hash(state);
                downcutting.to_bits().hash(state);
                lateral_erosion.to_bits().hash(state);
                rock_softness.to_bits().hash(state);
                suspended_ratio.to_bits().hash(state);
                strata_strength.to_bits().hash(state);
                strata_freq.to_bits().hash(state);
                strata_tilt_deg.to_bits().hash(state);
                preset.hash(state);
            }
            Self::DropletErosion {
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
                droplets.hash(state);
                inertia.to_bits().hash(state);
                sediment_capacity.to_bits().hash(state);
                min_slope.to_bits().hash(state);
                erode_speed.to_bits().hash(state);
                deposit_speed.to_bits().hash(state);
                evaporate_speed.to_bits().hash(state);
                gravity.to_bits().hash(state);
                max_steps.hash(state);
                radius.hash(state);
                seed.hash(state);
            }
            Self::ThermalErosion {
                iterations,
                talus_angle,
                strength,
                hardness_repose_boost,
                strata_strength,
                strata_freq,
            } => {
                iterations.hash(state);
                talus_angle.to_bits().hash(state);
                strength.to_bits().hash(state);
                hardness_repose_boost.to_bits().hash(state);
                strata_strength.to_bits().hash(state);
                strata_freq.to_bits().hash(state);
            }
            Self::StreamPowerErosion {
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
                iterations.hash(state);
                erodibility.to_bits().hash(state);
                uplift.to_bits().hash(state);
                area_exponent.to_bits().hash(state);
                slope_exponent.to_bits().hash(state);
                talus_angle.to_bits().hash(state);
                strata_strength.to_bits().hash(state);
                strata_freq.to_bits().hash(state);
                alluvial_fill.to_bits().hash(state);
            }
            Self::WindErosion {
                iterations,
                wind_angle,
                wind_strength,
                abrasion,
                suspension,
                deposition,
                ripple_strength,
                repose_angle,
            } => {
                iterations.hash(state);
                wind_angle.to_bits().hash(state);
                wind_strength.to_bits().hash(state);
                abrasion.to_bits().hash(state);
                suspension.to_bits().hash(state);
                deposition.to_bits().hash(state);
                ripple_strength.to_bits().hash(state);
                repose_angle.to_bits().hash(state);
            }
            Self::CoastalErosion {
                water_level,
                wave_strength,
                cliff_height,
                beach_width,
                shelf_depth,
                erosion_passes,
            } => {
                water_level.to_bits().hash(state);
                wave_strength.to_bits().hash(state);
                cliff_height.to_bits().hash(state);
                beach_width.to_bits().hash(state);
                shelf_depth.to_bits().hash(state);
                erosion_passes.hash(state);
            }
            Self::SlopeMask {
                min_angle,
                max_angle,
                falloff,
                height_scale,
            } => {
                min_angle.to_bits().hash(state);
                max_angle.to_bits().hash(state);
                falloff.to_bits().hash(state);
                height_scale.to_bits().hash(state);
            }
            Self::HeightMask {
                min_height,
                max_height,
                falloff,
            } => {
                min_height.to_bits().hash(state);
                max_height.to_bits().hash(state);
                falloff.to_bits().hash(state);
            }
            Self::CurvatureMask {
                mode,
                strength,
                radius,
            } => {
                mode.hash(state);
                strength.to_bits().hash(state);
                radius.to_bits().hash(state);
            }
            Self::AmbientOcclusion {
                radius,
                samples,
                strength,
                height_scale,
            } => {
                radius.to_bits().hash(state);
                samples.hash(state);
                strength.to_bits().hash(state);
                height_scale.to_bits().hash(state);
            }
            Self::AspectMask {
                azimuth_deg,
                spread_deg,
                min_slope_deg,
                height_scale,
            } => {
                azimuth_deg.to_bits().hash(state);
                spread_deg.to_bits().hash(state);
                min_slope_deg.to_bits().hash(state);
                height_scale.to_bits().hash(state);
            }
            Self::CavityMask {
                radius,
                strength,
                bias,
            } => {
                radius.to_bits().hash(state);
                strength.to_bits().hash(state);
                bias.to_bits().hash(state);
            }
            Self::RoughnessMask {
                radius,
                gain,
                normalize,
            } => {
                radius.to_bits().hash(state);
                gain.to_bits().hash(state);
                normalize.hash(state);
            }
            Self::MaskCurves { points } => {
                points.len().hash(state);
                for pt in points {
                    pt[0].to_bits().hash(state);
                    pt[1].to_bits().hash(state);
                }
            }
            Self::MaskUtility {
                op,
                low,
                high,
                strength,
                radius,
                seed,
            } => {
                op.hash(state);
                low.to_bits().hash(state);
                high.to_bits().hash(state);
                strength.to_bits().hash(state);
                radius.hash(state);
                seed.hash(state);
            }
            Self::ColorRamp { stops } => {
                stops.len().hash(state);
                for stop in stops {
                    stop.pos.to_bits().hash(state);
                    for c in stop.color {
                        c.to_bits().hash(state);
                    }
                }
            }
            Self::ColorBlend { opacity, mode } => {
                opacity.to_bits().hash(state);
                mode.hash(state);
            }
            Self::SplatStack {
                pack_mode,
                layer_count,
                height_contrast,
            } => {
                pack_mode.hash(state);
                layer_count.hash(state);
                height_contrast.to_bits().hash(state);
            }
            Self::PortalOut { name, socket } | Self::PortalIn { name, socket } => {
                name.hash(state);
                socket.hash(state);
            }
            Self::Reroute { socket } => {
                socket.hash(state);
            }
            Self::AssetScatter {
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
                asset_id.hash(state);
                algorithm.hash(state);
                min_spacing_m.to_bits().hash(state);
                density.to_bits().hash(state);
                min_elevation.to_bits().hash(state);
                max_elevation.to_bits().hash(state);
                min_slope_deg.to_bits().hash(state);
                max_slope_deg.to_bits().hash(state);
                normal_align.to_bits().hash(state);
                scale_min.to_bits().hash(state);
                scale_max.to_bits().hash(state);
                ground_sink_m.to_bits().hash(state);
                biome_id.hash(state);
                seed.hash(state);
            }
            Self::ChannelPacker {
                default_r,
                default_g,
                default_b,
                default_a,
                invert_a,
            } => {
                default_r.to_bits().hash(state);
                default_g.to_bits().hash(state);
                default_b.to_bits().hash(state);
                default_a.to_bits().hash(state);
                invert_a.hash(state);
            }
            Self::SatelliteColor {
                ref_image_path,
                contrast,
                saturation,
                slope_tint,
                seed,
            } => {
                ref_image_path.hash(state);
                contrast.to_bits().hash(state);
                saturation.to_bits().hash(state);
                slope_tint.to_bits().hash(state);
                seed.hash(state);
            }
            Self::PhysMatId {
                snow_altitude,
                rock_slope_deg,
                sand_altitude,
                water_level,
            } => {
                snow_altitude.to_bits().hash(state);
                rock_slope_deg.to_bits().hash(state);
                sand_altitude.to_bits().hash(state);
                water_level.to_bits().hash(state);
            }
            Self::BiomeComposer {
                temperature_bias,
                moisture_bias,
                transition_softness,
                snowline,
                coast_level,
            } => {
                temperature_bias.to_bits().hash(state);
                moisture_bias.to_bits().hash(state);
                transition_softness.to_bits().hash(state);
                snowline.to_bits().hash(state);
                coast_level.to_bits().hash(state);
            }
            Self::Group {
                name,
                def_json,
                inputs,
                outputs,
            } => {
                name.hash(state);
                def_json.hash(state);
                inputs.hash(state);
                outputs.hash(state);
            }
            Self::FileInput {
                path,
                is_color,
                normalize,
                invert,
                r16_size,
            } => {
                path.hash(state);
                is_color.hash(state);
                normalize.hash(state);
                invert.hash(state);
                r16_size.hash(state);
            }
            Self::Sculpt {
                grid_res,
                revision,
                strength,
                symmetry,
                target_height,
                min_height_lock,
                max_height_lock,
                max_slope_lock_deg,
                ..
            } => {
                grid_res.hash(state);
                revision.hash(state);
                strength.to_bits().hash(state);
                symmetry.hash(state);
                target_height.to_bits().hash(state);
                min_height_lock.to_bits().hash(state);
                max_height_lock.to_bits().hash(state);
                max_slope_lock_deg.to_bits().hash(state);
            }
            Self::Stamp {
                builtin,
                custom_path,
                center,
                scale,
                rotation_deg,
                height_scale,
                falloff_edge,
                blend_mode,
            } => {
                builtin.hash(state);
                custom_path.hash(state);
                center[0].to_bits().hash(state);
                center[1].to_bits().hash(state);
                scale.to_bits().hash(state);
                rotation_deg.to_bits().hash(state);
                height_scale.to_bits().hash(state);
                falloff_edge.to_bits().hash(state);
                blend_mode.hash(state);
            }
            Self::GeoPrimitive {
                kind,
                scale_m,
                height,
                sharpness,
                asymmetry,
                detail,
                angle_deg,
                seed,
            } => {
                kind.hash(state);
                scale_m.to_bits().hash(state);
                height.to_bits().hash(state);
                sharpness.to_bits().hash(state);
                asymmetry.to_bits().hash(state);
                detail.to_bits().hash(state);
                angle_deg.to_bits().hash(state);
                seed.hash(state);
            }
            Self::MaskPaint {
                grid_res,
                revision,
                strength,
                ..
            } => {
                grid_res.hash(state);
                revision.hash(state);
                strength.to_bits().hash(state);
            }
            Self::Spline {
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
                kind.hash(state);
                points.len().hash(state);
                for pt in points {
                    pt[0].to_bits().hash(state);
                    pt[1].to_bits().hash(state);
                }
                width.to_bits().hash(state);
                falloff.to_bits().hash(state);
                depth.to_bits().hash(state);
                smoothness.hash(state);
                curve_mode.hash(state);
                closed.hash(state);
                max_grade_deg.to_bits().hash(state);
                banking_deg.to_bits().hash(state);
                bank_slope.to_bits().hash(state);
                floodplain_width.to_bits().hash(state);
                shoulder_noise.to_bits().hash(state);
                point_attrs.hash(state);
            }
            Self::PoiZone {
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
                shape_radial.hash(state);
                center[0].to_bits().hash(state);
                center[1].to_bits().hash(state);
                radius.to_bits().hash(state);
                vertices.len().hash(state);
                for v in vertices {
                    v[0].to_bits().hash(state);
                    v[1].to_bits().hash(state);
                }
                blend_mode.hash(state);
                target_height.to_bits().hash(state);
                falloff.to_bits().hash(state);
                noise_breakup.to_bits().hash(state);
                seed.hash(state);
            }
            Self::HoleMask {
                threshold,
                invert,
                feather,
            } => {
                threshold.to_bits().hash(state);
                invert.hash(state);
                feather.to_bits().hash(state);
            }
            Self::DistanceField {
                threshold,
                max_distance_m,
                signed,
                invert,
            } => {
                threshold.to_bits().hash(state);
                max_distance_m.to_bits().hash(state);
                signed.hash(state);
                invert.hash(state);
            }
            Self::SoilWetness {
                max_slope_deg,
                flow_weight,
                curvature_weight,
                water_level,
            } => {
                max_slope_deg.to_bits().hash(state);
                flow_weight.to_bits().hash(state);
                curvature_weight.to_bits().hash(state);
                water_level.to_bits().hash(state);
            }
            Self::ColorErosion {
                iterations,
                rain_rate,
                sediment_capacity,
                erosion_rate,
                deposition_rate,
                evaporation,
                color_advect,
                sediment_tint,
            } => {
                iterations.hash(state);
                rain_rate.to_bits().hash(state);
                sediment_capacity.to_bits().hash(state);
                erosion_rate.to_bits().hash(state);
                deposition_rate.to_bits().hash(state);
                evaporation.to_bits().hash(state);
                color_advect.to_bits().hash(state);
                for c in sediment_tint {
                    c.to_bits().hash(state);
                }
            }
            Self::RiversLakes {
                river_threshold,
                carve_depth,
                carve_width,
                lake_min_depth,
                max_lake_depth,
                routing,
                fill_pits,
            } => {
                river_threshold.to_bits().hash(state);
                carve_depth.to_bits().hash(state);
                carve_width.hash(state);
                lake_min_depth.to_bits().hash(state);
                max_lake_depth.to_bits().hash(state);
                routing.hash(state);
                fill_pits.hash(state);
            }
            Self::Snowfield {
                altitude,
                max_slope,
                depth,
                drift_iters,
                wind_angle,
            } => {
                altitude.to_bits().hash(state);
                max_slope.to_bits().hash(state);
                depth.to_bits().hash(state);
                drift_iters.hash(state);
                wind_angle.to_bits().hash(state);
            }
            Self::Glacier {
                iterations,
                snowline,
                flow_rate,
                carve_strength,
                ice_thickness,
            } => {
                iterations.hash(state);
                snowline.to_bits().hash(state);
                flow_rate.to_bits().hash(state);
                carve_strength.to_bits().hash(state);
                ice_thickness.to_bits().hash(state);
            }
            Self::DebrisScatter {
                min_slope,
                max_slope,
                density,
                min_spacing,
                rock_scale,
                embed_strength,
                seed,
            } => {
                min_slope.to_bits().hash(state);
                max_slope.to_bits().hash(state);
                density.to_bits().hash(state);
                min_spacing.to_bits().hash(state);
                rock_scale.to_bits().hash(state);
                embed_strength.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Output => {}
        }
    }

    pub fn default_perlin() -> Self {
        Self::Perlin {
            scale: 3.0,
            octaves: 6,
            persistence: 0.5,
            lacunarity: 2.05,
            seed: 42,
            offset: [0.0, 0.0],
        }
    }

    pub fn default_ridged() -> Self {
        Self::Ridged {
            scale: 2.6,
            octaves: 5,
            lacunarity: 2.1,
            gain: 0.52,
            sharpness: 1.5,
            seed: 73,
        }
    }

    pub fn default_voronoi() -> Self {
        Self::Voronoi {
            scale: 4.5,
            jitter: 0.85,
            mode: VoronoiMode::F1,
            metric: DistanceMetric::Euclidean,
            invert: true,
            seed: 19,
        }
    }

    pub fn default_noise() -> Self {
        Self::Noise {
            basis: NoiseBasis::Simplex,
            fractal: FractalMode::Fbm,
            scale_m: 1200.0,
            octaves: 6,
            persistence: 0.5,
            lacunarity: 2.05,
            anisotropy: 1.0,
            rotation_deg: 0.0,
            offset: [0.0, 0.0],
            seed: 55,
        }
    }

    pub fn default_polygon_shape() -> Self {
        Self::PolygonShape {
            sides: 6,
            radius: 0.34,
            softness: 0.08,
            angle_deg: 0.0,
            star_ratio: 1.0,
        }
    }

    pub fn default_tectonic_plates() -> Self {
        Self::TectonicPlates {
            plates: 10,
            uplift_height: 0.72,
            subduction_depth: 0.18,
            ridge_width: 0.07,
            seed: 77,
        }
    }

    pub fn default_mountain() -> Self {
        Self::Mountain {
            scale: 2.2,
            height: 0.92,
            ridge_strength: 0.65,
            falloff: 1.35,
            seed: 42,
        }
    }

    pub fn default_crater() -> Self {
        Self::Crater {
            radius: 0.34,
            rim_height: 0.72,
            rim_width: 0.14,
            floor_depth: 0.32,
            breakup: 0.45,
            seed: 108,
        }
    }

    pub fn default_gradient() -> Self {
        Self::Gradient {
            kind: GradientKind::Radial,
            angle: 0.0,
            falloff: 1.2,
            invert: false,
        }
    }

    pub fn default_combine() -> Self {
        Self::Combine {
            mode: CombineMode::Add,
            ratio: 0.38,
            smoothness: 0.15,
        }
    }

    pub fn default_multi_switch() -> Self {
        Self::MultiSwitch {
            index: 0,
            blend: 0.1,
        }
    }

    pub fn default_warp() -> Self {
        Self::Warp {
            strength: 0.12,
            frequency: 2.8,
            octaves: 3,
            seed: 101,
            passes: 1,
            direction_deg: 0.0,
            directional_bias: 0.0,
            curl_mode: false,
        }
    }

    pub fn default_edge_falloff() -> Self {
        Self::EdgeFalloff {
            shape: FalloffShape::Superellipse,
            width: 0.22,
            power: 1.6,
            seed: 31,
        }
    }

    pub fn default_terrace() -> Self {
        Self::Terrace {
            steps: 9,
            sharpness: 0.72,
            uniformity: 0.8,
        }
    }

    pub fn default_stratify() -> Self {
        Self::Stratify {
            layers: 14,
            strength: 0.70,
            sharpness: 0.62,
            tilt_deg: 12.0,
            tilt_azimuth: 35.0,
            warp_strength: 0.35,
            warp_scale: 3.0,
            thickness_variation: 0.45,
            slope_bias: 0.30,
            seed: 107,
        }
    }

    pub fn default_fracture() -> Self {
        Self::Fracture {
            scale: 10.0,
            depth: 0.075,
            crack_width: 0.08,
            sharpness: 0.72,
            warp_strength: 0.38,
            block_tilt: 0.25,
            slope_bias: 0.35,
            seed: 701,
        }
    }

    pub fn default_fault() -> Self {
        Self::Fault {
            angle_deg: 28.0,
            offset: 0.0,
            throw: 0.16,
            shear: 0.06,
            width: 0.045,
            curve_amp: 0.10,
            curve_freq: 2.4,
            count: 2,
            seed: 809,
        }
    }

    pub fn default_transpose() -> Self {
        Self::Transpose {
            detail_radius: 5.0,
            strength: 1.0,
            slope_adapt: 0.35,
            volume_preserve: 0.85,
            clamp_detail: 0.22,
        }
    }

    pub fn default_clamp() -> Self {
        Self::Clamp {
            min: 0.0,
            max: 1.0,
            normalize: false,
            invert: false,
            bias: 0.5,
            gain: 0.5,
        }
    }

    pub fn default_blur() -> Self {
        Self::Blur {
            radius: 2.0,
            iterations: 2,
        }
    }

    pub fn default_transform() -> Self {
        Self::Transform {
            scale: 1.0,
            rotation_deg: 0.0,
            offset: [0.0, 0.0],
            tile_mode: false,
            flip_x: false,
            flip_y: false,
            crop_min: [0.0, 0.0],
            crop_max: [1.0, 1.0],
            filter: ResampleFilter::Bilinear,
        }
    }

    pub fn default_modifier_op(modifier: InlineModifier) -> Self {
        Self::ModifierOp { modifier, mix: 1.0 }
    }

    pub fn default_droplet_erosion() -> Self {
        Self::DropletErosion {
            droplets: 30_000,
            inertia: 0.3,
            sediment_capacity: 4.0,
            min_slope: 0.01,
            erode_speed: 0.3,
            deposit_speed: 0.3,
            evaporate_speed: 0.02,
            gravity: 4.0,
            max_steps: 48,
            radius: 3,
            seed: 42,
        }
    }

    pub fn default_hydraulic() -> Self {
        Self::HydraulicErosion {
            iterations: 48,
            rain_rate: 0.015,
            sediment_capacity: 4.0,
            erosion_rate: 0.35,
            deposition_rate: 0.25,
            evaporation: 0.025,
            min_slope: 0.01,
            downcutting: 1.0,
            lateral_erosion: 0.35,
            rock_softness: 0.65,
            suspended_ratio: 0.55,
            strata_strength: 0.0,
            strata_freq: 12.0,
            strata_tilt_deg: 8.0,
            preset: ErosionPreset::Custom,
        }
    }

    pub fn default_thermal() -> Self {
        Self::ThermalErosion {
            iterations: 28,
            talus_angle: 34.0,
            strength: 0.50,
            hardness_repose_boost: 25.0,
            strata_strength: 0.0,
            strata_freq: 12.0,
        }
    }

    pub fn default_stream_power_erosion() -> Self {
        Self::StreamPowerErosion {
            iterations: 16,
            erodibility: 0.55,
            uplift: 0.004,
            area_exponent: 0.50,
            slope_exponent: 1.00,
            talus_angle: 36.0,
            strata_strength: 0.0,
            strata_freq: 12.0,
            alluvial_fill: 0.45,
        }
    }

    pub fn default_wind_erosion() -> Self {
        Self::WindErosion {
            iterations: 36,
            wind_angle: 35.0,
            wind_strength: 0.85,
            abrasion: 0.75,
            suspension: 0.65,
            deposition: 0.70,
            ripple_strength: 0.35,
            repose_angle: 32.0,
        }
    }

    pub fn default_coastal_erosion() -> Self {
        Self::CoastalErosion {
            water_level: 0.22,
            wave_strength: 0.90,
            cliff_height: 0.22,
            beach_width: 0.045,
            shelf_depth: 0.14,
            erosion_passes: 8,
        }
    }

    pub fn default_slope_mask() -> Self {
        Self::SlopeMask {
            min_angle: 24.0,
            max_angle: 68.0,
            falloff: 0.25,
            height_scale: 0.65,
        }
    }

    pub fn default_height_mask() -> Self {
        Self::HeightMask {
            min_height: 0.45,
            max_height: 1.0,
            falloff: 0.15,
        }
    }

    pub fn default_curvature_mask() -> Self {
        Self::CurvatureMask {
            mode: CurvatureMode::All,
            strength: 1.8,
            radius: 1.5,
        }
    }

    pub fn default_ao() -> Self {
        Self::AmbientOcclusion {
            radius: 0.06,
            samples: 12,
            strength: 1.0,
            height_scale: 0.65,
        }
    }

    pub fn default_aspect_mask() -> Self {
        Self::AspectMask {
            azimuth_deg: 0.0,
            spread_deg: 90.0,
            min_slope_deg: 6.0,
            height_scale: 0.65,
        }
    }

    pub fn default_cavity_mask() -> Self {
        Self::CavityMask {
            radius: 2.0,
            strength: 2.2,
            bias: 0.5,
        }
    }

    pub fn default_roughness_mask() -> Self {
        Self::RoughnessMask {
            radius: 3.0,
            gain: 6.0,
            normalize: true,
        }
    }

    pub fn default_mask_curves() -> Self {
        Self::MaskCurves {
            points: vec![[0.0, 0.0], [0.5, 0.65], [1.0, 1.0]],
        }
    }

    pub fn default_mask_utility() -> Self {
        Self::MaskUtility {
            op: MaskUtilityOp::Levels,
            low: 0.15,
            high: 0.85,
            strength: 1.0,
            radius: 2,
            seed: 17,
        }
    }

    pub fn default_splat_stack() -> Self {
        Self::SplatStack {
            pack_mode: SplatPackMode::Rgba4,
            layer_count: 4,
            height_contrast: 0.25,
        }
    }

    pub fn default_color_ramp() -> Self {
        Self::ColorRamp {
            stops: BiomePreset::Alpine.stops(),
        }
    }

    pub fn default_color_blend() -> Self {
        Self::ColorBlend {
            opacity: 0.8,
            mode: ColorBlendMode::Normal,
        }
    }

    pub fn default_portal_out() -> Self {
        Self::PortalOut {
            name: "portal_1".to_string(),
            socket: SocketType::Heightfield,
        }
    }

    pub fn default_portal_in() -> Self {
        Self::PortalIn {
            name: "portal_1".to_string(),
            socket: SocketType::Heightfield,
        }
    }

    pub fn default_reroute() -> Self {
        Self::Reroute {
            socket: SocketType::Heightfield,
        }
    }

    pub fn default_file_input() -> Self {
        Self::FileInput {
            path: String::new(),
            is_color: false,
            normalize: true,
            invert: false,
            r16_size: 512,
        }
    }

    pub fn default_geo_primitive(kind: GeoPrimitiveKind) -> Self {
        Self::GeoPrimitive {
            kind,
            scale_m: 1400.0,
            height: 0.9,
            sharpness: 0.65,
            asymmetry: 0.35,
            detail: 0.6,
            angle_deg: 25.0,
            seed: 42,
        }
    }

    pub fn default_stamp() -> Self {
        Self::Stamp {
            builtin: BuiltinStamp::AlpinePeak,
            custom_path: String::new(),
            center: [0.5, 0.5],
            scale: 0.38,
            rotation_deg: 0.0,
            height_scale: 0.55,
            falloff_edge: 0.25,
            blend_mode: StampBlendMode::Add,
        }
    }

    pub fn default_sculpt() -> Self {
        let grid_res = 128;
        Self::Sculpt {
            grid_res,
            delta: vec![0.0; (grid_res * grid_res) as usize],
            revision: 0,
            strength: 0.25,
            brush: BrushKind::Raise,
            radius: 0.08,
            falloff: 0.6,
            symmetry: BrushSymmetry::None,
            target_height: 0.4,
            min_height_lock: -0.5,
            max_height_lock: 1.5,
            max_slope_lock_deg: 90.0,
        }
    }

    pub fn default_mask_paint() -> Self {
        let grid_res = 128;
        Self::MaskPaint {
            grid_res,
            values: vec![0.0; (grid_res * grid_res) as usize],
            revision: 0,
            brush: BrushKind::Raise,
            radius: 0.08,
            falloff: 0.6,
            strength: 0.5,
        }
    }

    pub fn default_spline() -> Self {
        Self::Spline {
            kind: SplineKind::River,
            points: vec![[0.12, 0.20], [0.38, 0.44], [0.64, 0.56], [0.88, 0.80]],
            width: 0.032,
            falloff: 0.06,
            depth: 0.14,
            smoothness: 10,
            curve_mode: SplineCurveMode::CatmullRom,
            closed: false,
            max_grade_deg: 12.0,
            banking_deg: 6.0,
            bank_slope: 1.2,
            floodplain_width: 0.02,
            shoulder_noise: 0.25,
            point_attrs: Vec::new(),
        }
    }

    pub fn default_poi_zone() -> Self {
        Self::PoiZone {
            shape_radial: true,
            center: [0.5, 0.5],
            radius: 0.16,
            vertices: vec![[0.35, 0.35], [0.65, 0.35], [0.68, 0.65], [0.32, 0.62]],
            blend_mode: PoiBlendMode::FlattenAverage,
            target_height: 0.35,
            falloff: 0.08,
            noise_breakup: 0.2,
            seed: 42,
        }
    }

    pub fn default_hole_mask() -> Self {
        Self::HoleMask {
            threshold: 0.5,
            invert: false,
            feather: 0.02,
        }
    }

    pub fn default_distance_field() -> Self {
        Self::DistanceField {
            threshold: 0.5,
            max_distance_m: 120.0,
            signed: false,
            invert: true,
        }
    }

    pub fn default_soil_wetness() -> Self {
        Self::SoilWetness {
            max_slope_deg: 36.0,
            flow_weight: 0.65,
            curvature_weight: 0.5,
            water_level: 0.18,
        }
    }

    pub fn default_color_erosion() -> Self {
        Self::ColorErosion {
            iterations: 36,
            rain_rate: 0.015,
            sediment_capacity: 4.0,
            erosion_rate: 0.35,
            deposition_rate: 0.25,
            evaporation: 0.025,
            color_advect: 0.65,
            sediment_tint: [0.52, 0.44, 0.36],
        }
    }

    pub fn default_rivers_lakes() -> Self {
        Self::RiversLakes {
            river_threshold: 0.38,
            carve_depth: 0.12,
            carve_width: 2,
            lake_min_depth: 0.004,
            max_lake_depth: 0.35,
            routing: FlowRoutingMode::DInfinity,
            fill_pits: true,
        }
    }

    pub fn default_snowfield() -> Self {
        Self::Snowfield {
            altitude: 0.42,
            max_slope: 48.0,
            depth: 0.10,
            drift_iters: 16,
            wind_angle: 35.0,
        }
    }

    pub fn default_glacier() -> Self {
        Self::Glacier {
            iterations: 24,
            snowline: 0.50,
            flow_rate: 0.45,
            carve_strength: 0.35,
            ice_thickness: 0.14,
        }
    }

    pub fn default_debris_scatter() -> Self {
        Self::DebrisScatter {
            min_slope: 18.0,
            max_slope: 65.0,
            density: 0.65,
            min_spacing: 0.028,
            rock_scale: 0.018,
            embed_strength: 0.04,
            seed: 101,
        }
    }

    pub fn default_asset_scatter() -> Self {
        Self::AssetScatter {
            asset_id: "SM_Pine_01".to_string(),
            algorithm: ScatterAlgorithm::PoissonDisk,
            min_spacing_m: 18.0,
            density: 0.75,
            min_elevation: 0.05,
            max_elevation: 0.85,
            min_slope_deg: 0.0,
            max_slope_deg: 36.0,
            normal_align: 0.15,
            scale_min: 0.75,
            scale_max: 1.35,
            ground_sink_m: 0.15,
            biome_id: 1,
            seed: 303,
        }
    }

    pub fn default_channel_packer() -> Self {
        Self::ChannelPacker {
            default_r: 0.0,
            default_g: 0.0,
            default_b: 0.0,
            default_a: 1.0,
            invert_a: false,
        }
    }

    pub fn default_satellite_color() -> Self {
        Self::SatelliteColor {
            ref_image_path: String::new(),
            contrast: 1.15,
            saturation: 1.0,
            slope_tint: 0.45,
            seed: 77,
        }
    }

    pub fn default_physmat_id() -> Self {
        Self::PhysMatId {
            snow_altitude: 0.72,
            rock_slope_deg: 34.0,
            sand_altitude: 0.18,
            water_level: 0.10,
        }
    }

    pub fn default_biome_composer() -> Self {
        Self::BiomeComposer {
            temperature_bias: 0.0,
            moisture_bias: 0.0,
            transition_softness: 0.35,
            snowline: 0.72,
            coast_level: 0.14,
        }
    }

    pub fn catalog() -> &'static [NodeCatalogEntry] {
        &[
            // --- Primitives (base noises, shapes & external inputs) ---
            NodeCatalogEntry { name: "Perlin", shortcode: "p", category: NodeCategory::Primitive, description: "Smooth fractal Perlin noise for rolling hills, base terrain, and organic masks.", make: Self::default_perlin },
            NodeCatalogEntry { name: "Ridged", shortcode: "r", category: NodeCategory::Primitive, description: "Sharp ridged multifractal noise ideal for alpine peaks, spines, and crests.", make: Self::default_ridged },
            NodeCatalogEntry { name: "Voronoi", shortcode: "v", category: NodeCategory::Primitive, description: "Cellular Worley/Voronoi patterns (F1, F2, edges) for rock plates, cracks, and crags.", make: Self::default_voronoi },
            NodeCatalogEntry { name: "Noise", shortcode: "n", category: NodeCategory::Primitive, description: "Multi-basis world-meter noise (Perlin, Simplex, Value, Worley, Gabor, Curl) with fractal modes.", make: Self::default_noise },
            NodeCatalogEntry { name: "Gradient", shortcode: "g", category: NodeCategory::Primitive, description: "Linear, radial, angular, or conical ramps for masking and directional shaping.", make: Self::default_gradient },
            NodeCatalogEntry { name: "PolygonShape", shortcode: "poly", category: NodeCategory::Primitive, description: "Crisp or feathered regular polygon/star shape for plateaus, pads, and masks.", make: Self::default_polygon_shape },
            NodeCatalogEntry { name: "TectonicPlates", shortcode: "tec", category: NodeCategory::Primitive, description: "Continental Voronoi plate boundaries with uplift ridges and subduction trenches.", make: Self::default_tectonic_plates },
            NodeCatalogEntry { name: "FileInput", shortcode: "fi", category: NodeCategory::Primitive, description: "Imports an external heightmap or image (16-bit PNG, .r16 RAW, 8-bit image).", make: Self::default_file_input },

            // --- Landforms (parametric geological shapes) ---
            NodeCatalogEntry { name: "Mountain", shortcode: "m", category: NodeCategory::Landform, description: "Classic isolated mountain massif with ridge sharpness and falloff controls.", make: Self::default_mountain },
            NodeCatalogEntry { name: "GeoPrimitive", shortcode: "geo", category: NodeCategory::Landform, description: "Art-directable geological landform primitive with selectable landform type.", make: || Self::default_geo_primitive(GeoPrimitiveKind::MountainRange) },
            NodeCatalogEntry { name: "Volcano", shortcode: "vol", category: NodeCategory::Landform, description: "Volcanic cone with caldera rim, crater basin, and radial erosion gullies.", make: || Self::default_geo_primitive(GeoPrimitiveKind::Volcano) },
            NodeCatalogEntry { name: "Canyon", shortcode: "can", category: NodeCategory::Landform, description: "Meandering gorge with steep stepped canyon walls and a flat floor.", make: || Self::default_geo_primitive(GeoPrimitiveKind::Canyon) },
            NodeCatalogEntry { name: "Mesa", shortcode: "mesa", category: NodeCategory::Landform, description: "Flat-topped desert plateau with sharp caprock cliffs and sloped talus skirt.", make: || Self::default_geo_primitive(GeoPrimitiveKind::Mesa) },
            NodeCatalogEntry { name: "Island", shortcode: "isl", category: NodeCategory::Landform, description: "Natural island mass with irregular coastline and gentle coastal shelf falloff.", make: || Self::default_geo_primitive(GeoPrimitiveKind::Island) },
            NodeCatalogEntry { name: "SandDunes", shortcode: "dune", category: NodeCategory::Landform, description: "Wind-shaped dune ridges with asymmetric windward and slip faces.", make: || Self::default_geo_primitive(GeoPrimitiveKind::SandDunes) },
            NodeCatalogEntry { name: "FaultEscarpment", shortcode: "fault", category: NodeCategory::Landform, description: "Tilted tectonic fault scarp with a steep cliff drop along the strike line.", make: || Self::default_geo_primitive(GeoPrimitiveKind::FaultEscarpment) },
            NodeCatalogEntry { name: "FoldedRidges", shortcode: "fold", category: NodeCategory::Landform, description: "Repeating folded geological ridges and parallel syncline valleys.", make: || Self::default_geo_primitive(GeoPrimitiveKind::FoldedRidges) },
            NodeCatalogEntry { name: "Badlands", shortcode: "bad", category: NodeCategory::Landform, description: "Sharply eroded arid ridges, tight gullies, and layered badlands crests.", make: || Self::default_geo_primitive(GeoPrimitiveKind::Badlands) },
            NodeCatalogEntry { name: "GlacialValley", shortcode: "gv", category: NodeCategory::Landform, description: "Wide U-shaped glacial trough with steep flanking cirque walls.", make: || Self::default_geo_primitive(GeoPrimitiveKind::GlacialValley) },
            NodeCatalogEntry { name: "Crater", shortcode: "crater", category: NodeCategory::Landform, description: "Impact crater bowl with raised ejecta rim and organic breakup noise.", make: Self::default_crater },

            // --- Geology & Surface (structural geology, warping & spatial transforms) ---
            NodeCatalogEntry { name: "Warp", shortcode: "w", category: NodeCategory::Surface, description: "Multi-pass directional or curl domain warping for organic ridges and flow.", make: Self::default_warp },
            NodeCatalogEntry { name: "Stratify", shortcode: "str", category: NodeCategory::Surface, description: "Tilted, folded sedimentary rock strata shelves with per-layer hardness and Strata mask.", make: Self::default_stratify },
            NodeCatalogEntry { name: "Terrace", shortcode: "tr", category: NodeCategory::Surface, description: "Shapes heightfields into stepped elevation ledges or geological terraces.", make: Self::default_terrace },
            NodeCatalogEntry { name: "Fracture", shortcode: "frac", category: NodeCategory::Surface, description: "Carves warped Voronoi rock fissures and block offsets, outputting a Cracks mask.", make: Self::default_fracture },
            NodeCatalogEntry { name: "Fault", shortcode: "flt", category: NodeCategory::Surface, description: "Curved tectonic fault lines with vertical uplift throw, lateral shear, and FaultLine mask.", make: Self::default_fault },
            NodeCatalogEntry { name: "Transpose", shortcode: "trp", category: NodeCategory::Surface, description: "Transfers high-frequency detail from a source terrain onto a target while keeping macro shape.", make: Self::default_transpose },
            NodeCatalogEntry { name: "Micro Detail", shortcode: "md", category: NodeCategory::Surface, description: "Adds bounded high-frequency rock/soil surface detail without drifting macro height.", make: || Self::default_modifier_op(InlineModifier::MicroDetail { amplitude: 0.04, frequency: 24.0, seed: 42 }) },
            NodeCatalogEntry { name: "EdgeFalloff", shortcode: "ef", category: NodeCategory::Surface, description: "Smoothly fades terrain elevation down toward zero at the world borders.", make: Self::default_edge_falloff },
            NodeCatalogEntry { name: "Transform", shortcode: "xf", category: NodeCategory::Surface, description: "Scales, rotates, pans, flips, crops, tiles, or resamples a heightfield or mask.", make: Self::default_transform },

            // --- Adjust & Combine (combiners, tonal curves & filters) ---
            NodeCatalogEntry { name: "Combine", shortcode: "c", category: NodeCategory::Modifier, description: "Blends two fields via Add, Subtract, Multiply, Min/Max, SmoothMin/Max, or HeightBlend.", make: Self::default_combine },
            NodeCatalogEntry { name: "MultiSwitch", shortcode: "ms", category: NodeCategory::Modifier, description: "Selects or smoothly blends across up to four inputs using an index or selector mask.", make: Self::default_multi_switch },
            NodeCatalogEntry { name: "Levels", shortcode: "lvl", category: NodeCategory::Modifier, description: "Remaps black point, white point, midtone gamma, and output range interactively.", make: || Self::default_modifier_op(InlineModifier::Levels { in_min: 0.0, in_max: 1.0, gamma: 1.0, out_min: 0.0, out_max: 1.0 }) },
            NodeCatalogEntry { name: "Spline Curve", shortcode: "cur", category: NodeCategory::Modifier, description: "Remaps elevations through a custom multi-point spline transfer curve.", make: || Self::default_modifier_op(InlineModifier::SplineCurve { points: vec![[0.0, 0.0], [0.32, 0.22], [0.68, 0.78], [1.0, 1.0]] }) },
            NodeCatalogEntry { name: "Equalize", shortcode: "eq", category: NodeCategory::Modifier, description: "Histogram-equalizes heights to spread relief evenly across the full elevation range.", make: || Self::default_modifier_op(InlineModifier::Equalize { strength: 0.75 }) },
            NodeCatalogEntry { name: "Contrast", shortcode: "con", category: NodeCategory::Modifier, description: "Expands or compresses height contrast around a configurable pivot elevation.", make: || Self::default_modifier_op(InlineModifier::Contrast { contrast: 1.35, pivot: 0.5 }) },
            NodeCatalogEntry { name: "Bias / Gain", shortcode: "bg", category: NodeCategory::Modifier, description: "Reshapes midtone distribution and S-curve steepness using Schlick bias and gain.", make: || Self::default_modifier_op(InlineModifier::BiasGain { bias: 0.5, gain: 0.5 }) },
            NodeCatalogEntry { name: "Curve Gamma", shortcode: "gam", category: NodeCategory::Modifier, description: "Applies a smooth power gamma curve to lift or lower midtone elevations.", make: || Self::default_modifier_op(InlineModifier::Curve { gamma: 1.25, strength: 1.0 }) },
            NodeCatalogEntry { name: "Auto-Level", shortcode: "al", category: NodeCategory::Modifier, description: "Stretches the input's actual min/max range to span the full 0..1 range.", make: || Self::default_modifier_op(InlineModifier::AutoLevel) },
            NodeCatalogEntry { name: "Invert", shortcode: "inv", category: NodeCategory::Modifier, description: "Flips heightfield or mask values upside down (1 - value).", make: || Self::default_modifier_op(InlineModifier::Invert) },
            NodeCatalogEntry { name: "Scale / Offset", shortcode: "so", category: NodeCategory::Modifier, description: "Multiplies height amplitude and shifts elevation vertically by an offset.", make: || Self::default_modifier_op(InlineModifier::HeightScale { scale: 1.0, offset: 0.0 }) },
            NodeCatalogEntry { name: "Fold", shortcode: "fld", category: NodeCategory::Modifier, description: "Reflects peaks above a threshold back downward to sculpt folded ridges.", make: || Self::default_modifier_op(InlineModifier::Fold { threshold: 0.65, strength: 1.0 }) },
            NodeCatalogEntry { name: "Inflate / Pinch", shortcode: "inf", category: NodeCategory::Modifier, description: "Expands high areas (inflate) or tightens crests (pinch) via morphological filtering.", make: || Self::default_modifier_op(InlineModifier::Inflate { strength: 0.5, radius: 2 }) },
            NodeCatalogEntry { name: "Abs / Ridge", shortcode: "abs", category: NodeCategory::Modifier, description: "Folds elevations around a pivot height to carve sharp ridge creases or valleys.", make: || Self::default_modifier_op(InlineModifier::Abs { pivot: 0.5, invert: true }) },
            NodeCatalogEntry { name: "Quantize", shortcode: "qnt", category: NodeCategory::Modifier, description: "Posterizes continuous heights into a fixed number of discrete elevation bands.", make: || Self::default_modifier_op(InlineModifier::Quantize { levels: 12, blend: 1.0 }) },
            NodeCatalogEntry { name: "Clamp", shortcode: "cl", category: NodeCategory::Modifier, description: "Clamps, normalizes, inverts, or adjusts bias/gain range of a heightfield or mask.", make: Self::default_clamp },
            NodeCatalogEntry { name: "Blur", shortcode: "b", category: NodeCategory::Modifier, description: "Fast separable Gaussian smoothing to soften sharp edges, ridges, or masks.", make: Self::default_blur },
            NodeCatalogEntry { name: "Sharpen", shortcode: "sh", category: NodeCategory::Modifier, description: "Boosts crisp ridge crests and fine local elevation contrast.", make: || Self::default_modifier_op(InlineModifier::Sharpen { strength: 0.8 }) },
            NodeCatalogEntry { name: "Drop to Floor", shortcode: "df", category: NodeCategory::Modifier, description: "Shifts the lowest point of the terrain down to zero elevation.", make: || Self::default_modifier_op(InlineModifier::DropToFloor) },
            NodeCatalogEntry { name: "Flip", shortcode: "flp", category: NodeCategory::Modifier, description: "Mirrors the heightfield or mask horizontally and/or vertically.", make: || Self::default_modifier_op(InlineModifier::Flip { flip_x: true, flip_y: false }) },

            // --- Simulation (erosion, hydrology & weather) ---
            NodeCatalogEntry { name: "HydraulicErosion", shortcode: "e", category: NodeCategory::Erosion, description: "Shallow-water dual-load erosion carving gullies, fans, flow, wear, and deposition masks.", make: Self::default_hydraulic },
            NodeCatalogEntry { name: "StreamPowerErosion", shortcode: "spe", category: NodeCategory::Erosion, description: "Fast tectonic drainage carving using the stream-power law and strata hardness.", make: Self::default_stream_power_erosion },
            NodeCatalogEntry { name: "DropletErosion", shortcode: "de", category: NodeCategory::Erosion, description: "Deterministic raindrop particle erosion carving channels, wear, and sediment masks.", make: Self::default_droplet_erosion },
            NodeCatalogEntry { name: "ThermalErosion", shortcode: "t", category: NodeCategory::Erosion, description: "Relaxes overly steep cliffs to the angle of repose, building talus scree and bedrock masks.", make: Self::default_thermal },
            NodeCatalogEntry { name: "WindErosion", shortcode: "wind", category: NodeCategory::Erosion, description: "Directional aeolian wind scouring and drifted sand ripple accumulation.", make: Self::default_wind_erosion },
            NodeCatalogEntry { name: "CoastalErosion", shortcode: "coast", category: NodeCategory::Erosion, description: "Wave-cut beaches, retreating sea cliffs, and shallow underwater shoal profiles.", make: Self::default_coastal_erosion },
            NodeCatalogEntry { name: "ColorErosion", shortcode: "ce", category: NodeCategory::Erosion, description: "Advects color/albedo maps downhill along erosion flow paths for natural staining.", make: Self::default_color_erosion },
            NodeCatalogEntry { name: "RiversLakes", shortcode: "rl", category: NodeCategory::Erosion, description: "Fills pits, routes drainage (D8/D-Inf), carves rivers/lakes, and outputs WaterSurface & FlowMap.", make: Self::default_rivers_lakes },
            NodeCatalogEntry { name: "Snowfield", shortcode: "sn", category: NodeCategory::Erosion, description: "Accumulates altitude/slope snow with wind drift transport and a snow depth mask.", make: Self::default_snowfield },
            NodeCatalogEntry { name: "Glacier", shortcode: "gl", category: NodeCategory::Erosion, description: "Simulates glacial ice flow widening U-shaped valleys and depositing moraines.", make: Self::default_glacier },

            // --- Sculpt & Level (interactive 3D tools & gameplay shaping) ---
            NodeCatalogEntry { name: "Sculpt", shortcode: "sc", category: NodeCategory::Sculpt, description: "Interactive 3D brush layer for raising, lowering, smoothing, flattening, ramps, and symmetry.", make: Self::default_sculpt },
            NodeCatalogEntry { name: "MaskPaint", shortcode: "mp", category: NodeCategory::Sculpt, description: "Interactive 3D brush layer for painting grayscale masks directly on the terrain.", make: Self::default_mask_paint },
            NodeCatalogEntry { name: "Stamp", shortcode: "st", category: NodeCategory::Sculpt, description: "Interactive 3D placement gizmo for built-in or custom heightmap stamps.", make: Self::default_stamp },
            NodeCatalogEntry { name: "Spline", shortcode: "sp", category: NodeCategory::Sculpt, description: "Interactive 3D Bezier/Catmull-Rom road or river spline with grading and flow maps.", make: Self::default_spline },
            NodeCatalogEntry { name: "PoiZone", shortcode: "poi", category: NodeCategory::Sculpt, description: "Radial or polygon grading pad for towns, arenas, and level landmarks.", make: Self::default_poi_zone },
            NodeCatalogEntry { name: "HoleMask", shortcode: "hole", category: NodeCategory::Sculpt, description: "Punches landscape visibility holes for caves, tunnels, and underground entrances.", make: Self::default_hole_mask },

            // --- Selectors & Masks (topographic, proximity & utility masks) ---
            NodeCatalogEntry { name: "SlopeMask", shortcode: "s", category: NodeCategory::Mask, description: "Selects terrain areas between a minimum and maximum slope angle in degrees.", make: Self::default_slope_mask },
            NodeCatalogEntry { name: "HeightMask", shortcode: "h", category: NodeCategory::Mask, description: "Selects terrain areas within a target elevation range with smooth feathering.", make: Self::default_height_mask },
            NodeCatalogEntry { name: "CurvatureMask", shortcode: "cv", category: NodeCategory::Mask, description: "Isolates convex ridges, concave valleys, or mean surface curvature.", make: Self::default_curvature_mask },
            NodeCatalogEntry { name: "AmbientOcclusion", shortcode: "ao", category: NodeCategory::Mask, description: "Horizon-based heightfield ambient occlusion highlighting sheltered crevices and valleys.", make: Self::default_ao },
            NodeCatalogEntry { name: "AspectMask", shortcode: "am", category: NodeCategory::Mask, description: "Selects slopes facing a specific compass direction (e.g., north-facing snow or moss).", make: Self::default_aspect_mask },
            NodeCatalogEntry { name: "CavityMask", shortcode: "cm", category: NodeCategory::Mask, description: "Highlights fine local dips, cracks, and recessed rock pockets.", make: Self::default_cavity_mask },
            NodeCatalogEntry { name: "RoughnessMask", shortcode: "rm", category: NodeCategory::Mask, description: "Measures local elevation variance to separate jagged rock from smooth plains.", make: Self::default_roughness_mask },
            NodeCatalogEntry { name: "DistanceField", shortcode: "sdf", category: NodeCategory::Mask, description: "Exact Euclidean distance transform (SDF) outward from any mask, river, or coastline.", make: Self::default_distance_field },
            NodeCatalogEntry { name: "SoilWetness", shortcode: "sw", category: NodeCategory::Mask, description: "Derives soil regolith depth and wetness masks from slope, flow, and water level.", make: Self::default_soil_wetness },
            NodeCatalogEntry { name: "MaskCurves", shortcode: "mc", category: NodeCategory::Mask, description: "Shapes any mask with an interactive multi-point spline curve editor.", make: Self::default_mask_curves },
            NodeCatalogEntry { name: "MaskUtility", shortcode: "mu", category: NodeCategory::Mask, description: "Mask utilities: Levels, AutoLevel, HistogramScan, Dilate, Erode, Sharpen, Breakup, Quantize.", make: Self::default_mask_utility },
            NodeCatalogEntry { name: "PhysMatId", shortcode: "pm", category: NodeCategory::Mask, description: "Generates discrete surface IDs (Grass, Rock, Sand, Mud, Snow, Water) for audio/VFX.", make: Self::default_physmat_id },

            // --- Biomes & Scatter ---
            NodeCatalogEntry { name: "BiomeComposer", shortcode: "bio", category: NodeCategory::Biome, description: "Blends elevation, slope, temperature, and moisture into normalized biome weights & ID map.", make: Self::default_biome_composer },
            NodeCatalogEntry { name: "AssetScatter", shortcode: "scx", category: NodeCategory::Biome, description: "Scatters trees/props via Poisson-Disk, jittered, or clustered sampling with rule filters.", make: Self::default_asset_scatter },
            NodeCatalogEntry { name: "DebrisScatter", shortcode: "db", category: NodeCategory::Biome, description: "Scatters rocks and boulders on steep slopes while embedding subtle terrain bumps.", make: Self::default_debris_scatter },

            // --- Color & Texturing ---
            NodeCatalogEntry { name: "ColorRamp", shortcode: "cr", category: NodeCategory::Color, description: "Maps heights or masks to a multi-stop color gradient with biome presets.", make: Self::default_color_ramp },
            NodeCatalogEntry { name: "ColorBlend", shortcode: "cb", category: NodeCategory::Color, description: "Composites two color maps using blend modes and optional opacity/mask input.", make: Self::default_color_blend },
            NodeCatalogEntry { name: "SplatStack", shortcode: "ss", category: NodeCategory::Color, description: "Packs procedural masks into normalized RGBA splatmaps or texture-ID/weight layers.", make: Self::default_splat_stack },
            NodeCatalogEntry { name: "ChannelPacker", shortcode: "cp", category: NodeCategory::Color, description: "Packs up to four grayscale masks into custom R, G, B, and A texture channels.", make: Self::default_channel_packer },
            NodeCatalogEntry { name: "SatelliteColor", shortcode: "sat", category: NodeCategory::Color, description: "Extracts real-world palette colors from a reference image onto terrain maps.", make: Self::default_satellite_color },

            // --- Workflow ---
            NodeCatalogEntry { name: "PortalOut", shortcode: "po", category: NodeCategory::Workflow, description: "Broadcasts a named signal wirelessly to PortalIn nodes across sheets.", make: Self::default_portal_out },
            NodeCatalogEntry { name: "PortalIn", shortcode: "pi", category: NodeCategory::Workflow, description: "Receives a named signal from a matching PortalOut node to reduce wire clutter.", make: Self::default_portal_in },
            NodeCatalogEntry { name: "Reroute", shortcode: "rr", category: NodeCategory::Workflow, description: "Spline waypoint knot for routing wires cleanly; double-click any wire to insert one.", make: Self::default_reroute },

            // --- Output ---
            NodeCatalogEntry { name: "Output", shortcode: "o", category: NodeCategory::Output, description: "Final graph output feeding Height, Color, RGBA splat masks, and HoleMask to viewport & export.", make: || Self::Output },
        ]
    }
}
