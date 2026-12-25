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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SatMapPreset {
    #[default]
    Alpine,
    Desert,
    Canyon,
    Arctic,
    Volcanic,
    Tundra,
    Coastal,
    Badlands,
    Rainforest,
    Steppe,
    Glacial,
    Mars,
}

impl SatMapPreset {
    pub const ALL: &'static [Self] = &[
        Self::Alpine,
        Self::Desert,
        Self::Canyon,
        Self::Arctic,
        Self::Volcanic,
        Self::Tundra,
        Self::Coastal,
        Self::Badlands,
        Self::Rainforest,
        Self::Steppe,
        Self::Glacial,
        Self::Mars,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Alpine => "Alpine",
            Self::Desert => "Desert",
            Self::Canyon => "Canyon",
            Self::Arctic => "Arctic",
            Self::Volcanic => "Volcanic",
            Self::Tundra => "Tundra",
            Self::Coastal => "Coastal",
            Self::Badlands => "Badlands",
            Self::Rainforest => "Rainforest",
            Self::Steppe => "Steppe",
            Self::Glacial => "Glacial",
            Self::Mars => "Mars",
        }
    }

    pub fn stops(self) -> Vec<ColorStop> {
        let s = |pos: f32, r: u8, g: u8, b: u8| ColorStop {
            pos,
            color: [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0],
        };
        match self {
            Self::Alpine => vec![
                s(0.00, 34, 52, 33),
                s(0.16, 55, 78, 44),
                s(0.32, 88, 102, 58),
                s(0.46, 114, 106, 86),
                s(0.60, 128, 122, 112),
                s(0.74, 152, 148, 144),
                s(0.86, 208, 214, 222),
                s(1.00, 240, 244, 249),
            ],
            Self::Desert => vec![
                s(0.00, 104, 72, 46),
                s(0.14, 142, 102, 65),
                s(0.28, 174, 130, 82),
                s(0.44, 198, 154, 100),
                s(0.60, 214, 174, 120),
                s(0.74, 202, 158, 108),
                s(0.88, 222, 186, 138),
                s(1.00, 236, 208, 168),
            ],
            Self::Canyon => vec![
                s(0.00, 68, 40, 29),
                s(0.14, 110, 62, 40),
                s(0.28, 148, 82, 48),
                s(0.44, 178, 104, 62),
                s(0.58, 162, 92, 58),
                s(0.72, 194, 128, 78),
                s(0.86, 182, 116, 76),
                s(1.00, 214, 166, 122),
            ],
            Self::Arctic => vec![
                s(0.00, 28, 46, 62),
                s(0.14, 52, 74, 92),
                s(0.28, 82, 98, 112),
                s(0.42, 118, 130, 140),
                s(0.56, 158, 170, 182),
                s(0.72, 194, 206, 218),
                s(0.86, 222, 232, 240),
                s(1.00, 242, 247, 252),
            ],
            Self::Volcanic => vec![
                s(0.00, 18, 17, 19),
                s(0.16, 36, 32, 31),
                s(0.32, 58, 50, 46),
                s(0.48, 82, 68, 58),
                s(0.62, 108, 78, 62),
                s(0.76, 128, 88, 66),
                s(0.88, 164, 92, 54),
                s(1.00, 206, 118, 62),
            ],
            Self::Tundra => vec![
                s(0.00, 48, 58, 50),
                s(0.16, 72, 82, 66),
                s(0.32, 98, 102, 78),
                s(0.48, 118, 112, 90),
                s(0.62, 134, 128, 114),
                s(0.74, 156, 156, 148),
                s(0.86, 198, 204, 210),
                s(1.00, 236, 240, 244),
            ],
            Self::Coastal => vec![
                s(0.00, 26, 62, 78),
                s(0.12, 56, 104, 112),
                s(0.22, 176, 164, 124),
                s(0.34, 194, 182, 140),
                s(0.48, 106, 126, 74),
                s(0.64, 72, 98, 56),
                s(0.80, 122, 118, 108),
                s(1.00, 186, 184, 178),
            ],
            Self::Badlands => vec![
                s(0.00, 86, 66, 52),
                s(0.16, 126, 94, 68),
                s(0.32, 156, 116, 82),
                s(0.48, 174, 138, 102),
                s(0.60, 142, 108, 86),
                s(0.74, 184, 150, 116),
                s(0.88, 168, 128, 98),
                s(1.00, 204, 178, 148),
            ],
            Self::Rainforest => vec![
                s(0.00, 20, 42, 24),
                s(0.16, 32, 62, 32),
                s(0.32, 46, 82, 38),
                s(0.48, 62, 98, 46),
                s(0.64, 78, 112, 56),
                s(0.78, 96, 118, 72),
                s(0.90, 118, 116, 94),
                s(1.00, 142, 138, 124),
            ],
            Self::Steppe => vec![
                s(0.00, 74, 78, 44),
                s(0.16, 108, 104, 58),
                s(0.32, 136, 124, 72),
                s(0.48, 158, 138, 86),
                s(0.64, 146, 124, 84),
                s(0.78, 132, 112, 86),
                s(0.90, 152, 138, 116),
                s(1.00, 184, 174, 156),
            ],
            Self::Glacial => vec![
                s(0.00, 42, 68, 88),
                s(0.16, 68, 104, 126),
                s(0.32, 104, 142, 166),
                s(0.48, 142, 178, 200),
                s(0.64, 178, 206, 224),
                s(0.78, 206, 226, 238),
                s(0.90, 228, 238, 246),
                s(1.00, 244, 249, 253),
            ],
            Self::Mars => vec![
                s(0.00, 66, 30, 20),
                s(0.16, 102, 46, 30),
                s(0.32, 136, 64, 40),
                s(0.48, 164, 82, 48),
                s(0.64, 182, 98, 58),
                s(0.78, 194, 116, 72),
                s(0.90, 178, 108, 72),
                s(1.00, 208, 146, 104),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SlopeBlurMode {
    #[default]
    Downhill,
    Uphill,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ApertureMode {
    #[default]
    Open,
    Close,
    Expand,
    Shrink,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum DenoiseMode {
    #[default]
    Bilateral,
    Median,
    Heal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SeamlessMode {
    #[default]
    MirrorBlend,
    OffsetCrossfade,
    EdgeMargin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ShaperMode {
    #[default]
    ConcavePeaks,
    ConvexDomes,
    ThermalProfile,
    PlateauLift,
    SCurve,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum CompareOp {
    #[default]
    DiffAbs,
    DiffSigned,
    GreaterThan,
    LessThan,
    Equal,
    Min,
    Max,
    Ratio,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum EdgeMode {
    #[default]
    Both,
    Outer,
    Inner,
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
        clamp_edges: bool,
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

    // Gaea 2 expansion (29 nodes)
    // Primitive
    Constant {
        value: f32,
    },
    // Landform
    CraterField {
        count: u32,
        min_radius: f32,
        max_radius: f32,
        depth: f32,
        rim_height: f32,
        age_soften: f32,
        seed: u32,
    },
    // Surface
    Outcrops {
        scale: f32,
        strength: f32,
        min_slope_deg: f32,
        sharpness: f32,
        octaves: u32,
        strata_bias: f32,
        seed: u32,
    },
    Stones {
        scale: f32,
        density: f32,
        height: f32,
        min_slope_deg: f32,
        max_slope_deg: f32,
        angularity: f32,
        embed: f32,
        seed: u32,
    },
    FractalTerraces {
        steps: u32,
        strength: f32,
        sharpness: f32,
        warp_strength: f32,
        warp_scale: f32,
        jitter: f32,
        seed: u32,
    },
    Sandstone {
        layers: u32,
        strength: f32,
        fluting: f32,
        weathering: f32,
        tilt_deg: f32,
        seed: u32,
    },
    Shear {
        angle_deg: f32,
        strength: f32,
        height_power: f32,
        curve: f32,
        seed: u32,
    },
    Swirl {
        center: [f32; 2],
        radius: f32,
        angle_deg: f32,
        falloff: f32,
        multi_vortex: u32,
        seed: u32,
    },
    SlopeWarp {
        strength: f32,
        slope_power: f32,
        smooth_radius: f32,
        uphill: bool,
    },
    // Modifier
    SlopeBlur {
        mode: SlopeBlurMode,
        samples: u32,
        radius: f32,
        strength: f32,
        slope_scale: f32,
    },
    Aperture {
        mode: ApertureMode,
        radius: u32,
        strength: f32,
        iterations: u32,
    },
    Denoise {
        mode: DenoiseMode,
        radius: u32,
        edge_preserve: f32,
        strength: f32,
        iterations: u32,
    },
    Seamless {
        mode: SeamlessMode,
        margin: f32,
        noise_breakup: f32,
        seed: u32,
    },
    Shaper {
        mode: ShaperMode,
        strength: f32,
        exponent: f32,
        midpoint: f32,
    },
    Layers {
        mode1: CombineMode,
        opacity1: f32,
        mode2: CombineMode,
        opacity2: f32,
        mode3: CombineMode,
        opacity3: f32,
        smoothness: f32,
    },
    MultiCombine {
        mode: CombineMode,
        ratio: f32,
        smoothness: f32,
        equal_weight: bool,
    },
    Compare {
        op: CompareOp,
        tolerance: f32,
        gain: f32,
    },
    // Simulation
    Crumble {
        iterations: u32,
        threshold_deg: f32,
        strength: f32,
        roughness: f32,
        talus_spread: f32,
        seed: u32,
    },
    Alluvium {
        iterations: u32,
        strength: f32,
        min_slope_deg: f32,
        smoothing: f32,
        leveling: f32,
    },
    Anastomosis {
        channels: u32,
        braid_freq: f32,
        depth: f32,
        width: f32,
        angle_deg: f32,
        spread: f32,
        seed: u32,
    },
    Dusting {
        wind_angle: f32,
        amount: f32,
        max_slope_deg: f32,
        crevice_bias: f32,
        smoothing: f32,
    },
    // Mask / Derive
    TextureBase {
        slope_weight: f32,
        curvature_weight: f32,
        height_weight: f32,
        detail_scale: f32,
        detail_strength: f32,
        contrast: f32,
        seed: u32,
    },
    FlowMap {
        iterations: u32,
        rain: f32,
        decay: f32,
        contrast: f32,
        min_slope: f32,
    },
    Sunlight {
        azimuth_deg: f32,
        elevation_deg: f32,
        height_scale: f32,
        softness: f32,
        shadow_steps: u32,
        ambient: f32,
    },
    Peaks {
        radius: f32,
        prominence: f32,
        sharpness: f32,
        min_height: f32,
        ridge_mix: f32,
    },
    Edge {
        threshold: f32,
        width: f32,
        mode: EdgeMode,
        feather: f32,
    },
    // Color
    SatMap {
        preset: SatMapPreset,
        range_min: f32,
        range_max: f32,
        bias: f32,
        jitter: f32,
        reverse: bool,
        seed: u32,
    },
    HSL {
        hue_deg: f32,
        saturation: f32,
        lightness: f32,
        contrast: f32,
        gamma: f32,
        tint: [f32; 3],
        tint_strength: f32,
    },
    RGBSplit {
        normalize: bool,
    },
    Weathering {
        grime_strength: f32,
        moss_strength: f32,
        dust_strength: f32,
        streak_strength: f32,
        slope_max_deg: f32,
        grime_color: [f32; 3],
        moss_color: [f32; 3],
        dust_color: [f32; 3],
    },

    // Output (1)
    Output,
}

#[derive(Clone, Copy, Debug)]
pub struct NodeCatalogEntry {
    pub name: &'static str,
    pub shortcode: &'static str,
    pub category: NodeCategory,
    pub subgroup: &'static str,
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
            Self::Constant { .. } => "Constant",
            Self::CraterField { .. } => "CraterField",
            Self::Outcrops { .. } => "Outcrops",
            Self::Stones { .. } => "Stones",
            Self::FractalTerraces { .. } => "FractalTerraces",
            Self::Sandstone { .. } => "Sandstone",
            Self::Shear { .. } => "Shear",
            Self::Swirl { .. } => "Swirl",
            Self::SlopeWarp { .. } => "SlopeWarp",
            Self::SlopeBlur { .. } => "SlopeBlur",
            Self::Aperture { .. } => "Aperture",
            Self::Denoise { .. } => "Denoise",
            Self::Seamless { .. } => "Seamless",
            Self::Shaper { .. } => "Shaper",
            Self::Layers { .. } => "Layers",
            Self::MultiCombine { .. } => "MultiCombine",
            Self::Compare { .. } => "Compare",
            Self::Crumble { .. } => "Crumble",
            Self::Alluvium { .. } => "Alluvium",
            Self::Anastomosis { .. } => "Anastomosis",
            Self::Dusting { .. } => "Dusting",
            Self::TextureBase { .. } => "TextureBase",
            Self::FlowMap { .. } => "FlowMap",
            Self::Sunlight { .. } => "Sunlight",
            Self::Peaks { .. } => "Peaks",
            Self::Edge { .. } => "Edge",
            Self::SatMap { .. } => "SatMap",
            Self::HSL { .. } => "HSL",
            Self::RGBSplit { .. } => "RGBSplit",
            Self::Weathering { .. } => "Weathering",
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

            // Gaea 2 expansion descriptions
            Self::Constant { .. } => "Outputs a uniform scalar height or mask value across the entire terrain domain.",
            Self::CraterField { .. } => "Scatters multi-scale impact craters with raised rims and age softening across terrain.",
            Self::Outcrops { .. } => "Extrudes angular fractured rock slabs on steep slopes while preserving macro volume.",
            Self::Stones { .. } => "Bakes multi-scale procedural boulders and cobbles onto slopes with an output StonesMask.",
            Self::FractalTerraces { .. } => "Applies organically warped and jittered rock terraces for natural stepped cliffs.",
            Self::Sandstone { .. } => "Carves tilted sedimentary caprock ledges with vertical wind/water fluting.",
            Self::Shear { .. } => "Applies directional height-driven tectonic shearing across rock strata.",
            Self::Swirl { .. } => "Warps terrain coordinates using single or multi-vortex rotational flow fields.",
            Self::SlopeWarp { .. } => "Displaces terrain detail organically downhill or uphill along the local slope vector.",
            Self::SlopeBlur { .. } => "Blurs and smears terrain along local slope directions for natural rocky/talus shaping.",
            Self::Aperture { .. } => "Morphological open, close, expand, or shrink filter for valleys and peaks.",
            Self::Denoise { .. } => "Edge-preserving Bilateral, Median, or Heal spike-removal cleanup filter.",
            Self::Seamless { .. } => "Makes any terrain or stamp tile seamlessly along both X and Y edges.",
            Self::Shaper { .. } => "Zero-simulation mountain silhouette shaper (concave peaks, convex domes, thermal, plateau, S-curve).",
            Self::Layers { .. } => "Stacks up to three masked terrain layers over a base using selectable blend modes.",
            Self::MultiCombine { .. } => "Combines up to 8 heightfields or masks using a shared blend mode and optional mask.",
            Self::Compare { .. } => "Pixel-wise comparison between two fields (diff, greater/less, equal, min/max, ratio).",
            Self::Crumble { .. } => "Iteratively crumbles steep cliff edges into rough rocky talus debris.",
            Self::Alluvium { .. } => "Fills enclosed valleys and low-slope basins with smooth alluvial sediment beds.",
            Self::Anastomosis { .. } => "Carves multi-strand braided river deltas and alluvial channel networks.",
            Self::Dusting { .. } => "Deposits directional wind-blown dust, sand, or snow onto flat slopes and crevices.",
            Self::TextureBase { .. } => "Combines height, slope, curvature, and micro-detail into a rich non-banded SatMap driver.",
            Self::FlowMap { .. } => "Fast read-only MFD-8 drainage accumulation mask without modifying terrain height.",
            Self::Sunlight { .. } => "Computes directional Lambertian lighting and raymarched cast-shadow masks.",
            Self::Peaks { .. } => "Isolates prominent summits and ridge crests for snow caps and hero rock masks.",
            Self::Edge { .. } => "Extracts outer, inner, or double border bands around any thresholded mask.",
            Self::SatMap { .. } => "Applies curated real-world satellite biome palettes with range, bias, and organic jitter.",
            Self::HSL { .. } => "Adjusts Hue, Saturation, Lightness, Contrast, Gamma, and Tint on color maps.",
            Self::RGBSplit { .. } => "Splits an RGBA color map back into separate R, G, B, and A scalar masks.",
            Self::Weathering { .. } => "Composites cavity grime, slope moss, flow streaks, and ridge dust onto color maps.",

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
            | Self::FileInput { .. }
            | Self::Constant { .. } => NodeCategory::Primitive,

            Self::GeoPrimitive { .. }
            | Self::Mountain { .. }
            | Self::Crater { .. }
            | Self::CraterField { .. } => NodeCategory::Landform,

            Self::Warp { .. }
            | Self::EdgeFalloff { .. }
            | Self::Terrace { .. }
            | Self::Stratify { .. }
            | Self::Fracture { .. }
            | Self::Fault { .. }
            | Self::Transpose { .. }
            | Self::Transform { .. }
            | Self::Outcrops { .. }
            | Self::Stones { .. }
            | Self::FractalTerraces { .. }
            | Self::Sandstone { .. }
            | Self::Shear { .. }
            | Self::Swirl { .. }
            | Self::SlopeWarp { .. }
            | Self::ModifierOp {
                modifier: InlineModifier::MicroDetail { .. },
                ..
            } => NodeCategory::Surface,

            Self::Combine { .. }
            | Self::MultiSwitch { .. }
            | Self::Clamp { .. }
            | Self::Blur { .. }
            | Self::SlopeBlur { .. }
            | Self::Aperture { .. }
            | Self::Denoise { .. }
            | Self::Seamless { .. }
            | Self::Shaper { .. }
            | Self::Layers { .. }
            | Self::MultiCombine { .. }
            | Self::Compare { .. }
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
            | Self::Glacier { .. }
            | Self::Crumble { .. }
            | Self::Alluvium { .. }
            | Self::Anastomosis { .. }
            | Self::Dusting { .. } => NodeCategory::Erosion,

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
            | Self::PhysMatId { .. }
            | Self::TextureBase { .. }
            | Self::FlowMap { .. }
            | Self::Sunlight { .. }
            | Self::Peaks { .. }
            | Self::Edge { .. } => NodeCategory::Mask,

            Self::BiomeComposer { .. }
            | Self::AssetScatter { .. }
            | Self::DebrisScatter { .. } => NodeCategory::Biome,

            Self::ColorRamp { .. }
            | Self::ColorBlend { .. }
            | Self::SplatStack { .. }
            | Self::ChannelPacker { .. }
            | Self::SatelliteColor { .. }
            | Self::SatMap { .. }
            | Self::HSL { .. }
            | Self::RGBSplit { .. }
            | Self::Weathering { .. } => NodeCategory::Color,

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
            | Self::PortalIn { .. }
            | Self::Constant { .. } => Vec::new(),
            Self::CraterField { .. } => vec![p("In", SocketType::Heightfield, true)],
            Self::Outcrops { .. }
            | Self::Stones { .. }
            | Self::FractalTerraces { .. }
            | Self::Sandstone { .. }
            | Self::Shear { .. }
            | Self::Swirl { .. }
            | Self::Aperture { .. }
            | Self::Denoise { .. }
            | Self::Shaper { .. }
            | Self::Crumble { .. }
            | Self::Anastomosis { .. }
            | Self::Dusting { .. }
            | Self::SatMap { .. } => vec![
                p("In", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::SlopeWarp { .. } | Self::SlopeBlur { .. } => vec![
                p("In", SocketType::Heightfield, false),
                p("Guide", SocketType::Heightfield, true),
                p("Mask", SocketType::Mask, true),
            ],
            Self::Alluvium { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Flow", SocketType::Mask, true),
                p("Mask", SocketType::Mask, true),
            ],
            Self::Seamless { .. } => vec![p("In", SocketType::Heightfield, false)],
            Self::Layers { .. } => vec![
                p("Base", SocketType::Heightfield, false),
                p("Layer1", SocketType::Heightfield, true),
                p("Mask1", SocketType::Mask, true),
                p("Layer2", SocketType::Heightfield, true),
                p("Mask2", SocketType::Mask, true),
                p("Layer3", SocketType::Heightfield, true),
                p("Mask3", SocketType::Mask, true),
            ],
            Self::MultiCombine { .. } => vec![
                p("In0", SocketType::Heightfield, false),
                p("In1", SocketType::Heightfield, true),
                p("In2", SocketType::Heightfield, true),
                p("In3", SocketType::Heightfield, true),
                p("In4", SocketType::Heightfield, true),
                p("In5", SocketType::Heightfield, true),
                p("In6", SocketType::Heightfield, true),
                p("In7", SocketType::Heightfield, true),
                p("Mask", SocketType::Mask, true),
            ],
            Self::Compare { .. } => vec![
                p("A", SocketType::Heightfield, false),
                p("B", SocketType::Heightfield, false),
            ],
            Self::TextureBase { .. }
            | Self::FlowMap { .. }
            | Self::Sunlight { .. }
            | Self::Peaks { .. } => vec![p("Height", SocketType::Heightfield, false)],
            Self::Edge { .. } => vec![p("Mask", SocketType::Mask, false)],
            Self::HSL { .. } => vec![
                p("Color", SocketType::Color, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::RGBSplit { .. } => vec![p("Color", SocketType::Color, false)],
            Self::Weathering { .. } => vec![
                p("Color", SocketType::Color, false),
                p("Height", SocketType::Heightfield, true),
                p("Flow", SocketType::Mask, true),
                p("Mask", SocketType::Mask, true),
            ],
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
            | Self::Sculpt { .. }
            | Self::Constant { .. }
            | Self::Shear { .. }
            | Self::Swirl { .. }
            | Self::SlopeWarp { .. }
            | Self::SlopeBlur { .. }
            | Self::Aperture { .. }
            | Self::Denoise { .. }
            | Self::Seamless { .. }
            | Self::Shaper { .. }
            | Self::Layers { .. }
            | Self::MultiCombine { .. } => vec![p("Height", SocketType::Heightfield, false)],
            Self::CraterField { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("CratersMask", SocketType::Mask, false),
            ],
            Self::Outcrops { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("OutcropMask", SocketType::Mask, false),
            ],
            Self::Stones { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("StonesMask", SocketType::Mask, false),
            ],
            Self::FractalTerraces { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("TerraceMask", SocketType::Mask, false),
            ],
            Self::Sandstone { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, false),
            ],
            Self::Crumble { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Debris", SocketType::Mask, false),
            ],
            Self::Alluvium { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("AlluviumMask", SocketType::Mask, false),
            ],
            Self::Anastomosis { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Channels", SocketType::Mask, false),
            ],
            Self::Dusting { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("DustMask", SocketType::Mask, false),
            ],
            Self::Compare { .. } => vec![p("Result", SocketType::Mask, false)],
            Self::TextureBase { .. } => vec![p("Map", SocketType::Mask, false)],
            Self::FlowMap { .. } => vec![
                p("Flow", SocketType::Mask, false),
                p("Primary", SocketType::Mask, false),
            ],
            Self::Sunlight { .. } => vec![
                p("Lit", SocketType::Mask, false),
                p("Shadow", SocketType::Mask, false),
            ],
            Self::Peaks { .. } => vec![p("Peaks", SocketType::Mask, false)],
            Self::Edge { .. } => vec![p("Edge", SocketType::Mask, false)],
            Self::SatMap { .. } | Self::HSL { .. } | Self::Weathering { .. } => {
                vec![p("Color", SocketType::Color, false)]
            }
            Self::RGBSplit { .. } => vec![
                p("R", SocketType::Mask, false),
                p("G", SocketType::Mask, false),
                p("B", SocketType::Mask, false),
                p("A", SocketType::Mask, false),
            ],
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
                clamp_edges,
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
                clamp_edges.hash(state);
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
            Self::Constant { value } => {
                value.to_bits().hash(state);
            }
            Self::CraterField {
                count,
                min_radius,
                max_radius,
                depth,
                rim_height,
                age_soften,
                seed,
            } => {
                count.hash(state);
                min_radius.to_bits().hash(state);
                max_radius.to_bits().hash(state);
                depth.to_bits().hash(state);
                rim_height.to_bits().hash(state);
                age_soften.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Outcrops {
                scale,
                strength,
                min_slope_deg,
                sharpness,
                octaves,
                strata_bias,
                seed,
            } => {
                scale.to_bits().hash(state);
                strength.to_bits().hash(state);
                min_slope_deg.to_bits().hash(state);
                sharpness.to_bits().hash(state);
                octaves.hash(state);
                strata_bias.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Stones {
                scale,
                density,
                height,
                min_slope_deg,
                max_slope_deg,
                angularity,
                embed,
                seed,
            } => {
                scale.to_bits().hash(state);
                density.to_bits().hash(state);
                height.to_bits().hash(state);
                min_slope_deg.to_bits().hash(state);
                max_slope_deg.to_bits().hash(state);
                angularity.to_bits().hash(state);
                embed.to_bits().hash(state);
                seed.hash(state);
            }
            Self::FractalTerraces {
                steps,
                strength,
                sharpness,
                warp_strength,
                warp_scale,
                jitter,
                seed,
            } => {
                steps.hash(state);
                strength.to_bits().hash(state);
                sharpness.to_bits().hash(state);
                warp_strength.to_bits().hash(state);
                warp_scale.to_bits().hash(state);
                jitter.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Sandstone {
                layers,
                strength,
                fluting,
                weathering,
                tilt_deg,
                seed,
            } => {
                layers.hash(state);
                strength.to_bits().hash(state);
                fluting.to_bits().hash(state);
                weathering.to_bits().hash(state);
                tilt_deg.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Shear {
                angle_deg,
                strength,
                height_power,
                curve,
                seed,
            } => {
                angle_deg.to_bits().hash(state);
                strength.to_bits().hash(state);
                height_power.to_bits().hash(state);
                curve.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Swirl {
                center,
                radius,
                angle_deg,
                falloff,
                multi_vortex,
                seed,
            } => {
                center[0].to_bits().hash(state);
                center[1].to_bits().hash(state);
                radius.to_bits().hash(state);
                angle_deg.to_bits().hash(state);
                falloff.to_bits().hash(state);
                multi_vortex.hash(state);
                seed.hash(state);
            }
            Self::SlopeWarp {
                strength,
                slope_power,
                smooth_radius,
                uphill,
            } => {
                strength.to_bits().hash(state);
                slope_power.to_bits().hash(state);
                smooth_radius.to_bits().hash(state);
                uphill.hash(state);
            }
            Self::SlopeBlur {
                mode,
                samples,
                radius,
                strength,
                slope_scale,
            } => {
                mode.hash(state);
                samples.hash(state);
                radius.to_bits().hash(state);
                strength.to_bits().hash(state);
                slope_scale.to_bits().hash(state);
            }
            Self::Aperture {
                mode,
                radius,
                strength,
                iterations,
            } => {
                mode.hash(state);
                radius.hash(state);
                strength.to_bits().hash(state);
                iterations.hash(state);
            }
            Self::Denoise {
                mode,
                radius,
                edge_preserve,
                strength,
                iterations,
            } => {
                mode.hash(state);
                radius.hash(state);
                edge_preserve.to_bits().hash(state);
                strength.to_bits().hash(state);
                iterations.hash(state);
            }
            Self::Seamless {
                mode,
                margin,
                noise_breakup,
                seed,
            } => {
                mode.hash(state);
                margin.to_bits().hash(state);
                noise_breakup.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Shaper {
                mode,
                strength,
                exponent,
                midpoint,
            } => {
                mode.hash(state);
                strength.to_bits().hash(state);
                exponent.to_bits().hash(state);
                midpoint.to_bits().hash(state);
            }
            Self::Layers {
                mode1,
                opacity1,
                mode2,
                opacity2,
                mode3,
                opacity3,
                smoothness,
            } => {
                mode1.hash(state);
                opacity1.to_bits().hash(state);
                mode2.hash(state);
                opacity2.to_bits().hash(state);
                mode3.hash(state);
                opacity3.to_bits().hash(state);
                smoothness.to_bits().hash(state);
            }
            Self::MultiCombine {
                mode,
                ratio,
                smoothness,
                equal_weight,
            } => {
                mode.hash(state);
                ratio.to_bits().hash(state);
                smoothness.to_bits().hash(state);
                equal_weight.hash(state);
            }
            Self::Compare {
                op,
                tolerance,
                gain,
            } => {
                op.hash(state);
                tolerance.to_bits().hash(state);
                gain.to_bits().hash(state);
            }
            Self::Crumble {
                iterations,
                threshold_deg,
                strength,
                roughness,
                talus_spread,
                seed,
            } => {
                iterations.hash(state);
                threshold_deg.to_bits().hash(state);
                strength.to_bits().hash(state);
                roughness.to_bits().hash(state);
                talus_spread.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Alluvium {
                iterations,
                strength,
                min_slope_deg,
                smoothing,
                leveling,
            } => {
                iterations.hash(state);
                strength.to_bits().hash(state);
                min_slope_deg.to_bits().hash(state);
                smoothing.to_bits().hash(state);
                leveling.to_bits().hash(state);
            }
            Self::Anastomosis {
                channels,
                braid_freq,
                depth,
                width,
                angle_deg,
                spread,
                seed,
            } => {
                channels.hash(state);
                braid_freq.to_bits().hash(state);
                depth.to_bits().hash(state);
                width.to_bits().hash(state);
                angle_deg.to_bits().hash(state);
                spread.to_bits().hash(state);
                seed.hash(state);
            }
            Self::Dusting {
                wind_angle,
                amount,
                max_slope_deg,
                crevice_bias,
                smoothing,
            } => {
                wind_angle.to_bits().hash(state);
                amount.to_bits().hash(state);
                max_slope_deg.to_bits().hash(state);
                crevice_bias.to_bits().hash(state);
                smoothing.to_bits().hash(state);
            }
            Self::TextureBase {
                slope_weight,
                curvature_weight,
                height_weight,
                detail_scale,
                detail_strength,
                contrast,
                seed,
            } => {
                slope_weight.to_bits().hash(state);
                curvature_weight.to_bits().hash(state);
                height_weight.to_bits().hash(state);
                detail_scale.to_bits().hash(state);
                detail_strength.to_bits().hash(state);
                contrast.to_bits().hash(state);
                seed.hash(state);
            }
            Self::FlowMap {
                iterations,
                rain,
                decay,
                contrast,
                min_slope,
            } => {
                iterations.hash(state);
                rain.to_bits().hash(state);
                decay.to_bits().hash(state);
                contrast.to_bits().hash(state);
                min_slope.to_bits().hash(state);
            }
            Self::Sunlight {
                azimuth_deg,
                elevation_deg,
                height_scale,
                softness,
                shadow_steps,
                ambient,
            } => {
                azimuth_deg.to_bits().hash(state);
                elevation_deg.to_bits().hash(state);
                height_scale.to_bits().hash(state);
                softness.to_bits().hash(state);
                shadow_steps.hash(state);
                ambient.to_bits().hash(state);
            }
            Self::Peaks {
                radius,
                prominence,
                sharpness,
                min_height,
                ridge_mix,
            } => {
                radius.to_bits().hash(state);
                prominence.to_bits().hash(state);
                sharpness.to_bits().hash(state);
                min_height.to_bits().hash(state);
                ridge_mix.to_bits().hash(state);
            }
            Self::Edge {
                threshold,
                width,
                mode,
                feather,
            } => {
                threshold.to_bits().hash(state);
                width.to_bits().hash(state);
                mode.hash(state);
                feather.to_bits().hash(state);
            }
            Self::SatMap {
                preset,
                range_min,
                range_max,
                bias,
                jitter,
                reverse,
                seed,
            } => {
                preset.hash(state);
                range_min.to_bits().hash(state);
                range_max.to_bits().hash(state);
                bias.to_bits().hash(state);
                jitter.to_bits().hash(state);
                reverse.hash(state);
                seed.hash(state);
            }
            Self::HSL {
                hue_deg,
                saturation,
                lightness,
                contrast,
                gamma,
                tint,
                tint_strength,
            } => {
                hue_deg.to_bits().hash(state);
                saturation.to_bits().hash(state);
                lightness.to_bits().hash(state);
                contrast.to_bits().hash(state);
                gamma.to_bits().hash(state);
                for c in tint {
                    c.to_bits().hash(state);
                }
                tint_strength.to_bits().hash(state);
            }
            Self::RGBSplit { normalize } => {
                normalize.hash(state);
            }
            Self::Weathering {
                grime_strength,
                moss_strength,
                dust_strength,
                streak_strength,
                slope_max_deg,
                grime_color,
                moss_color,
                dust_color,
            } => {
                grime_strength.to_bits().hash(state);
                moss_strength.to_bits().hash(state);
                dust_strength.to_bits().hash(state);
                streak_strength.to_bits().hash(state);
                slope_max_deg.to_bits().hash(state);
                for c in grime_color {
                    c.to_bits().hash(state);
                }
                for c in moss_color {
                    c.to_bits().hash(state);
                }
                for c in dust_color {
                    c.to_bits().hash(state);
                }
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
            clamp_edges: false,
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

    pub fn default_constant() -> Self {
        Self::Constant { value: 0.5 }
    }

    pub fn default_crater_field() -> Self {
        Self::CraterField {
            count: 14,
            min_radius: 0.04,
            max_radius: 0.14,
            depth: 0.18,
            rim_height: 0.10,
            age_soften: 0.25,
            seed: 412,
        }
    }

    pub fn default_outcrops() -> Self {
        Self::Outcrops {
            scale: 9.0,
            strength: 0.14,
            min_slope_deg: 22.0,
            sharpness: 0.72,
            octaves: 3,
            strata_bias: 0.40,
            seed: 511,
        }
    }

    pub fn default_stones() -> Self {
        Self::Stones {
            scale: 18.0,
            density: 0.55,
            height: 0.06,
            min_slope_deg: 0.0,
            max_slope_deg: 42.0,
            angularity: 0.45,
            embed: 0.35,
            seed: 613,
        }
    }

    pub fn default_fractal_terraces() -> Self {
        Self::FractalTerraces {
            steps: 10,
            strength: 0.75,
            sharpness: 0.70,
            warp_strength: 0.18,
            warp_scale: 4.5,
            jitter: 0.35,
            seed: 719,
        }
    }

    pub fn default_sandstone() -> Self {
        Self::Sandstone {
            layers: 18,
            strength: 0.65,
            fluting: 0.55,
            weathering: 0.40,
            tilt_deg: 10.0,
            seed: 823,
        }
    }

    pub fn default_shear() -> Self {
        Self::Shear {
            angle_deg: 25.0,
            strength: 0.10,
            height_power: 1.4,
            curve: 0.25,
            seed: 907,
        }
    }

    pub fn default_swirl() -> Self {
        Self::Swirl {
            center: [0.5, 0.5],
            radius: 0.42,
            angle_deg: 85.0,
            falloff: 1.6,
            multi_vortex: 1,
            seed: 953,
        }
    }

    pub fn default_slope_warp() -> Self {
        Self::SlopeWarp {
            strength: 0.045,
            slope_power: 1.2,
            smooth_radius: 2.0,
            uphill: false,
        }
    }

    pub fn default_slope_blur() -> Self {
        Self::SlopeBlur {
            mode: SlopeBlurMode::Downhill,
            samples: 8,
            radius: 6.0,
            strength: 0.75,
            slope_scale: 1.2,
        }
    }

    pub fn default_aperture() -> Self {
        Self::Aperture {
            mode: ApertureMode::Open,
            radius: 2,
            strength: 0.85,
            iterations: 1,
        }
    }

    pub fn default_denoise() -> Self {
        Self::Denoise {
            mode: DenoiseMode::Bilateral,
            radius: 2,
            edge_preserve: 0.06,
            strength: 0.90,
            iterations: 1,
        }
    }

    pub fn default_seamless() -> Self {
        Self::Seamless {
            mode: SeamlessMode::OffsetCrossfade,
            margin: 0.22,
            noise_breakup: 0.35,
            seed: 1021,
        }
    }

    pub fn default_shaper() -> Self {
        Self::Shaper {
            mode: ShaperMode::ConcavePeaks,
            strength: 0.75,
            exponent: 1.65,
            midpoint: 0.5,
        }
    }

    pub fn default_layers() -> Self {
        Self::Layers {
            mode1: CombineMode::Add,
            opacity1: 0.5,
            mode2: CombineMode::Max,
            opacity2: 0.5,
            mode3: CombineMode::Blend,
            opacity3: 0.5,
            smoothness: 0.15,
        }
    }

    pub fn default_multi_combine() -> Self {
        Self::MultiCombine {
            mode: CombineMode::Max,
            ratio: 1.0,
            smoothness: 0.15,
            equal_weight: true,
        }
    }

    pub fn default_compare() -> Self {
        Self::Compare {
            op: CompareOp::DiffAbs,
            tolerance: 0.02,
            gain: 2.0,
        }
    }

    pub fn default_crumble() -> Self {
        Self::Crumble {
            iterations: 12,
            threshold_deg: 28.0,
            strength: 0.55,
            roughness: 0.55,
            talus_spread: 0.50,
            seed: 1103,
        }
    }

    pub fn default_alluvium() -> Self {
        Self::Alluvium {
            iterations: 16,
            strength: 0.65,
            min_slope_deg: 20.0,
            smoothing: 0.55,
            leveling: 0.60,
        }
    }

    pub fn default_anastomosis() -> Self {
        Self::Anastomosis {
            channels: 5,
            braid_freq: 4.5,
            depth: 0.08,
            width: 0.022,
            angle_deg: 18.0,
            spread: 0.28,
            seed: 1217,
        }
    }

    pub fn default_dusting() -> Self {
        Self::Dusting {
            wind_angle: 35.0,
            amount: 0.07,
            max_slope_deg: 46.0,
            crevice_bias: 0.55,
            smoothing: 0.45,
        }
    }

    pub fn default_texture_base() -> Self {
        Self::TextureBase {
            slope_weight: 0.45,
            curvature_weight: 0.35,
            height_weight: 0.40,
            detail_scale: 14.0,
            detail_strength: 0.30,
            contrast: 1.25,
            seed: 1301,
        }
    }

    pub fn default_flow_map() -> Self {
        Self::FlowMap {
            iterations: 36,
            rain: 0.02,
            decay: 0.94,
            contrast: 2.2,
            min_slope: 0.001,
        }
    }

    pub fn default_sunlight() -> Self {
        Self::Sunlight {
            azimuth_deg: 135.0,
            elevation_deg: 32.0,
            height_scale: 0.65,
            softness: 0.08,
            shadow_steps: 24,
            ambient: 0.22,
        }
    }

    pub fn default_peaks() -> Self {
        Self::Peaks {
            radius: 4.0,
            prominence: 2.2,
            sharpness: 1.35,
            min_height: 0.35,
            ridge_mix: 0.45,
        }
    }

    pub fn default_edge() -> Self {
        Self::Edge {
            threshold: 0.5,
            width: 3.0,
            mode: EdgeMode::Both,
            feather: 0.35,
        }
    }

    pub fn default_sat_map() -> Self {
        Self::SatMap {
            preset: SatMapPreset::Alpine,
            range_min: 0.0,
            range_max: 1.0,
            bias: 0.5,
            jitter: 0.06,
            reverse: false,
            seed: 1409,
        }
    }

    pub fn default_hsl() -> Self {
        Self::HSL {
            hue_deg: 0.0,
            saturation: 1.0,
            lightness: 0.0,
            contrast: 1.0,
            gamma: 1.0,
            tint: [1.0, 1.0, 1.0],
            tint_strength: 0.0,
        }
    }

    pub fn default_rgb_split() -> Self {
        Self::RGBSplit { normalize: false }
    }

    pub fn default_weathering() -> Self {
        Self::Weathering {
            grime_strength: 0.35,
            moss_strength: 0.25,
            dust_strength: 0.20,
            streak_strength: 0.35,
            slope_max_deg: 32.0,
            grime_color: [0.16, 0.14, 0.12],
            moss_color: [0.22, 0.34, 0.16],
            dust_color: [0.70, 0.63, 0.52],
        }
    }

    pub fn catalog() -> &'static [NodeCatalogEntry] {
        &[
            // --- Primitives (base noises, shapes & external inputs) ---
            NodeCatalogEntry { name: "Perlin", shortcode: "p", category: NodeCategory::Primitive, subgroup: "Basic", description: "Smooth fractal Perlin noise for rolling hills, base terrain, and organic masks.", make: Self::default_perlin },
            NodeCatalogEntry { name: "Ridged", shortcode: "r", category: NodeCategory::Primitive, subgroup: "Basic", description: "Sharp ridged multifractal noise ideal for alpine peaks, spines, and crests.", make: Self::default_ridged },
            NodeCatalogEntry { name: "Voronoi", shortcode: "v", category: NodeCategory::Primitive, subgroup: "Basic", description: "Cellular Worley/Voronoi patterns (F1, F2, edges) for rock plates, cracks, and crags.", make: Self::default_voronoi },
            NodeCatalogEntry { name: "Noise", shortcode: "n", category: NodeCategory::Primitive, subgroup: "Basic", description: "Multi-basis world-meter noise (Perlin, Simplex, Value, Worley, Gabor, Curl) with fractal modes.", make: Self::default_noise },
            NodeCatalogEntry { name: "Constant", shortcode: "cst", category: NodeCategory::Primitive, subgroup: "Basic", description: "Outputs a uniform scalar height or mask value across the terrain domain.", make: Self::default_constant },
            NodeCatalogEntry { name: "Gradient", shortcode: "g", category: NodeCategory::Primitive, subgroup: "Gradient & Shape", description: "Linear, radial, angular, or conical ramps for masking and directional shaping.", make: Self::default_gradient },
            NodeCatalogEntry { name: "PolygonShape", shortcode: "poly", category: NodeCategory::Primitive, subgroup: "Gradient & Shape", description: "Crisp or feathered regular polygon/star shape for plateaus, pads, and masks.", make: Self::default_polygon_shape },
            NodeCatalogEntry { name: "TectonicPlates", shortcode: "tec", category: NodeCategory::Primitive, subgroup: "Gradient & Shape", description: "Continental Voronoi plate boundaries with uplift ridges and subduction trenches.", make: Self::default_tectonic_plates },
            NodeCatalogEntry { name: "FileInput", shortcode: "fi", category: NodeCategory::Primitive, subgroup: "Assets", description: "Imports an external heightmap or image (16-bit PNG, .r16 RAW, 8-bit image).", make: Self::default_file_input },

            // --- Landforms (parametric geological shapes) ---
            NodeCatalogEntry { name: "Mountain", shortcode: "m", category: NodeCategory::Landform, subgroup: "Mountains & Ridges", description: "Classic isolated mountain massif with ridge sharpness and falloff controls.", make: Self::default_mountain },
            NodeCatalogEntry { name: "GeoPrimitive", shortcode: "geo", category: NodeCategory::Landform, subgroup: "Mountains & Ridges", description: "Art-directable geological landform primitive with selectable landform type.", make: || Self::default_geo_primitive(GeoPrimitiveKind::MountainRange) },
            NodeCatalogEntry { name: "FoldedRidges", shortcode: "fold", category: NodeCategory::Landform, subgroup: "Mountains & Ridges", description: "Repeating folded geological ridges and parallel syncline valleys.", make: || Self::default_geo_primitive(GeoPrimitiveKind::FoldedRidges) },
            NodeCatalogEntry { name: "Badlands", shortcode: "bad", category: NodeCategory::Landform, subgroup: "Mountains & Ridges", description: "Sharply eroded arid ridges, tight gullies, and layered badlands crests.", make: || Self::default_geo_primitive(GeoPrimitiveKind::Badlands) },
            NodeCatalogEntry { name: "GlacialValley", shortcode: "gv", category: NodeCategory::Landform, subgroup: "Mountains & Ridges", description: "Wide U-shaped glacial trough with steep flanking cirque walls.", make: || Self::default_geo_primitive(GeoPrimitiveKind::GlacialValley) },
            NodeCatalogEntry { name: "FaultEscarpment", shortcode: "fault", category: NodeCategory::Landform, subgroup: "Mountains & Ridges", description: "Tilted tectonic fault scarp with a steep cliff drop along the strike line.", make: || Self::default_geo_primitive(GeoPrimitiveKind::FaultEscarpment) },
            NodeCatalogEntry { name: "Canyon", shortcode: "can", category: NodeCategory::Landform, subgroup: "Canyons & Basins", description: "Meandering gorge with steep stepped canyon walls and a flat floor.", make: || Self::default_geo_primitive(GeoPrimitiveKind::Canyon) },
            NodeCatalogEntry { name: "Mesa", shortcode: "mesa", category: NodeCategory::Landform, subgroup: "Canyons & Basins", description: "Flat-topped desert plateau with sharp caprock cliffs and sloped talus skirt.", make: || Self::default_geo_primitive(GeoPrimitiveKind::Mesa) },
            NodeCatalogEntry { name: "Island", shortcode: "isl", category: NodeCategory::Landform, subgroup: "Canyons & Basins", description: "Natural island mass with irregular coastline and gentle coastal shelf falloff.", make: || Self::default_geo_primitive(GeoPrimitiveKind::Island) },
            NodeCatalogEntry { name: "SandDunes", shortcode: "dune", category: NodeCategory::Landform, subgroup: "Canyons & Basins", description: "Wind-shaped dune ridges with asymmetric windward and slip faces.", make: || Self::default_geo_primitive(GeoPrimitiveKind::SandDunes) },
            NodeCatalogEntry { name: "Volcano", shortcode: "vol", category: NodeCategory::Landform, subgroup: "Volcanic & Impact", description: "Volcanic cone with caldera rim, crater basin, and radial erosion gullies.", make: || Self::default_geo_primitive(GeoPrimitiveKind::Volcano) },
            NodeCatalogEntry { name: "Crater", shortcode: "crater", category: NodeCategory::Landform, subgroup: "Volcanic & Impact", description: "Impact crater bowl with raised ejecta rim and organic breakup noise.", make: Self::default_crater },
            NodeCatalogEntry { name: "CraterField", shortcode: "crf", category: NodeCategory::Landform, subgroup: "Volcanic & Impact", description: "Multi-scale scattered impact crater field with raised rims and age softening.", make: Self::default_crater_field },

            // --- Geology & Surface (structural geology, detailing, warp & spatial transforms) ---
            NodeCatalogEntry { name: "Stratify", shortcode: "str", category: NodeCategory::Surface, subgroup: "Geology", description: "Tilted, folded sedimentary rock strata shelves with per-layer hardness and Strata mask.", make: Self::default_stratify },
            NodeCatalogEntry { name: "Terrace", shortcode: "tr", category: NodeCategory::Surface, subgroup: "Geology", description: "Shapes heightfields into stepped elevation ledges or geological terraces.", make: Self::default_terrace },
            NodeCatalogEntry { name: "FractalTerraces", shortcode: "ftr", category: NodeCategory::Surface, subgroup: "Geology", description: "Organically warped, jittered rock terraces for natural stepped cliff faces.", make: Self::default_fractal_terraces },
            NodeCatalogEntry { name: "Sandstone", shortcode: "snd", category: NodeCategory::Surface, subgroup: "Geology", description: "Tilted sedimentary sandstone shelves with vertical wind/water fluting.", make: Self::default_sandstone },
            NodeCatalogEntry { name: "Fault", shortcode: "flt", category: NodeCategory::Surface, subgroup: "Geology", description: "Curved tectonic fault lines with vertical uplift throw, lateral shear, and FaultLine mask.", make: Self::default_fault },
            NodeCatalogEntry { name: "Shear", shortcode: "shr", category: NodeCategory::Surface, subgroup: "Geology", description: "Directional height-driven tectonic shearing across rock formations.", make: Self::default_shear },
            NodeCatalogEntry { name: "Outcrops", shortcode: "out", category: NodeCategory::Surface, subgroup: "Detailing", description: "Extrudes angular fractured rock slabs on steep slopes while preserving macro volume.", make: Self::default_outcrops },
            NodeCatalogEntry { name: "Stones", shortcode: "stn", category: NodeCategory::Surface, subgroup: "Detailing", description: "Bakes multi-scale procedural boulders and cobbles with an output StonesMask.", make: Self::default_stones },
            NodeCatalogEntry { name: "Fracture", shortcode: "frac", category: NodeCategory::Surface, subgroup: "Detailing", description: "Carves warped Voronoi rock fissures and block offsets, outputting a Cracks mask.", make: Self::default_fracture },
            NodeCatalogEntry { name: "Transpose", shortcode: "trp", category: NodeCategory::Surface, subgroup: "Detailing", description: "Transfers high-frequency detail from a source terrain onto a target while keeping macro shape.", make: Self::default_transpose },
            NodeCatalogEntry { name: "Micro Detail", shortcode: "md", category: NodeCategory::Surface, subgroup: "Detailing", description: "Adds bounded high-frequency rock/soil surface detail without drifting macro height.", make: || Self::default_modifier_op(InlineModifier::MicroDetail { amplitude: 0.04, frequency: 24.0, seed: 42 }) },
            NodeCatalogEntry { name: "Warp", shortcode: "w", category: NodeCategory::Surface, subgroup: "Warp", description: "Multi-pass directional or curl domain warping for organic ridges and flow.", make: Self::default_warp },
            NodeCatalogEntry { name: "Swirl", shortcode: "swl", category: NodeCategory::Surface, subgroup: "Warp", description: "Single or multi-vortex rotational UV warp for geological swirl patterns.", make: Self::default_swirl },
            NodeCatalogEntry { name: "SlopeWarp", shortcode: "slw", category: NodeCategory::Surface, subgroup: "Warp", description: "Displaces terrain detail organically downhill or uphill along local slope vectors.", make: Self::default_slope_warp },
            NodeCatalogEntry { name: "EdgeFalloff", shortcode: "ef", category: NodeCategory::Surface, subgroup: "Spatial", description: "Smoothly fades terrain elevation down toward zero at the world borders.", make: Self::default_edge_falloff },
            NodeCatalogEntry { name: "Transform", shortcode: "xf", category: NodeCategory::Surface, subgroup: "Spatial", description: "Scales, rotates, pans, flips, crops, tiles, or resamples a heightfield or mask.", make: Self::default_transform },

            // --- Adjust & Combine (combiners, tonal curves, blur/clean & profiles) ---
            NodeCatalogEntry { name: "Combine", shortcode: "c", category: NodeCategory::Modifier, subgroup: "Combine", description: "Blends two fields via Add, Subtract, Multiply, Min/Max, SmoothMin/Max, or HeightBlend.", make: Self::default_combine },
            NodeCatalogEntry { name: "Layers", shortcode: "lay", category: NodeCategory::Modifier, subgroup: "Combine", description: "Stacks up to 3 masked terrain layers over a base with selectable blend modes.", make: Self::default_layers },
            NodeCatalogEntry { name: "MultiCombine", shortcode: "mcb", category: NodeCategory::Modifier, subgroup: "Combine", description: "Combines up to 8 heightfields or masks using a shared blend mode and optional mask.", make: Self::default_multi_combine },
            NodeCatalogEntry { name: "MultiSwitch", shortcode: "ms", category: NodeCategory::Modifier, subgroup: "Combine", description: "Selects or smoothly blends across up to four inputs using an index or selector mask.", make: Self::default_multi_switch },
            NodeCatalogEntry { name: "Compare", shortcode: "cmp", category: NodeCategory::Modifier, subgroup: "Combine", description: "Pixel-wise comparison between two fields (diff, greater/less, equal, min/max, ratio).", make: Self::default_compare },
            NodeCatalogEntry { name: "Levels", shortcode: "lvl", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Remaps black point, white point, midtone gamma, and output range interactively.", make: || Self::default_modifier_op(InlineModifier::Levels { in_min: 0.0, in_max: 1.0, gamma: 1.0, out_min: 0.0, out_max: 1.0 }) },
            NodeCatalogEntry { name: "Spline Curve", shortcode: "cur", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Remaps elevations through a custom multi-point spline transfer curve.", make: || Self::default_modifier_op(InlineModifier::SplineCurve { points: vec![[0.0, 0.0], [0.32, 0.22], [0.68, 0.78], [1.0, 1.0]] }) },
            NodeCatalogEntry { name: "Equalize", shortcode: "eq", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Histogram-equalizes heights to spread relief evenly across the full elevation range.", make: || Self::default_modifier_op(InlineModifier::Equalize { strength: 0.75 }) },
            NodeCatalogEntry { name: "Contrast", shortcode: "con", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Expands or compresses height contrast around a configurable pivot elevation.", make: || Self::default_modifier_op(InlineModifier::Contrast { contrast: 1.35, pivot: 0.5 }) },
            NodeCatalogEntry { name: "Bias / Gain", shortcode: "bg", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Reshapes midtone distribution and S-curve steepness using Schlick bias and gain.", make: || Self::default_modifier_op(InlineModifier::BiasGain { bias: 0.5, gain: 0.5 }) },
            NodeCatalogEntry { name: "Curve Gamma", shortcode: "gam", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Applies a smooth power gamma curve to lift or lower midtone elevations.", make: || Self::default_modifier_op(InlineModifier::Curve { gamma: 1.25, strength: 1.0 }) },
            NodeCatalogEntry { name: "Auto-Level", shortcode: "al", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Stretches the input's actual min/max range to span the full 0..1 range.", make: || Self::default_modifier_op(InlineModifier::AutoLevel) },
            NodeCatalogEntry { name: "Clamp", shortcode: "cl", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Clamps, normalizes, inverts, or adjusts bias/gain range of a heightfield or mask.", make: Self::default_clamp },
            NodeCatalogEntry { name: "Scale / Offset", shortcode: "so", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Multiplies height amplitude and shifts elevation vertically by an offset.", make: || Self::default_modifier_op(InlineModifier::HeightScale { scale: 1.0, offset: 0.0 }) },
            NodeCatalogEntry { name: "Invert", shortcode: "inv", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Flips heightfield or mask values upside down (1 - value).", make: || Self::default_modifier_op(InlineModifier::Invert) },
            NodeCatalogEntry { name: "Drop to Floor", shortcode: "df", category: NodeCategory::Modifier, subgroup: "Adjust", description: "Shifts the lowest point of the terrain down to zero elevation.", make: || Self::default_modifier_op(InlineModifier::DropToFloor) },
            NodeCatalogEntry { name: "Blur", shortcode: "b", category: NodeCategory::Modifier, subgroup: "Blur & Clean", description: "Fast separable Gaussian smoothing to soften sharp edges, ridges, or masks.", make: Self::default_blur },
            NodeCatalogEntry { name: "SlopeBlur", shortcode: "sb", category: NodeCategory::Modifier, subgroup: "Blur & Clean", description: "Smears terrain along local slope directions for natural rocky/talus shaping.", make: Self::default_slope_blur },
            NodeCatalogEntry { name: "Aperture", shortcode: "ap", category: NodeCategory::Modifier, subgroup: "Blur & Clean", description: "Morphological open, close, expand, or shrink filter for valleys and peaks.", make: Self::default_aperture },
            NodeCatalogEntry { name: "Denoise", shortcode: "dn", category: NodeCategory::Modifier, subgroup: "Blur & Clean", description: "Edge-preserving Bilateral, Median, or Heal spike-removal cleanup filter.", make: Self::default_denoise },
            NodeCatalogEntry { name: "Sharpen", shortcode: "sh", category: NodeCategory::Modifier, subgroup: "Blur & Clean", description: "Boosts crisp ridge crests and fine local elevation contrast.", make: || Self::default_modifier_op(InlineModifier::Sharpen { strength: 0.8 }) },
            NodeCatalogEntry { name: "Shaper", shortcode: "shp", category: NodeCategory::Modifier, subgroup: "Profile", description: "Zero-sim mountain profile shaper: concave peaks, convex domes, thermal, plateau, or S-curve.", make: Self::default_shaper },
            NodeCatalogEntry { name: "Fold", shortcode: "fld", category: NodeCategory::Modifier, subgroup: "Profile", description: "Reflects peaks above a threshold back downward to sculpt folded ridges.", make: || Self::default_modifier_op(InlineModifier::Fold { threshold: 0.65, strength: 1.0 }) },
            NodeCatalogEntry { name: "Inflate / Pinch", shortcode: "inf", category: NodeCategory::Modifier, subgroup: "Profile", description: "Expands high areas (inflate) or tightens crests (pinch) via morphological filtering.", make: || Self::default_modifier_op(InlineModifier::Inflate { strength: 0.5, radius: 2 }) },
            NodeCatalogEntry { name: "Abs / Ridge", shortcode: "abs", category: NodeCategory::Modifier, subgroup: "Profile", description: "Folds elevations around a pivot height to carve sharp ridge creases or valleys.", make: || Self::default_modifier_op(InlineModifier::Abs { pivot: 0.5, invert: true }) },
            NodeCatalogEntry { name: "Quantize", shortcode: "qnt", category: NodeCategory::Modifier, subgroup: "Profile", description: "Posterizes continuous heights into a fixed number of discrete elevation bands.", make: || Self::default_modifier_op(InlineModifier::Quantize { levels: 12, blend: 1.0 }) },
            NodeCatalogEntry { name: "Seamless", shortcode: "sml", category: NodeCategory::Modifier, subgroup: "Utilities", description: "Makes any terrain or stamp tile seamlessly along both X and Y borders.", make: Self::default_seamless },
            NodeCatalogEntry { name: "Flip", shortcode: "flp", category: NodeCategory::Modifier, subgroup: "Utilities", description: "Mirrors the heightfield or mask horizontally and/or vertically.", make: || Self::default_modifier_op(InlineModifier::Flip { flip_x: true, flip_y: false }) },

            // --- Simulation (erosion, hydrology & weather) ---
            NodeCatalogEntry { name: "HydraulicErosion", shortcode: "e", category: NodeCategory::Erosion, subgroup: "Erosion", description: "Shallow-water dual-load erosion carving gullies, fans, flow, wear, and deposition masks.", make: Self::default_hydraulic },
            NodeCatalogEntry { name: "StreamPowerErosion", shortcode: "spe", category: NodeCategory::Erosion, subgroup: "Erosion", description: "Fast tectonic drainage carving using the stream-power law and strata hardness.", make: Self::default_stream_power_erosion },
            NodeCatalogEntry { name: "DropletErosion", shortcode: "de", category: NodeCategory::Erosion, subgroup: "Erosion", description: "Deterministic raindrop particle erosion carving channels, wear, and sediment masks.", make: Self::default_droplet_erosion },
            NodeCatalogEntry { name: "ThermalErosion", shortcode: "t", category: NodeCategory::Erosion, subgroup: "Erosion", description: "Relaxes overly steep cliffs to the angle of repose, building talus scree and bedrock masks.", make: Self::default_thermal },
            NodeCatalogEntry { name: "Crumble", shortcode: "crm", category: NodeCategory::Erosion, subgroup: "Erosion", description: "Iteratively crumbles steep cliff edges into rough rocky talus debris.", make: Self::default_crumble },
            NodeCatalogEntry { name: "Alluvium", shortcode: "alv", category: NodeCategory::Erosion, subgroup: "Erosion", description: "Fills enclosed valleys and low-slope basins with smooth alluvial sediment beds.", make: Self::default_alluvium },
            NodeCatalogEntry { name: "ColorErosion", shortcode: "ce", category: NodeCategory::Erosion, subgroup: "Erosion", description: "Advects color/albedo maps downhill along erosion flow paths for natural staining.", make: Self::default_color_erosion },
            NodeCatalogEntry { name: "RiversLakes", shortcode: "rl", category: NodeCategory::Erosion, subgroup: "Hydrology", description: "Fills pits, routes drainage (D8/D-Inf), carves rivers/lakes, and outputs WaterSurface & FlowMap.", make: Self::default_rivers_lakes },
            NodeCatalogEntry { name: "Anastomosis", shortcode: "ana", category: NodeCategory::Erosion, subgroup: "Hydrology", description: "Carves multi-strand braided river deltas and alluvial channel networks.", make: Self::default_anastomosis },
            NodeCatalogEntry { name: "CoastalErosion", shortcode: "coast", category: NodeCategory::Erosion, subgroup: "Hydrology", description: "Wave-cut beaches, retreating sea cliffs, and shallow underwater shoal profiles.", make: Self::default_coastal_erosion },
            NodeCatalogEntry { name: "WindErosion", shortcode: "wind", category: NodeCategory::Erosion, subgroup: "Weather & Ice", description: "Directional aeolian wind scouring and drifted sand ripple accumulation.", make: Self::default_wind_erosion },
            NodeCatalogEntry { name: "Dusting", shortcode: "dst", category: NodeCategory::Erosion, subgroup: "Weather & Ice", description: "Deposits directional wind-blown dust, sand, or snow onto flat slopes and crevices.", make: Self::default_dusting },
            NodeCatalogEntry { name: "Snowfield", shortcode: "sn", category: NodeCategory::Erosion, subgroup: "Weather & Ice", description: "Accumulates altitude/slope snow with wind drift transport and a snow depth mask.", make: Self::default_snowfield },
            NodeCatalogEntry { name: "Glacier", shortcode: "gl", category: NodeCategory::Erosion, subgroup: "Weather & Ice", description: "Simulates glacial ice flow widening U-shaped valleys and depositing moraines.", make: Self::default_glacier },

            // --- Sculpt & Level (interactive 3D tools & gameplay shaping) ---
            NodeCatalogEntry { name: "Sculpt", shortcode: "sc", category: NodeCategory::Sculpt, subgroup: "", description: "Interactive 3D brush layer for raising, lowering, smoothing, flattening, ramps, and symmetry.", make: Self::default_sculpt },
            NodeCatalogEntry { name: "MaskPaint", shortcode: "mp", category: NodeCategory::Sculpt, subgroup: "", description: "Interactive 3D brush layer for painting grayscale masks directly on the terrain.", make: Self::default_mask_paint },
            NodeCatalogEntry { name: "Stamp", shortcode: "st", category: NodeCategory::Sculpt, subgroup: "", description: "Interactive 3D placement gizmo for built-in or custom heightmap stamps.", make: Self::default_stamp },
            NodeCatalogEntry { name: "Spline", shortcode: "sp", category: NodeCategory::Sculpt, subgroup: "", description: "Interactive 3D Bezier/Catmull-Rom road or river spline with grading and flow maps.", make: Self::default_spline },
            NodeCatalogEntry { name: "PoiZone", shortcode: "poi", category: NodeCategory::Sculpt, subgroup: "", description: "Radial or polygon grading pad for towns, arenas, and level landmarks.", make: Self::default_poi_zone },
            NodeCatalogEntry { name: "HoleMask", shortcode: "hole", category: NodeCategory::Sculpt, subgroup: "", description: "Punches landscape visibility holes for caves, tunnels, and underground entrances.", make: Self::default_hole_mask },

            // --- Selectors & Masks (topographic, analysis, flow/light & utility masks) ---
            NodeCatalogEntry { name: "SlopeMask", shortcode: "s", category: NodeCategory::Mask, subgroup: "Topographic", description: "Selects terrain areas between a minimum and maximum slope angle in degrees.", make: Self::default_slope_mask },
            NodeCatalogEntry { name: "HeightMask", shortcode: "h", category: NodeCategory::Mask, subgroup: "Topographic", description: "Selects terrain areas within a target elevation range with smooth feathering.", make: Self::default_height_mask },
            NodeCatalogEntry { name: "AspectMask", shortcode: "am", category: NodeCategory::Mask, subgroup: "Topographic", description: "Selects slopes facing a specific compass direction (e.g., north-facing snow or moss).", make: Self::default_aspect_mask },
            NodeCatalogEntry { name: "Peaks", shortcode: "pk", category: NodeCategory::Mask, subgroup: "Topographic", description: "Isolates prominent summits and ridge crests for snow caps and hero rock masks.", make: Self::default_peaks },
            NodeCatalogEntry { name: "CurvatureMask", shortcode: "cv", category: NodeCategory::Mask, subgroup: "Surface Analysis", description: "Isolates convex ridges, concave valleys, or mean surface curvature.", make: Self::default_curvature_mask },
            NodeCatalogEntry { name: "AmbientOcclusion", shortcode: "ao", category: NodeCategory::Mask, subgroup: "Surface Analysis", description: "Horizon-based heightfield ambient occlusion highlighting sheltered crevices and valleys.", make: Self::default_ao },
            NodeCatalogEntry { name: "CavityMask", shortcode: "cm", category: NodeCategory::Mask, subgroup: "Surface Analysis", description: "Highlights fine local dips, cracks, and recessed rock pockets.", make: Self::default_cavity_mask },
            NodeCatalogEntry { name: "RoughnessMask", shortcode: "rm", category: NodeCategory::Mask, subgroup: "Surface Analysis", description: "Measures local elevation variance to separate jagged rock from smooth plains.", make: Self::default_roughness_mask },
            NodeCatalogEntry { name: "TextureBase", shortcode: "tb", category: NodeCategory::Mask, subgroup: "Surface Analysis", description: "Combines height, slope, curvature, and micro-detail into a rich non-banded SatMap driver.", make: Self::default_texture_base },
            NodeCatalogEntry { name: "FlowMap", shortcode: "fm", category: NodeCategory::Mask, subgroup: "Flow & Light", description: "Fast read-only MFD-8 drainage accumulation mask without modifying terrain height.", make: Self::default_flow_map },
            NodeCatalogEntry { name: "Sunlight", shortcode: "sun", category: NodeCategory::Mask, subgroup: "Flow & Light", description: "Computes directional Lambertian lighting and raymarched cast-shadow masks.", make: Self::default_sunlight },
            NodeCatalogEntry { name: "SoilWetness", shortcode: "sw", category: NodeCategory::Mask, subgroup: "Flow & Light", description: "Derives soil regolith depth and wetness masks from slope, flow, and water level.", make: Self::default_soil_wetness },
            NodeCatalogEntry { name: "DistanceField", shortcode: "sdf", category: NodeCategory::Mask, subgroup: "Utility", description: "Exact Euclidean distance transform (SDF) outward from any mask, river, or coastline.", make: Self::default_distance_field },
            NodeCatalogEntry { name: "Edge", shortcode: "edg", category: NodeCategory::Mask, subgroup: "Utility", description: "Extracts outer, inner, or double border bands around any thresholded mask.", make: Self::default_edge },
            NodeCatalogEntry { name: "MaskCurves", shortcode: "mc", category: NodeCategory::Mask, subgroup: "Utility", description: "Shapes any mask with an interactive multi-point spline curve editor.", make: Self::default_mask_curves },
            NodeCatalogEntry { name: "MaskUtility", shortcode: "mu", category: NodeCategory::Mask, subgroup: "Utility", description: "Mask utilities: Levels, AutoLevel, HistogramScan, Dilate, Erode, Sharpen, Breakup, Quantize.", make: Self::default_mask_utility },
            NodeCatalogEntry { name: "PhysMatId", shortcode: "pm", category: NodeCategory::Mask, subgroup: "Utility", description: "Generates discrete surface IDs (Grass, Rock, Sand, Mud, Snow, Water) for audio/VFX.", make: Self::default_physmat_id },

            // --- Biomes & Scatter ---
            NodeCatalogEntry { name: "BiomeComposer", shortcode: "bio", category: NodeCategory::Biome, subgroup: "", description: "Blends elevation, slope, temperature, and moisture into normalized biome weights & ID map.", make: Self::default_biome_composer },
            NodeCatalogEntry { name: "AssetScatter", shortcode: "scx", category: NodeCategory::Biome, subgroup: "", description: "Scatters trees/props via Poisson-Disk, jittered, or clustered sampling with rule filters.", make: Self::default_asset_scatter },
            NodeCatalogEntry { name: "DebrisScatter", shortcode: "db", category: NodeCategory::Biome, subgroup: "", description: "Scatters rocks and boulders on steep slopes while embedding subtle terrain bumps.", make: Self::default_debris_scatter },

            // --- Color & Texturing ---
            NodeCatalogEntry { name: "SatMap", shortcode: "sm", category: NodeCategory::Color, subgroup: "Colorize", description: "Applies curated real-world satellite biome palettes with range, bias, and organic jitter.", make: Self::default_sat_map },
            NodeCatalogEntry { name: "ColorRamp", shortcode: "cr", category: NodeCategory::Color, subgroup: "Colorize", description: "Maps heights or masks to a multi-stop color gradient with biome presets.", make: Self::default_color_ramp },
            NodeCatalogEntry { name: "SatelliteColor", shortcode: "sat", category: NodeCategory::Color, subgroup: "Colorize", description: "Extracts real-world palette colors from a reference image onto terrain maps.", make: Self::default_satellite_color },
            NodeCatalogEntry { name: "HSL", shortcode: "hsl", category: NodeCategory::Color, subgroup: "Grading & FX", description: "Adjusts Hue, Saturation, Lightness, Contrast, Gamma, and Tint on color maps.", make: Self::default_hsl },
            NodeCatalogEntry { name: "Weathering", shortcode: "wth", category: NodeCategory::Color, subgroup: "Grading & FX", description: "Composites cavity grime, slope moss, flow streaks, and ridge dust onto color maps.", make: Self::default_weathering },
            NodeCatalogEntry { name: "ColorBlend", shortcode: "cb", category: NodeCategory::Color, subgroup: "Grading & FX", description: "Composites two color maps using blend modes and optional opacity/mask input.", make: Self::default_color_blend },
            NodeCatalogEntry { name: "SplatStack", shortcode: "ss", category: NodeCategory::Color, subgroup: "Channels & Splat", description: "Packs procedural masks into normalized RGBA splatmaps or texture-ID/weight layers.", make: Self::default_splat_stack },
            NodeCatalogEntry { name: "ChannelPacker", shortcode: "cp", category: NodeCategory::Color, subgroup: "Channels & Splat", description: "Packs up to four grayscale masks into custom R, G, B, and A texture channels.", make: Self::default_channel_packer },
            NodeCatalogEntry { name: "RGBSplit", shortcode: "rgb", category: NodeCategory::Color, subgroup: "Channels & Splat", description: "Splits an RGBA color map back into separate R, G, B, and A scalar masks.", make: Self::default_rgb_split },

            // --- Workflow ---
            NodeCatalogEntry { name: "PortalOut", shortcode: "po", category: NodeCategory::Workflow, subgroup: "", description: "Broadcasts a named signal wirelessly to PortalIn nodes across sheets.", make: Self::default_portal_out },
            NodeCatalogEntry { name: "PortalIn", shortcode: "pi", category: NodeCategory::Workflow, subgroup: "", description: "Receives a named signal from a matching PortalOut node to reduce wire clutter.", make: Self::default_portal_in },
            NodeCatalogEntry { name: "Reroute", shortcode: "rr", category: NodeCategory::Workflow, subgroup: "", description: "Spline waypoint knot for routing wires cleanly; double-click any wire to insert one.", make: Self::default_reroute },

            // --- Output ---
            NodeCatalogEntry { name: "Output", shortcode: "o", category: NodeCategory::Output, subgroup: "", description: "Final graph output feeding Height, Color, RGBA splat masks, and HoleMask to viewport & export.", make: || Self::Output },
        ]
    }
}
