use crate::graph::node::{
    BrushKind, BrushSymmetry, BuiltinStamp, ColorBlendMode, ColorStop, CombineMode, CurvatureMode,
    DistanceMetric, ErosionPreset, FalloffShape, FlowRoutingMode, FractalMode, GeoPrimitiveKind,
    GradientKind, MaskUtilityOp, NodeCategory, NoiseBasis, PoiBlendMode, ResampleFilter,
    ScatterAlgorithm, SocketType, SplatPackMode, SplineCurveMode, SplineKind, StampBlendMode,
    TerrainNode, VoronoiMode,
};

#[derive(Clone, Copy, Debug)]
pub enum ParamKind {
    FloatRange {
        min: f32,
        max: f32,
        speed: f32,
        unit: &'static str,
    },
    IntRange {
        min: i64,
        max: i64,
        unit: &'static str,
    },
    Enum {
        variants: &'static [&'static str],
    },
    Bool,
    Vec2 {
        speed: f32,
        unit: &'static str,
    },
    ColorRgb,
    Seed,
    Curve,
    ColorRamp,
    AssetPath {
        extensions: &'static [&'static str],
    },
}

#[derive(Clone, Copy, Debug)]
pub struct ParamDescriptor {
    pub key: &'static str,
    pub label: &'static str,
    pub tooltip: &'static str,
    pub kind: ParamKind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    Float(f32),
    Int(i64),
    EnumIdx(usize),
    Bool(bool),
    Vec2([f32; 2]),
    ColorRgb([f32; 3]),
    Seed(u32),
    Curve(Vec<[f32; 2]>),
    ColorStops(Vec<ColorStop>),
    AssetPath(String),
}

pub trait TerrainNodeMeta {
    fn type_name(&self) -> &'static str;
    fn node_category(&self) -> NodeCategory;
    fn param_schema(&self) -> &'static [ParamDescriptor];
    fn get_param(&self, key: &str) -> Option<ParamValue>;
    fn set_param(&mut self, key: &str, value: ParamValue) -> bool;
}

const fn f_range(
    key: &'static str,
    label: &'static str,
    tooltip: &'static str,
    min: f32,
    max: f32,
    speed: f32,
    unit: &'static str,
) -> ParamDescriptor {
    ParamDescriptor {
        key,
        label,
        tooltip,
        kind: ParamKind::FloatRange {
            min,
            max,
            speed,
            unit,
        },
    }
}

const fn i_range(
    key: &'static str,
    label: &'static str,
    tooltip: &'static str,
    min: i64,
    max: i64,
    unit: &'static str,
) -> ParamDescriptor {
    ParamDescriptor {
        key,
        label,
        tooltip,
        kind: ParamKind::IntRange { min, max, unit },
    }
}

const fn e_param(
    key: &'static str,
    label: &'static str,
    tooltip: &'static str,
    variants: &'static [&'static str],
) -> ParamDescriptor {
    ParamDescriptor {
        key,
        label,
        tooltip,
        kind: ParamKind::Enum { variants },
    }
}

const fn b_param(key: &'static str, label: &'static str, tooltip: &'static str) -> ParamDescriptor {
    ParamDescriptor {
        key,
        label,
        tooltip,
        kind: ParamKind::Bool,
    }
}

const fn v2_param(
    key: &'static str,
    label: &'static str,
    tooltip: &'static str,
    speed: f32,
    unit: &'static str,
) -> ParamDescriptor {
    ParamDescriptor {
        key,
        label,
        tooltip,
        kind: ParamKind::Vec2 { speed, unit },
    }
}

const fn seed_param() -> ParamDescriptor {
    ParamDescriptor {
        key: "seed",
        label: "Seed",
        tooltip: "Deterministic local node seed mixed with World Seed",
        kind: ParamKind::Seed,
    }
}

static PERLIN_SCHEMA: &[ParamDescriptor] = &[
    f_range("scale", "Scale", "Feature frequency across world domain", 0.5, 16.0, 0.05, ""),
    i_range("octaves", "Octaves", "Fractal harmonic octave count", 1, 10, ""),
    f_range("persistence", "Persistence", "Amplitude decay per octave", 0.1, 0.9, 0.01, ""),
    f_range("lacunarity", "Lacunarity", "Frequency multiplier per octave", 1.2, 3.5, 0.02, ""),
    v2_param("offset", "Offset", "Domain translation in normalized units", 0.02, ""),
    seed_param(),
];

static RIDGED_SCHEMA: &[ParamDescriptor] = &[
    f_range("scale", "Scale", "Ridge frequency across world domain", 0.5, 16.0, 0.05, ""),
    i_range("octaves", "Octaves", "Fractal harmonic octave count", 1, 10, ""),
    f_range("lacunarity", "Lacunarity", "Frequency multiplier per octave", 1.2, 3.5, 0.02, ""),
    f_range("gain", "Gain", "Octave weight decay", 0.2, 0.85, 0.01, ""),
    f_range("sharpness", "Sharpness", "Crest sharpness exponent", 0.3, 3.5, 0.02, ""),
    seed_param(),
];

static VORONOI_SCHEMA: &[ParamDescriptor] = &[
    f_range("scale", "Scale", "Cell density across world domain", 1.0, 20.0, 0.05, ""),
    f_range("jitter", "Jitter", "Cell site randomness [0..1]", 0.0, 1.0, 0.01, ""),
    e_param("mode", "Mode", "Voronoi feature mode", &["F1", "F2", "F2MinusF1", "SmoothF1"]),
    e_param("metric", "Metric", "Distance metric", &["Euclidean", "Manhattan", "Chebyshev"]),
    b_param("invert", "Invert", "Invert distance field"),
    seed_param(),
];

static NOISE_SCHEMA: &[ParamDescriptor] = &[
    e_param("basis", "Basis", "Noise basis kernel", &["Perlin", "Simplex", "Value", "Worley", "Gabor", "Curl"]),
    e_param("fractal", "Fractal", "Multifractal summation mode", &["Single", "Fbm", "Ridged", "Billow", "Hybrid", "Swiss", "Jordan"]),
    f_range("scale_m", "Scale (m)", "Feature wavelength in world meters", 50.0, 16000.0, 25.0, "m"),
    i_range("octaves", "Octaves", "Harmonic octave count", 1, 12, ""),
    f_range("persistence", "Persistence", "Octave amplitude decay", 0.1, 0.9, 0.01, ""),
    f_range("lacunarity", "Lacunarity", "Octave frequency multiplier", 1.2, 3.5, 0.02, ""),
    f_range("anisotropy", "Anisotropy", "Directional stretch factor", 0.2, 5.0, 0.02, ""),
    f_range("rotation_deg", "Rotation", "Orientation azimuth", -180.0, 180.0, 1.0, "deg"),
    v2_param("offset", "Offset", "Domain translation", 0.02, ""),
    seed_param(),
];

static POLYGON_SHAPE_SCHEMA: &[ParamDescriptor] = &[
    i_range("sides", "Sides", "Polygon vertex count", 3, 24, ""),
    f_range("radius", "Radius", "Outer radius in normalized space", 0.05, 0.65, 0.005, ""),
    f_range("softness", "Softness", "Edge bevel width", 0.0, 0.4, 0.005, ""),
    f_range("angle_deg", "Rotation", "Polygon rotation angle", -180.0, 180.0, 1.0, "deg"),
    f_range("star_ratio", "Star Ratio", "Inner/outer vertex ratio (1.0 = regular polygon)", 0.25, 1.0, 0.01, ""),
];

static TECTONIC_PLATES_SCHEMA: &[ParamDescriptor] = &[
    i_range("plates", "Plates", "Continental plate cell count", 3, 32, ""),
    f_range("uplift_height", "Uplift", "Convergent mountain suture height", 0.0, 1.5, 0.01, ""),
    f_range("subduction_depth", "Trench Depth", "Subduction trench depression", 0.0, 0.8, 0.01, ""),
    f_range("ridge_width", "Boundary Width", "Suture ridge falloff width", 0.01, 0.25, 0.005, ""),
    seed_param(),
];

static MOUNTAIN_SCHEMA: &[ParamDescriptor] = &[
    f_range("scale", "Scale", "Mountain massif frequency", 0.8, 8.0, 0.05, ""),
    f_range("height", "Height", "Peak elevation factor", 0.2, 1.5, 0.01, ""),
    f_range("ridge_strength", "Ridge", "Ridged crest contribution", 0.0, 1.0, 0.01, ""),
    f_range("falloff", "Falloff", "Radial envelope falloff", 0.5, 2.5, 0.02, ""),
    seed_param(),
];

static CRATER_SCHEMA: &[ParamDescriptor] = &[
    f_range("radius", "Radius", "Crater rim radius (normalized world)", 0.1, 0.65, 0.005, ""),
    f_range("rim_height", "Rim Height", "Elevated rim peak height", 0.1, 1.4, 0.01, ""),
    f_range("rim_width", "Rim Width", "Rim wall width", 0.03, 0.35, 0.005, ""),
    f_range("floor_depth", "Floor Depth", "Interior basin excavation depth", 0.0, 0.8, 0.01, ""),
    f_range("breakup", "Breakup", "Noise breakup along crater rim", 0.0, 1.0, 0.01, ""),
    seed_param(),
];

static GRADIENT_SCHEMA: &[ParamDescriptor] = &[
    e_param("kind", "Kind", "Gradient geometry", &["Linear", "Radial", "Cone", "Plateau", "Angular"]),
    f_range("angle", "Angle", "Linear gradient azimuth", 0.0, 360.0, 1.0, "deg"),
    f_range("falloff", "Falloff", "Profile curve exponent", 0.2, 4.0, 0.02, ""),
    b_param("invert", "Invert", "Flip gradient 1 - v"),
];

static COMBINE_SCHEMA: &[ParamDescriptor] = &[
    e_param(
        "mode",
        "Mode",
        "Heightfield combine operation",
        &[
            "Add",
            "Subtract",
            "Multiply",
            "Divide",
            "Average",
            "Max",
            "Min",
            "SmoothMin",
            "SmoothMax",
            "Screen",
            "Overlay",
            "Difference",
            "Blend",
            "HeightBlend",
            "Signed Add",
            "Soft Light",
            "Hard Light",
            "Exclusion",
            "Color Dodge",
            "Color Burn",
            "Linear Light",
            "Pin Light",
            "Hypotenuse",
            "Power",
        ],
    ),
    f_range("ratio", "Ratio", "Blend weight for input B", 0.0, 1.0, 0.01, ""),
    f_range(
        "smoothness",
        "Smooth / Sharp",
        "SmoothMin/Max k radius or HeightBlend sharpness",
        0.01,
        1.0,
        0.01,
        "",
    ),
];

static MULTI_SWITCH_SCHEMA: &[ParamDescriptor] = &[
    i_range("index", "Index", "Selected input port (0..3) when Selector mask is disconnected", 0, 3, ""),
    f_range("blend", "Blend", "Transition smoothness between inputs when driven by Selector mask", 0.0, 1.0, 0.01, ""),
];

static WARP_SCHEMA: &[ParamDescriptor] = &[
    f_range("strength", "Strength", "Domain warp displacement amplitude", 0.0, 0.45, 0.005, ""),
    f_range("frequency", "Frequency", "Warp noise frequency", 0.5, 10.0, 0.05, ""),
    i_range("octaves", "Octaves", "Warp noise octaves", 1, 6, ""),
    i_range("passes", "Passes", "Iterative domain warp passes", 1, 8, ""),
    f_range("direction_deg", "Direction", "Directional bias azimuth", -180.0, 180.0, 1.0, "deg"),
    f_range("directional_bias", "Dir Bias", "Directional push strength [0..1]", 0.0, 1.0, 0.01, ""),
    b_param("curl_mode", "Curl Warp", "Use divergence-free curl displacement"),
    seed_param(),
];

static EDGE_FALLOFF_SCHEMA: &[ParamDescriptor] = &[
    e_param("shape", "Shape", "Perimeter fade shape", &["Radial", "Box", "Superellipse", "NoiseWarped"]),
    f_range("width", "Width", "Falloff margin width [0..0.5]", 0.02, 0.5, 0.005, ""),
    f_range("power", "Power", "Falloff curve sharpness", 0.25, 4.0, 0.02, ""),
    seed_param(),
];

static TERRACE_SCHEMA: &[ParamDescriptor] = &[
    i_range("steps", "Steps", "Number of strata terraces", 2, 32, ""),
    f_range("sharpness", "Sharpness", "Step riser steepness", 0.0, 1.0, 0.01, ""),
    f_range("uniformity", "Uniformity", "Step spacing uniformity", 0.1, 1.0, 0.01, ""),
];

static STRATIFY_SCHEMA: &[ParamDescriptor] = &[
    i_range("layers", "Layers", "Number of geological rock strata beds", 3, 48, ""),
    f_range("strength", "Strength", "Overall stratification intensity", 0.0, 1.0, 0.01, ""),
    f_range("sharpness", "Sharpness", "Crispness of sedimentary cliff shelves", 0.0, 1.0, 0.01, ""),
    f_range("tilt_deg", "Tilt Angle", "Geological bedding dip angle", -45.0, 45.0, 0.5, "deg"),
    f_range("tilt_azimuth", "Tilt Direction", "Compass direction of strata dip", 0.0, 360.0, 1.0, "deg"),
    f_range("warp_strength", "Folding / Warp", "Organic geological folding of strata bands", 0.0, 1.0, 0.01, ""),
    f_range("warp_scale", "Fold Scale", "Spatial frequency of strata folding", 0.5, 12.0, 0.1, ""),
    f_range("thickness_variation", "Bed Variation", "Alternating thick/thin layer thickness variance", 0.0, 1.0, 0.01, ""),
    f_range("slope_bias", "Cliff Focus", "Concentrate exposed strata on steeper slopes", 0.0, 1.0, 0.01, ""),
    seed_param(),
];

static FRACTURE_SCHEMA: &[ParamDescriptor] = &[
    f_range("scale", "Scale", "Primary Voronoi fracture cell density", 2.0, 40.0, 0.25, ""),
    f_range("depth", "Depth", "Carved crack depth and block displacement", 0.0, 0.35, 0.005, ""),
    f_range("crack_width", "Crack Width", "Width of primary rock joints", 0.01, 0.35, 0.005, ""),
    f_range("sharpness", "Sharpness", "Edge crispness of fracture fissures", 0.0, 1.0, 0.01, ""),
    f_range("warp_strength", "Warp", "Organic domain warping along rock joints", 0.0, 1.0, 0.01, ""),
    f_range("block_tilt", "Block Offset", "Per-plate rock block height shift", 0.0, 1.0, 0.01, ""),
    f_range("slope_bias", "Cliff Focus", "Emphasize fracturing on steep rock faces", 0.0, 1.0, 0.01, ""),
    seed_param(),
];

static FAULT_SCHEMA: &[ParamDescriptor] = &[
    f_range("angle_deg", "Strike Angle", "Compass orientation of tectonic fault line", 0.0, 360.0, 1.0, "deg"),
    f_range("offset", "Offset", "Shift fault trace perpendicular to strike", -0.45, 0.45, 0.005, ""),
    f_range("throw", "Vertical Throw", "Uplift step height across the fault scarp", -0.45, 0.45, 0.005, ""),
    f_range("shear", "Lateral Shear", "Horizontal strike-slip displacement", -0.25, 0.25, 0.002, ""),
    f_range("width", "Scarp Width", "Transition width of the fault ramp", 0.005, 0.25, 0.002, ""),
    f_range("curve_amp", "Curve Amp", "Meander amplitude along the fault trace", 0.0, 0.35, 0.005, ""),
    f_range("curve_freq", "Curve Freq", "Meander spatial frequency along the fault", 0.5, 10.0, 0.1, ""),
    i_range("count", "Fault Count", "Number of parallel curved fault traces", 1, 6, ""),
    seed_param(),
];

static TRANSPOSE_SCHEMA: &[ParamDescriptor] = &[
    f_range("detail_radius", "Detail Radius", "Gaussian separation radius between macro shape & detail", 1.0, 12.0, 0.25, "px"),
    f_range("strength", "Strength", "Intensity of transferred high-frequency detail", 0.0, 2.0, 0.02, ""),
    f_range("slope_adapt", "Slope Adapt", "Attenuate detail on extreme cliffs or flat pads", 0.0, 1.0, 0.01, ""),
    f_range("volume_preserve", "Volume Preserve", "Suppress macro drift on flat target regions", 0.0, 1.0, 0.01, ""),
    f_range("clamp_detail", "Detail Clamp", "Maximum height delta transferred per sample", 0.02, 0.6, 0.01, ""),
];

static CLAMP_SCHEMA: &[ParamDescriptor] = &[
    f_range("min", "Min", "Lower clamp / remap bound", 0.0, 1.0, 0.01, ""),
    f_range("max", "Max", "Upper clamp / remap bound", 0.0, 1.5, 0.01, ""),
    b_param("normalize", "Normalize Range", "Auto-stretch input [min..max] to [0..1]"),
    b_param("invert", "Invert", "Invert normalized output"),
    f_range("bias", "Bias", "Schlick bias midpoint", 0.05, 0.95, 0.01, ""),
    f_range("gain", "Gain", "Schlick contrast gain", 0.05, 0.95, 0.01, ""),
];

static BLUR_SCHEMA: &[ParamDescriptor] = &[
    f_range("radius", "Radius", "Gaussian kernel radius", 1.0, 8.0, 0.1, "px"),
    i_range("iterations", "Iterations", "Repeated separable blur passes", 1, 10, "iters"),
];

static TRANSFORM_SCHEMA: &[ParamDescriptor] = &[
    f_range("scale", "Scale", "Uniform spatial scale factor", 0.2, 4.0, 0.01, ""),
    f_range("rotation_deg", "Rotation", "Counter-clockwise rotation", -180.0, 180.0, 1.0, "deg"),
    v2_param("offset", "Offset", "Pan offset in normalized domain", 0.01, ""),
    b_param("tile_mode", "Tile Mode", "Wrap UV coordinates periodically"),
    b_param("flip_x", "Flip X", "Mirror horizontally"),
    b_param("flip_y", "Flip Y", "Mirror vertically"),
    v2_param("crop_min", "Crop Min", "Minimum normalized crop UV", 0.01, ""),
    v2_param("crop_max", "Crop Max", "Maximum normalized crop UV", 0.01, ""),
    e_param("filter", "Resample", "Spatial interpolation kernel", &["Nearest", "Bilinear", "Bicubic", "Lanczos2"]),
];

static DROPLET_EROSION_SCHEMA: &[ParamDescriptor] = &[
    i_range("droplets", "Droplets", "Number of particle raindrops simulated", 1000, 250000, ""),
    f_range("inertia", "Inertia", "Velocity momentum retention [0..1]", 0.0, 0.98, 0.01, ""),
    f_range("sediment_capacity", "Capacity", "Sediment transport multiplier", 0.5, 16.0, 0.1, ""),
    f_range("min_slope", "Min Slope", "Minimum slope floor for capacity", 0.001, 0.2, 0.001, ""),
    f_range("erode_speed", "Erode Speed", "Bedrock dissolution rate", 0.02, 1.0, 0.01, ""),
    f_range("deposit_speed", "Deposit Speed", "Sediment deposition rate", 0.02, 1.0, 0.01, ""),
    f_range("evaporate_speed", "Evaporate", "Water loss fraction per step", 0.002, 0.25, 0.002, ""),
    f_range("gravity", "Gravity", "Downhill acceleration constant", 0.5, 16.0, 0.1, ""),
    i_range("max_steps", "Max Steps", "Droplet lifetime step limit", 8, 128, ""),
    i_range("radius", "Brush Radius", "Erosion smoothing kernel radius (px)", 1, 8, "px"),
    seed_param(),
];

static HYDRAULIC_SCHEMA: &[ParamDescriptor] = &[
    e_param("preset", "Preset", "Quick biome erosion template", &["Custom", "Alpine", "Canyon", "Badlands", "GentleRolling", "Coastal"]),
    i_range("iterations", "Iterations", "Shallow-water simulation steps", 4, 160, "iters"),
    f_range("rain_rate", "Rain Rate", "Precipitation depth per step", 0.002, 0.06, 0.001, ""),
    f_range("sediment_capacity", "Capacity", "Transport capacity multiplier", 0.5, 12.0, 0.05, ""),
    f_range("erosion_rate", "Erosion Rate", "Bedrock dissolution rate", 0.05, 1.0, 0.01, ""),
    f_range("deposition_rate", "Deposition", "Sediment settling rate", 0.05, 1.0, 0.01, ""),
    f_range("evaporation", "Evaporation", "Water loss rate per step", 0.005, 0.15, 0.002, ""),
    f_range("min_slope", "Min Slope", "Minimum slope threshold for capacity", 0.0, 0.1, 0.001, ""),
    f_range("downcutting", "Downcutting", "Bed-load channel incision multiplier", 0.1, 3.0, 0.02, ""),
    f_range("lateral_erosion", "Lateral Erosion", "Channel widening & bank undercutting", 0.0, 2.0, 0.02, ""),
    f_range("rock_softness", "Rock Softness", "Baseline bedrock erodibility", 0.1, 2.0, 0.02, ""),
    f_range("suspended_ratio", "Suspended Ratio", "Fraction carried as fine silt vs bed load", 0.0, 1.0, 0.01, ""),
    f_range("strata_strength", "Strata Hardness", "3D alternating hard/soft sedimentary beds", 0.0, 1.0, 0.01, ""),
    f_range("strata_freq", "Strata Freq", "Sedimentary layer frequency", 2.0, 48.0, 0.5, ""),
    f_range("strata_tilt_deg", "Strata Tilt", "Sedimentary bedding dip azimuth", -60.0, 60.0, 1.0, "deg"),
];

static THERMAL_SCHEMA: &[ParamDescriptor] = &[
    i_range("iterations", "Iterations", "Talus relaxation passes", 1, 96, "iters"),
    f_range("talus_angle", "Talus Angle", "Angle of repose threshold", 10.0, 65.0, 0.5, "deg"),
    f_range("strength", "Strength", "Material transfer fraction", 0.05, 1.0, 0.01, ""),
    f_range("hardness_repose_boost", "Hardness Repose", "Repose angle boost for hard lithology", 0.0, 45.0, 0.5, "deg"),
    f_range("strata_strength", "Strata Hardness", "3D alternating rock bed strength", 0.0, 1.0, 0.01, ""),
    f_range("strata_freq", "Strata Freq", "Rock strata vertical frequency", 2.0, 48.0, 0.5, ""),
];

static STREAM_POWER_EROSION_SCHEMA: &[ParamDescriptor] = &[
    i_range("iterations", "Iterations", "Implicit fluvial incision steps", 1, 64, "iters"),
    f_range("erodibility", "Erodibility", "Fluvial bedrock incision strength", 0.05, 4.0, 0.05, ""),
    f_range("uplift", "Uplift", "Tectonic uplift per step", 0.0, 0.05, 0.001, ""),
    f_range("area_exponent", "Area Exp (m)", "Drainage area concavity exponent", 0.25, 0.85, 0.01, ""),
    f_range("slope_exponent", "Slope Exp (n)", "Channel slope exponent", 0.75, 1.5, 0.01, ""),
    f_range("talus_angle", "Talus Angle", "Hillslope angle of repose", 12.0, 65.0, 0.5, "deg"),
    f_range("strata_strength", "Strata Hardness", "Alternating hard/soft sedimentary beds", 0.0, 1.0, 0.01, ""),
    f_range("strata_freq", "Strata Freq", "Sedimentary layer frequency", 2.0, 48.0, 0.5, ""),
    f_range("alluvial_fill", "Alluvial Fill", "Gradual infilling of enclosed basins", 0.0, 1.0, 0.02, ""),
];

static WIND_EROSION_SCHEMA: &[ParamDescriptor] = &[
    i_range("iterations", "Iterations", "Wind scour & saltation steps", 4, 128, "iters"),
    f_range("wind_angle", "Wind Angle", "Prevailing wind direction azimuth", 0.0, 360.0, 1.0, "deg"),
    f_range("wind_strength", "Wind Strength", "Overall wind speed multiplier", 0.05, 2.0, 0.02, ""),
    f_range("abrasion", "Abrasion", "Windward rock/sand scouring strength", 0.0, 2.0, 0.02, ""),
    f_range("suspension", "Suspension", "Airborne sand transport distance", 0.0, 2.0, 0.02, ""),
    f_range("deposition", "Deposition", "Leeward wind-shadow sand settling", 0.0, 2.0, 0.02, ""),
    f_range("ripple_strength", "Ripples", "Transverse dune ripple amplitude", 0.0, 1.0, 0.01, ""),
    f_range("repose_angle", "Slip Face", "Sand dune angle of repose", 20.0, 45.0, 0.5, "deg"),
];

static COASTAL_EROSION_SCHEMA: &[ParamDescriptor] = &[
    f_range("water_level", "Water Level", "Normalized sea/lake elevation", -0.2, 0.85, 0.005, ""),
    f_range("wave_strength", "Wave Strength", "Wave-cut notching & beach grading intensity", 0.0, 2.0, 0.02, ""),
    f_range("cliff_height", "Cliff Height", "Threshold separating beaches from sea cliffs", 0.02, 0.8, 0.01, ""),
    f_range("beach_width", "Beach Width", "Shoreline beach/berm width fraction", 0.005, 0.25, 0.002, ""),
    f_range("shelf_depth", "Shelf Depth", "Shallow offshore shoal depth", 0.01, 0.5, 0.005, ""),
    i_range("erosion_passes", "Cliff Collapse", "Thermal slump passes for sea cliffs", 1, 24, "iters"),
];

static SLOPE_MASK_SCHEMA: &[ParamDescriptor] = &[
    f_range("min_angle", "Min Angle", "Minimum slope angle", 0.0, 85.0, 0.5, "deg"),
    f_range("max_angle", "Max Angle", "Maximum slope angle", 5.0, 90.0, 0.5, "deg"),
    f_range("falloff", "Falloff", "Smooth transition width", 0.02, 1.0, 0.01, ""),
    f_range("height_scale", "Height Scale", "Elevation multiplier for slope", 0.1, 2.0, 0.02, ""),
];

static HEIGHT_MASK_SCHEMA: &[ParamDescriptor] = &[
    f_range("min_height", "Min Height", "Minimum elevation threshold", 0.0, 1.0, 0.01, ""),
    f_range("max_height", "Max Height", "Maximum elevation threshold", 0.0, 1.5, 0.01, ""),
    f_range("falloff", "Falloff", "Smooth transition width", 0.01, 0.5, 0.005, ""),
];

static CURVATURE_MASK_SCHEMA: &[ParamDescriptor] = &[
    e_param("mode", "Mode", "Curvature component filter", &["All", "Convex", "Concave", "Profile", "Plan"]),
    f_range("strength", "Strength", "Curvature gain", 0.2, 6.0, 0.05, ""),
    f_range("radius", "Radius", "Sampling neighborhood radius", 1.0, 6.0, 0.1, "px"),
];

static AO_SCHEMA: &[ParamDescriptor] = &[
    f_range("radius", "Radius", "Horizon ray search radius", 0.01, 0.25, 0.005, ""),
    i_range("samples", "Samples", "Ray directions per pixel", 4, 16, ""),
    f_range("strength", "Strength", "Occlusion darkening strength", 0.1, 2.5, 0.05, ""),
    f_range("height_scale", "Height Scale", "Vertical relief scale", 0.1, 2.0, 0.02, ""),
];

static ASPECT_MASK_SCHEMA: &[ParamDescriptor] = &[
    f_range("azimuth_deg", "Azimuth", "Target compass azimuth (0=N, 90=E, 180=S, 270=W)", 0.0, 360.0, 1.0, "deg"),
    f_range("spread_deg", "Spread", "Angular acceptance half-width", 10.0, 180.0, 1.0, "deg"),
    f_range("min_slope_deg", "Min Slope", "Suppress flat terrain below slope angle", 0.0, 45.0, 0.5, "deg"),
    f_range("height_scale", "Height Scale", "Vertical relief scale", 0.1, 2.0, 0.02, ""),
];

static CAVITY_MASK_SCHEMA: &[ParamDescriptor] = &[
    f_range("radius", "Radius", "Cavity sampling radius in pixels", 1.0, 8.0, 0.1, "px"),
    f_range("strength", "Strength", "Crevice contrast multiplier", 0.2, 8.0, 0.05, ""),
    f_range("bias", "Bias", "Midpoint bias offset", 0.0, 1.0, 0.01, ""),
];

static ROUGHNESS_MASK_SCHEMA: &[ParamDescriptor] = &[
    f_range("radius", "Radius", "Local variance window radius", 1.0, 8.0, 0.1, "px"),
    f_range("gain", "Gain", "Roughness contrast gain", 0.5, 24.0, 0.1, ""),
    b_param("normalize", "Normalize", "Normalize output against world amplitude"),
];

static MASK_CURVES_SCHEMA: &[ParamDescriptor] = &[ParamDescriptor {
    key: "points",
    label: "Mask Curve",
    tooltip: "Remap input mask [0..1] through spline control points",
    kind: ParamKind::Curve,
}];

static MASK_UTILITY_SCHEMA: &[ParamDescriptor] = &[
    e_param("op", "Operation", "Mask utility filter", &["Levels", "AutoLevel", "HistogramScan", "Dilate", "Erode", "Sharpen", "NoiseBreakup", "Quantize"]),
    f_range("low", "Low / Pos", "Lower level, threshold position, or quantile", 0.0, 1.0, 0.01, ""),
    f_range("high", "High / Contrast", "Upper level, scan contrast, or step count", 0.0, 1.0, 0.01, ""),
    f_range("strength", "Strength", "Operation intensity / breakup scale", 0.0, 4.0, 0.02, ""),
    i_range("radius", "Radius / Steps", "Morphological kernel radius or quantize steps", 1, 16, ""),
    seed_param(),
];

static COLOR_RAMP_SCHEMA: &[ParamDescriptor] = &[ParamDescriptor {
    key: "stops",
    label: "Color Stops",
    tooltip: "Elevation-to-color lookup table stops",
    kind: ParamKind::ColorRamp,
}];

static COLOR_BLEND_SCHEMA: &[ParamDescriptor] = &[
    e_param(
        "mode",
        "Mode",
        "Color compositing mode",
        &[
            "Normal",
            "Multiply",
            "Overlay",
            "Screen",
            "Soft Light",
            "Hard Light",
            "Darken",
            "Lighten",
            "Add",
            "Difference",
        ],
    ),
    f_range("opacity", "Opacity", "Overlay opacity", 0.0, 1.0, 0.01, ""),
];

static SPLAT_STACK_SCHEMA: &[ParamDescriptor] = &[
    e_param("pack_mode", "Output Mode", "Preview primary RGBA channels or top-2 ID+Weight encoding", &["RGBA 4-Channel", "Top-2 ID + Weight"]),
    i_range("layer_count", "Active Layers", "Active layer count from L0..L15", 1, 16, ""),
    f_range("height_contrast", "Height-Lerp", "Height-modulated blending sharpness along layer transitions", 0.0, 1.0, 0.01, ""),
];

static PORTAL_SCHEMA: &[ParamDescriptor] = &[e_param(
    "socket",
    "Socket",
    "Data channel type carried across sheets",
    &["Heightfield", "Mask", "Color"],
)];

static FILE_INPUT_SCHEMA: &[ParamDescriptor] = &[
    ParamDescriptor {
        key: "path",
        label: "File Path",
        tooltip: "External heightmap or image path (.png, .r16, .raw, .jpg, .bmp, .tga)",
        kind: ParamKind::AssetPath {
            extensions: &["png", "r16", "raw", "jpg", "jpeg", "bmp", "tga"],
        },
    },
    b_param("is_color", "Color Map (RGBA)", "Interpret file as RGBA color instead of scalar height"),
    b_param("normalize", "Normalize [0..1]", "Normalize loaded heights to [0..1]"),
    b_param("invert", "Invert", "Invert loaded scalar values"),
    i_range("r16_size", "RAW Size", "Square grid side length for headerless .r16/.raw files", 16, 8192, "px"),
];

static GEO_PRIMITIVE_SCHEMA: &[ParamDescriptor] = &[
    e_param(
        "kind",
        "Landform",
        "Geological landform generator preset",
        &[
            "MountainRange",
            "Volcano",
            "Canyon",
            "Mesa",
            "Island",
            "SandDunes",
            "FaultEscarpment",
            "FoldedRidges",
            "Badlands",
            "GlacialValley",
        ],
    ),
    f_range("scale_m", "Scale (m)", "Characteristic feature wavelength in meters", 100.0, 12000.0, 25.0, "m"),
    f_range("height", "Height", "Vertical elevation amplitude", 0.1, 1.5, 0.01, ""),
    f_range("sharpness", "Sharpness", "Ridge/cliff wall sharpness", 0.1, 1.5, 0.01, ""),
    f_range("asymmetry", "Asymmetry", "Windward/leeward or tectonic asymmetry", 0.0, 1.0, 0.01, ""),
    f_range("detail", "Detail", "Micro-surface geological breakup", 0.0, 1.2, 0.01, ""),
    f_range("angle_deg", "Strike Angle", "Orientation azimuth in degrees", -180.0, 180.0, 1.0, "deg"),
    seed_param(),
];

static STAMP_SCHEMA: &[ParamDescriptor] = &[
    e_param(
        "builtin",
        "Builtin Stamp",
        "Starter geological stamp preset",
        &["AlpinePeak", "Caldera", "CanyonGorge", "MesaButte", "CraterRim", "DuneField"],
    ),
    ParamDescriptor {
        key: "custom_path",
        label: "Custom Stamp",
        tooltip: "Optional external 16-bit PNG/.r16 stamp heightmap override",
        kind: ParamKind::AssetPath {
            extensions: &["png", "r16", "raw"],
        },
    },
    v2_param("center", "Center UV", "Placement center in normalized [0..1] world", 0.005, ""),
    f_range("scale", "Scale", "Stamp diameter as fraction of world", 0.05, 1.2, 0.005, ""),
    f_range("rotation_deg", "Rotation", "Stamp rotation azimuth", -180.0, 180.0, 1.0, "deg"),
    f_range("height_scale", "Height Scale", "Vertical height multiplier", -1.0, 1.5, 0.01, ""),
    f_range("falloff_edge", "Edge Falloff", "Soft fade along stamp perimeter", 0.02, 0.5, 0.005, ""),
    e_param("blend_mode", "Blend Mode", "How stamp combines with base terrain", &["Add", "Max", "Blend", "Subtract"]),
];

static SCULPT_SCHEMA: &[ParamDescriptor] = &[
    e_param(
        "brush",
        "Brush",
        "Interactive 3D sculpt brush tool",
        &[
            "Raise",
            "Lower",
            "Smooth",
            "Flatten",
            "Pinch",
            "Erase",
            "SetHeight",
            "Ramp",
            "Terrace",
            "Noise",
            "Stamp",
            "LiveErosion",
        ],
    ),
    f_range("radius", "Radius", "Brush radius in normalized terrain space", 0.02, 0.35, 0.005, ""),
    f_range("strength", "Strength", "Brush displacement intensity", 0.02, 1.0, 0.01, ""),
    f_range("falloff", "Falloff", "Brush edge softness", 0.0, 1.0, 0.01, ""),
    e_param(
        "symmetry",
        "Symmetry",
        "Mirrored / radial stroke symmetry",
        &["None", "MirrorX", "MirrorZ", "MirrorXZ", "Radial4"],
    ),
    f_range("target_height", "Target Height", "Elevation target for SetHeight brush", -0.5, 1.5, 0.01, ""),
    f_range("min_height_lock", "Min Height Lock", "Minimum elevation allowed under brush", -1.0, 1.0, 0.01, ""),
    f_range("max_height_lock", "Max Height Lock", "Maximum elevation allowed under brush", 0.0, 2.0, 0.01, ""),
    f_range("max_slope_lock_deg", "Max Slope Lock", "Skip painting above this local slope angle", 5.0, 90.0, 0.5, "deg"),
];

static MASK_PAINT_SCHEMA: &[ParamDescriptor] = &[
    e_param(
        "brush",
        "Brush",
        "Interactive 3D mask paint brush",
        &[
            "Raise",
            "Lower",
            "Smooth",
            "Flatten",
            "Pinch",
            "Erase",
            "SetHeight",
            "Ramp",
            "Terrace",
            "Noise",
            "Stamp",
            "LiveErosion",
        ],
    ),
    f_range("radius", "Radius", "Brush radius in normalized terrain space", 0.02, 0.35, 0.005, ""),
    f_range("strength", "Strength", "Brush paint opacity", 0.05, 1.0, 0.01, ""),
    f_range("falloff", "Falloff", "Brush edge softness", 0.0, 1.0, 0.01, ""),
];

static SPLINE_SCHEMA: &[ParamDescriptor] = &[
    e_param("kind", "Kind", "Spline grading mode", &["Road", "River"]),
    e_param("curve_mode", "Curve Mode", "Interpolation spline basis", &["CatmullRom", "CubicBezier"]),
    b_param("closed", "Closed Loop", "Connect last control point back to first"),
    f_range("width", "Width", "Corridor half-width", 0.005, 0.12, 0.002, ""),
    f_range("falloff", "Falloff", "Embankment blend falloff", 0.005, 0.2, 0.002, ""),
    f_range("depth", "Depth / Blend", "River carve depth or road blend", 0.0, 0.4, 0.005, ""),
    i_range("smoothness", "Smoothness", "Subdivisions per spline segment", 2, 24, "segs"),
    f_range("max_grade_deg", "Max Grade", "Longitudinal road slope limit", 1.0, 45.0, 0.5, "deg"),
    f_range("banking_deg", "Turn Banking", "Cross-slope superelevation around curves", -20.0, 20.0, 0.5, "deg"),
    f_range("bank_slope", "Channel Bank", "River cross-section U/V profile exponent", 0.5, 2.8, 0.05, ""),
    f_range("floodplain_width", "Floodplain", "Adjacent floodplain terrace width", 0.0, 0.1, 0.002, ""),
    f_range("shoulder_noise", "Shoulder Breakup", "Organic noise roughening along shoulders", 0.0, 1.0, 0.02, ""),
    ParamDescriptor {
        key: "points",
        label: "Control Points",
        tooltip: "2D UV control points along terrain surface",
        kind: ParamKind::Curve,
    },
];

static POI_ZONE_SCHEMA: &[ParamDescriptor] = &[
    b_param("shape_radial", "Radial Footprint", "Use circular pad vs custom polygon vertices"),
    v2_param("center", "Center UV", "Pad center in normalized [0..1] domain", 0.005, ""),
    f_range("radius", "Radius", "Pad radius when radial", 0.02, 0.45, 0.005, ""),
    e_param(
        "blend_mode",
        "Blend Mode",
        "POI height grading rule",
        &[
            "FlattenAverage",
            "FlattenMin",
            "FlattenMax",
            "FlattenExplicit",
            "RaisePlateau",
            "LowerPlateau",
            "SmoothInterior",
        ],
    ),
    f_range("target_height", "Target Height", "Explicit pad/plateau elevation", -0.2, 1.2, 0.01, ""),
    f_range("falloff", "Falloff", "Smooth distance blend skirt", 0.005, 0.35, 0.005, ""),
    f_range("noise_breakup", "Perimeter Noise", "Organic edge noise breakup", 0.0, 1.0, 0.02, ""),
    seed_param(),
];

static HOLE_MASK_SCHEMA: &[ParamDescriptor] = &[
    f_range("threshold", "Threshold", "Cutout threshold above which terrain becomes a hole", 0.05, 0.95, 0.01, ""),
    b_param("invert", "Invert", "Invert hole cutout polarity"),
    f_range("feather", "Feather", "Smooth transition width around threshold", 0.0, 0.25, 0.005, ""),
];

static DISTANCE_FIELD_SCHEMA: &[ParamDescriptor] = &[
    f_range("threshold", "Mask Threshold", "Source feature mask threshold", 0.05, 0.95, 0.01, ""),
    f_range("max_distance_m", "Max Distance", "Maximum SDF distance normalization range", 5.0, 1000.0, 2.0, "m"),
    b_param("signed", "Signed SDF", "Compute negative distance inside mask as well as outside"),
    b_param("invert", "Invert", "Output 1 at feature boundary falling off with distance"),
];

static SOIL_WETNESS_SCHEMA: &[ParamDescriptor] = &[
    f_range("max_slope_deg", "Max Soil Slope", "Slope angle above which loose soil washes away", 10.0, 80.0, 0.5, "deg"),
    f_range("flow_weight", "Flow Weight", "Influence of flow accumulation on wetness", 0.0, 1.5, 0.02, ""),
    f_range("curvature_weight", "Curvature Weight", "Concave basin soil accumulation weight", 0.0, 1.5, 0.02, ""),
    f_range("water_level", "Water Table", "Elevation below which terrain saturates wet", -0.2, 0.8, 0.01, ""),
];

static COLOR_EROSION_SCHEMA: &[ParamDescriptor] = &[
    i_range("iterations", "Iterations", "Advection erosion iterations", 4, 120, "iters"),
    f_range("rain_rate", "Rain Rate", "Precipitation depth per step", 0.002, 0.06, 0.001, ""),
    f_range("sediment_capacity", "Capacity", "Sediment carrying capacity", 0.5, 12.0, 0.05, ""),
    f_range("erosion_rate", "Erosion", "Erosion factor", 0.05, 1.0, 0.01, ""),
    f_range("deposition_rate", "Deposition", "Deposition factor", 0.05, 1.0, 0.01, ""),
    f_range("evaporation", "Evaporation", "Water evaporation rate", 0.005, 0.15, 0.002, ""),
    f_range("color_advect", "Color Advect", "Downhill pigment advection strength", 0.0, 1.5, 0.02, ""),
    ParamDescriptor {
        key: "sediment_tint",
        label: "Sediment Tint",
        tooltip: "Deposited silt tint RGB",
        kind: ParamKind::ColorRgb,
    },
];

static RIVERS_LAKES_SCHEMA: &[ParamDescriptor] = &[
    e_param("routing", "Flow Routing", "Drainage routing algorithm (D8 vs Tarboton D-Infinity)", &["D8", "DInfinity"]),
    b_param("fill_pits", "Fill Sinks", "Run Priority-Flood depression filling before drainage routing"),
    f_range("river_threshold", "River Threshold", "Drainage threshold for river extraction", 0.1, 0.85, 0.01, ""),
    f_range("carve_depth", "Carve Depth", "Maximum river channel carve depth", 0.0, 0.4, 0.005, ""),
    i_range("carve_width", "Channel Width", "River channel half-width in cells", 0, 5, "px"),
    f_range("lake_min_depth", "Lake Min Depth", "Minimum flooded basin depth", 0.001, 0.05, 0.001, ""),
    f_range("max_lake_depth", "Max Lake Depth", "Clamp maximum lake depth", 0.05, 1.0, 0.01, ""),
];

static SNOWFIELD_SCHEMA: &[ParamDescriptor] = &[
    f_range("altitude", "Snowline Alt", "Minimum snowline elevation", 0.0, 1.0, 0.01, ""),
    f_range("max_slope", "Max Slope", "Slope angle above which snow slides off", 15.0, 80.0, 0.5, "deg"),
    f_range("depth", "Depth", "Maximum snowpack thickness", 0.01, 0.4, 0.005, ""),
    i_range("drift_iters", "Drift Iters", "Wind redistribution passes", 0, 48, "iters"),
    f_range("wind_angle", "Wind Angle", "Prevailing wind direction", 0.0, 360.0, 1.0, "deg"),
];

static GLACIER_SCHEMA: &[ParamDescriptor] = &[
    i_range("iterations", "Iterations", "Glacial ice flow & abrasion steps", 4, 64, "iters"),
    f_range("snowline", "Snowline", "Accumulation zone altitude", 0.1, 0.95, 0.01, ""),
    f_range("flow_rate", "Ice Flow", "Viscoplastic ice creep rate", 0.05, 1.0, 0.01, ""),
    f_range("carve_strength", "Carve Strength", "U-valley bedrock abrasion factor", 0.0, 1.2, 0.02, ""),
    f_range("ice_thickness", "Max Ice", "Maximum glacier thickness", 0.02, 0.4, 0.005, ""),
];

static DEBRIS_SCATTER_SCHEMA: &[ParamDescriptor] = &[
    f_range("min_slope", "Min Slope", "Minimum slope angle for rock spawning", 0.0, 75.0, 0.5, "deg"),
    f_range("max_slope", "Max Slope", "Maximum slope angle for rock spawning", 10.0, 89.0, 0.5, "deg"),
    f_range("density", "Density", "Scatter spawn probability", 0.05, 1.0, 0.01, ""),
    f_range("min_spacing", "Min Spacing", "Minimum distance between rocks", 0.012, 0.15, 0.002, ""),
    f_range("rock_scale", "Rock Scale", "Average rock radius", 0.005, 0.08, 0.001, ""),
    f_range("embed_strength", "Embed Relief", "Heightfield rock bump strength", 0.0, 0.15, 0.002, ""),
    seed_param(),
];

static ASSET_SCATTER_SCHEMA: &[ParamDescriptor] = &[
    ParamDescriptor {
        key: "asset_id",
        label: "Asset / Mesh",
        tooltip: "Target engine asset ID or proxy mesh path",
        kind: ParamKind::AssetPath {
            extensions: &["glb", "gltf", "obj"],
        },
    },
    e_param("algorithm", "Algorithm", "Spatial distribution solver", &["PoissonDisk", "JitteredGrid", "ClusteredPatch"]),
    f_range("min_spacing_m", "Min Spacing", "Minimum spacing between instances in meters", 2.0, 200.0, 1.0, "m"),
    f_range("density", "Density", "Probability multiplier after spacing check", 0.05, 1.0, 0.01, ""),
    f_range("min_elevation", "Min Elev", "Minimum normalized elevation", -0.2, 1.2, 0.01, ""),
    f_range("max_elevation", "Max Elev", "Maximum normalized elevation", -0.2, 1.5, 0.01, ""),
    f_range("min_slope_deg", "Min Slope", "Minimum terrain slope", 0.0, 80.0, 0.5, "deg"),
    f_range("max_slope_deg", "Max Slope", "Maximum terrain slope", 5.0, 89.0, 0.5, "deg"),
    f_range("normal_align", "Normal Align", "0 = vertical trees, 1 = slope-hugging rocks", 0.0, 1.0, 0.02, ""),
    f_range("scale_min", "Scale Min", "Minimum random instance scale", 0.2, 3.0, 0.02, ""),
    f_range("scale_max", "Scale Max", "Maximum random instance scale", 0.2, 5.0, 0.02, ""),
    f_range("ground_sink_m", "Ground Sink", "Vertical offset embedding roots into ground", -1.0, 2.0, 0.02, "m"),
    i_range("biome_id", "Biome ID", "Numeric biome tag exported with points", 0, 15, ""),
    seed_param(),
];

static CHANNEL_PACKER_SCHEMA: &[ParamDescriptor] = &[
    f_range("default_r", "Default R", "Fallback value when R pin is unconnected", 0.0, 1.0, 0.01, ""),
    f_range("default_g", "Default G", "Fallback value when G pin is unconnected", 0.0, 1.0, 0.01, ""),
    f_range("default_b", "Default B", "Fallback value when B pin is unconnected", 0.0, 1.0, 0.01, ""),
    f_range("default_a", "Default A", "Fallback value when A pin is unconnected", 0.0, 1.0, 0.01, ""),
    b_param("invert_a", "Invert A", "Invert alpha channel (e.g. smoothness <-> roughness)"),
];

static SATELLITE_COLOR_SCHEMA: &[ParamDescriptor] = &[
    ParamDescriptor {
        key: "ref_image_path",
        label: "Reference Image",
        tooltip: "Optional real-world satellite/terrain photo for palette extraction",
        kind: ParamKind::AssetPath {
            extensions: &["png", "jpg", "jpeg", "tga", "bmp"],
        },
    },
    f_range("contrast", "Contrast", "Palette ramp contrast stretch", 0.3, 2.5, 0.02, ""),
    f_range("saturation", "Saturation", "Extracted color saturation", 0.0, 2.0, 0.02, ""),
    f_range("slope_tint", "Slope Tint", "Rock exposure weight on steep slopes", 0.0, 1.0, 0.02, ""),
    seed_param(),
];

static PHYSMAT_ID_SCHEMA: &[ParamDescriptor] = &[
    f_range("snow_altitude", "Snow Altitude", "Normalized elevation for snow surface ID", 0.3, 1.2, 0.01, ""),
    f_range("rock_slope_deg", "Rock Slope", "Slope angle threshold for exposed rock surface ID", 15.0, 75.0, 0.5, "deg"),
    f_range("sand_altitude", "Sand Altitude", "Coastal sand ceiling elevation", 0.0, 0.5, 0.01, ""),
    f_range("water_level", "Water Level", "Shallow water threshold elevation", -0.2, 0.5, 0.01, ""),
];

static BIOME_COMPOSER_SCHEMA: &[ParamDescriptor] = &[
    f_range("temperature_bias", "Temp Bias", "Global climate temperature shift", -0.5, 0.5, 0.01, ""),
    f_range("moisture_bias", "Moisture Bias", "Global precipitation/moisture shift", -0.5, 0.5, 0.01, ""),
    f_range("transition_softness", "Transition Softness", "Biome border blending feather", 0.05, 1.0, 0.01, ""),
    f_range("snowline", "Snowline", "Alpine snow biome elevation threshold", 0.3, 1.2, 0.01, ""),
    f_range("coast_level", "Coast Level", "Coastal biome elevation reference", 0.0, 0.4, 0.01, ""),
];

static MODIFIER_OP_SCHEMA: &[ParamDescriptor] = &[f_range(
    "mix",
    "Mix",
    "Blend strength between original and modified height (multiplied by optional Mask)",
    0.0,
    1.0,
    0.01,
    "",
)];

static EMPTY_SCHEMA: &[ParamDescriptor] = &[];

impl TerrainNodeMeta for TerrainNode {
    fn type_name(&self) -> &'static str {
        self.title()
    }

    fn node_category(&self) -> NodeCategory {
        self.category()
    }

    fn param_schema(&self) -> &'static [ParamDescriptor] {
        match self {
            Self::Perlin { .. } => PERLIN_SCHEMA,
            Self::Ridged { .. } => RIDGED_SCHEMA,
            Self::Voronoi { .. } => VORONOI_SCHEMA,
            Self::Noise { .. } => NOISE_SCHEMA,
            Self::GeoPrimitive { .. } => GEO_PRIMITIVE_SCHEMA,
            Self::Mountain { .. } => MOUNTAIN_SCHEMA,
            Self::Crater { .. } => CRATER_SCHEMA,
            Self::Gradient { .. } => GRADIENT_SCHEMA,
            Self::PolygonShape { .. } => POLYGON_SHAPE_SCHEMA,
            Self::TectonicPlates { .. } => TECTONIC_PLATES_SCHEMA,
            Self::Combine { .. } => COMBINE_SCHEMA,
            Self::MultiSwitch { .. } => MULTI_SWITCH_SCHEMA,
            Self::Warp { .. } => WARP_SCHEMA,
            Self::EdgeFalloff { .. } => EDGE_FALLOFF_SCHEMA,
            Self::Terrace { .. } => TERRACE_SCHEMA,
            Self::Stratify { .. } => STRATIFY_SCHEMA,
            Self::Fracture { .. } => FRACTURE_SCHEMA,
            Self::Fault { .. } => FAULT_SCHEMA,
            Self::Transpose { .. } => TRANSPOSE_SCHEMA,
            Self::Clamp { .. } => CLAMP_SCHEMA,
            Self::Blur { .. } => BLUR_SCHEMA,
            Self::Transform { .. } => TRANSFORM_SCHEMA,
            Self::ModifierOp { .. } => MODIFIER_OP_SCHEMA,
            Self::HydraulicErosion { .. } => HYDRAULIC_SCHEMA,
            Self::DropletErosion { .. } => DROPLET_EROSION_SCHEMA,
            Self::ThermalErosion { .. } => THERMAL_SCHEMA,
            Self::StreamPowerErosion { .. } => STREAM_POWER_EROSION_SCHEMA,
            Self::WindErosion { .. } => WIND_EROSION_SCHEMA,
            Self::CoastalErosion { .. } => COASTAL_EROSION_SCHEMA,
            Self::SlopeMask { .. } => SLOPE_MASK_SCHEMA,
            Self::HeightMask { .. } => HEIGHT_MASK_SCHEMA,
            Self::CurvatureMask { .. } => CURVATURE_MASK_SCHEMA,
            Self::AmbientOcclusion { .. } => AO_SCHEMA,
            Self::AspectMask { .. } => ASPECT_MASK_SCHEMA,
            Self::CavityMask { .. } => CAVITY_MASK_SCHEMA,
            Self::RoughnessMask { .. } => ROUGHNESS_MASK_SCHEMA,
            Self::MaskCurves { .. } => MASK_CURVES_SCHEMA,
            Self::MaskUtility { .. } => MASK_UTILITY_SCHEMA,
            Self::ColorRamp { .. } => COLOR_RAMP_SCHEMA,
            Self::ColorBlend { .. } => COLOR_BLEND_SCHEMA,
            Self::ChannelPacker { .. } => CHANNEL_PACKER_SCHEMA,
            Self::SatelliteColor { .. } => SATELLITE_COLOR_SCHEMA,
            Self::PhysMatId { .. } => PHYSMAT_ID_SCHEMA,
            Self::BiomeComposer { .. } => BIOME_COMPOSER_SCHEMA,
            Self::AssetScatter { .. } => ASSET_SCATTER_SCHEMA,
            Self::SplatStack { .. } => SPLAT_STACK_SCHEMA,
            Self::PortalOut { .. } | Self::PortalIn { .. } => PORTAL_SCHEMA,
            Self::Group { .. } | Self::Reroute { .. } | Self::Output => EMPTY_SCHEMA,
            Self::FileInput { .. } => FILE_INPUT_SCHEMA,
            Self::Sculpt { .. } => SCULPT_SCHEMA,
            Self::Stamp { .. } => STAMP_SCHEMA,
            Self::MaskPaint { .. } => MASK_PAINT_SCHEMA,
            Self::Spline { .. } => SPLINE_SCHEMA,
            Self::PoiZone { .. } => POI_ZONE_SCHEMA,
            Self::HoleMask { .. } => HOLE_MASK_SCHEMA,
            Self::DistanceField { .. } => DISTANCE_FIELD_SCHEMA,
            Self::SoilWetness { .. } => SOIL_WETNESS_SCHEMA,
            Self::ColorErosion { .. } => COLOR_EROSION_SCHEMA,
            Self::RiversLakes { .. } => RIVERS_LAKES_SCHEMA,
            Self::Snowfield { .. } => SNOWFIELD_SCHEMA,
            Self::Glacier { .. } => GLACIER_SCHEMA,
            Self::DebrisScatter { .. } => DEBRIS_SCATTER_SCHEMA,
        }
    }

    fn get_param(&self, key: &str) -> Option<ParamValue> {
        use ParamValue as V;
        match (self, key) {
            (Self::Perlin { scale, .. }, "scale") => Some(V::Float(*scale)),
            (Self::Perlin { octaves, .. }, "octaves") => Some(V::Int(*octaves as i64)),
            (Self::Perlin { persistence, .. }, "persistence") => Some(V::Float(*persistence)),
            (Self::Perlin { lacunarity, .. }, "lacunarity") => Some(V::Float(*lacunarity)),
            (Self::Perlin { offset, .. }, "offset") => Some(V::Vec2(*offset)),
            (Self::Perlin { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Ridged { scale, .. }, "scale") => Some(V::Float(*scale)),
            (Self::Ridged { octaves, .. }, "octaves") => Some(V::Int(*octaves as i64)),
            (Self::Ridged { lacunarity, .. }, "lacunarity") => Some(V::Float(*lacunarity)),
            (Self::Ridged { gain, .. }, "gain") => Some(V::Float(*gain)),
            (Self::Ridged { sharpness, .. }, "sharpness") => Some(V::Float(*sharpness)),
            (Self::Ridged { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Voronoi { scale, .. }, "scale") => Some(V::Float(*scale)),
            (Self::Voronoi { jitter, .. }, "jitter") => Some(V::Float(*jitter)),
            (Self::Voronoi { mode, .. }, "mode") => Some(V::EnumIdx(match mode {
                VoronoiMode::F1 => 0,
                VoronoiMode::F2 => 1,
                VoronoiMode::F2MinusF1 => 2,
                VoronoiMode::SmoothF1 => 3,
            })),
            (Self::Voronoi { metric, .. }, "metric") => Some(V::EnumIdx(match metric {
                DistanceMetric::Euclidean => 0,
                DistanceMetric::Manhattan => 1,
                DistanceMetric::Chebyshev => 2,
            })),
            (Self::Voronoi { invert, .. }, "invert") => Some(V::Bool(*invert)),
            (Self::Voronoi { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Noise { basis, .. }, "basis") => Some(V::EnumIdx(match basis {
                NoiseBasis::Perlin => 0,
                NoiseBasis::Simplex => 1,
                NoiseBasis::Value => 2,
                NoiseBasis::Worley => 3,
                NoiseBasis::Gabor => 4,
                NoiseBasis::Curl => 5,
            })),
            (Self::Noise { fractal, .. }, "fractal") => Some(V::EnumIdx(match fractal {
                FractalMode::Single => 0,
                FractalMode::Fbm => 1,
                FractalMode::Ridged => 2,
                FractalMode::Billow => 3,
                FractalMode::Hybrid => 4,
                FractalMode::Swiss => 5,
                FractalMode::Jordan => 6,
            })),
            (Self::Noise { scale_m, .. }, "scale_m") => Some(V::Float(*scale_m)),
            (Self::Noise { octaves, .. }, "octaves") => Some(V::Int(*octaves as i64)),
            (Self::Noise { persistence, .. }, "persistence") => Some(V::Float(*persistence)),
            (Self::Noise { lacunarity, .. }, "lacunarity") => Some(V::Float(*lacunarity)),
            (Self::Noise { anisotropy, .. }, "anisotropy") => Some(V::Float(*anisotropy)),
            (Self::Noise { rotation_deg, .. }, "rotation_deg") => Some(V::Float(*rotation_deg)),
            (Self::Noise { offset, .. }, "offset") => Some(V::Vec2(*offset)),
            (Self::Noise { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::PolygonShape { sides, .. }, "sides") => Some(V::Int(*sides as i64)),
            (Self::PolygonShape { radius, .. }, "radius") => Some(V::Float(*radius)),
            (Self::PolygonShape { softness, .. }, "softness") => Some(V::Float(*softness)),
            (Self::PolygonShape { angle_deg, .. }, "angle_deg") => Some(V::Float(*angle_deg)),
            (Self::PolygonShape { star_ratio, .. }, "star_ratio") => Some(V::Float(*star_ratio)),

            (Self::TectonicPlates { plates, .. }, "plates") => Some(V::Int(*plates as i64)),
            (Self::TectonicPlates { uplift_height, .. }, "uplift_height") => Some(V::Float(*uplift_height)),
            (Self::TectonicPlates { subduction_depth, .. }, "subduction_depth") => Some(V::Float(*subduction_depth)),
            (Self::TectonicPlates { ridge_width, .. }, "ridge_width") => Some(V::Float(*ridge_width)),
            (Self::TectonicPlates { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Mountain { scale, .. }, "scale") => Some(V::Float(*scale)),
            (Self::Mountain { height, .. }, "height") => Some(V::Float(*height)),
            (Self::Mountain { ridge_strength, .. }, "ridge_strength") => {
                Some(V::Float(*ridge_strength))
            }
            (Self::Mountain { falloff, .. }, "falloff") => Some(V::Float(*falloff)),
            (Self::Mountain { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Crater { radius, .. }, "radius") => Some(V::Float(*radius)),
            (Self::Crater { rim_height, .. }, "rim_height") => Some(V::Float(*rim_height)),
            (Self::Crater { rim_width, .. }, "rim_width") => Some(V::Float(*rim_width)),
            (Self::Crater { floor_depth, .. }, "floor_depth") => Some(V::Float(*floor_depth)),
            (Self::Crater { breakup, .. }, "breakup") => Some(V::Float(*breakup)),
            (Self::Crater { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Gradient { kind, .. }, "kind") => Some(V::EnumIdx(match kind {
                GradientKind::Linear => 0,
                GradientKind::Radial => 1,
                GradientKind::Cone => 2,
                GradientKind::Plateau => 3,
                GradientKind::Angular => 4,
            })),
            (Self::Gradient { angle, .. }, "angle") => Some(V::Float(*angle)),
            (Self::Gradient { falloff, .. }, "falloff") => Some(V::Float(*falloff)),
            (Self::Gradient { invert, .. }, "invert") => Some(V::Bool(*invert)),

            (Self::Combine { mode, .. }, "mode") => Some(V::EnumIdx(match mode {
                CombineMode::Add => 0,
                CombineMode::Subtract => 1,
                CombineMode::Multiply => 2,
                CombineMode::Divide => 3,
                CombineMode::Average => 4,
                CombineMode::Max => 5,
                CombineMode::Min => 6,
                CombineMode::SmoothMin => 7,
                CombineMode::SmoothMax => 8,
                CombineMode::Screen => 9,
                CombineMode::Overlay => 10,
                CombineMode::Difference => 11,
                CombineMode::Blend => 12,
                CombineMode::HeightBlend => 13,
                CombineMode::SignedAdd => 14,
                CombineMode::SoftLight => 15,
                CombineMode::HardLight => 16,
                CombineMode::Exclusion => 17,
                CombineMode::Dodge => 18,
                CombineMode::Burn => 19,
                CombineMode::LinearLight => 20,
                CombineMode::PinLight => 21,
                CombineMode::Hypotenuse => 22,
                CombineMode::Power => 23,
            })),
            (Self::Combine { ratio, .. }, "ratio") => Some(V::Float(*ratio)),
            (Self::Combine { smoothness, .. }, "smoothness") => Some(V::Float(*smoothness)),

            (Self::MultiSwitch { index, .. }, "index") => Some(V::Int(*index as i64)),
            (Self::MultiSwitch { blend, .. }, "blend") => Some(V::Float(*blend)),

            (Self::Warp { strength, .. }, "strength") => Some(V::Float(*strength)),
            (Self::Warp { frequency, .. }, "frequency") => Some(V::Float(*frequency)),
            (Self::Warp { octaves, .. }, "octaves") => Some(V::Int(*octaves as i64)),
            (Self::Warp { passes, .. }, "passes") => Some(V::Int(*passes as i64)),
            (Self::Warp { direction_deg, .. }, "direction_deg") => Some(V::Float(*direction_deg)),
            (Self::Warp { directional_bias, .. }, "directional_bias") => Some(V::Float(*directional_bias)),
            (Self::Warp { curl_mode, .. }, "curl_mode") => Some(V::Bool(*curl_mode)),
            (Self::Warp { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::EdgeFalloff { shape, .. }, "shape") => Some(V::EnumIdx(match shape {
                FalloffShape::Radial => 0,
                FalloffShape::Box => 1,
                FalloffShape::Superellipse => 2,
                FalloffShape::NoiseWarped => 3,
            })),
            (Self::EdgeFalloff { width, .. }, "width") => Some(V::Float(*width)),
            (Self::EdgeFalloff { power, .. }, "power") => Some(V::Float(*power)),
            (Self::EdgeFalloff { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Terrace { steps, .. }, "steps") => Some(V::Int(*steps as i64)),
            (Self::Terrace { sharpness, .. }, "sharpness") => Some(V::Float(*sharpness)),
            (Self::Terrace { uniformity, .. }, "uniformity") => Some(V::Float(*uniformity)),

            (Self::Stratify { layers, .. }, "layers") => Some(V::Int(*layers as i64)),
            (Self::Stratify { strength, .. }, "strength") => Some(V::Float(*strength)),
            (Self::Stratify { sharpness, .. }, "sharpness") => Some(V::Float(*sharpness)),
            (Self::Stratify { tilt_deg, .. }, "tilt_deg") => Some(V::Float(*tilt_deg)),
            (Self::Stratify { tilt_azimuth, .. }, "tilt_azimuth") => Some(V::Float(*tilt_azimuth)),
            (Self::Stratify { warp_strength, .. }, "warp_strength") => Some(V::Float(*warp_strength)),
            (Self::Stratify { warp_scale, .. }, "warp_scale") => Some(V::Float(*warp_scale)),
            (Self::Stratify { thickness_variation, .. }, "thickness_variation") => Some(V::Float(*thickness_variation)),
            (Self::Stratify { slope_bias, .. }, "slope_bias") => Some(V::Float(*slope_bias)),
            (Self::Stratify { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Fracture { scale, .. }, "scale") => Some(V::Float(*scale)),
            (Self::Fracture { depth, .. }, "depth") => Some(V::Float(*depth)),
            (Self::Fracture { crack_width, .. }, "crack_width") => Some(V::Float(*crack_width)),
            (Self::Fracture { sharpness, .. }, "sharpness") => Some(V::Float(*sharpness)),
            (Self::Fracture { warp_strength, .. }, "warp_strength") => Some(V::Float(*warp_strength)),
            (Self::Fracture { block_tilt, .. }, "block_tilt") => Some(V::Float(*block_tilt)),
            (Self::Fracture { slope_bias, .. }, "slope_bias") => Some(V::Float(*slope_bias)),
            (Self::Fracture { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Fault { angle_deg, .. }, "angle_deg") => Some(V::Float(*angle_deg)),
            (Self::Fault { offset, .. }, "offset") => Some(V::Float(*offset)),
            (Self::Fault { throw, .. }, "throw") => Some(V::Float(*throw)),
            (Self::Fault { shear, .. }, "shear") => Some(V::Float(*shear)),
            (Self::Fault { width, .. }, "width") => Some(V::Float(*width)),
            (Self::Fault { curve_amp, .. }, "curve_amp") => Some(V::Float(*curve_amp)),
            (Self::Fault { curve_freq, .. }, "curve_freq") => Some(V::Float(*curve_freq)),
            (Self::Fault { count, .. }, "count") => Some(V::Int(*count as i64)),
            (Self::Fault { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Transpose { detail_radius, .. }, "detail_radius") => Some(V::Float(*detail_radius)),
            (Self::Transpose { strength, .. }, "strength") => Some(V::Float(*strength)),
            (Self::Transpose { slope_adapt, .. }, "slope_adapt") => Some(V::Float(*slope_adapt)),
            (Self::Transpose { volume_preserve, .. }, "volume_preserve") => Some(V::Float(*volume_preserve)),
            (Self::Transpose { clamp_detail, .. }, "clamp_detail") => Some(V::Float(*clamp_detail)),

            (Self::Clamp { min, .. }, "min") => Some(V::Float(*min)),
            (Self::Clamp { max, .. }, "max") => Some(V::Float(*max)),
            (Self::Clamp { normalize, .. }, "normalize") => Some(V::Bool(*normalize)),
            (Self::Clamp { invert, .. }, "invert") => Some(V::Bool(*invert)),
            (Self::Clamp { bias, .. }, "bias") => Some(V::Float(*bias)),
            (Self::Clamp { gain, .. }, "gain") => Some(V::Float(*gain)),

            (Self::Blur { radius, .. }, "radius") => Some(V::Float(*radius)),
            (Self::Blur { iterations, .. }, "iterations") => Some(V::Int(*iterations as i64)),

            (Self::Transform { scale, .. }, "scale") => Some(V::Float(*scale)),
            (Self::Transform { rotation_deg, .. }, "rotation_deg") => Some(V::Float(*rotation_deg)),
            (Self::Transform { offset, .. }, "offset") => Some(V::Vec2(*offset)),
            (Self::Transform { tile_mode, .. }, "tile_mode") => Some(V::Bool(*tile_mode)),
            (Self::Transform { flip_x, .. }, "flip_x") => Some(V::Bool(*flip_x)),
            (Self::Transform { flip_y, .. }, "flip_y") => Some(V::Bool(*flip_y)),
            (Self::Transform { crop_min, .. }, "crop_min") => Some(V::Vec2(*crop_min)),
            (Self::Transform { crop_max, .. }, "crop_max") => Some(V::Vec2(*crop_max)),
            (Self::Transform { filter, .. }, "filter") => Some(V::EnumIdx(match filter {
                ResampleFilter::Nearest => 0,
                ResampleFilter::Bilinear => 1,
                ResampleFilter::Bicubic => 2,
                ResampleFilter::Lanczos2 => 3,
            })),

            (Self::DropletErosion { droplets, .. }, "droplets") => Some(V::Int(*droplets as i64)),
            (Self::DropletErosion { inertia, .. }, "inertia") => Some(V::Float(*inertia)),
            (Self::DropletErosion { sediment_capacity, .. }, "sediment_capacity") => Some(V::Float(*sediment_capacity)),
            (Self::DropletErosion { min_slope, .. }, "min_slope") => Some(V::Float(*min_slope)),
            (Self::DropletErosion { erode_speed, .. }, "erode_speed") => Some(V::Float(*erode_speed)),
            (Self::DropletErosion { deposit_speed, .. }, "deposit_speed") => Some(V::Float(*deposit_speed)),
            (Self::DropletErosion { evaporate_speed, .. }, "evaporate_speed") => Some(V::Float(*evaporate_speed)),
            (Self::DropletErosion { gravity, .. }, "gravity") => Some(V::Float(*gravity)),
            (Self::DropletErosion { max_steps, .. }, "max_steps") => Some(V::Int(*max_steps as i64)),
            (Self::DropletErosion { radius, .. }, "radius") => Some(V::Int(*radius as i64)),
            (Self::DropletErosion { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::HydraulicErosion { preset, .. }, "preset") => Some(V::EnumIdx(match preset {
                ErosionPreset::Custom => 0,
                ErosionPreset::Alpine => 1,
                ErosionPreset::Canyon => 2,
                ErosionPreset::Badlands => 3,
                ErosionPreset::GentleRolling => 4,
                ErosionPreset::Coastal => 5,
            })),
            (Self::HydraulicErosion { iterations, .. }, "iterations") => {
                Some(V::Int(*iterations as i64))
            }
            (Self::HydraulicErosion { rain_rate, .. }, "rain_rate") => Some(V::Float(*rain_rate)),
            (
                Self::HydraulicErosion {
                    sediment_capacity, ..
                },
                "sediment_capacity",
            ) => Some(V::Float(*sediment_capacity)),
            (Self::HydraulicErosion { erosion_rate, .. }, "erosion_rate") => {
                Some(V::Float(*erosion_rate))
            }
            (
                Self::HydraulicErosion {
                    deposition_rate, ..
                },
                "deposition_rate",
            ) => Some(V::Float(*deposition_rate)),
            (Self::HydraulicErosion { evaporation, .. }, "evaporation") => {
                Some(V::Float(*evaporation))
            }
            (Self::HydraulicErosion { min_slope, .. }, "min_slope") => Some(V::Float(*min_slope)),
            (Self::HydraulicErosion { downcutting, .. }, "downcutting") => Some(V::Float(*downcutting)),
            (Self::HydraulicErosion { lateral_erosion, .. }, "lateral_erosion") => {
                Some(V::Float(*lateral_erosion))
            }
            (Self::HydraulicErosion { rock_softness, .. }, "rock_softness") => {
                Some(V::Float(*rock_softness))
            }
            (Self::HydraulicErosion { suspended_ratio, .. }, "suspended_ratio") => {
                Some(V::Float(*suspended_ratio))
            }
            (Self::HydraulicErosion { strata_strength, .. }, "strata_strength") => {
                Some(V::Float(*strata_strength))
            }
            (Self::HydraulicErosion { strata_freq, .. }, "strata_freq") => {
                Some(V::Float(*strata_freq))
            }
            (Self::HydraulicErosion { strata_tilt_deg, .. }, "strata_tilt_deg") => {
                Some(V::Float(*strata_tilt_deg))
            }

            (Self::ThermalErosion { iterations, .. }, "iterations") => {
                Some(V::Int(*iterations as i64))
            }
            (Self::ThermalErosion { talus_angle, .. }, "talus_angle") => {
                Some(V::Float(*talus_angle))
            }
            (Self::ThermalErosion { strength, .. }, "strength") => Some(V::Float(*strength)),
            (
                Self::ThermalErosion {
                    hardness_repose_boost,
                    ..
                },
                "hardness_repose_boost",
            ) => Some(V::Float(*hardness_repose_boost)),
            (Self::ThermalErosion { strata_strength, .. }, "strata_strength") => {
                Some(V::Float(*strata_strength))
            }
            (Self::ThermalErosion { strata_freq, .. }, "strata_freq") => Some(V::Float(*strata_freq)),

            (Self::StreamPowerErosion { iterations, .. }, "iterations") => Some(V::Int(*iterations as i64)),
            (Self::StreamPowerErosion { erodibility, .. }, "erodibility") => Some(V::Float(*erodibility)),
            (Self::StreamPowerErosion { uplift, .. }, "uplift") => Some(V::Float(*uplift)),
            (Self::StreamPowerErosion { area_exponent, .. }, "area_exponent") => Some(V::Float(*area_exponent)),
            (Self::StreamPowerErosion { slope_exponent, .. }, "slope_exponent") => Some(V::Float(*slope_exponent)),
            (Self::StreamPowerErosion { talus_angle, .. }, "talus_angle") => Some(V::Float(*talus_angle)),
            (Self::StreamPowerErosion { strata_strength, .. }, "strata_strength") => Some(V::Float(*strata_strength)),
            (Self::StreamPowerErosion { strata_freq, .. }, "strata_freq") => Some(V::Float(*strata_freq)),
            (Self::StreamPowerErosion { alluvial_fill, .. }, "alluvial_fill") => Some(V::Float(*alluvial_fill)),

            (Self::WindErosion { iterations, .. }, "iterations") => Some(V::Int(*iterations as i64)),
            (Self::WindErosion { wind_angle, .. }, "wind_angle") => Some(V::Float(*wind_angle)),
            (Self::WindErosion { wind_strength, .. }, "wind_strength") => Some(V::Float(*wind_strength)),
            (Self::WindErosion { abrasion, .. }, "abrasion") => Some(V::Float(*abrasion)),
            (Self::WindErosion { suspension, .. }, "suspension") => Some(V::Float(*suspension)),
            (Self::WindErosion { deposition, .. }, "deposition") => Some(V::Float(*deposition)),
            (Self::WindErosion { ripple_strength, .. }, "ripple_strength") => Some(V::Float(*ripple_strength)),
            (Self::WindErosion { repose_angle, .. }, "repose_angle") => Some(V::Float(*repose_angle)),

            (Self::CoastalErosion { water_level, .. }, "water_level") => Some(V::Float(*water_level)),
            (Self::CoastalErosion { wave_strength, .. }, "wave_strength") => Some(V::Float(*wave_strength)),
            (Self::CoastalErosion { cliff_height, .. }, "cliff_height") => Some(V::Float(*cliff_height)),
            (Self::CoastalErosion { beach_width, .. }, "beach_width") => Some(V::Float(*beach_width)),
            (Self::CoastalErosion { shelf_depth, .. }, "shelf_depth") => Some(V::Float(*shelf_depth)),
            (Self::CoastalErosion { erosion_passes, .. }, "erosion_passes") => Some(V::Int(*erosion_passes as i64)),

            (Self::SlopeMask { min_angle, .. }, "min_angle") => Some(V::Float(*min_angle)),
            (Self::SlopeMask { max_angle, .. }, "max_angle") => Some(V::Float(*max_angle)),
            (Self::SlopeMask { falloff, .. }, "falloff") => Some(V::Float(*falloff)),
            (Self::SlopeMask { height_scale, .. }, "height_scale") => Some(V::Float(*height_scale)),

            (Self::HeightMask { min_height, .. }, "min_height") => Some(V::Float(*min_height)),
            (Self::HeightMask { max_height, .. }, "max_height") => Some(V::Float(*max_height)),
            (Self::HeightMask { falloff, .. }, "falloff") => Some(V::Float(*falloff)),

            (Self::CurvatureMask { mode, .. }, "mode") => Some(V::EnumIdx(match mode {
                CurvatureMode::All => 0,
                CurvatureMode::Convex => 1,
                CurvatureMode::Concave => 2,
                CurvatureMode::Profile => 3,
                CurvatureMode::Plan => 4,
            })),
            (Self::CurvatureMask { strength, .. }, "strength") => Some(V::Float(*strength)),
            (Self::CurvatureMask { radius, .. }, "radius") => Some(V::Float(*radius)),

            (Self::AmbientOcclusion { radius, .. }, "radius") => Some(V::Float(*radius)),
            (Self::AmbientOcclusion { samples, .. }, "samples") => Some(V::Int(*samples as i64)),
            (Self::AmbientOcclusion { strength, .. }, "strength") => Some(V::Float(*strength)),
            (Self::AmbientOcclusion { height_scale, .. }, "height_scale") => {
                Some(V::Float(*height_scale))
            }

            (Self::AspectMask { azimuth_deg, .. }, "azimuth_deg") => Some(V::Float(*azimuth_deg)),
            (Self::AspectMask { spread_deg, .. }, "spread_deg") => Some(V::Float(*spread_deg)),
            (Self::AspectMask { min_slope_deg, .. }, "min_slope_deg") => Some(V::Float(*min_slope_deg)),
            (Self::AspectMask { height_scale, .. }, "height_scale") => Some(V::Float(*height_scale)),

            (Self::CavityMask { radius, .. }, "radius") => Some(V::Float(*radius)),
            (Self::CavityMask { strength, .. }, "strength") => Some(V::Float(*strength)),
            (Self::CavityMask { bias, .. }, "bias") => Some(V::Float(*bias)),

            (Self::RoughnessMask { radius, .. }, "radius") => Some(V::Float(*radius)),
            (Self::RoughnessMask { gain, .. }, "gain") => Some(V::Float(*gain)),
            (Self::RoughnessMask { normalize, .. }, "normalize") => Some(V::Bool(*normalize)),

            (Self::MaskCurves { points }, "points") => Some(V::Curve(points.clone())),

            (Self::MaskUtility { op, .. }, "op") => Some(V::EnumIdx(match op {
                MaskUtilityOp::Levels => 0,
                MaskUtilityOp::AutoLevel => 1,
                MaskUtilityOp::HistogramScan => 2,
                MaskUtilityOp::Dilate => 3,
                MaskUtilityOp::Erode => 4,
                MaskUtilityOp::Sharpen => 5,
                MaskUtilityOp::NoiseBreakup => 6,
                MaskUtilityOp::Quantize => 7,
            })),
            (Self::MaskUtility { low, .. }, "low") => Some(V::Float(*low)),
            (Self::MaskUtility { high, .. }, "high") => Some(V::Float(*high)),
            (Self::MaskUtility { strength, .. }, "strength") => Some(V::Float(*strength)),
            (Self::MaskUtility { radius, .. }, "radius") => Some(V::Int(*radius as i64)),
            (Self::MaskUtility { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::ColorRamp { stops }, "stops") => Some(V::ColorStops(stops.clone())),

            (Self::ColorBlend { mode, .. }, "mode") => Some(V::EnumIdx(match mode {
                ColorBlendMode::Normal => 0,
                ColorBlendMode::Multiply => 1,
                ColorBlendMode::Overlay => 2,
                ColorBlendMode::Screen => 3,
                ColorBlendMode::SoftLight => 4,
                ColorBlendMode::HardLight => 5,
                ColorBlendMode::Darken => 6,
                ColorBlendMode::Lighten => 7,
                ColorBlendMode::Add => 8,
                ColorBlendMode::Difference => 9,
            })),
            (Self::ColorBlend { opacity, .. }, "opacity") => Some(V::Float(*opacity)),

            (Self::SplatStack { pack_mode, .. }, "pack_mode") => Some(V::EnumIdx(match pack_mode {
                SplatPackMode::Rgba4 => 0,
                SplatPackMode::Top2IdWeight => 1,
            })),
            (Self::SplatStack { layer_count, .. }, "layer_count") => Some(V::Int(*layer_count as i64)),
            (Self::SplatStack { height_contrast, .. }, "height_contrast") => Some(V::Float(*height_contrast)),

            (Self::PortalOut { socket, .. } | Self::PortalIn { socket, .. }, "socket") => {
                Some(V::EnumIdx(match socket {
                    SocketType::Heightfield => 0,
                    SocketType::Mask => 1,
                    SocketType::Color => 2,
                }))
            }

            (Self::FileInput { path, .. }, "path") => Some(V::AssetPath(path.clone())),
            (Self::FileInput { is_color, .. }, "is_color") => Some(V::Bool(*is_color)),
            (Self::FileInput { normalize, .. }, "normalize") => Some(V::Bool(*normalize)),
            (Self::FileInput { invert, .. }, "invert") => Some(V::Bool(*invert)),
            (Self::FileInput { r16_size, .. }, "r16_size") => Some(V::Int(*r16_size as i64)),

            (Self::Sculpt { brush, .. } | Self::MaskPaint { brush, .. }, "brush") => {
                Some(V::EnumIdx(match brush {
                    BrushKind::Raise => 0,
                    BrushKind::Lower => 1,
                    BrushKind::Smooth => 2,
                    BrushKind::Flatten => 3,
                    BrushKind::Pinch => 4,
                    BrushKind::Erase => 5,
                    BrushKind::SetHeight => 6,
                    BrushKind::Ramp => 7,
                    BrushKind::Terrace => 8,
                    BrushKind::Noise => 9,
                    BrushKind::Stamp => 10,
                    BrushKind::LiveErosion => 11,
                }))
            }
            (Self::Sculpt { radius, .. } | Self::MaskPaint { radius, .. }, "radius") => {
                Some(V::Float(*radius))
            }
            (Self::Sculpt { strength, .. } | Self::MaskPaint { strength, .. }, "strength") => {
                Some(V::Float(*strength))
            }
            (Self::Sculpt { falloff, .. } | Self::MaskPaint { falloff, .. }, "falloff") => {
                Some(V::Float(*falloff))
            }
            (Self::Sculpt { symmetry, .. }, "symmetry") => Some(V::EnumIdx(match symmetry {
                BrushSymmetry::None => 0,
                BrushSymmetry::MirrorX => 1,
                BrushSymmetry::MirrorZ => 2,
                BrushSymmetry::MirrorXZ => 3,
                BrushSymmetry::Radial4 => 4,
            })),
            (Self::Sculpt { target_height, .. }, "target_height") => Some(V::Float(*target_height)),
            (Self::Sculpt { min_height_lock, .. }, "min_height_lock") => Some(V::Float(*min_height_lock)),
            (Self::Sculpt { max_height_lock, .. }, "max_height_lock") => Some(V::Float(*max_height_lock)),
            (Self::Sculpt { max_slope_lock_deg, .. }, "max_slope_lock_deg") => Some(V::Float(*max_slope_lock_deg)),

            (Self::Stamp { builtin, .. }, "builtin") => Some(V::EnumIdx(match builtin {
                BuiltinStamp::AlpinePeak => 0,
                BuiltinStamp::Caldera => 1,
                BuiltinStamp::CanyonGorge => 2,
                BuiltinStamp::MesaButte => 3,
                BuiltinStamp::CraterRim => 4,
                BuiltinStamp::DuneField => 5,
            })),
            (Self::Stamp { custom_path, .. }, "custom_path") => Some(V::AssetPath(custom_path.clone())),
            (Self::Stamp { center, .. }, "center") => Some(V::Vec2(*center)),
            (Self::Stamp { scale, .. }, "scale") => Some(V::Float(*scale)),
            (Self::Stamp { rotation_deg, .. }, "rotation_deg") => Some(V::Float(*rotation_deg)),
            (Self::Stamp { height_scale, .. }, "height_scale") => Some(V::Float(*height_scale)),
            (Self::Stamp { falloff_edge, .. }, "falloff_edge") => Some(V::Float(*falloff_edge)),
            (Self::Stamp { blend_mode, .. }, "blend_mode") => Some(V::EnumIdx(match blend_mode {
                StampBlendMode::Add => 0,
                StampBlendMode::Max => 1,
                StampBlendMode::Blend => 2,
                StampBlendMode::Subtract => 3,
            })),

            (Self::GeoPrimitive { kind, .. }, "kind") => Some(V::EnumIdx(match kind {
                GeoPrimitiveKind::MountainRange => 0,
                GeoPrimitiveKind::Volcano => 1,
                GeoPrimitiveKind::Canyon => 2,
                GeoPrimitiveKind::Mesa => 3,
                GeoPrimitiveKind::Island => 4,
                GeoPrimitiveKind::SandDunes => 5,
                GeoPrimitiveKind::FaultEscarpment => 6,
                GeoPrimitiveKind::FoldedRidges => 7,
                GeoPrimitiveKind::Badlands => 8,
                GeoPrimitiveKind::GlacialValley => 9,
            })),
            (Self::GeoPrimitive { scale_m, .. }, "scale_m") => Some(V::Float(*scale_m)),
            (Self::GeoPrimitive { height, .. }, "height") => Some(V::Float(*height)),
            (Self::GeoPrimitive { sharpness, .. }, "sharpness") => Some(V::Float(*sharpness)),
            (Self::GeoPrimitive { asymmetry, .. }, "asymmetry") => Some(V::Float(*asymmetry)),
            (Self::GeoPrimitive { detail, .. }, "detail") => Some(V::Float(*detail)),
            (Self::GeoPrimitive { angle_deg, .. }, "angle_deg") => Some(V::Float(*angle_deg)),
            (Self::GeoPrimitive { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::Spline { kind, .. }, "kind") => Some(V::EnumIdx(match kind {
                SplineKind::Road => 0,
                SplineKind::River => 1,
            })),
            (Self::Spline { curve_mode, .. }, "curve_mode") => Some(V::EnumIdx(match curve_mode {
                SplineCurveMode::CatmullRom => 0,
                SplineCurveMode::CubicBezier => 1,
            })),
            (Self::Spline { closed, .. }, "closed") => Some(V::Bool(*closed)),
            (Self::Spline { width, .. }, "width") => Some(V::Float(*width)),
            (Self::Spline { falloff, .. }, "falloff") => Some(V::Float(*falloff)),
            (Self::Spline { depth, .. }, "depth") => Some(V::Float(*depth)),
            (Self::Spline { smoothness, .. }, "smoothness") => Some(V::Int(*smoothness as i64)),
            (Self::Spline { max_grade_deg, .. }, "max_grade_deg") => Some(V::Float(*max_grade_deg)),
            (Self::Spline { banking_deg, .. }, "banking_deg") => Some(V::Float(*banking_deg)),
            (Self::Spline { bank_slope, .. }, "bank_slope") => Some(V::Float(*bank_slope)),
            (Self::Spline { floodplain_width, .. }, "floodplain_width") => {
                Some(V::Float(*floodplain_width))
            }
            (Self::Spline { shoulder_noise, .. }, "shoulder_noise") => {
                Some(V::Float(*shoulder_noise))
            }
            (Self::Spline { points, .. }, "points") => Some(V::Curve(points.clone())),

            (Self::PoiZone { shape_radial, .. }, "shape_radial") => Some(V::Bool(*shape_radial)),
            (Self::PoiZone { center, .. }, "center") => Some(V::Vec2(*center)),
            (Self::PoiZone { radius, .. }, "radius") => Some(V::Float(*radius)),
            (Self::PoiZone { blend_mode, .. }, "blend_mode") => Some(V::EnumIdx(match blend_mode {
                PoiBlendMode::FlattenAverage => 0,
                PoiBlendMode::FlattenMin => 1,
                PoiBlendMode::FlattenMax => 2,
                PoiBlendMode::FlattenExplicit => 3,
                PoiBlendMode::RaisePlateau => 4,
                PoiBlendMode::LowerPlateau => 5,
                PoiBlendMode::SmoothInterior => 6,
            })),
            (Self::PoiZone { target_height, .. }, "target_height") => Some(V::Float(*target_height)),
            (Self::PoiZone { falloff, .. }, "falloff") => Some(V::Float(*falloff)),
            (Self::PoiZone { noise_breakup, .. }, "noise_breakup") => Some(V::Float(*noise_breakup)),
            (Self::PoiZone { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::HoleMask { threshold, .. }, "threshold") => Some(V::Float(*threshold)),
            (Self::HoleMask { invert, .. }, "invert") => Some(V::Bool(*invert)),
            (Self::HoleMask { feather, .. }, "feather") => Some(V::Float(*feather)),

            (Self::ModifierOp { mix, .. }, "mix") => Some(V::Float(*mix)),

            (Self::DistanceField { threshold, .. }, "threshold") => Some(V::Float(*threshold)),
            (Self::DistanceField { max_distance_m, .. }, "max_distance_m") => {
                Some(V::Float(*max_distance_m))
            }
            (Self::DistanceField { signed, .. }, "signed") => Some(V::Bool(*signed)),
            (Self::DistanceField { invert, .. }, "invert") => Some(V::Bool(*invert)),

            (Self::SoilWetness { max_slope_deg, .. }, "max_slope_deg") => {
                Some(V::Float(*max_slope_deg))
            }
            (Self::SoilWetness { flow_weight, .. }, "flow_weight") => Some(V::Float(*flow_weight)),
            (
                Self::SoilWetness {
                    curvature_weight, ..
                },
                "curvature_weight",
            ) => Some(V::Float(*curvature_weight)),
            (Self::SoilWetness { water_level, .. }, "water_level") => Some(V::Float(*water_level)),

            (Self::ColorErosion { iterations, .. }, "iterations") => Some(V::Int(*iterations as i64)),
            (Self::ColorErosion { rain_rate, .. }, "rain_rate") => Some(V::Float(*rain_rate)),
            (
                Self::ColorErosion {
                    sediment_capacity, ..
                },
                "sediment_capacity",
            ) => Some(V::Float(*sediment_capacity)),
            (Self::ColorErosion { erosion_rate, .. }, "erosion_rate") => {
                Some(V::Float(*erosion_rate))
            }
            (
                Self::ColorErosion {
                    deposition_rate, ..
                },
                "deposition_rate",
            ) => Some(V::Float(*deposition_rate)),
            (Self::ColorErosion { evaporation, .. }, "evaporation") => Some(V::Float(*evaporation)),
            (Self::ColorErosion { color_advect, .. }, "color_advect") => {
                Some(V::Float(*color_advect))
            }
            (Self::ColorErosion { sediment_tint, .. }, "sediment_tint") => {
                Some(V::ColorRgb(*sediment_tint))
            }

            (Self::RiversLakes { routing, .. }, "routing") => Some(V::EnumIdx(match routing {
                FlowRoutingMode::D8 => 0,
                FlowRoutingMode::DInfinity => 1,
            })),
            (Self::RiversLakes { fill_pits, .. }, "fill_pits") => Some(V::Bool(*fill_pits)),
            (
                Self::RiversLakes {
                    river_threshold, ..
                },
                "river_threshold",
            ) => Some(V::Float(*river_threshold)),
            (Self::RiversLakes { carve_depth, .. }, "carve_depth") => Some(V::Float(*carve_depth)),
            (Self::RiversLakes { carve_width, .. }, "carve_width") => {
                Some(V::Int(*carve_width as i64))
            }
            (Self::RiversLakes { lake_min_depth, .. }, "lake_min_depth") => {
                Some(V::Float(*lake_min_depth))
            }
            (Self::RiversLakes { max_lake_depth, .. }, "max_lake_depth") => {
                Some(V::Float(*max_lake_depth))
            }

            (Self::Snowfield { altitude, .. }, "altitude") => Some(V::Float(*altitude)),
            (Self::Snowfield { max_slope, .. }, "max_slope") => Some(V::Float(*max_slope)),
            (Self::Snowfield { depth, .. }, "depth") => Some(V::Float(*depth)),
            (Self::Snowfield { drift_iters, .. }, "drift_iters") => {
                Some(V::Int(*drift_iters as i64))
            }
            (Self::Snowfield { wind_angle, .. }, "wind_angle") => Some(V::Float(*wind_angle)),

            (Self::Glacier { iterations, .. }, "iterations") => Some(V::Int(*iterations as i64)),
            (Self::Glacier { snowline, .. }, "snowline") => Some(V::Float(*snowline)),
            (Self::Glacier { flow_rate, .. }, "flow_rate") => Some(V::Float(*flow_rate)),
            (Self::Glacier { carve_strength, .. }, "carve_strength") => {
                Some(V::Float(*carve_strength))
            }
            (Self::Glacier { ice_thickness, .. }, "ice_thickness") => Some(V::Float(*ice_thickness)),

            (Self::DebrisScatter { min_slope, .. }, "min_slope") => Some(V::Float(*min_slope)),
            (Self::DebrisScatter { max_slope, .. }, "max_slope") => Some(V::Float(*max_slope)),
            (Self::DebrisScatter { density, .. }, "density") => Some(V::Float(*density)),
            (Self::DebrisScatter { min_spacing, .. }, "min_spacing") => Some(V::Float(*min_spacing)),
            (Self::DebrisScatter { rock_scale, .. }, "rock_scale") => Some(V::Float(*rock_scale)),
            (Self::DebrisScatter { embed_strength, .. }, "embed_strength") => {
                Some(V::Float(*embed_strength))
            }
            (Self::DebrisScatter { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::AssetScatter { asset_id, .. }, "asset_id") => Some(V::AssetPath(asset_id.clone())),
            (Self::AssetScatter { algorithm, .. }, "algorithm") => Some(V::EnumIdx(match algorithm {
                ScatterAlgorithm::PoissonDisk => 0,
                ScatterAlgorithm::JitteredGrid => 1,
                ScatterAlgorithm::ClusteredPatch => 2,
            })),
            (Self::AssetScatter { min_spacing_m, .. }, "min_spacing_m") => Some(V::Float(*min_spacing_m)),
            (Self::AssetScatter { density, .. }, "density") => Some(V::Float(*density)),
            (Self::AssetScatter { min_elevation, .. }, "min_elevation") => Some(V::Float(*min_elevation)),
            (Self::AssetScatter { max_elevation, .. }, "max_elevation") => Some(V::Float(*max_elevation)),
            (Self::AssetScatter { min_slope_deg, .. }, "min_slope_deg") => Some(V::Float(*min_slope_deg)),
            (Self::AssetScatter { max_slope_deg, .. }, "max_slope_deg") => Some(V::Float(*max_slope_deg)),
            (Self::AssetScatter { normal_align, .. }, "normal_align") => Some(V::Float(*normal_align)),
            (Self::AssetScatter { scale_min, .. }, "scale_min") => Some(V::Float(*scale_min)),
            (Self::AssetScatter { scale_max, .. }, "scale_max") => Some(V::Float(*scale_max)),
            (Self::AssetScatter { ground_sink_m, .. }, "ground_sink_m") => Some(V::Float(*ground_sink_m)),
            (Self::AssetScatter { biome_id, .. }, "biome_id") => Some(V::Int(*biome_id as i64)),
            (Self::AssetScatter { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::ChannelPacker { default_r, .. }, "default_r") => Some(V::Float(*default_r)),
            (Self::ChannelPacker { default_g, .. }, "default_g") => Some(V::Float(*default_g)),
            (Self::ChannelPacker { default_b, .. }, "default_b") => Some(V::Float(*default_b)),
            (Self::ChannelPacker { default_a, .. }, "default_a") => Some(V::Float(*default_a)),
            (Self::ChannelPacker { invert_a, .. }, "invert_a") => Some(V::Bool(*invert_a)),

            (Self::SatelliteColor { ref_image_path, .. }, "ref_image_path") => {
                Some(V::AssetPath(ref_image_path.clone()))
            }
            (Self::SatelliteColor { contrast, .. }, "contrast") => Some(V::Float(*contrast)),
            (Self::SatelliteColor { saturation, .. }, "saturation") => Some(V::Float(*saturation)),
            (Self::SatelliteColor { slope_tint, .. }, "slope_tint") => Some(V::Float(*slope_tint)),
            (Self::SatelliteColor { seed, .. }, "seed") => Some(V::Seed(*seed)),

            (Self::PhysMatId { snow_altitude, .. }, "snow_altitude") => Some(V::Float(*snow_altitude)),
            (Self::PhysMatId { rock_slope_deg, .. }, "rock_slope_deg") => Some(V::Float(*rock_slope_deg)),
            (Self::PhysMatId { sand_altitude, .. }, "sand_altitude") => Some(V::Float(*sand_altitude)),
            (Self::PhysMatId { water_level, .. }, "water_level") => Some(V::Float(*water_level)),

            (Self::BiomeComposer { temperature_bias, .. }, "temperature_bias") => {
                Some(V::Float(*temperature_bias))
            }
            (Self::BiomeComposer { moisture_bias, .. }, "moisture_bias") => {
                Some(V::Float(*moisture_bias))
            }
            (Self::BiomeComposer { transition_softness, .. }, "transition_softness") => {
                Some(V::Float(*transition_softness))
            }
            (Self::BiomeComposer { snowline, .. }, "snowline") => Some(V::Float(*snowline)),
            (Self::BiomeComposer { coast_level, .. }, "coast_level") => Some(V::Float(*coast_level)),

            _ => None,
        }
    }

    fn set_param(&mut self, key: &str, value: ParamValue) -> bool {
        use ParamValue as V;
        match (self, key, value) {
            (Self::Perlin { scale, .. }, "scale", V::Float(v)) => *scale = v,
            (Self::Perlin { octaves, .. }, "octaves", V::Int(v)) => *octaves = v.max(1) as u32,
            (Self::Perlin { persistence, .. }, "persistence", V::Float(v)) => *persistence = v,
            (Self::Perlin { lacunarity, .. }, "lacunarity", V::Float(v)) => *lacunarity = v,
            (Self::Perlin { offset, .. }, "offset", V::Vec2(v)) => *offset = v,
            (Self::Perlin { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Ridged { scale, .. }, "scale", V::Float(v)) => *scale = v,
            (Self::Ridged { octaves, .. }, "octaves", V::Int(v)) => *octaves = v.max(1) as u32,
            (Self::Ridged { lacunarity, .. }, "lacunarity", V::Float(v)) => *lacunarity = v,
            (Self::Ridged { gain, .. }, "gain", V::Float(v)) => *gain = v,
            (Self::Ridged { sharpness, .. }, "sharpness", V::Float(v)) => *sharpness = v,
            (Self::Ridged { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Voronoi { scale, .. }, "scale", V::Float(v)) => *scale = v,
            (Self::Voronoi { jitter, .. }, "jitter", V::Float(v)) => *jitter = v,
            (Self::Voronoi { mode, .. }, "mode", V::EnumIdx(idx)) => {
                *mode = match idx {
                    1 => VoronoiMode::F2,
                    2 => VoronoiMode::F2MinusF1,
                    3 => VoronoiMode::SmoothF1,
                    _ => VoronoiMode::F1,
                };
            }
            (Self::Voronoi { metric, .. }, "metric", V::EnumIdx(idx)) => {
                *metric = match idx {
                    1 => DistanceMetric::Manhattan,
                    2 => DistanceMetric::Chebyshev,
                    _ => DistanceMetric::Euclidean,
                };
            }
            (Self::Voronoi { invert, .. }, "invert", V::Bool(v)) => *invert = v,
            (Self::Voronoi { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Noise { basis, .. }, "basis", V::EnumIdx(idx)) => {
                *basis = match idx {
                    1 => NoiseBasis::Simplex,
                    2 => NoiseBasis::Value,
                    3 => NoiseBasis::Worley,
                    4 => NoiseBasis::Gabor,
                    5 => NoiseBasis::Curl,
                    _ => NoiseBasis::Perlin,
                };
            }
            (Self::Noise { fractal, .. }, "fractal", V::EnumIdx(idx)) => {
                *fractal = match idx {
                    0 => FractalMode::Single,
                    2 => FractalMode::Ridged,
                    3 => FractalMode::Billow,
                    4 => FractalMode::Hybrid,
                    5 => FractalMode::Swiss,
                    6 => FractalMode::Jordan,
                    _ => FractalMode::Fbm,
                };
            }
            (Self::Noise { scale_m, .. }, "scale_m", V::Float(v)) => *scale_m = v,
            (Self::Noise { octaves, .. }, "octaves", V::Int(v)) => *octaves = v.max(1) as u32,
            (Self::Noise { persistence, .. }, "persistence", V::Float(v)) => *persistence = v,
            (Self::Noise { lacunarity, .. }, "lacunarity", V::Float(v)) => *lacunarity = v,
            (Self::Noise { anisotropy, .. }, "anisotropy", V::Float(v)) => *anisotropy = v,
            (Self::Noise { rotation_deg, .. }, "rotation_deg", V::Float(v)) => *rotation_deg = v,
            (Self::Noise { offset, .. }, "offset", V::Vec2(v)) => *offset = v,
            (Self::Noise { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::PolygonShape { sides, .. }, "sides", V::Int(v)) => *sides = v.max(3) as u32,
            (Self::PolygonShape { radius, .. }, "radius", V::Float(v)) => *radius = v,
            (Self::PolygonShape { softness, .. }, "softness", V::Float(v)) => *softness = v,
            (Self::PolygonShape { angle_deg, .. }, "angle_deg", V::Float(v)) => *angle_deg = v,
            (Self::PolygonShape { star_ratio, .. }, "star_ratio", V::Float(v)) => *star_ratio = v,

            (Self::TectonicPlates { plates, .. }, "plates", V::Int(v)) => *plates = v.max(2) as u32,
            (Self::TectonicPlates { uplift_height, .. }, "uplift_height", V::Float(v)) => *uplift_height = v,
            (Self::TectonicPlates { subduction_depth, .. }, "subduction_depth", V::Float(v)) => *subduction_depth = v,
            (Self::TectonicPlates { ridge_width, .. }, "ridge_width", V::Float(v)) => *ridge_width = v,
            (Self::TectonicPlates { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Mountain { scale, .. }, "scale", V::Float(v)) => *scale = v,
            (Self::Mountain { height, .. }, "height", V::Float(v)) => *height = v,
            (Self::Mountain { ridge_strength, .. }, "ridge_strength", V::Float(v)) => {
                *ridge_strength = v
            }
            (Self::Mountain { falloff, .. }, "falloff", V::Float(v)) => *falloff = v,
            (Self::Mountain { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Crater { radius, .. }, "radius", V::Float(v)) => *radius = v,
            (Self::Crater { rim_height, .. }, "rim_height", V::Float(v)) => *rim_height = v,
            (Self::Crater { rim_width, .. }, "rim_width", V::Float(v)) => *rim_width = v,
            (Self::Crater { floor_depth, .. }, "floor_depth", V::Float(v)) => *floor_depth = v,
            (Self::Crater { breakup, .. }, "breakup", V::Float(v)) => *breakup = v,
            (Self::Crater { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Gradient { kind, .. }, "kind", V::EnumIdx(idx)) => {
                *kind = match idx {
                    0 => GradientKind::Linear,
                    2 => GradientKind::Cone,
                    3 => GradientKind::Plateau,
                    4 => GradientKind::Angular,
                    _ => GradientKind::Radial,
                };
            }
            (Self::Gradient { angle, .. }, "angle", V::Float(v)) => *angle = v,
            (Self::Gradient { falloff, .. }, "falloff", V::Float(v)) => *falloff = v,
            (Self::Gradient { invert, .. }, "invert", V::Bool(v)) => *invert = v,

            (Self::Combine { mode, .. }, "mode", V::EnumIdx(idx)) => {
                *mode = match idx {
                    1 => CombineMode::Subtract,
                    2 => CombineMode::Multiply,
                    3 => CombineMode::Divide,
                    4 => CombineMode::Average,
                    5 => CombineMode::Max,
                    6 => CombineMode::Min,
                    7 => CombineMode::SmoothMin,
                    8 => CombineMode::SmoothMax,
                    9 => CombineMode::Screen,
                    10 => CombineMode::Overlay,
                    11 => CombineMode::Difference,
                    12 => CombineMode::Blend,
                    13 => CombineMode::HeightBlend,
                    14 => CombineMode::SignedAdd,
                    15 => CombineMode::SoftLight,
                    16 => CombineMode::HardLight,
                    17 => CombineMode::Exclusion,
                    18 => CombineMode::Dodge,
                    19 => CombineMode::Burn,
                    20 => CombineMode::LinearLight,
                    21 => CombineMode::PinLight,
                    22 => CombineMode::Hypotenuse,
                    23 => CombineMode::Power,
                    _ => CombineMode::Add,
                };
            }
            (Self::Combine { ratio, .. }, "ratio", V::Float(v)) => *ratio = v,
            (Self::Combine { smoothness, .. }, "smoothness", V::Float(v)) => *smoothness = v,

            (Self::MultiSwitch { index, .. }, "index", V::Int(v)) => {
                *index = v.clamp(0, 3) as u32
            }
            (Self::MultiSwitch { blend, .. }, "blend", V::Float(v)) => *blend = v,

            (Self::Warp { strength, .. }, "strength", V::Float(v)) => *strength = v,
            (Self::Warp { frequency, .. }, "frequency", V::Float(v)) => *frequency = v,
            (Self::Warp { octaves, .. }, "octaves", V::Int(v)) => *octaves = v.max(1) as u32,
            (Self::Warp { passes, .. }, "passes", V::Int(v)) => *passes = v.clamp(1, 8) as u32,
            (Self::Warp { direction_deg, .. }, "direction_deg", V::Float(v)) => *direction_deg = v,
            (Self::Warp { directional_bias, .. }, "directional_bias", V::Float(v)) => *directional_bias = v,
            (Self::Warp { curl_mode, .. }, "curl_mode", V::Bool(v)) => *curl_mode = v,
            (Self::Warp { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::EdgeFalloff { shape, .. }, "shape", V::EnumIdx(idx)) => {
                *shape = match idx {
                    0 => FalloffShape::Radial,
                    1 => FalloffShape::Box,
                    3 => FalloffShape::NoiseWarped,
                    _ => FalloffShape::Superellipse,
                };
            }
            (Self::EdgeFalloff { width, .. }, "width", V::Float(v)) => *width = v,
            (Self::EdgeFalloff { power, .. }, "power", V::Float(v)) => *power = v,
            (Self::EdgeFalloff { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Terrace { steps, .. }, "steps", V::Int(v)) => *steps = v.max(2) as u32,
            (Self::Terrace { sharpness, .. }, "sharpness", V::Float(v)) => *sharpness = v,
            (Self::Terrace { uniformity, .. }, "uniformity", V::Float(v)) => *uniformity = v,

            (Self::Stratify { layers, .. }, "layers", V::Int(v)) => *layers = v.clamp(3, 48) as u32,
            (Self::Stratify { strength, .. }, "strength", V::Float(v)) => *strength = v,
            (Self::Stratify { sharpness, .. }, "sharpness", V::Float(v)) => *sharpness = v,
            (Self::Stratify { tilt_deg, .. }, "tilt_deg", V::Float(v)) => *tilt_deg = v,
            (Self::Stratify { tilt_azimuth, .. }, "tilt_azimuth", V::Float(v)) => *tilt_azimuth = v,
            (Self::Stratify { warp_strength, .. }, "warp_strength", V::Float(v)) => *warp_strength = v,
            (Self::Stratify { warp_scale, .. }, "warp_scale", V::Float(v)) => *warp_scale = v,
            (Self::Stratify { thickness_variation, .. }, "thickness_variation", V::Float(v)) => *thickness_variation = v,
            (Self::Stratify { slope_bias, .. }, "slope_bias", V::Float(v)) => *slope_bias = v,
            (Self::Stratify { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Fracture { scale, .. }, "scale", V::Float(v)) => *scale = v,
            (Self::Fracture { depth, .. }, "depth", V::Float(v)) => *depth = v,
            (Self::Fracture { crack_width, .. }, "crack_width", V::Float(v)) => *crack_width = v,
            (Self::Fracture { sharpness, .. }, "sharpness", V::Float(v)) => *sharpness = v,
            (Self::Fracture { warp_strength, .. }, "warp_strength", V::Float(v)) => *warp_strength = v,
            (Self::Fracture { block_tilt, .. }, "block_tilt", V::Float(v)) => *block_tilt = v,
            (Self::Fracture { slope_bias, .. }, "slope_bias", V::Float(v)) => *slope_bias = v,
            (Self::Fracture { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Fault { angle_deg, .. }, "angle_deg", V::Float(v)) => *angle_deg = v,
            (Self::Fault { offset, .. }, "offset", V::Float(v)) => *offset = v,
            (Self::Fault { throw, .. }, "throw", V::Float(v)) => *throw = v,
            (Self::Fault { shear, .. }, "shear", V::Float(v)) => *shear = v,
            (Self::Fault { width, .. }, "width", V::Float(v)) => *width = v,
            (Self::Fault { curve_amp, .. }, "curve_amp", V::Float(v)) => *curve_amp = v,
            (Self::Fault { curve_freq, .. }, "curve_freq", V::Float(v)) => *curve_freq = v,
            (Self::Fault { count, .. }, "count", V::Int(v)) => *count = v.clamp(1, 6) as u32,
            (Self::Fault { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Transpose { detail_radius, .. }, "detail_radius", V::Float(v)) => *detail_radius = v,
            (Self::Transpose { strength, .. }, "strength", V::Float(v)) => *strength = v,
            (Self::Transpose { slope_adapt, .. }, "slope_adapt", V::Float(v)) => *slope_adapt = v,
            (Self::Transpose { volume_preserve, .. }, "volume_preserve", V::Float(v)) => *volume_preserve = v,
            (Self::Transpose { clamp_detail, .. }, "clamp_detail", V::Float(v)) => *clamp_detail = v,

            (Self::Clamp { min, .. }, "min", V::Float(v)) => *min = v,
            (Self::Clamp { max, .. }, "max", V::Float(v)) => *max = v,
            (Self::Clamp { normalize, .. }, "normalize", V::Bool(v)) => *normalize = v,
            (Self::Clamp { invert, .. }, "invert", V::Bool(v)) => *invert = v,
            (Self::Clamp { bias, .. }, "bias", V::Float(v)) => *bias = v,
            (Self::Clamp { gain, .. }, "gain", V::Float(v)) => *gain = v,

            (Self::Blur { radius, .. }, "radius", V::Float(v)) => *radius = v,
            (Self::Blur { iterations, .. }, "iterations", V::Int(v)) => {
                *iterations = v.max(1) as u32
            }

            (Self::Transform { scale, .. }, "scale", V::Float(v)) => *scale = v,
            (Self::Transform { rotation_deg, .. }, "rotation_deg", V::Float(v)) => {
                *rotation_deg = v
            }
            (Self::Transform { offset, .. }, "offset", V::Vec2(v)) => *offset = v,
            (Self::Transform { tile_mode, .. }, "tile_mode", V::Bool(v)) => *tile_mode = v,
            (Self::Transform { flip_x, .. }, "flip_x", V::Bool(v)) => *flip_x = v,
            (Self::Transform { flip_y, .. }, "flip_y", V::Bool(v)) => *flip_y = v,
            (Self::Transform { crop_min, .. }, "crop_min", V::Vec2(v)) => *crop_min = v,
            (Self::Transform { crop_max, .. }, "crop_max", V::Vec2(v)) => *crop_max = v,
            (Self::Transform { filter, .. }, "filter", V::EnumIdx(idx)) => {
                *filter = match idx {
                    0 => ResampleFilter::Nearest,
                    2 => ResampleFilter::Bicubic,
                    3 => ResampleFilter::Lanczos2,
                    _ => ResampleFilter::Bilinear,
                };
            }

            (Self::DropletErosion { droplets, .. }, "droplets", V::Int(v)) => *droplets = v.max(1) as u32,
            (Self::DropletErosion { inertia, .. }, "inertia", V::Float(v)) => *inertia = v,
            (Self::DropletErosion { sediment_capacity, .. }, "sediment_capacity", V::Float(v)) => *sediment_capacity = v,
            (Self::DropletErosion { min_slope, .. }, "min_slope", V::Float(v)) => *min_slope = v,
            (Self::DropletErosion { erode_speed, .. }, "erode_speed", V::Float(v)) => *erode_speed = v,
            (Self::DropletErosion { deposit_speed, .. }, "deposit_speed", V::Float(v)) => *deposit_speed = v,
            (Self::DropletErosion { evaporate_speed, .. }, "evaporate_speed", V::Float(v)) => *evaporate_speed = v,
            (Self::DropletErosion { gravity, .. }, "gravity", V::Float(v)) => *gravity = v,
            (Self::DropletErosion { max_steps, .. }, "max_steps", V::Int(v)) => *max_steps = v.max(1) as u32,
            (Self::DropletErosion { radius, .. }, "radius", V::Int(v)) => *radius = v.clamp(1, 8) as u32,
            (Self::DropletErosion { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (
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
                    preset,
                    ..
                },
                "preset",
                V::EnumIdx(idx),
            ) => {
                let next = match idx {
                    1 => ErosionPreset::Alpine,
                    2 => ErosionPreset::Canyon,
                    3 => ErosionPreset::Badlands,
                    4 => ErosionPreset::GentleRolling,
                    5 => ErosionPreset::Coastal,
                    _ => ErosionPreset::Custom,
                };
                *preset = next;
                if let Some((it, r, cap, er, dep, ev, ms, dc, lat, soft, susp)) = next.params() {
                    *iterations = it;
                    *rain_rate = r;
                    *sediment_capacity = cap;
                    *erosion_rate = er;
                    *deposition_rate = dep;
                    *evaporation = ev;
                    *min_slope = ms;
                    *downcutting = dc;
                    *lateral_erosion = lat;
                    *rock_softness = soft;
                    *suspended_ratio = susp;
                }
            }
            (Self::HydraulicErosion { iterations, .. }, "iterations", V::Int(v)) => {
                *iterations = v.max(1) as u32
            }
            (Self::HydraulicErosion { rain_rate, .. }, "rain_rate", V::Float(v)) => *rain_rate = v,
            (
                Self::HydraulicErosion {
                    sediment_capacity, ..
                },
                "sediment_capacity",
                V::Float(v),
            ) => *sediment_capacity = v,
            (Self::HydraulicErosion { erosion_rate, .. }, "erosion_rate", V::Float(v)) => {
                *erosion_rate = v
            }
            (
                Self::HydraulicErosion {
                    deposition_rate, ..
                },
                "deposition_rate",
                V::Float(v),
            ) => *deposition_rate = v,
            (Self::HydraulicErosion { evaporation, .. }, "evaporation", V::Float(v)) => {
                *evaporation = v
            }
            (Self::HydraulicErosion { min_slope, .. }, "min_slope", V::Float(v)) => *min_slope = v,
            (Self::HydraulicErosion { downcutting, .. }, "downcutting", V::Float(v)) => {
                *downcutting = v
            }
            (Self::HydraulicErosion { lateral_erosion, .. }, "lateral_erosion", V::Float(v)) => {
                *lateral_erosion = v
            }
            (Self::HydraulicErosion { rock_softness, .. }, "rock_softness", V::Float(v)) => {
                *rock_softness = v
            }
            (Self::HydraulicErosion { suspended_ratio, .. }, "suspended_ratio", V::Float(v)) => {
                *suspended_ratio = v
            }
            (Self::HydraulicErosion { strata_strength, .. }, "strata_strength", V::Float(v)) => {
                *strata_strength = v
            }
            (Self::HydraulicErosion { strata_freq, .. }, "strata_freq", V::Float(v)) => {
                *strata_freq = v
            }
            (Self::HydraulicErosion { strata_tilt_deg, .. }, "strata_tilt_deg", V::Float(v)) => {
                *strata_tilt_deg = v
            }

            (Self::ThermalErosion { iterations, .. }, "iterations", V::Int(v)) => {
                *iterations = v.max(1) as u32
            }
            (Self::ThermalErosion { talus_angle, .. }, "talus_angle", V::Float(v)) => {
                *talus_angle = v
            }
            (Self::ThermalErosion { strength, .. }, "strength", V::Float(v)) => *strength = v,
            (
                Self::ThermalErosion {
                    hardness_repose_boost,
                    ..
                },
                "hardness_repose_boost",
                V::Float(v),
            ) => *hardness_repose_boost = v,
            (Self::ThermalErosion { strata_strength, .. }, "strata_strength", V::Float(v)) => {
                *strata_strength = v
            }
            (Self::ThermalErosion { strata_freq, .. }, "strata_freq", V::Float(v)) => {
                *strata_freq = v
            }

            (Self::StreamPowerErosion { iterations, .. }, "iterations", V::Int(v)) => *iterations = v.max(1) as u32,
            (Self::StreamPowerErosion { erodibility, .. }, "erodibility", V::Float(v)) => *erodibility = v,
            (Self::StreamPowerErosion { uplift, .. }, "uplift", V::Float(v)) => *uplift = v,
            (Self::StreamPowerErosion { area_exponent, .. }, "area_exponent", V::Float(v)) => *area_exponent = v,
            (Self::StreamPowerErosion { slope_exponent, .. }, "slope_exponent", V::Float(v)) => *slope_exponent = v,
            (Self::StreamPowerErosion { talus_angle, .. }, "talus_angle", V::Float(v)) => *talus_angle = v,
            (Self::StreamPowerErosion { strata_strength, .. }, "strata_strength", V::Float(v)) => *strata_strength = v,
            (Self::StreamPowerErosion { strata_freq, .. }, "strata_freq", V::Float(v)) => *strata_freq = v,
            (Self::StreamPowerErosion { alluvial_fill, .. }, "alluvial_fill", V::Float(v)) => *alluvial_fill = v,

            (Self::WindErosion { iterations, .. }, "iterations", V::Int(v)) => *iterations = v.max(1) as u32,
            (Self::WindErosion { wind_angle, .. }, "wind_angle", V::Float(v)) => *wind_angle = v,
            (Self::WindErosion { wind_strength, .. }, "wind_strength", V::Float(v)) => *wind_strength = v,
            (Self::WindErosion { abrasion, .. }, "abrasion", V::Float(v)) => *abrasion = v,
            (Self::WindErosion { suspension, .. }, "suspension", V::Float(v)) => *suspension = v,
            (Self::WindErosion { deposition, .. }, "deposition", V::Float(v)) => *deposition = v,
            (Self::WindErosion { ripple_strength, .. }, "ripple_strength", V::Float(v)) => *ripple_strength = v,
            (Self::WindErosion { repose_angle, .. }, "repose_angle", V::Float(v)) => *repose_angle = v,

            (Self::CoastalErosion { water_level, .. }, "water_level", V::Float(v)) => *water_level = v,
            (Self::CoastalErosion { wave_strength, .. }, "wave_strength", V::Float(v)) => *wave_strength = v,
            (Self::CoastalErosion { cliff_height, .. }, "cliff_height", V::Float(v)) => *cliff_height = v,
            (Self::CoastalErosion { beach_width, .. }, "beach_width", V::Float(v)) => *beach_width = v,
            (Self::CoastalErosion { shelf_depth, .. }, "shelf_depth", V::Float(v)) => *shelf_depth = v,
            (Self::CoastalErosion { erosion_passes, .. }, "erosion_passes", V::Int(v)) => *erosion_passes = v.max(1) as u32,

            (Self::SlopeMask { min_angle, .. }, "min_angle", V::Float(v)) => *min_angle = v,
            (Self::SlopeMask { max_angle, .. }, "max_angle", V::Float(v)) => *max_angle = v,
            (Self::SlopeMask { falloff, .. }, "falloff", V::Float(v)) => *falloff = v,
            (Self::SlopeMask { height_scale, .. }, "height_scale", V::Float(v)) => {
                *height_scale = v
            }

            (Self::HeightMask { min_height, .. }, "min_height", V::Float(v)) => *min_height = v,
            (Self::HeightMask { max_height, .. }, "max_height", V::Float(v)) => *max_height = v,
            (Self::HeightMask { falloff, .. }, "falloff", V::Float(v)) => *falloff = v,

            (Self::CurvatureMask { mode, .. }, "mode", V::EnumIdx(idx)) => {
                *mode = match idx {
                    1 => CurvatureMode::Convex,
                    2 => CurvatureMode::Concave,
                    3 => CurvatureMode::Profile,
                    4 => CurvatureMode::Plan,
                    _ => CurvatureMode::All,
                };
            }
            (Self::CurvatureMask { strength, .. }, "strength", V::Float(v)) => *strength = v,
            (Self::CurvatureMask { radius, .. }, "radius", V::Float(v)) => *radius = v,

            (Self::AmbientOcclusion { radius, .. }, "radius", V::Float(v)) => *radius = v,
            (Self::AmbientOcclusion { samples, .. }, "samples", V::Int(v)) => {
                *samples = v.max(1) as u32
            }
            (Self::AmbientOcclusion { strength, .. }, "strength", V::Float(v)) => *strength = v,
            (Self::AmbientOcclusion { height_scale, .. }, "height_scale", V::Float(v)) => {
                *height_scale = v
            }

            (Self::AspectMask { azimuth_deg, .. }, "azimuth_deg", V::Float(v)) => *azimuth_deg = v,
            (Self::AspectMask { spread_deg, .. }, "spread_deg", V::Float(v)) => *spread_deg = v,
            (Self::AspectMask { min_slope_deg, .. }, "min_slope_deg", V::Float(v)) => *min_slope_deg = v,
            (Self::AspectMask { height_scale, .. }, "height_scale", V::Float(v)) => *height_scale = v,

            (Self::CavityMask { radius, .. }, "radius", V::Float(v)) => *radius = v,
            (Self::CavityMask { strength, .. }, "strength", V::Float(v)) => *strength = v,
            (Self::CavityMask { bias, .. }, "bias", V::Float(v)) => *bias = v,

            (Self::RoughnessMask { radius, .. }, "radius", V::Float(v)) => *radius = v,
            (Self::RoughnessMask { gain, .. }, "gain", V::Float(v)) => *gain = v,
            (Self::RoughnessMask { normalize, .. }, "normalize", V::Bool(v)) => *normalize = v,

            (Self::MaskCurves { points }, "points", V::Curve(v)) => *points = v,

            (Self::MaskUtility { op, .. }, "op", V::EnumIdx(idx)) => {
                *op = match idx {
                    1 => MaskUtilityOp::AutoLevel,
                    2 => MaskUtilityOp::HistogramScan,
                    3 => MaskUtilityOp::Dilate,
                    4 => MaskUtilityOp::Erode,
                    5 => MaskUtilityOp::Sharpen,
                    6 => MaskUtilityOp::NoiseBreakup,
                    7 => MaskUtilityOp::Quantize,
                    _ => MaskUtilityOp::Levels,
                };
            }
            (Self::MaskUtility { low, .. }, "low", V::Float(v)) => *low = v,
            (Self::MaskUtility { high, .. }, "high", V::Float(v)) => *high = v,
            (Self::MaskUtility { strength, .. }, "strength", V::Float(v)) => *strength = v,
            (Self::MaskUtility { radius, .. }, "radius", V::Int(v)) => *radius = v.max(1) as u32,
            (Self::MaskUtility { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::ColorRamp { stops }, "stops", V::ColorStops(v)) => *stops = v,

            (Self::ColorBlend { mode, .. }, "mode", V::EnumIdx(idx)) => {
                *mode = match idx {
                    1 => ColorBlendMode::Multiply,
                    2 => ColorBlendMode::Overlay,
                    3 => ColorBlendMode::Screen,
                    4 => ColorBlendMode::SoftLight,
                    5 => ColorBlendMode::HardLight,
                    6 => ColorBlendMode::Darken,
                    7 => ColorBlendMode::Lighten,
                    8 => ColorBlendMode::Add,
                    9 => ColorBlendMode::Difference,
                    _ => ColorBlendMode::Normal,
                };
            }
            (Self::ColorBlend { opacity, .. }, "opacity", V::Float(v)) => *opacity = v,

            (Self::SplatStack { pack_mode, .. }, "pack_mode", V::EnumIdx(idx)) => {
                *pack_mode = match idx {
                    1 => SplatPackMode::Top2IdWeight,
                    _ => SplatPackMode::Rgba4,
                };
            }
            (Self::SplatStack { layer_count, .. }, "layer_count", V::Int(v)) => *layer_count = v.clamp(1, 16) as u32,
            (Self::SplatStack { height_contrast, .. }, "height_contrast", V::Float(v)) => *height_contrast = v,

            (
                Self::PortalOut { socket, .. } | Self::PortalIn { socket, .. },
                "socket",
                V::EnumIdx(idx),
            ) => {
                *socket = match idx {
                    1 => SocketType::Mask,
                    2 => SocketType::Color,
                    _ => SocketType::Heightfield,
                };
            }

            (Self::FileInput { path, .. }, "path", V::AssetPath(v)) => *path = v,
            (Self::FileInput { is_color, .. }, "is_color", V::Bool(v)) => *is_color = v,
            (Self::FileInput { normalize, .. }, "normalize", V::Bool(v)) => *normalize = v,
            (Self::FileInput { invert, .. }, "invert", V::Bool(v)) => *invert = v,
            (Self::FileInput { r16_size, .. }, "r16_size", V::Int(v)) => {
                *r16_size = v.max(16) as u32
            }

            (Self::Sculpt { brush, .. } | Self::MaskPaint { brush, .. }, "brush", V::EnumIdx(idx)) => {
                *brush = match idx {
                    1 => BrushKind::Lower,
                    2 => BrushKind::Smooth,
                    3 => BrushKind::Flatten,
                    4 => BrushKind::Pinch,
                    5 => BrushKind::Erase,
                    6 => BrushKind::SetHeight,
                    7 => BrushKind::Ramp,
                    8 => BrushKind::Terrace,
                    9 => BrushKind::Noise,
                    10 => BrushKind::Stamp,
                    11 => BrushKind::LiveErosion,
                    _ => BrushKind::Raise,
                };
            }
            (
                Self::Sculpt { radius, .. } | Self::MaskPaint { radius, .. },
                "radius",
                V::Float(v),
            ) => *radius = v,
            (
                Self::Sculpt { strength, .. } | Self::MaskPaint { strength, .. },
                "strength",
                V::Float(v),
            ) => *strength = v,
            (
                Self::Sculpt { falloff, .. } | Self::MaskPaint { falloff, .. },
                "falloff",
                V::Float(v),
            ) => *falloff = v,
            (Self::Sculpt { symmetry, .. }, "symmetry", V::EnumIdx(idx)) => {
                *symmetry = match idx {
                    1 => BrushSymmetry::MirrorX,
                    2 => BrushSymmetry::MirrorZ,
                    3 => BrushSymmetry::MirrorXZ,
                    4 => BrushSymmetry::Radial4,
                    _ => BrushSymmetry::None,
                };
            }
            (Self::Sculpt { target_height, .. }, "target_height", V::Float(v)) => *target_height = v,
            (Self::Sculpt { min_height_lock, .. }, "min_height_lock", V::Float(v)) => *min_height_lock = v,
            (Self::Sculpt { max_height_lock, .. }, "max_height_lock", V::Float(v)) => *max_height_lock = v,
            (Self::Sculpt { max_slope_lock_deg, .. }, "max_slope_lock_deg", V::Float(v)) => *max_slope_lock_deg = v,

            (Self::Stamp { builtin, .. }, "builtin", V::EnumIdx(idx)) => {
                *builtin = match idx {
                    1 => BuiltinStamp::Caldera,
                    2 => BuiltinStamp::CanyonGorge,
                    3 => BuiltinStamp::MesaButte,
                    4 => BuiltinStamp::CraterRim,
                    5 => BuiltinStamp::DuneField,
                    _ => BuiltinStamp::AlpinePeak,
                };
            }
            (Self::Stamp { custom_path, .. }, "custom_path", V::AssetPath(v)) => *custom_path = v,
            (Self::Stamp { center, .. }, "center", V::Vec2(v)) => *center = v,
            (Self::Stamp { scale, .. }, "scale", V::Float(v)) => *scale = v,
            (Self::Stamp { rotation_deg, .. }, "rotation_deg", V::Float(v)) => *rotation_deg = v,
            (Self::Stamp { height_scale, .. }, "height_scale", V::Float(v)) => *height_scale = v,
            (Self::Stamp { falloff_edge, .. }, "falloff_edge", V::Float(v)) => *falloff_edge = v,
            (Self::Stamp { blend_mode, .. }, "blend_mode", V::EnumIdx(idx)) => {
                *blend_mode = match idx {
                    1 => StampBlendMode::Max,
                    2 => StampBlendMode::Blend,
                    3 => StampBlendMode::Subtract,
                    _ => StampBlendMode::Add,
                };
            }

            (Self::GeoPrimitive { kind, .. }, "kind", V::EnumIdx(idx)) => {
                *kind = match idx {
                    1 => GeoPrimitiveKind::Volcano,
                    2 => GeoPrimitiveKind::Canyon,
                    3 => GeoPrimitiveKind::Mesa,
                    4 => GeoPrimitiveKind::Island,
                    5 => GeoPrimitiveKind::SandDunes,
                    6 => GeoPrimitiveKind::FaultEscarpment,
                    7 => GeoPrimitiveKind::FoldedRidges,
                    8 => GeoPrimitiveKind::Badlands,
                    9 => GeoPrimitiveKind::GlacialValley,
                    _ => GeoPrimitiveKind::MountainRange,
                };
            }
            (Self::GeoPrimitive { scale_m, .. }, "scale_m", V::Float(v)) => *scale_m = v,
            (Self::GeoPrimitive { height, .. }, "height", V::Float(v)) => *height = v,
            (Self::GeoPrimitive { sharpness, .. }, "sharpness", V::Float(v)) => *sharpness = v,
            (Self::GeoPrimitive { asymmetry, .. }, "asymmetry", V::Float(v)) => *asymmetry = v,
            (Self::GeoPrimitive { detail, .. }, "detail", V::Float(v)) => *detail = v,
            (Self::GeoPrimitive { angle_deg, .. }, "angle_deg", V::Float(v)) => *angle_deg = v,
            (Self::GeoPrimitive { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::Spline { kind, .. }, "kind", V::EnumIdx(idx)) => {
                *kind = if idx == 0 {
                    SplineKind::Road
                } else {
                    SplineKind::River
                };
            }
            (Self::Spline { curve_mode, .. }, "curve_mode", V::EnumIdx(idx)) => {
                *curve_mode = if idx == 0 {
                    SplineCurveMode::CatmullRom
                } else {
                    SplineCurveMode::CubicBezier
                };
            }
            (Self::Spline { closed, .. }, "closed", V::Bool(v)) => *closed = v,
            (Self::Spline { width, .. }, "width", V::Float(v)) => *width = v,
            (Self::Spline { falloff, .. }, "falloff", V::Float(v)) => *falloff = v,
            (Self::Spline { depth, .. }, "depth", V::Float(v)) => *depth = v,
            (Self::Spline { smoothness, .. }, "smoothness", V::Int(v)) => {
                *smoothness = v.max(2) as u32
            }
            (Self::Spline { max_grade_deg, .. }, "max_grade_deg", V::Float(v)) => {
                *max_grade_deg = v
            }
            (Self::Spline { banking_deg, .. }, "banking_deg", V::Float(v)) => *banking_deg = v,
            (Self::Spline { bank_slope, .. }, "bank_slope", V::Float(v)) => *bank_slope = v,
            (
                Self::Spline {
                    floodplain_width, ..
                },
                "floodplain_width",
                V::Float(v),
            ) => *floodplain_width = v,
            (Self::Spline { shoulder_noise, .. }, "shoulder_noise", V::Float(v)) => {
                *shoulder_noise = v
            }
            (Self::Spline { points, .. }, "points", V::Curve(v)) => *points = v,

            (Self::PoiZone { shape_radial, .. }, "shape_radial", V::Bool(v)) => *shape_radial = v,
            (Self::PoiZone { center, .. }, "center", V::Vec2(v)) => *center = v,
            (Self::PoiZone { radius, .. }, "radius", V::Float(v)) => *radius = v,
            (Self::PoiZone { blend_mode, .. }, "blend_mode", V::EnumIdx(idx)) => {
                *blend_mode = match idx {
                    1 => PoiBlendMode::FlattenMin,
                    2 => PoiBlendMode::FlattenMax,
                    3 => PoiBlendMode::FlattenExplicit,
                    4 => PoiBlendMode::RaisePlateau,
                    5 => PoiBlendMode::LowerPlateau,
                    6 => PoiBlendMode::SmoothInterior,
                    _ => PoiBlendMode::FlattenAverage,
                };
            }
            (Self::PoiZone { target_height, .. }, "target_height", V::Float(v)) => {
                *target_height = v
            }
            (Self::PoiZone { falloff, .. }, "falloff", V::Float(v)) => *falloff = v,
            (Self::PoiZone { noise_breakup, .. }, "noise_breakup", V::Float(v)) => {
                *noise_breakup = v
            }
            (Self::PoiZone { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::HoleMask { threshold, .. }, "threshold", V::Float(v)) => *threshold = v,
            (Self::HoleMask { invert, .. }, "invert", V::Bool(v)) => *invert = v,
            (Self::HoleMask { feather, .. }, "feather", V::Float(v)) => *feather = v,

            (Self::ModifierOp { mix, .. }, "mix", V::Float(v)) => *mix = v.clamp(0.0, 1.0),

            (Self::DistanceField { threshold, .. }, "threshold", V::Float(v)) => *threshold = v,
            (Self::DistanceField { max_distance_m, .. }, "max_distance_m", V::Float(v)) => {
                *max_distance_m = v
            }
            (Self::DistanceField { signed, .. }, "signed", V::Bool(v)) => *signed = v,
            (Self::DistanceField { invert, .. }, "invert", V::Bool(v)) => *invert = v,

            (Self::SoilWetness { max_slope_deg, .. }, "max_slope_deg", V::Float(v)) => {
                *max_slope_deg = v
            }
            (Self::SoilWetness { flow_weight, .. }, "flow_weight", V::Float(v)) => {
                *flow_weight = v
            }
            (
                Self::SoilWetness {
                    curvature_weight, ..
                },
                "curvature_weight",
                V::Float(v),
            ) => *curvature_weight = v,
            (Self::SoilWetness { water_level, .. }, "water_level", V::Float(v)) => {
                *water_level = v
            }

            (Self::ColorErosion { iterations, .. }, "iterations", V::Int(v)) => {
                *iterations = v.max(1) as u32
            }
            (Self::ColorErosion { rain_rate, .. }, "rain_rate", V::Float(v)) => *rain_rate = v,
            (
                Self::ColorErosion {
                    sediment_capacity, ..
                },
                "sediment_capacity",
                V::Float(v),
            ) => *sediment_capacity = v,
            (Self::ColorErosion { erosion_rate, .. }, "erosion_rate", V::Float(v)) => {
                *erosion_rate = v
            }
            (
                Self::ColorErosion {
                    deposition_rate, ..
                },
                "deposition_rate",
                V::Float(v),
            ) => *deposition_rate = v,
            (Self::ColorErosion { evaporation, .. }, "evaporation", V::Float(v)) => {
                *evaporation = v
            }
            (Self::ColorErosion { color_advect, .. }, "color_advect", V::Float(v)) => {
                *color_advect = v
            }
            (Self::ColorErosion { sediment_tint, .. }, "sediment_tint", V::ColorRgb(v)) => {
                *sediment_tint = v
            }

            (Self::RiversLakes { routing, .. }, "routing", V::EnumIdx(idx)) => {
                *routing = if idx == 0 {
                    FlowRoutingMode::D8
                } else {
                    FlowRoutingMode::DInfinity
                };
            }
            (Self::RiversLakes { fill_pits, .. }, "fill_pits", V::Bool(v)) => *fill_pits = v,
            (
                Self::RiversLakes {
                    river_threshold, ..
                },
                "river_threshold",
                V::Float(v),
            ) => *river_threshold = v,
            (Self::RiversLakes { carve_depth, .. }, "carve_depth", V::Float(v)) => {
                *carve_depth = v
            }
            (Self::RiversLakes { carve_width, .. }, "carve_width", V::Int(v)) => {
                *carve_width = v.max(0) as u32
            }
            (Self::RiversLakes { lake_min_depth, .. }, "lake_min_depth", V::Float(v)) => {
                *lake_min_depth = v
            }
            (Self::RiversLakes { max_lake_depth, .. }, "max_lake_depth", V::Float(v)) => {
                *max_lake_depth = v
            }

            (Self::Snowfield { altitude, .. }, "altitude", V::Float(v)) => *altitude = v,
            (Self::Snowfield { max_slope, .. }, "max_slope", V::Float(v)) => *max_slope = v,
            (Self::Snowfield { depth, .. }, "depth", V::Float(v)) => *depth = v,
            (Self::Snowfield { drift_iters, .. }, "drift_iters", V::Int(v)) => {
                *drift_iters = v.max(0) as u32
            }
            (Self::Snowfield { wind_angle, .. }, "wind_angle", V::Float(v)) => *wind_angle = v,

            (Self::Glacier { iterations, .. }, "iterations", V::Int(v)) => {
                *iterations = v.max(1) as u32
            }
            (Self::Glacier { snowline, .. }, "snowline", V::Float(v)) => *snowline = v,
            (Self::Glacier { flow_rate, .. }, "flow_rate", V::Float(v)) => *flow_rate = v,
            (Self::Glacier { carve_strength, .. }, "carve_strength", V::Float(v)) => {
                *carve_strength = v
            }
            (Self::Glacier { ice_thickness, .. }, "ice_thickness", V::Float(v)) => {
                *ice_thickness = v
            }

            (Self::DebrisScatter { min_slope, .. }, "min_slope", V::Float(v)) => *min_slope = v,
            (Self::DebrisScatter { max_slope, .. }, "max_slope", V::Float(v)) => *max_slope = v,
            (Self::DebrisScatter { density, .. }, "density", V::Float(v)) => *density = v,
            (Self::DebrisScatter { min_spacing, .. }, "min_spacing", V::Float(v)) => {
                *min_spacing = v
            }
            (Self::DebrisScatter { rock_scale, .. }, "rock_scale", V::Float(v)) => *rock_scale = v,
            (Self::DebrisScatter { embed_strength, .. }, "embed_strength", V::Float(v)) => {
                *embed_strength = v
            }
            (Self::DebrisScatter { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::AssetScatter { asset_id, .. }, "asset_id", V::AssetPath(v)) => *asset_id = v,
            (Self::AssetScatter { algorithm, .. }, "algorithm", V::EnumIdx(idx)) => {
                *algorithm = match idx {
                    1 => ScatterAlgorithm::JitteredGrid,
                    2 => ScatterAlgorithm::ClusteredPatch,
                    _ => ScatterAlgorithm::PoissonDisk,
                };
            }
            (Self::AssetScatter { min_spacing_m, .. }, "min_spacing_m", V::Float(v)) => {
                *min_spacing_m = v
            }
            (Self::AssetScatter { density, .. }, "density", V::Float(v)) => *density = v,
            (Self::AssetScatter { min_elevation, .. }, "min_elevation", V::Float(v)) => {
                *min_elevation = v
            }
            (Self::AssetScatter { max_elevation, .. }, "max_elevation", V::Float(v)) => {
                *max_elevation = v
            }
            (Self::AssetScatter { min_slope_deg, .. }, "min_slope_deg", V::Float(v)) => {
                *min_slope_deg = v
            }
            (Self::AssetScatter { max_slope_deg, .. }, "max_slope_deg", V::Float(v)) => {
                *max_slope_deg = v
            }
            (Self::AssetScatter { normal_align, .. }, "normal_align", V::Float(v)) => {
                *normal_align = v
            }
            (Self::AssetScatter { scale_min, .. }, "scale_min", V::Float(v)) => *scale_min = v,
            (Self::AssetScatter { scale_max, .. }, "scale_max", V::Float(v)) => *scale_max = v,
            (Self::AssetScatter { ground_sink_m, .. }, "ground_sink_m", V::Float(v)) => {
                *ground_sink_m = v
            }
            (Self::AssetScatter { biome_id, .. }, "biome_id", V::Int(v)) => {
                *biome_id = v.max(0) as u32
            }
            (Self::AssetScatter { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::ChannelPacker { default_r, .. }, "default_r", V::Float(v)) => *default_r = v,
            (Self::ChannelPacker { default_g, .. }, "default_g", V::Float(v)) => *default_g = v,
            (Self::ChannelPacker { default_b, .. }, "default_b", V::Float(v)) => *default_b = v,
            (Self::ChannelPacker { default_a, .. }, "default_a", V::Float(v)) => *default_a = v,
            (Self::ChannelPacker { invert_a, .. }, "invert_a", V::Bool(v)) => *invert_a = v,

            (Self::SatelliteColor { ref_image_path, .. }, "ref_image_path", V::AssetPath(v)) => {
                *ref_image_path = v
            }
            (Self::SatelliteColor { contrast, .. }, "contrast", V::Float(v)) => *contrast = v,
            (Self::SatelliteColor { saturation, .. }, "saturation", V::Float(v)) => *saturation = v,
            (Self::SatelliteColor { slope_tint, .. }, "slope_tint", V::Float(v)) => *slope_tint = v,
            (Self::SatelliteColor { seed, .. }, "seed", V::Seed(v)) => *seed = v,

            (Self::PhysMatId { snow_altitude, .. }, "snow_altitude", V::Float(v)) => {
                *snow_altitude = v
            }
            (Self::PhysMatId { rock_slope_deg, .. }, "rock_slope_deg", V::Float(v)) => {
                *rock_slope_deg = v
            }
            (Self::PhysMatId { sand_altitude, .. }, "sand_altitude", V::Float(v)) => {
                *sand_altitude = v
            }
            (Self::PhysMatId { water_level, .. }, "water_level", V::Float(v)) => *water_level = v,

            (Self::BiomeComposer { temperature_bias, .. }, "temperature_bias", V::Float(v)) => {
                *temperature_bias = v
            }
            (Self::BiomeComposer { moisture_bias, .. }, "moisture_bias", V::Float(v)) => {
                *moisture_bias = v
            }
            (Self::BiomeComposer { transition_softness, .. }, "transition_softness", V::Float(v)) => {
                *transition_softness = v
            }
            (Self::BiomeComposer { snowline, .. }, "snowline", V::Float(v)) => *snowline = v,
            (Self::BiomeComposer { coast_level, .. }, "coast_level", V::Float(v)) => {
                *coast_level = v
            }

            _ => return false,
        }
        true
    }
}
