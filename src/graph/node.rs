use std::hash::{Hash, Hasher};

use eframe::egui::Color32;
use serde::{Deserialize, Serialize};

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
    Primitive,
    Modifier,
    Erosion,
    Mask,
    Color,
    Workflow,
    Output,
}

impl NodeCategory {
    pub fn label(self) -> &'static str {
        match self {
            Self::Primitive => "Primitive",
            Self::Modifier => "Modifier",
            Self::Erosion => "Erosion",
            Self::Mask => "Mask",
            Self::Color => "Color",
            Self::Workflow => "Workflow",
            Self::Output => "Output",
        }
    }

    pub fn header_color(self) -> Color32 {
        match self {
            Self::Primitive => Color32::from_rgb(37, 99, 235),
            Self::Modifier => Color32::from_rgb(13, 148, 136),
            Self::Erosion => Color32::from_rgb(234, 88, 12),
            Self::Mask => Color32::from_rgb(217, 119, 6),
            Self::Color => Color32::from_rgb(225, 29, 72),
            Self::Workflow => Color32::from_rgb(99, 102, 241),
            Self::Output => Color32::from_rgb(5, 150, 105),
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
    F2MinusF1,
    SmoothF1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GradientKind {
    Linear,
    Radial,
    Cone,
    Plateau,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CombineMode {
    Add,
    Subtract,
    Multiply,
    Max,
    Min,
    Screen,
    Overlay,
    Blend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CurvatureMode {
    All,
    Convex,
    Concave,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorBlendMode {
    Normal,
    Multiply,
    Overlay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BrushKind {
    Raise,
    Lower,
    Smooth,
    Flatten,
    Pinch,
    Erase,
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
        invert: bool,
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

    // Modifiers & Warps (6)
    Combine {
        mode: CombineMode,
        ratio: f32,
    },
    Warp {
        strength: f32,
        frequency: f32,
        octaves: u32,
        seed: u32,
    },
    Terrace {
        steps: u32,
        sharpness: f32,
        uniformity: f32,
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
    },

    // Erosion Simulations (2)
    HydraulicErosion {
        iterations: u32,
        rain_rate: f32,
        sediment_capacity: f32,
        erosion_rate: f32,
        deposition_rate: f32,
        evaporation: f32,
        min_slope: f32,
    },
    ThermalErosion {
        iterations: u32,
        talus_angle: f32,
        strength: f32,
    },

    // Data & Masks (4)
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

    // Color & Texturing (2)
    ColorRamp {
        stops: Vec<ColorStop>,
    },
    ColorBlend {
        opacity: f32,
        mode: ColorBlendMode,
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

    // Phase 3: Interactive Sculpting & Splines (3)
    Sculpt {
        grid_res: u32,
        delta: Vec<f32>,
        revision: u64,
        strength: f32,
        brush: BrushKind,
        radius: f32,
        falloff: f32,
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

    // Output (1)
    Output,
}

#[derive(Clone, Copy, Debug)]
pub struct NodeCatalogEntry {
    pub name: &'static str,
    pub shortcode: &'static str,
    pub category: NodeCategory,
    pub make: fn() -> TerrainNode,
}

impl TerrainNode {
    pub fn title(&self) -> &'static str {
        match self {
            Self::Perlin { .. } => "Perlin",
            Self::Ridged { .. } => "Ridged",
            Self::Voronoi { .. } => "Voronoi",
            Self::Mountain { .. } => "Mountain",
            Self::Crater { .. } => "Crater",
            Self::Gradient { .. } => "Gradient",
            Self::Combine { .. } => "Combine",
            Self::Warp { .. } => "Warp",
            Self::Terrace { .. } => "Terrace",
            Self::Clamp { .. } => "Clamp",
            Self::Blur { .. } => "Blur",
            Self::Transform { .. } => "Transform",
            Self::HydraulicErosion { .. } => "HydraulicErosion",
            Self::ThermalErosion { .. } => "ThermalErosion",
            Self::SlopeMask { .. } => "SlopeMask",
            Self::HeightMask { .. } => "HeightMask",
            Self::CurvatureMask { .. } => "CurvatureMask",
            Self::AmbientOcclusion { .. } => "AmbientOcclusion",
            Self::ColorRamp { .. } => "ColorRamp",
            Self::ColorBlend { .. } => "ColorBlend",
            Self::PortalOut { .. } => "PortalOut",
            Self::PortalIn { .. } => "PortalIn",
            Self::Group { .. } => "Group",
            Self::FileInput { .. } => "FileInput",
            Self::Sculpt { .. } => "Sculpt",
            Self::MaskPaint { .. } => "MaskPaint",
            Self::Spline { .. } => "Spline",
            Self::ColorErosion { .. } => "ColorErosion",
            Self::RiversLakes { .. } => "RiversLakes",
            Self::Snowfield { .. } => "Snowfield",
            Self::Glacier { .. } => "Glacier",
            Self::DebrisScatter { .. } => "DebrisScatter",
            Self::Output => "Output",
        }
    }

    pub fn display_title(&self) -> String {
        match self {
            Self::PortalOut { name, .. } => format!("PortalOut: {name}"),
            Self::PortalIn { name, .. } => format!("PortalIn: {name}"),
            Self::Group { name, .. } => format!("Group: {name}"),
            _ => self.title().to_string(),
        }
    }

    pub fn category(&self) -> NodeCategory {
        match self {
            Self::Perlin { .. }
            | Self::Ridged { .. }
            | Self::Voronoi { .. }
            | Self::Mountain { .. }
            | Self::Crater { .. }
            | Self::Gradient { .. }
            | Self::FileInput { .. } => NodeCategory::Primitive,
            Self::Combine { .. }
            | Self::Warp { .. }
            | Self::Terrace { .. }
            | Self::Clamp { .. }
            | Self::Blur { .. }
            | Self::Transform { .. }
            | Self::Sculpt { .. }
            | Self::Spline { .. } => NodeCategory::Modifier,
            Self::HydraulicErosion { .. }
            | Self::ThermalErosion { .. }
            | Self::ColorErosion { .. }
            | Self::RiversLakes { .. }
            | Self::Snowfield { .. }
            | Self::Glacier { .. }
            | Self::DebrisScatter { .. } => NodeCategory::Erosion,
            Self::SlopeMask { .. }
            | Self::HeightMask { .. }
            | Self::CurvatureMask { .. }
            | Self::AmbientOcclusion { .. }
            | Self::MaskPaint { .. } => NodeCategory::Mask,
            Self::ColorRamp { .. } | Self::ColorBlend { .. } => NodeCategory::Color,
            Self::PortalOut { .. } | Self::PortalIn { .. } | Self::Group { .. } => {
                NodeCategory::Workflow
            }
            Self::Output => NodeCategory::Output,
        }
    }

    pub fn input_specs(&self) -> Vec<PinSpec> {
        let p = PinSpec::new;
        match self {
            Self::Perlin { .. }
            | Self::Ridged { .. }
            | Self::Voronoi { .. }
            | Self::Mountain { .. }
            | Self::Crater { .. }
            | Self::Gradient { .. }
            | Self::FileInput { .. }
            | Self::PortalIn { .. } => Vec::new(),
            Self::Combine { .. } => vec![
                p("A", SocketType::Heightfield, false),
                p("B", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::Warp { .. } => vec![
                p("In", SocketType::Heightfield, false),
                p("WarpField", SocketType::Heightfield, true),
            ],
            Self::Terrace { .. } => vec![
                p("In", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::Clamp { .. } | Self::Blur { .. } | Self::Transform { .. } => {
                vec![p("In", SocketType::Heightfield, false)]
            }
            Self::Sculpt { .. } => vec![p("In", SocketType::Heightfield, true)],
            Self::MaskPaint { .. } => vec![p("BaseMask", SocketType::Mask, true)],
            Self::Spline { .. } => vec![p("Height", SocketType::Heightfield, true)],
            Self::HydraulicErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("RainMask", SocketType::Mask, true),
            ],
            Self::ThermalErosion { .. } => vec![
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
            Self::SlopeMask { .. }
            | Self::HeightMask { .. }
            | Self::CurvatureMask { .. }
            | Self::AmbientOcclusion { .. } => vec![p("Height", SocketType::Heightfield, false)],
            Self::ColorRamp { .. } => vec![p("In", SocketType::Heightfield, false)],
            Self::ColorBlend { .. } => vec![
                p("BaseColor", SocketType::Color, false),
                p("OverlayColor", SocketType::Color, false),
                p("Mask", SocketType::Mask, true),
            ],
            Self::PortalOut { socket, .. } => vec![p("In", *socket, false)],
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
            ],
        }
    }

    pub fn output_specs(&self) -> Vec<PinSpec> {
        let p = PinSpec::new;
        match self {
            Self::Perlin { .. }
            | Self::Ridged { .. }
            | Self::Voronoi { .. }
            | Self::Mountain { .. }
            | Self::Crater { .. }
            | Self::Gradient { .. }
            | Self::Combine { .. }
            | Self::Warp { .. }
            | Self::Terrace { .. }
            | Self::Clamp { .. }
            | Self::Blur { .. }
            | Self::Transform { .. }
            | Self::Sculpt { .. } => vec![p("Height", SocketType::Heightfield, false)],
            Self::Spline { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Mask", SocketType::Mask, false),
                p("Distance", SocketType::Mask, false),
            ],
            Self::HydraulicErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Flow", SocketType::Mask, false),
                p("Wear", SocketType::Mask, false),
                p("Deposition", SocketType::Mask, false),
            ],
            Self::ThermalErosion { .. } => vec![
                p("Height", SocketType::Heightfield, false),
                p("Talus", SocketType::Mask, false),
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
            Self::SlopeMask { .. }
            | Self::HeightMask { .. }
            | Self::CurvatureMask { .. }
            | Self::AmbientOcclusion { .. }
            | Self::MaskPaint { .. } => vec![p("Mask", SocketType::Mask, false)],
            Self::ColorRamp { .. } | Self::ColorBlend { .. } => {
                vec![p("Color", SocketType::Color, false)]
            }
            Self::PortalOut { .. } | Self::Output => Vec::new(),
            Self::PortalIn { socket, .. } => vec![p("Out", *socket, false)],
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
                invert,
                seed,
            } => {
                scale.to_bits().hash(state);
                jitter.to_bits().hash(state);
                mode.hash(state);
                invert.hash(state);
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
            Self::Combine { mode, ratio } => {
                mode.hash(state);
                ratio.to_bits().hash(state);
            }
            Self::Warp {
                strength,
                frequency,
                octaves,
                seed,
            } => {
                strength.to_bits().hash(state);
                frequency.to_bits().hash(state);
                octaves.hash(state);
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
            } => {
                scale.to_bits().hash(state);
                rotation_deg.to_bits().hash(state);
                offset[0].to_bits().hash(state);
                offset[1].to_bits().hash(state);
                tile_mode.hash(state);
            }
            Self::HydraulicErosion {
                iterations,
                rain_rate,
                sediment_capacity,
                erosion_rate,
                deposition_rate,
                evaporation,
                min_slope,
            } => {
                iterations.hash(state);
                rain_rate.to_bits().hash(state);
                sediment_capacity.to_bits().hash(state);
                erosion_rate.to_bits().hash(state);
                deposition_rate.to_bits().hash(state);
                evaporation.to_bits().hash(state);
                min_slope.to_bits().hash(state);
            }
            Self::ThermalErosion {
                iterations,
                talus_angle,
                strength,
            } => {
                iterations.hash(state);
                talus_angle.to_bits().hash(state);
                strength.to_bits().hash(state);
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
            Self::PortalOut { name, socket } | Self::PortalIn { name, socket } => {
                name.hash(state);
                socket.hash(state);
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
                ..
            } => {
                grid_res.hash(state);
                revision.hash(state);
                strength.to_bits().hash(state);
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
            } => {
                river_threshold.to_bits().hash(state);
                carve_depth.to_bits().hash(state);
                carve_width.hash(state);
                lake_min_depth.to_bits().hash(state);
                max_lake_depth.to_bits().hash(state);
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
            invert: true,
            seed: 19,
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
        }
    }

    pub fn default_warp() -> Self {
        Self::Warp {
            strength: 0.12,
            frequency: 2.8,
            octaves: 3,
            seed: 101,
        }
    }

    pub fn default_terrace() -> Self {
        Self::Terrace {
            steps: 9,
            sharpness: 0.72,
            uniformity: 0.8,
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
        }
    }

    pub fn default_thermal() -> Self {
        Self::ThermalErosion {
            iterations: 24,
            talus_angle: 34.0,
            strength: 0.45,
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

    pub fn default_file_input() -> Self {
        Self::FileInput {
            path: String::new(),
            is_color: false,
            normalize: true,
            invert: false,
            r16_size: 512,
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

    pub fn catalog() -> &'static [NodeCatalogEntry] {
        &[
            NodeCatalogEntry { name: "Mountain", shortcode: "m", category: NodeCategory::Primitive, make: Self::default_mountain },
            NodeCatalogEntry { name: "Perlin", shortcode: "p", category: NodeCategory::Primitive, make: Self::default_perlin },
            NodeCatalogEntry { name: "Ridged", shortcode: "r", category: NodeCategory::Primitive, make: Self::default_ridged },
            NodeCatalogEntry { name: "Voronoi", shortcode: "v", category: NodeCategory::Primitive, make: Self::default_voronoi },
            NodeCatalogEntry { name: "Crater", shortcode: "crater", category: NodeCategory::Primitive, make: Self::default_crater },
            NodeCatalogEntry { name: "Gradient", shortcode: "g", category: NodeCategory::Primitive, make: Self::default_gradient },
            NodeCatalogEntry { name: "FileInput", shortcode: "fi", category: NodeCategory::Primitive, make: Self::default_file_input },
            NodeCatalogEntry { name: "Combine", shortcode: "c", category: NodeCategory::Modifier, make: Self::default_combine },
            NodeCatalogEntry { name: "Warp", shortcode: "w", category: NodeCategory::Modifier, make: Self::default_warp },
            NodeCatalogEntry { name: "Terrace", shortcode: "tr", category: NodeCategory::Modifier, make: Self::default_terrace },
            NodeCatalogEntry { name: "Clamp", shortcode: "cl", category: NodeCategory::Modifier, make: Self::default_clamp },
            NodeCatalogEntry { name: "Blur", shortcode: "b", category: NodeCategory::Modifier, make: Self::default_blur },
            NodeCatalogEntry { name: "Transform", shortcode: "xf", category: NodeCategory::Modifier, make: Self::default_transform },
            NodeCatalogEntry { name: "Sculpt", shortcode: "sc", category: NodeCategory::Modifier, make: Self::default_sculpt },
            NodeCatalogEntry { name: "Spline", shortcode: "sp", category: NodeCategory::Modifier, make: Self::default_spline },
            NodeCatalogEntry { name: "HydraulicErosion", shortcode: "e", category: NodeCategory::Erosion, make: Self::default_hydraulic },
            NodeCatalogEntry { name: "ThermalErosion", shortcode: "t", category: NodeCategory::Erosion, make: Self::default_thermal },
            NodeCatalogEntry { name: "ColorErosion", shortcode: "ce", category: NodeCategory::Erosion, make: Self::default_color_erosion },
            NodeCatalogEntry { name: "RiversLakes", shortcode: "rl", category: NodeCategory::Erosion, make: Self::default_rivers_lakes },
            NodeCatalogEntry { name: "Snowfield", shortcode: "sn", category: NodeCategory::Erosion, make: Self::default_snowfield },
            NodeCatalogEntry { name: "Glacier", shortcode: "gl", category: NodeCategory::Erosion, make: Self::default_glacier },
            NodeCatalogEntry { name: "DebrisScatter", shortcode: "db", category: NodeCategory::Erosion, make: Self::default_debris_scatter },
            NodeCatalogEntry { name: "SlopeMask", shortcode: "s", category: NodeCategory::Mask, make: Self::default_slope_mask },
            NodeCatalogEntry { name: "HeightMask", shortcode: "h", category: NodeCategory::Mask, make: Self::default_height_mask },
            NodeCatalogEntry { name: "CurvatureMask", shortcode: "cv", category: NodeCategory::Mask, make: Self::default_curvature_mask },
            NodeCatalogEntry { name: "AmbientOcclusion", shortcode: "ao", category: NodeCategory::Mask, make: Self::default_ao },
            NodeCatalogEntry { name: "MaskPaint", shortcode: "mp", category: NodeCategory::Mask, make: Self::default_mask_paint },
            NodeCatalogEntry { name: "ColorRamp", shortcode: "cr", category: NodeCategory::Color, make: Self::default_color_ramp },
            NodeCatalogEntry { name: "ColorBlend", shortcode: "cb", category: NodeCategory::Color, make: Self::default_color_blend },
            NodeCatalogEntry { name: "PortalOut", shortcode: "po", category: NodeCategory::Workflow, make: Self::default_portal_out },
            NodeCatalogEntry { name: "PortalIn", shortcode: "pi", category: NodeCategory::Workflow, make: Self::default_portal_in },
            NodeCatalogEntry { name: "Output", shortcode: "o", category: NodeCategory::Output, make: || Self::Output },
        ]
    }
}
