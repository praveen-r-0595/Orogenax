use std::sync::{Arc, OnceLock};

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Id, Sense, Stroke,
    Vec2,
};
use iconflow::{fonts, try_icon, Pack, Size, Style};

use crate::graph::node::NodeCategory;
use crate::ui::theme;

pub const APP_ICON_SVG: &[u8] = include_bytes!("../../assets/orogenax.svg");

/// Rasterizes the embedded `assets/orogenax.svg` brand icon into straight (un-premultiplied) RGBA.
pub fn rasterize_app_icon_rgba(size: u32) -> Result<Vec<u8>, String> {
    if size == 0 {
        return Err("Icon size must be > 0".to_string());
    }
    let opts = resvg::usvg::Options::default();
    let tree = resvg::usvg::Tree::from_data(APP_ICON_SVG, &opts)
        .map_err(|e| format!("Failed to parse app icon SVG: {e}"))?;
    let mut pixmap = resvg::tiny_skia::Pixmap::new(size, size)
        .ok_or_else(|| "Failed to allocate icon pixmap".to_string())?;
    let tree_size = tree.size();
    let sx = size as f32 / tree_size.width().max(1e-3);
    let sy = size as f32 / tree_size.height().max(1e-3);
    let transform = resvg::tiny_skia::Transform::from_scale(sx, sy);
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    // Convert tiny_skia premultiplied RGBA -> straight RGBA
    let src = pixmap.data();
    let mut out = vec![0u8; src.len()];
    for (dst_px, src_px) in out.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        let a = src_px[3];
        if a == 0 {
            dst_px.copy_from_slice(&[0, 0, 0, 0]);
        } else {
            let a16 = a as u16;
            dst_px[0] = ((src_px[0] as u16 * 255 + a16 / 2) / a16).min(255) as u8;
            dst_px[1] = ((src_px[1] as u16 * 255 + a16 / 2) / a16).min(255) as u8;
            dst_px[2] = ((src_px[2] as u16 * 255 + a16 / 2) / a16).min(255) as u8;
            dst_px[3] = a;
        }
    }
    Ok(out)
}

/// Returns cached `egui::IconData` (`64x64` RGBA) for OS window/taskbar icons.
pub fn app_icon_data() -> Option<Arc<egui::IconData>> {
    static ICON: OnceLock<Option<Arc<egui::IconData>>> = OnceLock::new();
    ICON.get_or_init(|| {
        const SIZE: u32 = 64;
        rasterize_app_icon_rgba(SIZE).ok().map(|rgba| {
            Arc::new(egui::IconData {
                rgba,
                width: SIZE,
                height: SIZE,
            })
        })
    })
    .clone()
}

/// Returns a cached HiDPI `64x64` texture of the embedded SVG brand icon for UI chrome.
pub fn brand_icon_texture(ctx: &egui::Context) -> Option<egui::TextureHandle> {
    let id = Id::unique("orogenax-brand-icon-tex");
    if let Some(tex) = ctx.data(|d| d.get_temp::<egui::TextureHandle>(id)) {
        return Some(tex);
    }
    const SIZE: u32 = 64;
    let rgba = rasterize_app_icon_rgba(SIZE).ok()?;
    let img = egui::ColorImage::from_rgba_unmultiplied([SIZE as usize, SIZE as usize], &rgba);
    let tex = ctx.load_texture("orogenax-brand-icon", img, egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(id, tex.clone()));
    Some(tex)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Undo,
    Redo,
    Sun,
    Moon,
    Download,
    Plus,
    Minus,
    X,
    FolderOpen,
    Save,
    Layers,
    Group,
    Ungroup,
    Package,
    Pin,
    LayoutGrid,
    Frame,
    Scissors,
    Map,
    Image,
    Eye,
    EyeOff,
    VolumeX,
    Snowflake,
    Columns,
    AlertTriangle,
    AlertCircle,
    Camera,
    Video,
    Footprints,
    Waves,
    Mountain,
    ArrowUpDown,
    Crosshair,
    Wind,
    Grid3x3,
    Trees,
    Ruler,
    Lock,
    Unlock,
    RotateCcw,
    Paintbrush,
    Palette,
    Shapes,
    Sliders,
    Cpu,
    HardDrive,
    Zap,
    Monitor,
    Search,
    Dice5,
    HelpCircle,
    Sparkles,
    Droplets,
    Contrast,
    FileOutput,
    GitBranch,
    Box,
    Bookmark,
    Variable,
    Workflow,
    Wrench,
    Magnet,
    AlignLeft,
    AlignCenterH,
    AlignRight,
    AlignTop,
    AlignCenterV,
    AlignBottom,
    DistributeH,
    DistributeV,
    Spline,
    Play,
    Pause,
    Compass,
    ChevronUp,
    ChevronDown,
    ChevronLeft,
    ChevronRight,
    Copy,
    ExternalLink,
    ArrowDownLeft,
    Maximize2,
}

impl Icon {
    pub const ALL: &'static [Icon] = &[
        Icon::Undo,
        Icon::Redo,
        Icon::Sun,
        Icon::Moon,
        Icon::Download,
        Icon::Plus,
        Icon::Minus,
        Icon::X,
        Icon::FolderOpen,
        Icon::Save,
        Icon::Layers,
        Icon::Group,
        Icon::Ungroup,
        Icon::Package,
        Icon::Pin,
        Icon::LayoutGrid,
        Icon::Frame,
        Icon::Scissors,
        Icon::Map,
        Icon::Image,
        Icon::Eye,
        Icon::EyeOff,
        Icon::VolumeX,
        Icon::Snowflake,
        Icon::Columns,
        Icon::AlertTriangle,
        Icon::AlertCircle,
        Icon::Camera,
        Icon::Video,
        Icon::Footprints,
        Icon::Waves,
        Icon::Mountain,
        Icon::ArrowUpDown,
        Icon::Crosshair,
        Icon::Wind,
        Icon::Grid3x3,
        Icon::Trees,
        Icon::Ruler,
        Icon::Lock,
        Icon::Unlock,
        Icon::RotateCcw,
        Icon::Paintbrush,
        Icon::Palette,
        Icon::Shapes,
        Icon::Sliders,
        Icon::Cpu,
        Icon::HardDrive,
        Icon::Zap,
        Icon::Monitor,
        Icon::Search,
        Icon::Dice5,
        Icon::HelpCircle,
        Icon::Sparkles,
        Icon::Droplets,
        Icon::Contrast,
        Icon::FileOutput,
        Icon::GitBranch,
        Icon::Box,
        Icon::Bookmark,
        Icon::Variable,
        Icon::Workflow,
        Icon::Wrench,
        Icon::Magnet,
        Icon::AlignLeft,
        Icon::AlignCenterH,
        Icon::AlignRight,
        Icon::AlignTop,
        Icon::AlignCenterV,
        Icon::AlignBottom,
        Icon::DistributeH,
        Icon::DistributeV,
        Icon::Spline,
        Icon::Play,
        Icon::Pause,
        Icon::Compass,
        Icon::ChevronUp,
        Icon::ChevronDown,
        Icon::ChevronLeft,
        Icon::ChevronRight,
        Icon::Copy,
        Icon::ExternalLink,
        Icon::ArrowDownLeft,
        Icon::Maximize2,
    ];

    pub const fn lucide_name(self) -> &'static str {
        match self {
            Icon::Undo => "undo-2",
            Icon::Redo => "redo-2",
            Icon::Sun => "sun",
            Icon::Moon => "moon",
            Icon::Download => "download",
            Icon::Plus => "plus",
            Icon::Minus => "minus",
            Icon::X => "x",
            Icon::FolderOpen => "folder-open",
            Icon::Save => "save",
            Icon::Layers => "layers",
            Icon::Group => "group",
            Icon::Ungroup => "ungroup",
            Icon::Package => "package",
            Icon::Pin => "pin",
            Icon::LayoutGrid => "layout-grid",
            Icon::Frame => "frame",
            Icon::Scissors => "scissors",
            Icon::Map => "map",
            Icon::Image => "image",
            Icon::Eye => "eye",
            Icon::EyeOff => "eye-off",
            Icon::VolumeX => "volume-x",
            Icon::Snowflake => "snowflake",
            Icon::Columns => "columns-2",
            Icon::AlertTriangle => "triangle-alert",
            Icon::AlertCircle => "circle-alert",
            Icon::Camera => "camera",
            Icon::Video => "video",
            Icon::Footprints => "footprints",
            Icon::Waves => "waves",
            Icon::Mountain => "mountain",
            Icon::ArrowUpDown => "arrow-up-down",
            Icon::Crosshair => "crosshair",
            Icon::Wind => "wind",
            Icon::Grid3x3 => "grid-3x3",
            Icon::Trees => "trees",
            Icon::Ruler => "ruler",
            Icon::Lock => "lock",
            Icon::Unlock => "lock-open",
            Icon::RotateCcw => "rotate-ccw",
            Icon::Paintbrush => "paintbrush",
            Icon::Palette => "palette",
            Icon::Shapes => "shapes",
            Icon::Sliders => "sliders-horizontal",
            Icon::Cpu => "cpu",
            Icon::HardDrive => "hard-drive",
            Icon::Zap => "zap",
            Icon::Monitor => "monitor",
            Icon::Search => "search",
            Icon::Dice5 => "dice-5",
            Icon::HelpCircle => "circle-question-mark",
            Icon::Sparkles => "sparkles",
            Icon::Droplets => "droplets",
            Icon::Contrast => "contrast",
            Icon::FileOutput => "file-output",
            Icon::GitBranch => "git-branch",
            Icon::Box => "box",
            Icon::Bookmark => "bookmark",
            Icon::Variable => "variable",
            Icon::Workflow => "workflow",
            Icon::Wrench => "wrench",
            Icon::Magnet => "magnet",
            Icon::AlignLeft => "align-start-vertical",
            Icon::AlignCenterH => "align-center-vertical",
            Icon::AlignRight => "align-end-vertical",
            Icon::AlignTop => "align-start-horizontal",
            Icon::AlignCenterV => "align-center-horizontal",
            Icon::AlignBottom => "align-end-horizontal",
            Icon::DistributeH => "align-horizontal-distribute-center",
            Icon::DistributeV => "align-vertical-distribute-center",
            Icon::Spline => "spline",
            Icon::Play => "play",
            Icon::Pause => "pause",
            Icon::Compass => "compass",
            Icon::ChevronUp => "chevron-up",
            Icon::ChevronDown => "chevron-down",
            Icon::ChevronLeft => "chevron-left",
            Icon::ChevronRight => "chevron-right",
            Icon::Copy => "copy",
            Icon::ExternalLink => "external-link",
            Icon::ArrowDownLeft => "arrow-down-left",
            Icon::Maximize2 => "maximize-2",
        }
    }
}

pub fn ensure_icon_fonts(ctx: &egui::Context) {
    let id = Id::unique("orogenax-icon-fonts-installed");
    let installed = ctx.data(|d| d.get_temp::<bool>(id).unwrap_or(false));
    if installed {
        return;
    }

    let mut definitions = FontDefinitions::default();
    let fallback_fonts: Vec<String> = definitions.font_data.keys().cloned().collect();

    let mut semibold_chain: Vec<String> = Vec::new();
    #[cfg(target_os = "windows")]
    {
        if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
            definitions
                .font_data
                .insert("SegoeUI".to_string(), Arc::new(FontData::from_owned(bytes)));
            let prop = definitions
                .families
                .entry(FontFamily::Proportional)
                .or_default();
            if !prop.iter().any(|f| f == "SegoeUI") {
                prop.insert(0, "SegoeUI".to_string());
            }
        }
        if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\seguisb.ttf") {
            definitions.font_data.insert(
                "SegoeUISemibold".to_string(),
                Arc::new(FontData::from_owned(bytes)),
            );
            semibold_chain.push("SegoeUISemibold".to_string());
        }
        if definitions.font_data.contains_key("SegoeUI") {
            semibold_chain.push("SegoeUI".to_string());
        }
    }
    for fallback in &fallback_fonts {
        if !semibold_chain.iter().any(|f| f == fallback) {
            semibold_chain.push(fallback.clone());
        }
    }
    definitions
        .families
        .insert(FontFamily::Name("StudioSemibold".into()), semibold_chain);

    for font in fonts() {
        definitions
            .font_data
            .insert(font.family.to_string(), Arc::new(FontData::from_static(font.bytes)));
        let family = definitions
            .families
            .entry(FontFamily::Name(font.family.into()))
            .or_default();
        if !family.iter().any(|f| f == font.family) {
            family.insert(0, font.family.to_string());
        }
        for fallback in &fallback_fonts {
            if fallback != font.family && !family.iter().any(|f| f == fallback) {
                family.push(fallback.clone());
            }
        }
    }

    ctx.set_fonts(definitions);
    ctx.data_mut(|d| d.insert_temp(id, true));
}

pub fn semibold_font_id(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("StudioSemibold".into()))
}

pub fn glyph(icon: Icon) -> (&'static str, char) {
    if let Ok(iref) = try_icon(Pack::Lucide, icon.lucide_name(), Style::Regular, Size::Regular) {
        if let Some(ch) = char::from_u32(iref.codepoint) {
            return (iref.family, ch);
        }
    }
    ("Lucide Regular", '?')
}

pub fn font_id(icon: Icon, size: f32) -> FontId {
    let (family, _) = glyph(icon);
    FontId::new(size, FontFamily::Name(family.into()))
}

pub fn rich(icon: Icon, size: f32, color: Color32) -> egui::RichText {
    let (family, ch) = glyph(icon);
    egui::RichText::new(ch.to_string())
        .font(FontId::new(size, FontFamily::Name(family.into())))
        .color(color)
}

pub fn icon_label_job(
    icon: Icon,
    icon_size: f32,
    icon_color: Color32,
    text: &str,
    text_size: f32,
    text_color: Color32,
) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let (_, ch) = glyph(icon);
    job.append(
        &ch.to_string(),
        0.0,
        egui::TextFormat {
            font_id: font_id(icon, icon_size),
            color: icon_color,
            ..Default::default()
        },
    );
    job.append(
        &format!("  {text}"),
        0.0,
        egui::TextFormat {
            font_id: FontId::proportional(text_size),
            color: text_color,
            ..Default::default()
        },
    );
    job
}

pub fn category_icon(cat: NodeCategory) -> Icon {
    match cat {
        NodeCategory::Primitive => Icon::Shapes,
        NodeCategory::Landform => Icon::Mountain,
        NodeCategory::Surface => Icon::Layers,
        NodeCategory::Modifier => Icon::Sliders,
        NodeCategory::Erosion => Icon::Droplets,
        NodeCategory::Sculpt => Icon::Paintbrush,
        NodeCategory::Mask => Icon::Contrast,
        NodeCategory::Biome => Icon::Trees,
        NodeCategory::Color => Icon::Palette,
        NodeCategory::Workflow => Icon::GitBranch,
        NodeCategory::Output => Icon::FileOutput,
    }
}

pub fn res_short_label(res: u32) -> String {
    match res {
        1024 => "1K".to_string(),
        2048 => "2K".to_string(),
        4096 => "4K".to_string(),
        8192 => "8K".to_string(),
        16384 => "16K".to_string(),
        _ => format!("{res}"),
    }
}

pub fn icon_button(ui: &mut egui::Ui, icon: Icon, active: bool, tooltip: &str) -> egui::Response {
    icon_button_sized(ui, icon, active, tooltip, Vec2::splat(24.0), 13.5)
}

pub fn small_icon_button(
    ui: &mut egui::Ui,
    icon: Icon,
    active: bool,
    tooltip: &str,
) -> egui::Response {
    icon_button_sized(ui, icon, active, tooltip, Vec2::splat(19.0), 11.5)
}

pub fn icon_button_enabled(
    ui: &mut egui::Ui,
    enabled: bool,
    icon: Icon,
    active: bool,
    tooltip: &str,
) -> egui::Response {
    ui.add_enabled_ui(enabled, |ui| icon_button(ui, icon, active, tooltip))
        .inner
}

pub fn icon_text_button(
    ui: &mut egui::Ui,
    icon: Icon,
    label: &str,
    active: bool,
    tooltip: &str,
) -> egui::Response {
    let p = theme::palette_for_ui(ui);
    let (fill, stroke, text_col) = if active {
        (p.bg_active, Stroke::new(1.0, p.accent), p.text_primary)
    } else {
        (p.bg_elevated, Stroke::new(1.0, p.border_subtle), p.text_primary)
    };
    let (family, ch) = glyph(icon);
    let mut job = egui::text::LayoutJob::default();
    job.append(
        &ch.to_string(),
        0.0,
        egui::TextFormat {
            font_id: FontId::new(12.5, FontFamily::Name(family.into())),
            color: text_col,
            ..Default::default()
        },
    );
    if !label.is_empty() {
        job.append(
            &format!(" {label}"),
            0.0,
            egui::TextFormat {
                font_id: FontId::proportional(11.5),
                color: text_col,
                ..Default::default()
            },
        );
    }
    let resp = ui.add(
        egui::Button::new(job)
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(5)),
    );
    if tooltip.is_empty() {
        resp
    } else {
        resp.on_hover_text(tooltip)
    }
}

fn icon_button_sized(
    ui: &mut egui::Ui,
    icon: Icon,
    active: bool,
    tooltip: &str,
    size: Vec2,
    glyph_px: f32,
) -> egui::Response {
    let p = theme::palette_for_ui(ui);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let enabled = ui.is_enabled();
    let hovered = enabled && resp.hovered();

    let (fill, stroke, fg) = if !enabled {
        (
            Color32::TRANSPARENT,
            Stroke::NONE,
            p.text_muted.gamma_multiply(0.45),
        )
    } else if active {
        (p.bg_active, Stroke::new(1.0, p.accent), p.text_primary)
    } else if hovered {
        (p.bg_hover, Stroke::new(1.0, p.border_strong), p.text_primary)
    } else {
        (Color32::TRANSPARENT, Stroke::NONE, p.text_muted)
    };

    if fill != Color32::TRANSPARENT || stroke != Stroke::NONE {
        ui.painter().rect(
            rect,
            CornerRadius::same(5),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );
    }

    let (family, ch) = glyph(icon);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        ch,
        FontId::new(glyph_px, FontFamily::Name(family.into())),
        fg,
    );

    if tooltip.is_empty() {
        resp
    } else {
        resp.on_hover_text(tooltip)
    }
}
