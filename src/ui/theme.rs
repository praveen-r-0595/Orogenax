use eframe::egui::{self, Color32, CornerRadius, Margin, Stroke, Vec2};
use egui_snarl::ui::{BackgroundPattern, Grid, SnarlStyle};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
}

impl ThemeMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::Dark => Self::Light,
            Self::Light => Self::Dark,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Dark => "Dark",
            Self::Light => "Light",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StudioPalette {
    pub bg_chrome: Color32,
    pub bg_menu: Color32,
    pub bg_base: Color32,
    pub bg_canvas: Color32,
    pub bg_surface: Color32,
    pub bg_card: Color32,
    pub bg_elevated: Color32,
    pub bg_track: Color32,
    pub bg_hover: Color32,
    pub bg_active: Color32,
    pub border_subtle: Color32,
    pub border_strong: Color32,
    pub accent: Color32,
    pub accent_primary: Color32,
    pub text_on_primary: Color32,
    pub selection_fill: Color32,
    pub accent_fill: Color32,
    pub grid_line: Color32,
    pub text_primary: Color32,
    pub text_muted: Color32,
    pub danger_hover: Color32,
}

pub const DARK_PALETTE: StudioPalette = StudioPalette {
    bg_chrome: Color32::from_rgb(14, 14, 14),
    bg_menu: Color32::from_rgb(22, 22, 22),
    bg_base: Color32::from_rgb(18, 18, 18),
    bg_canvas: Color32::from_rgb(15, 15, 15),
    bg_surface: Color32::from_rgb(26, 26, 26),
    bg_card: Color32::from_rgb(33, 33, 33),
    bg_elevated: Color32::from_rgb(42, 42, 42),
    bg_track: Color32::from_rgb(58, 58, 58),
    bg_hover: Color32::from_rgb(72, 72, 72),
    bg_active: Color32::from_rgb(92, 92, 92),
    border_subtle: Color32::from_rgb(48, 48, 48),
    border_strong: Color32::from_rgb(86, 86, 86),
    accent: Color32::from_rgb(224, 224, 224),
    accent_primary: Color32::from_rgb(236, 236, 236),
    text_on_primary: Color32::from_rgb(16, 16, 16),
    selection_fill: Color32::from_rgb(120, 120, 120),
    accent_fill: Color32::from_rgba_premultiplied(28, 28, 28, 28),
    grid_line: Color32::from_rgb(30, 30, 30),
    text_primary: Color32::from_rgb(235, 235, 235),
    text_muted: Color32::from_rgb(150, 150, 150),
    danger_hover: Color32::from_rgb(196, 43, 28),
};

pub const LIGHT_PALETTE: StudioPalette = StudioPalette {
    bg_chrome: Color32::from_rgb(228, 228, 228),
    bg_menu: Color32::from_rgb(238, 238, 238),
    bg_base: Color32::from_rgb(232, 232, 232),
    bg_canvas: Color32::from_rgb(240, 240, 240),
    bg_surface: Color32::from_rgb(247, 247, 247),
    bg_card: Color32::from_rgb(255, 255, 255),
    bg_elevated: Color32::from_rgb(239, 239, 239),
    bg_track: Color32::from_rgb(206, 206, 206),
    bg_hover: Color32::from_rgb(218, 218, 218),
    bg_active: Color32::from_rgb(194, 194, 194),
    border_subtle: Color32::from_rgb(210, 210, 210),
    border_strong: Color32::from_rgb(142, 142, 142),
    accent: Color32::from_rgb(38, 38, 38),
    accent_primary: Color32::from_rgb(28, 28, 28),
    text_on_primary: Color32::from_rgb(255, 255, 255),
    selection_fill: Color32::from_rgb(90, 90, 90),
    accent_fill: Color32::from_rgba_premultiplied(0, 0, 0, 22),
    grid_line: Color32::from_rgb(220, 220, 220),
    text_primary: Color32::from_rgb(24, 24, 24),
    text_muted: Color32::from_rgb(104, 104, 104),
    danger_hover: Color32::from_rgb(196, 43, 28),
};

pub fn palette(mode: ThemeMode) -> StudioPalette {
    match mode {
        ThemeMode::Dark => DARK_PALETTE,
        ThemeMode::Light => LIGHT_PALETTE,
    }
}

pub fn palette_for_ui(ui: &egui::Ui) -> StudioPalette {
    if ui.visuals().dark_mode {
        DARK_PALETTE
    } else {
        LIGHT_PALETTE
    }
}

pub fn apply_modern_theme(ctx: &egui::Context) {
    apply_theme(ctx, ThemeMode::Dark);
}

pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) {
    let p = palette(mode);
    let mut visuals = match mode {
        ThemeMode::Dark => egui::Visuals::dark(),
        ThemeMode::Light => egui::Visuals::light(),
    };
    visuals.dark_mode = mode == ThemeMode::Dark;
    visuals.panel_fill = p.bg_surface;
    visuals.window_fill = p.bg_surface;
    visuals.extreme_bg_color = p.bg_canvas;
    visuals.faint_bg_color = p.bg_elevated;

    visuals.selection.bg_fill = p.selection_fill;
    visuals.selection.stroke = Stroke::new(1.2, Color32::WHITE);
    visuals.slider_trailing_fill = true;
    visuals.handle_shape = egui::style::HandleShape::Circle;

    visuals.window_stroke = Stroke::new(1.0, p.border_subtle);
    visuals.window_corner_radius = CornerRadius::same(8);
    visuals.menu_corner_radius = CornerRadius::same(8);

    let cr = CornerRadius::same(6);
    visuals.widgets.noninteractive.bg_fill = p.bg_surface;
    visuals.widgets.noninteractive.weak_bg_fill = p.bg_elevated;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.border_subtle);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.noninteractive.corner_radius = cr;

    visuals.widgets.inactive.bg_fill = p.bg_track;
    visuals.widgets.inactive.weak_bg_fill = p.bg_elevated;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border_strong);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.2, p.text_primary);
    visuals.widgets.inactive.corner_radius = cr;

    visuals.widgets.hovered.bg_fill = p.bg_hover;
    visuals.widgets.hovered.weak_bg_fill = p.bg_hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.3, p.text_primary);
    visuals.widgets.hovered.corner_radius = cr;

    visuals.widgets.active.bg_fill = p.bg_active;
    visuals.widgets.active.weak_bg_fill = p.bg_active;
    visuals.widgets.active.bg_stroke = Stroke::new(1.2, p.accent);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5, p.text_primary);
    visuals.widgets.active.corner_radius = cr;

    visuals.widgets.open.bg_fill = p.bg_elevated;
    visuals.widgets.open.weak_bg_fill = p.bg_elevated;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, p.border_strong);
    visuals.widgets.open.fg_stroke = Stroke::new(1.2, p.text_primary);
    visuals.widgets.open.corner_radius = cr;

    let egui_theme = match mode {
        ThemeMode::Dark => egui::Theme::Dark,
        ThemeMode::Light => egui::Theme::Light,
    };
    ctx.set_theme(egui_theme);
    ctx.set_visuals_of(egui_theme, visuals);

    ctx.style_mut_of(egui_theme, |style| {
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(10.0, 5.0);
        style.spacing.window_margin = Margin::same(10);
        style.spacing.interact_size.y = 24.0;
        style.spacing.slider_rail_height = 6.0;
        style.spacing.slider_width = 135.0;
    });
}

pub fn dock_style(egui_style: &egui::Style, mode: ThemeMode) -> egui_dock::Style {
    let p = palette(mode);
    let mut style = egui_dock::Style::from_egui(egui_style);
    style.dock_area_padding = Some(Margin::same(4));
    style.main_surface_border_stroke = Stroke::new(1.0, p.border_subtle);
    style.main_surface_border_rounding = CornerRadius::same(6);

    style.separator.width = 3.0;
    style.separator.extra_interact_width = 4.0;
    style.separator.color_idle = p.border_subtle;
    style.separator.color_hovered = p.accent;
    style.separator.color_dragged = p.accent;

    style.tab_bar.bg_fill = p.bg_base;
    style.tab_bar.height = 28.0;
    style.tab_bar.inner_margin = Margin::symmetric(6, 3);
    style.tab_bar.hline_color = p.border_subtle;
    style.tab_bar.corner_radius = CornerRadius::same(6);

    style.tab.spacing = 4.0;
    style.tab.hline_below_active_tab_name = true;
    style.tab.tab_body.bg_fill = p.bg_surface;
    style.tab.tab_body.stroke = Stroke::new(1.0, p.border_subtle);
    style.tab.tab_body.corner_radius = CornerRadius::same(6);
    style.tab.tab_body.inner_margin = Margin::same(6);

    let tab_cr = CornerRadius::same(5);
    style.tab.inactive.bg_fill = Color32::TRANSPARENT;
    style.tab.inactive.outline_color = Color32::TRANSPARENT;
    style.tab.inactive.text_color = p.text_muted;
    style.tab.inactive.corner_radius = tab_cr;

    style.tab.hovered.bg_fill = p.bg_elevated;
    style.tab.hovered.outline_color = p.border_subtle;
    style.tab.hovered.text_color = p.text_primary;
    style.tab.hovered.corner_radius = tab_cr;

    style.tab.active.bg_fill = p.bg_surface;
    style.tab.active.outline_color = p.border_subtle;
    style.tab.active.text_color = p.text_primary;
    style.tab.active.corner_radius = tab_cr;

    style.tab.focused = style.tab.active.clone();
    style.tab.focused.outline_color = p.accent;
    style.tab.active_with_kb_focus = style.tab.focused.clone();
    style.tab.focused_with_kb_focus = style.tab.focused.clone();
    style.tab.inactive_with_kb_focus = style.tab.inactive.clone();

    style.overlay.selection_color = p.accent_fill;
    style.overlay.selection_stroke_width = 1.5;
    style
}

pub fn snarl_style(mode: ThemeMode) -> SnarlStyle {
    let p = palette(mode);
    let mut style = SnarlStyle::new();
    style.wire_width = Some(2.4);
    style.pin_size = Some(8.0);
    style.bg_frame = Some(egui::Frame::NONE.fill(p.bg_canvas));
    style.node_frame = Some(
        egui::Frame::NONE
            .fill(p.bg_surface)
            .stroke(Stroke::new(1.0, p.border_subtle))
            .corner_radius(CornerRadius::same(7))
            .inner_margin(Margin::same(6)),
    );
    style.select_fill = Some(p.accent_fill);
    style.select_stoke = Some(Stroke::new(1.5, p.accent));
    style.bg_pattern = Some(BackgroundPattern::Grid(Grid {
        spacing: Vec2::new(32.0, 32.0),
        angle: 0.0,
    }));
    style.bg_pattern_stroke = Some(Stroke::new(1.0, p.grid_line));
    style
}

pub fn section_card<R>(
    ui: &mut egui::Ui,
    title: &str,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let p = palette_for_ui(ui);
    egui::Frame::new()
        .fill(p.bg_card)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(egui::RichText::new(title).strong().size(12.0).color(p.text_muted));
            ui.add_space(4.0);
            add_contents(ui)
        })
        .inner
}

pub fn pill_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let p = palette_for_ui(ui);
    let (fill, stroke, text_col) = if active {
        (p.accent_fill, Stroke::new(1.2, p.accent), p.text_primary)
    } else {
        (p.bg_elevated, Stroke::new(1.0, p.border_subtle), p.text_primary)
    };
    ui.add(
        egui::Button::new(egui::RichText::new(label).size(12.0).color(text_col))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(14)),
    )
}

pub fn primary_button(ui: &mut egui::Ui, label: &str) -> egui::Response {
    let p = palette_for_ui(ui);
    ui.add(
        egui::Button::new(egui::RichText::new(label).strong().color(p.text_on_primary))
            .fill(p.accent_primary)
            .stroke(Stroke::new(1.0, p.border_strong))
            .corner_radius(CornerRadius::same(6)),
    )
}
