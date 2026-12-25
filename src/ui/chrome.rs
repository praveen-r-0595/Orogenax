use eframe::egui::{
    self, pos2, Align, Color32, CornerRadius, Margin, ResizeDirection, Sense, Stroke, Vec2,
    ViewportCommand,
};

use crate::app::{LayoutPreset, StudioTab};
use crate::graph::presets::{PresetCategory, PresetKind};
use crate::ui::icons::{self, Icon};
use crate::ui::theme::{self, ThemeMode};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromeAction {
    OpenGraph,
    SaveGraph,
    LoadMacro,
    OpenExport,
    Exit,
    Undo,
    Redo,
    CopySelected,
    CutSelected,
    PasteNodes,
    DuplicateSelected,
    GroupSelected,
    DeleteSelected,
    QuickAddNode,
    OpenCommandPalette,
    SelectAllNodes,
    SnapToGrid,
    NewSheet,
    PinOutput,
    ClearCache,
    LoadPreset(PresetKind),
    OpenTemplates,
    SetTheme(ThemeMode),
    ToggleTab(StudioTab),
    DetachTab(StudioTab),
    RedockTab(StudioTab),
    RedockAllTabs,
    SetLayoutPreset(LayoutPreset),
    ResetLayout,
    SetUiScalePct(u16),
    ResetCamera,
    SetPreviewRes(u32),
    SetBuildRes(u32),
    CancelEval,
}

pub struct ChromeState<'a> {
    pub doc_title: &'a str,
    pub theme_mode: ThemeMode,
    pub active_preset: Option<PresetKind>,
    pub can_undo: bool,
    pub can_redo: bool,
    pub can_paste: bool,
    pub can_group: bool,
    pub node_count: usize,
    pub wire_count: usize,
    pub selected_count: usize,
    pub sheet_name: &'a str,
    pub inspected_label: &'a str,
    pub preview_res: u32,
    pub build_res: u32,
    pub active_layout: LayoutPreset,
    pub ui_scale_pct: u16,
    pub eval_ms: f32,
    pub cache_bytes: u64,
    pub eval_progress: Option<(&'a str, f32)>,
    pub status_msg: Option<&'a str>,
    pub open_tabs: [bool; 7],
    pub detached_tabs: [bool; 7],
}

fn bar_divider(ui: &mut egui::Ui, color: Color32) {
    let (r, _) = ui.allocate_exact_size(Vec2::new(1.0, 16.0), Sense::hover());
    ui.painter()
        .vline(r.center().x, r.y_range(), Stroke::new(1.0, color));
}

fn draw_mountain_mark(painter: &egui::Painter, rect: egui::Rect, color: Color32) {
    let w = rect.width();
    let h = rect.height();
    let left = pos2(rect.left() + w * 0.08, rect.bottom() - h * 0.14);
    let peak_main = pos2(rect.left() + w * 0.42, rect.top() + h * 0.14);
    let mid_valley = pos2(rect.left() + w * 0.60, rect.bottom() - h * 0.42);
    let peak_sub = pos2(rect.left() + w * 0.74, rect.top() + h * 0.34);
    let right = pos2(rect.right() - w * 0.08, rect.bottom() - h * 0.14);

    let stroke = Stroke::new(1.6, color);
    painter.line_segment([left, peak_main], stroke);
    painter.line_segment([peak_main, mid_valley], stroke);
    painter.line_segment([mid_valley, peak_sub], stroke);
    painter.line_segment([peak_sub, right], stroke);
    painter.line_segment([left, right], Stroke::new(1.1, color.gamma_multiply(0.7)));
}

#[derive(Clone, Copy)]
enum CaptionKind {
    Minimize,
    Maximize(bool),
    Close,
}

fn draw_caption_button(
    ui: &mut egui::Ui,
    kind: CaptionKind,
    p: &theme::StudioPalette,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(38.0, 32.0), Sense::click());
    let hovered = resp.hovered();

    let (bg, fg) = match kind {
        CaptionKind::Close if hovered => (p.danger_hover, Color32::WHITE),
        _ if hovered => (p.bg_hover, p.text_primary),
        _ => (Color32::TRANSPARENT, p.text_muted),
    };

    if bg != Color32::TRANSPARENT {
        ui.painter().rect_filled(rect, CornerRadius::ZERO, bg);
    }

    let c = rect.center();
    let stroke = Stroke::new(1.3, fg);
    match kind {
        CaptionKind::Minimize => {
            ui.painter()
                .line_segment([pos2(c.x - 5.0, c.y + 0.5), pos2(c.x + 5.0, c.y + 0.5)], stroke);
        }
        CaptionKind::Maximize(true) => {
            let back = egui::Rect::from_center_size(pos2(c.x + 1.5, c.y - 1.5), Vec2::splat(7.5));
            let front = egui::Rect::from_center_size(pos2(c.x - 1.5, c.y + 1.5), Vec2::splat(7.5));
            ui.painter()
                .rect_stroke(back, CornerRadius::ZERO, stroke, egui::StrokeKind::Middle);
            ui.painter().rect_filled(front, CornerRadius::ZERO, if hovered { bg } else { p.bg_chrome });
            ui.painter()
                .rect_stroke(front, CornerRadius::ZERO, stroke, egui::StrokeKind::Middle);
        }
        CaptionKind::Maximize(false) => {
            let box_rect = egui::Rect::from_center_size(c, Vec2::splat(9.0));
            ui.painter()
                .rect_stroke(box_rect, CornerRadius::ZERO, stroke, egui::StrokeKind::Middle);
        }
        CaptionKind::Close => {
            ui.painter()
                .line_segment([pos2(c.x - 4.5, c.y - 4.5), pos2(c.x + 4.5, c.y + 4.5)], stroke);
            ui.painter()
                .line_segment([pos2(c.x + 4.5, c.y - 4.5), pos2(c.x - 4.5, c.y + 4.5)], stroke);
        }
    }

    resp
}

pub fn show_title_bar(
    ui: &mut egui::Ui,
    state: &ChromeState<'_>,
    actions: &mut Vec<ChromeAction>,
) -> egui::Response {
    icons::ensure_icon_fonts(ui.ctx());
    let p = theme::palette(state.theme_mode);
    let (is_max, is_fullscreen) = ui.ctx().input(|i| {
        let vp = i.viewport();
        (
            vp.maximized.unwrap_or(false),
            vp.fullscreen.unwrap_or(false),
        )
    });
    let is_expanded = is_max || is_fullscreen;

    let panel_resp = egui::Panel::top("matgen-title-bar")
        .exact_size(32.0)
        .frame(egui::Frame::NONE.fill(p.bg_chrome).inner_margin(Margin::ZERO))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            let bar_rect = ui.max_rect();

            ui.horizontal_centered(|ui| {
                ui.add_space(10.0);
                let (icon_rect, _) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::hover());
                if let Some(tex) = icons::brand_icon_texture(ui.ctx()) {
                    ui.painter().image(
                        tex.id(),
                        icon_rect,
                        egui::Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                        Color32::WHITE,
                    );
                } else {
                    draw_mountain_mark(ui.painter(), icon_rect, p.text_primary);
                }
                ui.add_space(7.0);
                ui.label(
                    egui::RichText::new("Orogenax")
                        .font(icons::semibold_font_id(12.5))
                        .color(p.text_primary),
                );
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(format!("— {}", state.doc_title))
                        .size(11.5)
                        .color(p.text_muted),
                );

                // Reserve exact right controls first by drawing right-to-left in remaining space
                let rem_w = ui.available_width();
                ui.allocate_ui_with_layout(
                    Vec2::new(rem_w.max(0.0), 32.0),
                    egui::Layout::right_to_left(Align::Center),
                    |ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        if draw_caption_button(ui, CaptionKind::Close, &p)
                            .on_hover_text("Close")
                            .clicked()
                        {
                            ui.ctx().send_viewport_cmd(ViewportCommand::Close);
                        }
                        if draw_caption_button(ui, CaptionKind::Maximize(is_expanded), &p)
                            .on_hover_text(if is_fullscreen {
                                "Exit Fullscreen (F11)"
                            } else if is_max {
                                "Restore"
                            } else {
                                "Maximize"
                            })
                            .clicked()
                        {
                            if is_fullscreen {
                                ui.ctx().send_viewport_cmd(ViewportCommand::Fullscreen(false));
                            } else {
                                ui.ctx().send_viewport_cmd(ViewportCommand::Maximized(!is_max));
                            }
                        }
                        if draw_caption_button(ui, CaptionKind::Minimize, &p)
                            .on_hover_text("Minimize")
                            .clicked()
                        {
                            ui.ctx().send_viewport_cmd(ViewportCommand::Minimized(true));
                        }

                        ui.add_space(6.0);
                        let detached_count = state.detached_tabs.iter().filter(|&&d| d).count();
                        if detached_count > 0 {
                            let label = if detached_count == 1 {
                                "1 Window".to_string()
                            } else {
                                format!("{detached_count} Windows")
                            };
                            if icons::icon_text_button(
                                ui,
                                Icon::ArrowDownLeft,
                                &label,
                                false,
                                "Dock all detached windows back into main window",
                            )
                            .clicked()
                            {
                                actions.push(ChromeAction::RedockAllTabs);
                            }
                            ui.add_space(4.0);
                        }
                        let (theme_icon, tip) = match state.theme_mode {
                            ThemeMode::Dark => (Icon::Sun, "Switch to Light Theme"),
                            ThemeMode::Light => (Icon::Moon, "Switch to Dark Theme"),
                        };
                        if icons::icon_button(ui, theme_icon, false, tip).clicked() {
                            actions.push(ChromeAction::SetTheme(state.theme_mode.toggle()));
                        }

                        // Remaining drag area between app title and controls
                        let drag_w = ui.available_width().max(0.0);
                        let (_drag_rect, drag_resp) =
                            ui.allocate_exact_size(Vec2::new(drag_w, 32.0), Sense::click_and_drag());
                        if drag_resp.drag_started_by(egui::PointerButton::Primary) {
                            ui.ctx().send_viewport_cmd(ViewportCommand::StartDrag);
                        }
                        if drag_resp.double_clicked() {
                            if is_fullscreen {
                                ui.ctx().send_viewport_cmd(ViewportCommand::Fullscreen(false));
                            } else {
                                ui.ctx().send_viewport_cmd(ViewportCommand::Maximized(!is_max));
                            }
                        }
                    },
                );
            });

            ui.painter().hline(
                bar_rect.x_range(),
                bar_rect.bottom(),
                Stroke::new(1.0, p.border_subtle),
            );
        });

    panel_resp.response
}

pub fn show_menu_bar(
    ui: &mut egui::Ui,
    state: &ChromeState<'_>,
    actions: &mut Vec<ChromeAction>,
) -> egui::Response {
    icons::ensure_icon_fonts(ui.ctx());
    let p = theme::palette(state.theme_mode);
    let panel_resp = egui::Panel::top("matgen-menu-bar")
        .exact_size(28.0)
        .frame(
            egui::Frame::NONE
                .fill(p.bg_menu)
                .inner_margin(Margin::symmetric(12, 2)),
        )
        .show(ui, |ui| {
            let bar_rect = ui.max_rect();
            egui::MenuBar::new().ui(ui, |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.menu_button("File", |ui| {
                    if ui.button("Open Graph...  (Ctrl+O)").clicked() {
                        actions.push(ChromeAction::OpenGraph);
                        ui.close();
                    }
                    if ui.button("Save Graph...  (Ctrl+S)").clicked() {
                        actions.push(ChromeAction::SaveGraph);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Load Macro...").clicked() {
                        actions.push(ChromeAction::LoadMacro);
                        ui.close();
                    }
                    if ui.button("Export Game Pack...").clicked() {
                        actions.push(ChromeAction::OpenExport);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        actions.push(ChromeAction::Exit);
                        ui.close();
                    }
                });

                ui.menu_button("Edit", |ui| {
                    if ui
                        .add_enabled(state.can_undo, egui::Button::new("Undo  (Ctrl+Z)"))
                        .clicked()
                    {
                        actions.push(ChromeAction::Undo);
                        ui.close();
                    }
                    if ui
                        .add_enabled(state.can_redo, egui::Button::new("Redo  (Ctrl+Y)"))
                        .clicked()
                    {
                        actions.push(ChromeAction::Redo);
                        ui.close();
                    }
                    ui.separator();
                    if ui
                        .add_enabled(
                            state.selected_count > 0,
                            egui::Button::new("Copy  (Ctrl+C)"),
                        )
                        .clicked()
                    {
                        actions.push(ChromeAction::CopySelected);
                        ui.close();
                    }
                    if ui
                        .add_enabled(
                            state.selected_count > 0,
                            egui::Button::new("Cut  (Ctrl+X)"),
                        )
                        .clicked()
                    {
                        actions.push(ChromeAction::CutSelected);
                        ui.close();
                    }
                    if ui
                        .add_enabled(state.can_paste, egui::Button::new("Paste  (Ctrl+V)"))
                        .clicked()
                    {
                        actions.push(ChromeAction::PasteNodes);
                        ui.close();
                    }
                    if ui
                        .add_enabled(
                            state.selected_count > 0,
                            egui::Button::new("Duplicate  (Ctrl+D)"),
                        )
                        .clicked()
                    {
                        actions.push(ChromeAction::DuplicateSelected);
                        ui.close();
                    }
                    ui.separator();
                    if ui
                        .add_enabled(
                            state.can_group,
                            egui::Button::new("Group Selected  (Ctrl+G)"),
                        )
                        .clicked()
                    {
                        actions.push(ChromeAction::GroupSelected);
                        ui.close();
                    }
                    if ui
                        .add_enabled(
                            state.selected_count > 0,
                            egui::Button::new("Delete Selected  (Del)"),
                        )
                        .clicked()
                    {
                        actions.push(ChromeAction::DeleteSelected);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Command Palette...  (Ctrl+K)").clicked() {
                        actions.push(ChromeAction::OpenCommandPalette);
                        ui.close();
                    }
                });

                ui.menu_button("Graph", |ui| {
                    if ui.button("Quick Add Node  (Space)").clicked() {
                        actions.push(ChromeAction::QuickAddNode);
                        ui.close();
                    }
                    if ui.button("New Sheet").clicked() {
                        actions.push(ChromeAction::NewSheet);
                        ui.close();
                    }
                    if ui.button("Pin Output Node").clicked() {
                        actions.push(ChromeAction::PinOutput);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Select All Nodes  (Ctrl+A)").clicked() {
                        actions.push(ChromeAction::SelectAllNodes);
                        ui.close();
                    }
                    if ui.button("Snap Nodes to Grid").clicked() {
                        actions.push(ChromeAction::SnapToGrid);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Clear GPU Cache & Re-evaluate").clicked() {
                        actions.push(ChromeAction::ClearCache);
                        ui.close();
                    }
                });

                ui.menu_button("Presets", |ui| {
                    if ui.button(format!("Template Gallery...  ({})", PresetKind::all().len())).clicked() {
                        actions.push(ChromeAction::OpenTemplates);
                        ui.close();
                    }
                    ui.separator();
                    for &cat in PresetCategory::ALL {
                        let items: Vec<&PresetKind> = PresetKind::all()
                            .iter()
                            .filter(|p| p.category() == cat)
                            .collect();
                        ui.menu_button(format!("{}  ({})", cat.label(), items.len()), |ui| {
                            for preset in items {
                                let active = state.active_preset == Some(*preset);
                                if ui
                                    .selectable_label(active, preset.label())
                                    .on_hover_text(preset.description())
                                    .clicked()
                                {
                                    actions.push(ChromeAction::LoadPreset(*preset));
                                    ui.close();
                                }
                            }
                        });
                    }
                });

                ui.menu_button("View", |ui| {
                    ui.label(
                        egui::RichText::new("THEME")
                            .font(icons::semibold_font_id(10.0))
                            .color(p.text_muted),
                    );
                    for mode in [ThemeMode::Dark, ThemeMode::Light] {
                        if ui
                            .radio(state.theme_mode == mode, format!("{} Mode", mode.label()))
                            .clicked()
                        {
                            actions.push(ChromeAction::SetTheme(mode));
                            ui.close();
                        }
                    }
                    ui.separator();
                    ui.label(
                        egui::RichText::new("PANELS")
                            .font(icons::semibold_font_id(10.0))
                            .color(p.text_muted),
                    );
                    for (idx, tab) in StudioTab::ALL.iter().enumerate() {
                        let mut open = state.open_tabs[idx];
                        if ui.checkbox(&mut open, tab.label()).changed() {
                            actions.push(ChromeAction::ToggleTab(*tab));
                        }
                    }
                    ui.separator();
                    let any_detached = state.detached_tabs.iter().any(|&d| d);
                    ui.menu_button("Undock to Window", |ui| {
                        for (idx, tab) in StudioTab::ALL.iter().enumerate() {
                            let mut detached = state.detached_tabs[idx];
                            if ui.checkbox(&mut detached, tab.label()).changed() {
                                if detached {
                                    actions.push(ChromeAction::DetachTab(*tab));
                                } else {
                                    actions.push(ChromeAction::RedockTab(*tab));
                                }
                            }
                        }
                        ui.separator();
                        if ui
                            .add_enabled(any_detached, egui::Button::new("Dock All Windows Back"))
                            .clicked()
                        {
                            actions.push(ChromeAction::RedockAllTabs);
                            ui.close();
                        }
                    });
                    ui.separator();
                    ui.menu_button("Layout Presets", |ui| {
                        for &preset in LayoutPreset::ALL {
                            if ui
                                .radio(state.active_layout == preset, preset.label())
                                .clicked()
                            {
                                actions.push(ChromeAction::SetLayoutPreset(preset));
                                ui.close();
                            }
                        }
                    });
                    if ui.button("Reset Studio Layout").clicked() {
                        actions.push(ChromeAction::ResetLayout);
                        ui.close();
                    }
                    if ui.button("Reset 3D Camera  (F)").clicked() {
                        actions.push(ChromeAction::ResetCamera);
                        ui.close();
                    }
                    ui.separator();
                    let is_fs = ui
                        .ctx()
                        .input(|i| i.viewport().fullscreen.unwrap_or(false));
                    let fs_label = if is_fs {
                        "Exit Fullscreen  (F11)"
                    } else {
                        "Fullscreen  (F11)"
                    };
                    if ui.button(fs_label).clicked() {
                        ui.ctx().send_viewport_cmd(ViewportCommand::Fullscreen(!is_fs));
                        ui.close();
                    }
                });

                ui.menu_button("Tools", |ui| {
                    ui.menu_button(format!("UI Scaling ({}%)", state.ui_scale_pct), |ui| {
                        let stops: [u16; 9] = [75, 85, 90, 100, 110, 125, 150, 175, 200];
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if ui.button(" - ").on_hover_text("Decrease UI Scale (Ctrl+-)").clicked() {
                                let prev = stops
                                    .iter()
                                    .copied()
                                    .rev()
                                    .find(|&s| s < state.ui_scale_pct)
                                    .unwrap_or(75);
                                actions.push(ChromeAction::SetUiScalePct(prev));
                            }
                            if ui.button("100%").on_hover_text("Reset UI Scale (Ctrl+0)").clicked() {
                                actions.push(ChromeAction::SetUiScalePct(100));
                            }
                            if ui.button(" + ").on_hover_text("Increase UI Scale (Ctrl+=)").clicked() {
                                let next = stops
                                    .iter()
                                    .copied()
                                    .find(|&s| s > state.ui_scale_pct)
                                    .unwrap_or(200);
                                actions.push(ChromeAction::SetUiScalePct(next));
                            }
                        });
                        ui.add_space(2.0);
                        let mut pct = state.ui_scale_pct;
                        if ui
                            .add(egui::Slider::new(&mut pct, 75..=200).suffix("%"))
                            .changed()
                        {
                            actions.push(ChromeAction::SetUiScalePct(pct));
                        }
                        ui.separator();
                        for &stop in &stops {
                            let label = if stop == 100 {
                                "100% (Default)".to_string()
                            } else {
                                format!("{stop}%")
                            };
                            if ui.radio(state.ui_scale_pct == stop, label).clicked() {
                                actions.push(ChromeAction::SetUiScalePct(stop));
                                ui.close();
                            }
                        }
                    });
                    ui.separator();
                    if ui.button("Command Palette...  (Ctrl+K)").clicked() {
                        actions.push(ChromeAction::OpenCommandPalette);
                        ui.close();
                    }
                    if ui.button("Template Gallery...").clicked() {
                        actions.push(ChromeAction::OpenTemplates);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Clear GPU Cache & Re-evaluate").clicked() {
                        actions.push(ChromeAction::ClearCache);
                        ui.close();
                    }
                    if ui.button("Reset 3D Camera  (F)").clicked() {
                        actions.push(ChromeAction::ResetCamera);
                        ui.close();
                    }
                    ui.separator();
                    let is_fs = ui
                        .ctx()
                        .input(|i| i.viewport().fullscreen.unwrap_or(false));
                    let fs_label = if is_fs {
                        "Exit Fullscreen  (F11)"
                    } else {
                        "Fullscreen  (F11)"
                    };
                    if ui.button(fs_label).clicked() {
                        ui.ctx().send_viewport_cmd(ViewportCommand::Fullscreen(!is_fs));
                        ui.close();
                    }
                });

                ui.menu_button("Build", |ui| {
                    ui.menu_button(
                        format!("Preview ({})", icons::res_short_label(state.preview_res)),
                        |ui| {
                            for res in [256u32, 512, 1024, 2048, 4096] {
                                let label = format!("{res} x {res} ({})", icons::res_short_label(res));
                                if ui.radio(state.preview_res == res, label).clicked() {
                                    actions.push(ChromeAction::SetPreviewRes(res));
                                    ui.close();
                                }
                            }
                        },
                    );
                    ui.menu_button(
                        format!("Build ({})", icons::res_short_label(state.build_res)),
                        |ui| {
                            for res in [512u32, 1024, 2048, 4096, 8192] {
                                let label = format!("{res} x {res} ({})", icons::res_short_label(res));
                                if ui.radio(state.build_res == res, label).clicked() {
                                    actions.push(ChromeAction::SetBuildRes(res));
                                    ui.close();
                                }
                            }
                        },
                    );
                    ui.separator();
                    if ui.button("Export Game Pack...").clicked() {
                        actions.push(ChromeAction::OpenExport);
                        ui.close();
                    }
                });

                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let (dl_fam, dl_ch) = icons::glyph(Icon::Download);
                    let mut exp_job = egui::text::LayoutJob::default();
                    exp_job.append(
                        &dl_ch.to_string(),
                        0.0,
                        egui::TextFormat {
                            font_id: egui::FontId::new(12.0, egui::FontFamily::Name(dl_fam.into())),
                            color: p.text_primary,
                            ..Default::default()
                        },
                    );
                    exp_job.append(
                        " Export",
                        0.0,
                        egui::TextFormat {
                            font_id: egui::FontId::proportional(11.5),
                            color: p.text_primary,
                            ..Default::default()
                        },
                    );
                    if ui
                        .add(
                            egui::Button::new(exp_job)
                                .fill(p.bg_elevated)
                                .stroke(Stroke::new(1.0, p.border_strong))
                                .corner_radius(CornerRadius::same(5)),
                        )
                        .on_hover_text("Export Game Pack")
                        .clicked()
                    {
                        actions.push(ChromeAction::OpenExport);
                    }

                    ui.add_space(3.0);
                    bar_divider(ui, p.border_subtle);
                    ui.add_space(3.0);

                    let mut build_res = state.build_res;
                    egui::ComboBox::from_id_salt("menu-build-res")
                        .width(48.0)
                        .selected_text(icons::res_short_label(build_res))
                        .show_ui(ui, |ui| {
                            for res in [512u32, 1024, 2048, 4096, 8192] {
                                if ui
                                    .selectable_value(
                                        &mut build_res,
                                        res,
                                        icons::res_short_label(res),
                                    )
                                    .changed()
                                {
                                    actions.push(ChromeAction::SetBuildRes(res));
                                }
                            }
                        })
                        .response
                        .on_hover_text("Bake / Export Resolution (up to 8K)");
                    ui.label(icons::rich(Icon::Cpu, 12.5, p.text_muted))
                        .on_hover_text("Build Resolution");

                    let mut prev_res = state.preview_res;
                    egui::ComboBox::from_id_salt("menu-preview-res")
                        .width(48.0)
                        .selected_text(icons::res_short_label(prev_res))
                        .show_ui(ui, |ui| {
                            for res in [256u32, 512, 1024, 2048, 4096] {
                                if ui
                                    .selectable_value(
                                        &mut prev_res,
                                        res,
                                        icons::res_short_label(res),
                                    )
                                    .changed()
                                {
                                    actions.push(ChromeAction::SetPreviewRes(res));
                                }
                            }
                        })
                        .response
                        .on_hover_text("Viewport Preview Resolution (up to 4K)");
                    ui.label(icons::rich(Icon::Eye, 12.5, p.text_muted))
                        .on_hover_text("Preview Resolution");

                    ui.add_space(3.0);
                    bar_divider(ui, p.border_subtle);
                    ui.add_space(3.0);

                    let mut layout = state.active_layout;
                    egui::ComboBox::from_id_salt("menu-layout-preset")
                        .width(102.0)
                        .selected_text(layout.short_label())
                        .show_ui(ui, |ui| {
                            for &preset in LayoutPreset::ALL {
                                if ui
                                    .selectable_value(&mut layout, preset, preset.label())
                                    .changed()
                                {
                                    actions.push(ChromeAction::SetLayoutPreset(preset));
                                }
                            }
                            ui.separator();
                            if ui.button("Reset Default Layout").clicked() {
                                actions.push(ChromeAction::ResetLayout);
                                ui.close();
                            }
                        })
                        .response
                        .on_hover_text("Workspace Layout Preset");
                    ui.label(icons::rich(Icon::LayoutGrid, 12.5, p.text_muted))
                        .on_hover_text("Workspace Layout");

                    ui.add_space(3.0);
                    bar_divider(ui, p.border_subtle);
                    ui.add_space(3.0);

                    if icons::icon_button_enabled(ui, state.can_redo, Icon::Redo, false, "Redo (Ctrl+Y)")
                        .clicked()
                    {
                        actions.push(ChromeAction::Redo);
                    }
                    if icons::icon_button_enabled(ui, state.can_undo, Icon::Undo, false, "Undo (Ctrl+Z)")
                        .clicked()
                    {
                        actions.push(ChromeAction::Undo);
                    }
                });
            });

            ui.painter().hline(
                bar_rect.x_range(),
                bar_rect.bottom(),
                Stroke::new(1.0, p.border_subtle),
            );
        });

    panel_resp.response
}

pub fn show_status_bar(
    ui: &mut egui::Ui,
    state: &ChromeState<'_>,
    actions: &mut Vec<ChromeAction>,
) -> egui::Response {
    icons::ensure_icon_fonts(ui.ctx());
    let p = theme::palette(state.theme_mode);
    let panel_resp = egui::Panel::bottom("matgen-status-bar")
        .exact_size(24.0)
        .frame(
            egui::Frame::NONE
                .fill(p.bg_chrome)
                .inner_margin(Margin::symmetric(12, 0)),
        )
        .show(ui, |ui| {
            let bar_rect = ui.max_rect();
            ui.painter().hline(
                bar_rect.x_range(),
                bar_rect.top(),
                Stroke::new(1.0, p.border_subtle),
            );

            ui.horizontal_centered(|ui| {
                let status_text = state.status_msg.unwrap_or("Ready");
                ui.label(
                    egui::RichText::new(status_text)
                        .size(10.5)
                        .color(p.text_primary),
                );
                if let Some((node_name, pct)) = state.eval_progress {
                    ui.separator();
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(node_name)
                                .size(10.5)
                                .color(p.text_primary),
                        )
                        .truncate(),
                    );
                    let track_size = Vec2::new(116.0, 6.0);
                    let (track_rect, _) = ui.allocate_exact_size(track_size, Sense::hover());
                    let painter = ui.painter();
                    let radius = CornerRadius::same(3);
                    painter.rect_filled(track_rect, radius, p.bg_track);
                    painter.rect_stroke(
                        track_rect,
                        radius,
                        Stroke::new(1.0, p.border_subtle),
                        egui::StrokeKind::Inside,
                    );
                    let t = ui.ctx().input(|i| i.time);
                    if pct >= 0.0 {
                        let frac = pct.clamp(0.0, 1.0);
                        let fill_w = (track_rect.width() * frac).max(if frac > 0.0 { 3.0 } else { 0.0 });
                        let fill_rect = egui::Rect::from_min_size(
                            track_rect.min,
                            Vec2::new(fill_w, track_rect.height()),
                        );
                        painter.rect_filled(fill_rect, radius, p.accent);
                        // Subtle animated sheen sweeping along the active bar while running.
                        if frac > 0.02 && frac < 0.999 {
                            let sheen_w = 24.0_f32.min(fill_w);
                            let travel = (fill_w + sheen_w).max(1.0);
                            let sx = fill_rect.left() - sheen_w + ((t * 90.0) as f32 % travel);
                            let sheen_rect = egui::Rect::from_min_size(
                                pos2(sx, fill_rect.top()),
                                Vec2::new(sheen_w, fill_rect.height()),
                            )
                            .intersect(fill_rect);
                            if sheen_rect.width() > 1.0 {
                                painter.rect_filled(
                                    sheen_rect,
                                    radius,
                                    Color32::from_white_alpha(64),
                                );
                            }
                        }
                        ui.label(
                            egui::RichText::new(format!("{:>3.0}%", (frac * 100.0).clamp(0.0, 100.0)))
                                .monospace()
                                .size(10.5)
                                .color(p.text_muted),
                        );
                    } else {
                        // Indeterminate sliding capsule.
                        let seg_w = track_rect.width() * 0.32;
                        let travel = track_rect.width() + seg_w;
                        let sx = track_rect.left() - seg_w + ((t * 110.0) as f32 % travel);
                        let seg_rect = egui::Rect::from_min_size(
                            pos2(sx, track_rect.top()),
                            Vec2::new(seg_w, track_rect.height()),
                        )
                        .intersect(track_rect);
                        if seg_rect.width() > 1.0 {
                            painter.rect_filled(seg_rect, radius, p.accent);
                        }
                    }
                    if icons::small_icon_button(ui, Icon::X, false, "Cancel Evaluation").clicked() {
                        actions.push(ChromeAction::CancelEval);
                    }
                }
                ui.separator();
                ui.label(
                    egui::RichText::new(state.sheet_name)
                        .size(10.5)
                        .color(p.text_muted),
                )
                .on_hover_text("Active Graph Sheet");

                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    ui.label(
                        egui::RichText::new(format!(
                            "{:.0}MB",
                            state.cache_bytes as f64 / (1024.0 * 1024.0)
                        ))
                        .monospace()
                        .size(10.5)
                        .color(p.text_muted),
                    )
                    .on_hover_text("GPU Cache Usage");
                    ui.label(icons::rich(Icon::HardDrive, 11.5, p.text_muted));

                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!("{:.1}ms", state.eval_ms))
                            .monospace()
                            .size(10.5)
                            .color(p.text_primary),
                    )
                    .on_hover_text("Last Evaluation Time");
                    ui.label(icons::rich(Icon::Zap, 11.5, p.text_muted));

                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "{}/{}",
                            icons::res_short_label(state.preview_res),
                            icons::res_short_label(state.build_res)
                        ))
                        .monospace()
                        .size(10.5)
                        .color(p.text_muted),
                    )
                    .on_hover_text("Preview / Build Resolution");
                    ui.label(icons::rich(Icon::Monitor, 11.5, p.text_muted));

                    ui.separator();
                    ui.label(
                        egui::RichText::new(state.inspected_label)
                            .monospace()
                            .size(10.5)
                            .color(p.text_muted),
                    )
                    .on_hover_text("Inspected Node Output");
                    ui.label(icons::rich(Icon::Pin, 11.5, p.text_muted));

                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "{}·{} ({})",
                            state.node_count, state.wire_count, state.selected_count
                        ))
                        .size(10.5)
                        .color(p.text_muted),
                    )
                    .on_hover_text("Nodes · Wires · Selected");
                    ui.label(icons::rich(Icon::Layers, 11.5, p.text_muted));
                });
            });
        });

    panel_resp.response
}

pub fn handle_window_resize_and_border(ctx: &egui::Context, mode: ThemeMode) {
    let p = theme::palette(mode);
    let is_expanded = ctx.input(|i| {
        let vp = i.viewport();
        vp.maximized.unwrap_or(false) || vp.fullscreen.unwrap_or(false)
    });
    if is_expanded {
        return;
    }

    let rect = ctx.content_rect();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::unique("matgen-window-border"),
    ));
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(1.0, p.border_subtle),
        egui::StrokeKind::Inside,
    );

    let Some(pos) = ctx.input(|i| i.pointer.latest_pos()) else {
        return;
    };
    let edge = 5.0;
    let left = pos.x <= rect.left() + edge;
    let right = pos.x >= rect.right() - edge;
    let top = pos.y <= rect.top() + 3.5;
    let bottom = pos.y >= rect.bottom() - edge;

    let dir = match (left, right, top, bottom) {
        (true, _, true, _) => Some((ResizeDirection::NorthWest, egui::CursorIcon::ResizeNwSe)),
        (_, true, true, _) => Some((ResizeDirection::NorthEast, egui::CursorIcon::ResizeNeSw)),
        (true, _, _, true) => Some((ResizeDirection::SouthWest, egui::CursorIcon::ResizeNeSw)),
        (_, true, _, true) => Some((ResizeDirection::SouthEast, egui::CursorIcon::ResizeNwSe)),
        (true, _, _, _) => Some((ResizeDirection::West, egui::CursorIcon::ResizeHorizontal)),
        (_, true, _, _) => Some((ResizeDirection::East, egui::CursorIcon::ResizeHorizontal)),
        (_, _, true, _) => Some((ResizeDirection::North, egui::CursorIcon::ResizeVertical)),
        (_, _, _, true) => Some((ResizeDirection::South, egui::CursorIcon::ResizeVertical)),
        _ => None,
    };

    if let Some((resize_dir, icon)) = dir {
        ctx.set_cursor_icon(icon);
        if ctx.input(|i| i.pointer.primary_pressed()) {
            ctx.send_viewport_cmd(ViewportCommand::BeginResize(resize_dir));
        }
    }
}
