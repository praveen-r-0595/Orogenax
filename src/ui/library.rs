use std::collections::HashSet;

use eframe::egui::{self, Color32, CornerRadius, Sense, Stroke, Vec2};

use crate::graph::node::{NodeCatalogEntry, NodeCategory, TerrainNode};
use crate::ui::icons::{self, Icon};
use crate::ui::theme;

#[derive(Default)]
pub struct NodeLibraryState {
    pub query: String,
    pub category_filter: Option<NodeCategory>,
    pub collapsed_categories: HashSet<NodeCategory>,
    pub show_materials_tab: bool,
    pub show_macros_tab: bool,
}

fn draw_catalog_entry_row(
    ui: &mut egui::Ui,
    p: &theme::StudioPalette,
    entry: &NodeCatalogEntry,
) -> bool {
    let row_w = ui.available_width().max(60.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(row_w, 26.0), Sense::click());
    let hovered = resp.hovered();
    if hovered {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(4), p.bg_elevated);
    }

    let cat_icon = icons::category_icon(entry.category);
    let (fam, ch) = icons::glyph(cat_icon);
    let painter = ui.painter_at(rect);
    painter.text(
        egui::pos2(rect.left() + 14.0, rect.center().y),
        egui::Align2::CENTER_CENTER,
        ch,
        egui::FontId::new(11.5, egui::FontFamily::Name(fam.into())),
        entry.category.header_color(),
    );
    painter.text(
        egui::pos2(rect.left() + 29.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        entry.name,
        egui::FontId::proportional(11.5),
        if hovered { Color32::WHITE } else { p.text_primary },
    );
    painter.text(
        egui::pos2(rect.right() - 8.0, rect.center().y),
        egui::Align2::RIGHT_CENTER,
        entry.shortcode,
        egui::FontId::monospace(10.0),
        p.text_muted.gamma_multiply(if hovered { 0.95 } else { 0.72 }),
    );

    resp.on_hover_ui(|ui| {
        ui.set_max_width(250.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            ui.label(icons::rich(cat_icon, 12.0, entry.category.header_color()));
            ui.label(
                egui::RichText::new(entry.name)
                    .font(icons::semibold_font_id(11.5))
                    .color(p.text_primary),
            );
            ui.label(
                egui::RichText::new(format!("[{}]", entry.shortcode))
                    .monospace()
                    .size(10.0)
                    .color(p.text_muted),
            );
        });
        ui.label(
            egui::RichText::new(entry.category.label())
                .size(10.0)
                .color(entry.category.header_color()),
        );
        ui.add_space(2.0);
        ui.label(
            egui::RichText::new(entry.description)
                .size(11.0)
                .color(p.text_muted),
        );
    })
    .clicked()
}

pub fn show_node_library(
    ui: &mut egui::Ui,
    state: &mut NodeLibraryState,
) -> Option<NodeCatalogEntry> {
    icons::ensure_icon_fonts(ui.ctx());
    let p = theme::palette_for_ui(ui);
    let mut clicked = None;

    egui::Frame::NONE
        .fill(p.bg_base)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(icons::rich(Icon::Search, 12.5, p.text_muted));
                let has_query = !state.query.is_empty();
                let w = if has_query {
                    (ui.available_width() - 22.0).max(40.0)
                } else {
                    f32::INFINITY
                };
                ui.add(
                    egui::TextEdit::singleline(&mut state.query)
                        .frame(egui::Frame::NONE)
                        .hint_text("Search nodes or code...")
                        .desired_width(w),
                );
                if has_query
                    && icons::small_icon_button(ui, Icon::X, false, "Clear search").clicked()
                {
                    state.query.clear();
                }
            });
        });
    ui.add_space(7.0);

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(3.0, 3.0);
        let all_active = state.category_filter.is_none();
        if icons::small_icon_button(ui, Icon::LayoutGrid, all_active, "All Categories").clicked() {
            state.category_filter = None;
        }

        for &cat in NodeCategory::ALL {
            let active = state.category_filter == Some(cat);
            let cat_icon = icons::category_icon(cat);
            let (rect, resp) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::click());
            let hovered = resp.hovered();
            let fill = if active {
                cat.header_color()
            } else if hovered {
                p.bg_hover
            } else {
                Color32::TRANSPARENT
            };
            let fg = if active {
                Color32::WHITE
            } else {
                cat.header_color()
            };
            if fill != Color32::TRANSPARENT {
                ui.painter().rect_filled(rect, CornerRadius::same(4), fill);
            }
            let (fam, ch) = icons::glyph(cat_icon);
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                ch,
                egui::FontId::new(11.5, egui::FontFamily::Name(fam.into())),
                fg,
            );
            if resp.on_hover_text(cat.label()).clicked() {
                state.category_filter = if active { None } else { Some(cat) };
            }
        }
    });

    ui.add_space(6.0);
    let div_r = ui.available_rect_before_wrap();
    ui.painter().hline(
        div_r.x_range(),
        div_r.top(),
        Stroke::new(1.0, p.border_subtle),
    );
    ui.add_space(6.0);

    let q = state.query.trim().to_lowercase();
    let catalog = TerrainNode::catalog();
    let matches_entry = |entry: &&NodeCatalogEntry| {
        if let Some(filter) = state.category_filter {
            if entry.category != filter {
                return false;
            }
        }
        q.is_empty()
            || entry.name.to_lowercase().contains(&q)
            || entry.shortcode.eq_ignore_ascii_case(&q)
            || entry.category.label().to_lowercase().contains(&q)
            || entry.subgroup.to_lowercase().contains(&q)
    };

    let draw_grouped_entries =
        |ui: &mut egui::Ui, p: &theme::StudioPalette, group: &[&NodeCatalogEntry]| -> Option<NodeCatalogEntry> {
            let mut hit = None;
            let mut subgroups: Vec<&str> = Vec::new();
            for e in group {
                if !e.subgroup.is_empty() && !subgroups.contains(&e.subgroup) {
                    subgroups.push(e.subgroup);
                }
            }
            if q.is_empty() && subgroups.len() > 1 {
                for sub in subgroups {
                    ui.add_space(3.0);
                    ui.label(
                        egui::RichText::new(sub.to_ascii_uppercase())
                            .font(icons::semibold_font_id(9.2))
                            .color(p.text_muted.gamma_multiply(0.75)),
                    );
                    for entry in group.iter().filter(|e| e.subgroup == sub) {
                        if draw_catalog_entry_row(ui, p, entry) {
                            hit = Some(**entry);
                        }
                    }
                }
                for entry in group.iter().filter(|e| e.subgroup.is_empty()) {
                    if draw_catalog_entry_row(ui, p, entry) {
                        hit = Some(**entry);
                    }
                }
            } else {
                for entry in group {
                    if draw_catalog_entry_row(ui, p, entry) {
                        hit = Some(**entry);
                    }
                }
            }
            hit
        };

    egui::ScrollArea::vertical()
        .id_salt("node-library-scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            let mut total_shown = 0usize;

            if let Some(filter_cat) = state.category_filter {
                let group: Vec<&NodeCatalogEntry> =
                    catalog.iter().filter(|e| matches_entry(e)).collect();
                total_shown = group.len();
                if let Some(entry) = draw_grouped_entries(ui, &p, &group) {
                    clicked = Some(entry);
                }
                if total_shown == 0 {
                    ui.label(
                        egui::RichText::new(format!("No matching nodes in {}", filter_cat.label()))
                            .size(11.0)
                            .color(p.text_muted),
                    );
                }
            } else {
                for &cat in NodeCategory::ALL {
                    let group: Vec<&NodeCatalogEntry> = catalog
                        .iter()
                        .filter(|e| e.category == cat && matches_entry(e))
                        .collect();
                    if group.is_empty() {
                        continue;
                    }
                    total_shown += group.len();
                    let is_collapsed = q.is_empty() && state.collapsed_categories.contains(&cat);

                    let hdr_w = ui.available_width().max(60.0);
                    let (hdr_rect, hdr_resp) =
                        ui.allocate_exact_size(Vec2::new(hdr_w, 22.0), Sense::click());
                    if hdr_resp.hovered() {
                        ui.painter()
                            .rect_filled(hdr_rect, CornerRadius::same(4), p.bg_hover);
                    }
                    let hp = ui.painter_at(hdr_rect);
                    let chev_icon = if is_collapsed {
                        Icon::ChevronRight
                    } else {
                        Icon::ChevronDown
                    };
                    let (cfam, cch) = icons::glyph(chev_icon);
                    hp.text(
                        egui::pos2(hdr_rect.left() + 8.0, hdr_rect.center().y),
                        egui::Align2::CENTER_CENTER,
                        cch,
                        egui::FontId::new(10.0, egui::FontFamily::Name(cfam.into())),
                        p.text_muted,
                    );
                    let (ifam, ich) = icons::glyph(icons::category_icon(cat));
                    hp.text(
                        egui::pos2(hdr_rect.left() + 23.0, hdr_rect.center().y),
                        egui::Align2::CENTER_CENTER,
                        ich,
                        egui::FontId::new(11.0, egui::FontFamily::Name(ifam.into())),
                        cat.header_color(),
                    );
                    hp.text(
                        egui::pos2(hdr_rect.left() + 35.0, hdr_rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        cat.label(),
                        icons::semibold_font_id(10.5),
                        p.text_muted,
                    );
                    hp.text(
                        egui::pos2(hdr_rect.right() - 8.0, hdr_rect.center().y),
                        egui::Align2::RIGHT_CENTER,
                        format!("{}", group.len()),
                        egui::FontId::monospace(9.5),
                        p.text_muted.gamma_multiply(0.70),
                    );
                    if q.is_empty() && hdr_resp.clicked() {
                        if !state.collapsed_categories.insert(cat) {
                            state.collapsed_categories.remove(&cat);
                        }
                    }

                    if !is_collapsed {
                        if let Some(entry) = draw_grouped_entries(ui, &p, &group) {
                            clicked = Some(entry);
                        }
                        ui.add_space(4.0);
                    }
                }
                if total_shown == 0 {
                    ui.label(
                        egui::RichText::new("No matching nodes")
                            .size(11.0)
                            .color(p.text_muted),
                    );
                }
            }
        });

    clicked
}

pub fn show_macros_browser(ui: &mut egui::Ui) -> Option<std::path::PathBuf> {
    let p = theme::palette_for_ui(ui);
    let mut picked = None;
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("MACRO LIBRARY")
                .font(icons::semibold_font_id(10.0))
                .color(p.text_muted),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if icons::icon_text_button(
                ui,
                Icon::FolderOpen,
                "Import",
                false,
                "Import .tmacro.json macro file",
            )
            .clicked()
            {
                picked = rfd::FileDialog::new()
                    .add_filter("Orogenax Macro", &["tmacro.json", "json"])
                    .pick_file();
            }
        });
    });
    ui.add_space(6.0);
    let macros = crate::graph::macro_def::list_user_macros();
    if macros.is_empty() {
        ui.label(
            egui::RichText::new(
                "No saved macros yet.\nSelect nodes → Ctrl+G to group → Save Macro into %LOCALAPPDATA%\\Orogenax\\macros or click Import.",
            )
            .size(11.0)
            .color(p.text_muted),
        );
    } else {
        egui::ScrollArea::vertical()
            .id_salt("macro-lib-scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (name, path) in macros {
                    if ui
                        .add(
                            egui::Button::new(icons::icon_label_job(
                                Icon::Group,
                                12.5,
                                p.accent,
                                &name,
                                11.5,
                                p.text_primary,
                            ))
                                .min_size(egui::vec2(ui.available_width(), 26.0))
                                .corner_radius(CornerRadius::same(4)),
                        )
                        .on_hover_text(path.display().to_string())
                        .clicked()
                    {
                        picked = Some(path);
                    }
                }
            });
    }
    picked
}

pub fn show_material_slots_browser(
    ui: &mut egui::Ui,
    settings: &mut crate::viewport::ViewportSettings,
) {
    let p = theme::palette_for_ui(ui);
    ui.label(
        egui::RichText::new("LOOKDEV PBR MATERIAL SLOTS")
            .font(icons::semibold_font_id(10.0))
            .color(p.text_muted),
    );
    ui.horizontal(|ui| {
        ui.label("Tiling");
        ui.add(egui::Slider::new(&mut settings.pbr_tiling_scale, 0.2..=6.0).max_decimals(2));
    });
    ui.horizontal(|ui| {
        ui.label("Cliff°");
        ui.add(egui::Slider::new(&mut settings.pbr_triplanar_angle_deg, 10.0..=75.0).max_decimals(0));
    });
    ui.horizontal(|ui| {
        ui.label("Contrast");
        ui.add(egui::Slider::new(&mut settings.pbr_height_contrast, 0.05..=1.0).max_decimals(2));
    });
    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt("pbr-mat-slots-scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for (idx, slot) in settings.pbr_materials.iter_mut().enumerate() {
                theme::section_card(ui, &format!("SLOT {} · {}", idx, slot.name.to_uppercase()), |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Tint");
                        ui.color_edit_button_rgb(&mut slot.albedo_tint);
                        ui.label("Rough");
                        ui.add(egui::DragValue::new(&mut slot.roughness).range(0.05..=1.0).speed(0.01));
                    });
                    for (lbl, field) in [
                        ("Albedo", &mut slot.albedo_path),
                        ("Normal", &mut slot.normal_path),
                        ("Roughness", &mut slot.roughness_path),
                        ("Height", &mut slot.height_path),
                        ("AO", &mut slot.ao_path),
                    ] {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(lbl).size(11.5));
                            ui.add(
                                egui::TextEdit::singleline(field)
                                    .hint_text("Procedural fallback")
                                    .desired_width(f32::INFINITY),
                            );
                        });
                    }
                });
                ui.add_space(4.0);
            }
        });
}
