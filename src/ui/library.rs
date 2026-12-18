use eframe::egui::{self, Color32, CornerRadius, Sense, Stroke, Vec2};

use crate::graph::node::{NodeCatalogEntry, NodeCategory, TerrainNode};
use crate::ui::icons::{self, Icon};
use crate::ui::theme;

#[derive(Default)]
pub struct NodeLibraryState {
    pub query: String,
    pub category_filter: Option<NodeCategory>,
    pub show_materials_tab: bool,
}

const CATEGORIES: &[NodeCategory] = &[
    NodeCategory::Primitive,
    NodeCategory::Modifier,
    NodeCategory::Erosion,
    NodeCategory::Mask,
    NodeCategory::Color,
    NodeCategory::Workflow,
    NodeCategory::Output,
];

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
                ui.add(
                    egui::TextEdit::singleline(&mut state.query)
                        .frame(egui::Frame::NONE)
                        .hint_text("Search nodes...")
                        .desired_width(f32::INFINITY),
                );
            });
        });
    ui.add_space(8.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        let all_active = state.category_filter.is_none();
        if icons::small_icon_button(ui, Icon::Shapes, all_active, "All Categories").clicked() {
            state.category_filter = None;
        }

        for &cat in CATEGORIES {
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
    egui::ScrollArea::vertical()
        .id_salt("node-library-scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            for entry in TerrainNode::catalog() {
                if let Some(filter) = state.category_filter {
                    if entry.category != filter {
                        continue;
                    }
                }
                if !q.is_empty()
                    && !entry.name.to_lowercase().contains(&q)
                    && !entry.shortcode.eq_ignore_ascii_case(&q)
                    && !entry.category.label().to_lowercase().contains(&q)
                {
                    continue;
                }

                let row_w = ui.available_width().max(60.0);
                let (rect, resp) =
                    ui.allocate_exact_size(Vec2::new(row_w, 27.0), Sense::click());
                let hovered = resp.hovered();
                if hovered {
                    ui.painter()
                        .rect_filled(rect, CornerRadius::same(4), p.bg_elevated);
                }

                let cat_icon = icons::category_icon(entry.category);
                let (fam, ch) = icons::glyph(cat_icon);
                let painter = ui.painter_at(rect);
                painter.text(
                    egui::pos2(rect.left() + 13.0, rect.center().y),
                    egui::Align2::CENTER_CENTER,
                    ch,
                    egui::FontId::new(12.0, egui::FontFamily::Name(fam.into())),
                    entry.category.header_color(),
                );
                painter.text(
                    egui::pos2(rect.left() + 28.0, rect.center().y),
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

                if resp
                    .on_hover_text(format!("Click to add {} node", entry.name))
                    .clicked()
                {
                    clicked = Some(*entry);
                }
            }
        });

    clicked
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
