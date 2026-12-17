use eframe::egui::{self, Color32, CornerRadius, Margin, Stroke, Vec2};
use egui_flex::{item, Flex};

use crate::graph::node::{NodeCatalogEntry, NodeCategory, TerrainNode};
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
    let p = theme::palette_for_ui(ui);
    let mut clicked = None;

    ui.add(
        egui::TextEdit::singleline(&mut state.query)
            .hint_text("Search nodes or shortcodes...")
            .desired_width(f32::INFINITY),
    );
    ui.add_space(4.0);

    Flex::horizontal()
        .wrap(true)
        .gap(Vec2::new(4.0, 4.0))
        .show(ui, |flex| {
            let all_active = state.category_filter.is_none();
            if flex
                .add(
                    item(),
                    egui::Button::new(
                        egui::RichText::new("All")
                            .size(11.0)
                            .color(if all_active {
                                p.text_on_primary
                            } else {
                                p.text_muted
                            }),
                    )
                    .fill(if all_active {
                        p.accent_primary
                    } else {
                        p.bg_elevated
                    })
                    .corner_radius(CornerRadius::same(12)),
                )
                .clicked()
            {
                state.category_filter = None;
            }

            for &cat in CATEGORIES {
                let active = state.category_filter == Some(cat);
                let short_label = match cat {
                    NodeCategory::Primitive => "Prim",
                    NodeCategory::Modifier => "Mod",
                    NodeCategory::Erosion => "Sim",
                    NodeCategory::Mask => "Mask",
                    NodeCategory::Color => "Color",
                    NodeCategory::Workflow => "Flow",
                    NodeCategory::Output => "Out",
                };
                if flex
                    .add(
                        item(),
                        egui::Button::new(
                            egui::RichText::new(short_label)
                                .size(11.0)
                                .color(if active { Color32::WHITE } else { p.text_muted }),
                        )
                        .fill(if active {
                            cat.header_color()
                        } else {
                            p.bg_elevated
                        })
                        .corner_radius(CornerRadius::same(12)),
                    )
                    .on_hover_text(cat.label())
                    .clicked()
                {
                    state.category_filter = if active { None } else { Some(cat) };
                }
            }
        });

    ui.add_space(4.0);
    ui.separator();

    let q = state.query.trim().to_lowercase();
    egui::ScrollArea::vertical()
        .id_salt("node-library-scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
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

                let frame = egui::Frame::new()
                    .fill(p.bg_elevated)
                    .stroke(Stroke::new(1.0, p.border_subtle))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(8, 5));

                let resp = frame
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            let (dot_rect, _) =
                                ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
                            ui.painter().circle_filled(
                                dot_rect.center(),
                                4.0,
                                entry.category.header_color(),
                            );
                            ui.label(
                                egui::RichText::new(entry.name)
                                    .size(12.5)
                                    .color(p.text_primary),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        egui::RichText::new(entry.shortcode)
                                            .monospace()
                                            .size(10.5)
                                            .color(p.text_muted),
                                    );
                                },
                            );
                        });
                    })
                    .response
                    .interact(egui::Sense::click())
                    .on_hover_text(format!("Click to add {} node", entry.name));

                if resp.hovered() {
                    ui.painter().rect_stroke(
                        resp.rect,
                        CornerRadius::same(6),
                        Stroke::new(1.2, p.accent),
                        egui::StrokeKind::Inside,
                    );
                }

                if resp.clicked() {
                    clicked = Some(*entry);
                }
                ui.add_space(3.0);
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
            .monospace()
            .size(11.0)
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
                            ui.label(egui::RichText::new(lbl).size(11.0));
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
