use eframe::egui::{self, Vec2};
use egui_flex::{item, Flex, FlexAlign};

use crate::ui::theme;
use crate::viewport::camera::OrbitCamera;
use crate::viewport::{ShadingMode, ViewportSettings};

pub fn show_viewport_bar(
    ui: &mut egui::Ui,
    settings: &mut ViewportSettings,
    camera: &mut OrbitCamera,
    inspecting_label: &str,
    has_brush_node: bool,
) {
    Flex::horizontal()
        .w_full()
        .wrap(true)
        .align_items(FlexAlign::Center)
        .gap(Vec2::new(6.0, 4.0))
        .show(ui, |flex| {
            flex.add_ui(item(), |ui| {
                ui.horizontal(|ui| {
                    for mode in [
                        ShadingMode::LitPbr,
                        ShadingMode::Clay,
                        ShadingMode::MaskHeatmap,
                        ShadingMode::Normals,
                    ] {
                        if theme::pill_button(ui, mode.label(), settings.shading == mode).clicked()
                        {
                            settings.shading = mode;
                        }
                    }
                });
            });

            flex.add_ui(item(), |ui| {
                ui.horizontal(|ui| {
                    ui.label("Sun Az");
                    ui.add(
                        egui::Slider::new(&mut settings.sun_azimuth_deg, 0.0..=360.0)
                            .show_value(false)
                            .max_decimals(0),
                    );
                });
            });

            flex.add_ui(item(), |ui| {
                ui.horizontal(|ui| {
                    ui.label("El");
                    ui.add(
                        egui::Slider::new(&mut settings.sun_elevation_deg, 5.0..=85.0)
                            .show_value(false)
                            .max_decimals(0),
                    );
                });
            });

            flex.add_ui(item(), |ui| {
                ui.horizontal(|ui| {
                    ui.label("Height");
                    ui.add(
                        egui::Slider::new(&mut settings.height_scale, 0.15..=1.6).max_decimals(2),
                    );
                });
            });

            flex.add_ui(item(), |ui| {
                ui.horizontal(|ui| {
                    if theme::pill_button(ui, "Water", settings.water_enabled).clicked() {
                        settings.water_enabled = !settings.water_enabled;
                    }
                    if settings.water_enabled {
                        ui.add(
                            egui::Slider::new(&mut settings.water_level, 0.0..=0.8)
                                .show_value(false)
                                .max_decimals(2),
                        );
                    }
                });
            });

            flex.add_ui(item(), |ui| {
                if theme::pill_button(ui, "Contours", settings.contours).clicked() {
                    settings.contours = !settings.contours;
                }
            });

            flex.add_ui(item(), |ui| {
                if theme::pill_button(ui, "Lock", settings.lock_preview).clicked() {
                    settings.lock_preview = !settings.lock_preview;
                }
            });

            if has_brush_node {
                flex.add_ui(item(), |ui| {
                    let label = if settings.brush_paint_mode {
                        "Brush: ON"
                    } else {
                        "Brush: OFF"
                    };
                    if theme::pill_button(ui, label, settings.brush_paint_mode)
                        .on_hover_text("Drag LMB on terrain to paint; RMB or Alt+LMB orbits")
                        .clicked()
                    {
                        settings.brush_paint_mode = !settings.brush_paint_mode;
                    }
                });
            }

            flex.add_ui(item().grow(1.0), |_| {});

            flex.add_ui(item(), |ui| {
                let p = theme::palette_for_ui(ui);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("Pin: {inspecting_label}"))
                            .monospace()
                            .size(11.5)
                            .color(p.accent),
                    );
                    if ui.button("Reset Cam (F)").clicked() {
                        camera.reset();
                    }
                });
            });
        });
}
