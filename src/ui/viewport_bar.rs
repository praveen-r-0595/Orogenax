use eframe::egui::{self, Vec2};
use egui_flex::{item, Flex, FlexAlign};

use crate::ui::theme;
use crate::viewport::camera::{CameraMode, OrbitCamera};
use crate::viewport::{ScaleRefPropKind, ShadingMode, ViewportSettings};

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
                egui::ComboBox::from_id_salt("vp-shading-mode")
                    .width(84.0)
                    .selected_text(settings.shading.label())
                    .show_ui(ui, |ui| {
                        for mode in ShadingMode::ALL {
                            ui.selectable_value(&mut settings.shading, mode, mode.label());
                        }
                    });
            });

            flex.add_ui(item(), |ui| {
                let mut mode = camera.mode;
                egui::ComboBox::from_id_salt("vp-cam-mode")
                    .width(78.0)
                    .selected_text(mode.label())
                    .show_ui(ui, |ui| {
                        for m in [
                            CameraMode::Orbit,
                            CameraMode::FreeFly,
                            CameraMode::FirstPersonWalk,
                        ] {
                            if ui.selectable_value(&mut mode, m, m.label()).changed() {
                                camera.set_mode(mode);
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
                ui.horizontal(|ui| {
                    if theme::pill_button(ui, "Walk", settings.walkability_overlay)
                        .on_hover_text("Color slopes by player walkability limit")
                        .clicked()
                    {
                        settings.walkability_overlay = !settings.walkability_overlay;
                    }
                    if settings.walkability_overlay {
                        ui.add(
                            egui::Slider::new(&mut settings.walkable_max_deg, 10.0..=60.0)
                                .show_value(false)
                                .max_decimals(0),
                        );
                    }
                });
            });

            flex.add_ui(item(), |ui| {
                if theme::pill_button(ui, "LOS", settings.sightline_active)
                    .on_hover_text("Interactive 2-point elevation profile & line-of-sight validator")
                    .clicked()
                {
                    settings.sightline_active = !settings.sightline_active;
                }
            });

            flex.add_ui(item(), |ui| {
                egui::ComboBox::from_id_salt("vp-scale-prop")
                    .width(86.0)
                    .selected_text(settings.scale_prop.label())
                    .show_ui(ui, |ui| {
                        for prop in ScaleRefPropKind::ALL {
                            ui.selectable_value(&mut settings.scale_prop, prop, prop.label());
                        }
                    });
            });

            flex.add_ui(item(), |ui| {
                if theme::pill_button(ui, "Shadows", settings.shadows_enabled)
                    .on_hover_text("Toggle directional soft terrain shadows")
                    .clicked()
                {
                    settings.shadows_enabled = !settings.shadows_enabled;
                }
            });

            flex.add_ui(item(), |ui| {
                if theme::pill_button(ui, "Flow", settings.flow_overlay)
                    .on_hover_text("Display downhill flow vector arrows")
                    .clicked()
                {
                    settings.flow_overlay = !settings.flow_overlay;
                }
            });

            flex.add_ui(item(), |ui| {
                if theme::pill_button(ui, "Seams", settings.seam_grid_overlay)
                    .on_hover_text("Display tile grid & seam boundary inspector")
                    .clicked()
                {
                    settings.seam_grid_overlay = !settings.seam_grid_overlay;
                }
            });

            flex.add_ui(item(), |ui| {
                if theme::pill_button(ui, "Proxies", settings.show_scatter_proxies)
                    .on_hover_text("Display 3D scatter instance proxies in viewport")
                    .clicked()
                {
                    settings.show_scatter_proxies = !settings.show_scatter_proxies;
                }
            });

            flex.add_ui(item(), |ui| {
                if theme::pill_button(ui, "Lock", settings.lock_preview).clicked() {
                    settings.lock_preview = !settings.lock_preview;
                }
            });

            if settings.compare_active {
                flex.add_ui(item(), |ui| {
                    ui.horizontal(|ui| {
                        ui.label("A/B Split");
                        ui.add(
                            egui::Slider::new(&mut settings.compare_split, 0.05..=0.95)
                                .show_value(false)
                                .max_decimals(2),
                        );
                    });
                });
            }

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
