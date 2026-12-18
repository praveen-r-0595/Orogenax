use eframe::egui::{self, Vec2};
use egui_flex::{item, Flex, FlexAlign};

use crate::ui::icons::{self, Icon};
use crate::ui::theme;
use crate::viewport::camera::{CameraMode, OrbitCamera};
use crate::viewport::{ScaleRefPropKind, ShadingMode, ViewportSettings};

fn shading_short(mode: ShadingMode) -> &'static str {
    match mode {
        ShadingMode::LitPbr => "PBR",
        ShadingMode::MacroAlbedo => "Albedo",
        ShadingMode::Clay => "Clay",
        ShadingMode::Wireframe => "Wire",
        ShadingMode::MaskHeatmap => "Mask",
        ShadingMode::Normals => "Nrm",
        ShadingMode::TopDown2D => "2D",
    }
}

pub fn show_viewport_bar(
    ui: &mut egui::Ui,
    settings: &mut ViewportSettings,
    camera: &mut OrbitCamera,
    inspecting_label: &str,
    has_brush_node: bool,
) {
    icons::ensure_icon_fonts(ui.ctx());
    let p = theme::palette_for_ui(ui);

    Flex::horizontal()
        .w_full()
        .wrap(true)
        .align_items(FlexAlign::Center)
        .gap(Vec2::new(4.0, 4.0))
        .show(ui, |flex| {
            flex.add_ui(item(), |ui| {
                egui::ComboBox::from_id_salt("vp-shading-mode")
                    .width(66.0)
                    .selected_text(shading_short(settings.shading))
                    .show_ui(ui, |ui| {
                        for mode in ShadingMode::ALL {
                            ui.selectable_value(&mut settings.shading, mode, mode.label());
                        }
                    })
                    .response
                    .on_hover_text("Shading Mode");
            });

            flex.add_ui(item(), |ui| {
                let mut mode = camera.mode;
                egui::ComboBox::from_id_salt("vp-cam-mode")
                    .width(62.0)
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
                    })
                    .response
                    .on_hover_text("Camera Navigation Mode");
            });

            flex.add_ui(item(), |ui| {
                let sun_id = ui.make_persistent_id("vp-sun-popup");
                let sun_open = egui::Popup::is_id_open(ui.ctx(), sun_id);
                let resp = icons::icon_button(ui, Icon::Sun, sun_open, "Sun Direction & Elevation");
                egui::Popup::from_toggle_button_response(&resp)
                    .id(sun_id)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        ui.set_min_width(170.0);
                        ui.horizontal(|ui| {
                            ui.label("Azimuth");
                            ui.add(
                                egui::Slider::new(&mut settings.sun_azimuth_deg, 0.0..=360.0)
                                    .max_decimals(0)
                                    .suffix("°"),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label("Elevation");
                            ui.add(
                                egui::Slider::new(&mut settings.sun_elevation_deg, 5.0..=85.0)
                                    .max_decimals(0)
                                    .suffix("°"),
                            );
                        });
                    });
            });

            flex.add_ui(item(), |ui| {
                let h_id = ui.make_persistent_id("vp-height-popup");
                let h_open = egui::Popup::is_id_open(ui.ctx(), h_id);
                let resp =
                    icons::icon_button(ui, Icon::ArrowUpDown, h_open, "Vertical Height Scale");
                egui::Popup::from_toggle_button_response(&resp)
                    .id(h_id)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        ui.set_min_width(160.0);
                        ui.add(
                            egui::Slider::new(&mut settings.height_scale, 0.15..=1.6)
                                .text("Height")
                                .max_decimals(2),
                        );
                    });
            });

            flex.add_ui(item(), |ui| {
                ui.horizontal(|ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Waves,
                        settings.water_enabled,
                        "Toggle Water Plane & Level",
                    )
                    .clicked()
                    {
                        settings.water_enabled = !settings.water_enabled;
                    }
                    if settings.water_enabled {
                        ui.add_sized(
                            [64.0, 18.0],
                            egui::Slider::new(&mut settings.water_level, 0.0..=0.8)
                                .show_value(false)
                                .max_decimals(2),
                        )
                        .on_hover_text("Water Elevation");
                    }
                });
            });

            flex.add_ui(item(), |ui| {
                if icons::icon_button(
                    ui,
                    Icon::Mountain,
                    settings.contours,
                    "Elevation Contour Lines",
                )
                .clicked()
                {
                    settings.contours = !settings.contours;
                }
            });

            flex.add_ui(item(), |ui| {
                ui.horizontal(|ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Footprints,
                        settings.walkability_overlay,
                        "Walkability Slope Validator",
                    )
                    .clicked()
                    {
                        settings.walkability_overlay = !settings.walkability_overlay;
                    }
                    if settings.walkability_overlay {
                        ui.add(
                            egui::DragValue::new(&mut settings.walkable_max_deg)
                                .range(10.0..=60.0)
                                .speed(0.5)
                                .suffix("°"),
                        )
                        .on_hover_text("Max Walkable Slope");
                    }
                });
            });

            flex.add_ui(item(), |ui| {
                if icons::icon_button(
                    ui,
                    Icon::Crosshair,
                    settings.sightline_active,
                    "2-Point Line-of-Sight & Profile Validator",
                )
                .clicked()
                {
                    settings.sightline_active = !settings.sightline_active;
                }
            });

            flex.add_ui(item(), |ui| {
                if icons::icon_button(
                    ui,
                    Icon::Contrast,
                    settings.shadows_enabled,
                    "Directional Soft Terrain Shadows",
                )
                .clicked()
                {
                    settings.shadows_enabled = !settings.shadows_enabled;
                }
            });

            flex.add_ui(item(), |ui| {
                if icons::icon_button(
                    ui,
                    Icon::Wind,
                    settings.flow_overlay,
                    "Downhill Flow Vectors",
                )
                .clicked()
                {
                    settings.flow_overlay = !settings.flow_overlay;
                }
            });

            flex.add_ui(item(), |ui| {
                if icons::icon_button(
                    ui,
                    Icon::Grid3x3,
                    settings.seam_grid_overlay,
                    "Tile Grid & Seam Overlay",
                )
                .clicked()
                {
                    settings.seam_grid_overlay = !settings.seam_grid_overlay;
                }
            });

            flex.add_ui(item(), |ui| {
                if icons::icon_button(
                    ui,
                    Icon::Trees,
                    settings.show_scatter_proxies,
                    "3D Scatter Instance Proxies",
                )
                .clicked()
                {
                    settings.show_scatter_proxies = !settings.show_scatter_proxies;
                }
            });

            flex.add_ui(item(), |ui| {
                let prop_id = ui.make_persistent_id("vp-prop-popup");
                let prop_active = settings.scale_prop != ScaleRefPropKind::None;
                let resp = icons::icon_button(
                    ui,
                    Icon::Ruler,
                    prop_active,
                    "World Scale Reference Prop",
                );
                egui::Popup::from_toggle_button_response(&resp)
                    .id(prop_id)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClick)
                    .show(|ui| {
                        for prop in ScaleRefPropKind::ALL {
                            if ui
                                .selectable_label(settings.scale_prop == prop, prop.label())
                                .clicked()
                            {
                                settings.scale_prop = prop;
                            }
                        }
                    });
            });

            if settings.compare_active {
                flex.add_ui(item(), |ui| {
                    ui.horizontal(|ui| {
                        ui.label(icons::rich(Icon::Columns, 13.0, p.accent))
                            .on_hover_text("A/B Compare Split");
                        ui.add_sized(
                            [64.0, 18.0],
                            egui::Slider::new(&mut settings.compare_split, 0.05..=0.95)
                                .show_value(false)
                                .max_decimals(2),
                        );
                    });
                });
            }

            if has_brush_node {
                flex.add_ui(item(), |ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Paintbrush,
                        settings.brush_paint_mode,
                        "Toggle Viewport Brush Paint Mode (Alt+LMB orbits)",
                    )
                    .clicked()
                    {
                        settings.brush_paint_mode = !settings.brush_paint_mode;
                    }
                });
            }

            flex.add_ui(item().grow(1.0), |_| {});

            flex.add_ui(item(), |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(icons::rich(Icon::Pin, 12.0, p.accent))
                        .on_hover_text("Inspected Node");
                    ui.label(
                        egui::RichText::new(inspecting_label)
                            .size(11.0)
                            .color(p.text_muted),
                    );
                    let lock_icon = if settings.lock_preview {
                        Icon::Lock
                    } else {
                        Icon::Unlock
                    };
                    if icons::icon_button(
                        ui,
                        lock_icon,
                        settings.lock_preview,
                        "Lock Viewport Preview (P)",
                    )
                    .clicked()
                    {
                        settings.lock_preview = !settings.lock_preview;
                    }
                    if icons::icon_button(ui, Icon::RotateCcw, false, "Reset Camera (F)").clicked()
                    {
                        camera.reset();
                    }
                });
            });
        });
}
