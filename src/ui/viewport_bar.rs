use eframe::egui::{self, Vec2};
use egui_flex::{item, Flex, FlexAlign};

use crate::ui::icons::{self, Icon};
use crate::ui::theme;
use crate::viewport::camera::{CameraMode, OrbitCamera};
use crate::viewport::{
    EnvironmentPreset, MeshQuality, ScaleRefPropKind, ShadingMode, ViewportSettings,
};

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

fn vp_divider(ui: &mut egui::Ui, color: egui::Color32) {
    let (r, _) = ui.allocate_exact_size(Vec2::new(1.0, 16.0), egui::Sense::hover());
    ui.painter()
        .vline(r.center().x, r.y_range(), egui::Stroke::new(1.0, color));
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ViewportBarActions {
    pub capture_png: bool,
}

pub fn show_viewport_bar(
    ui: &mut egui::Ui,
    settings: &mut ViewportSettings,
    camera: &mut OrbitCamera,
    inspecting_label: &str,
    has_brush_node: bool,
) -> ViewportBarActions {
    let mut actions = ViewportBarActions::default();
    icons::ensure_icon_fonts(ui.ctx());
    let p = theme::palette_for_ui(ui);

    Flex::horizontal()
        .w_full()
        .wrap(true)
        .align_items(FlexAlign::Center)
        .gap(Vec2::new(6.0, 4.0))
        .show(ui, |flex| {
            // 1. Shading Mode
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

            // 1b. Lighting / Environment Preset Quick Switch
            flex.add_ui(item(), |ui| {
                let mut preset = settings.env_preset;
                egui::ComboBox::from_id_salt("vp-env-preset-quick")
                    .width(86.0)
                    .selected_text(preset.label())
                    .show_ui(ui, |ui| {
                        for ep in EnvironmentPreset::ALL {
                            if ui.selectable_value(&mut preset, ep, ep.label()).changed() {
                                settings.apply_env_preset(preset);
                            }
                        }
                    })
                    .response
                    .on_hover_text("Lighting & Sky Environment Preset");
            });

            flex.add_ui(item(), |ui| vp_divider(ui, p.border_subtle));

            // 2. Camera Mode + Quick Views & Lens Popover
            flex.add_ui(item(), |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    let mut mode = camera.mode;
                    egui::ComboBox::from_id_salt("vp-cam-mode")
                        .width(64.0)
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

                    let cam_id = ui.make_persistent_id("vp-cam-views-popup");
                    let cam_open = egui::Popup::is_id_open(ui.ctx(), cam_id);
                    let resp = icons::icon_button(
                        ui,
                        Icon::Video,
                        cam_open || settings.turntable,
                        "Camera Views, FOV & Turntable",
                    );
                    if icons::icon_button(
                        ui,
                        Icon::Camera,
                        false,
                        "Capture Clean Viewport PNG (F12)",
                    )
                    .clicked()
                    {
                        actions.capture_png = true;
                    }
                    egui::Popup::from_toggle_button_response(&resp)
                        .id(cam_id)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                        .show(|ui| {
                            ui.set_min_width(210.0);
                            ui.label(
                                egui::RichText::new("QUICK VIEWS")
                                    .font(icons::semibold_font_id(10.0))
                                    .color(p.text_muted),
                            );
                            ui.horizontal(|ui| {
                                if ui.button("Iso").clicked() {
                                    camera.snap_orbit(0.72, 0.48);
                                }
                                if ui.button("Top").clicked() {
                                    camera.snap_orbit(0.0, 1.50);
                                }
                                if ui.button("Front").clicked() {
                                    camera.snap_orbit(std::f32::consts::FRAC_PI_2, 0.14);
                                }
                                if ui.button("Side").clicked() {
                                    camera.snap_orbit(0.0, 0.14);
                                }
                            });
                            ui.separator();
                            let mut fov_deg = camera.fov_y_rad.to_degrees();
                            if ui
                                .add(
                                    egui::Slider::new(&mut fov_deg, 25.0..=75.0)
                                        .text("FOV")
                                        .max_decimals(0)
                                        .suffix("°"),
                                )
                                .changed()
                            {
                                camera.fov_y_rad = fov_deg.to_radians();
                            }
                            ui.add(
                                egui::Slider::new(&mut camera.move_speed, 0.2..=6.0)
                                    .text("Speed")
                                    .max_decimals(2),
                            );
                            ui.separator();
                            ui.checkbox(&mut settings.turntable, "Turntable Auto-Spin");
                            if settings.turntable {
                                ui.add(
                                    egui::Slider::new(&mut settings.turntable_speed, 0.05..=1.5)
                                        .text("Spin")
                                        .max_decimals(2)
                                        .suffix(" r/s"),
                                );
                            }
                        });
                });
            });

            flex.add_ui(item(), |ui| vp_divider(ui, p.border_subtle));

            // 3. Environment, Sky, Lighting & Mesh Quality Popover
            flex.add_ui(item(), |ui| {
                let env_id = ui.make_persistent_id("vp-env-popup");
                let env_open = egui::Popup::is_id_open(ui.ctx(), env_id);
                let resp = icons::icon_button(
                    ui,
                    Icon::Sun,
                    env_open,
                    "Environment, Lighting, Atmosphere & Mesh",
                );
                egui::Popup::from_toggle_button_response(&resp)
                    .id(env_id)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        ui.set_min_width(248.0);
                        ui.label(
                            egui::RichText::new("SKY & LIGHTING PRESET")
                                .font(icons::semibold_font_id(10.0))
                                .color(p.text_muted),
                        );
                        ui.horizontal_wrapped(|ui| {
                            for preset in EnvironmentPreset::ALL {
                                if ui
                                    .selectable_label(
                                        settings.env_preset == preset,
                                        preset.label(),
                                    )
                                    .clicked()
                                {
                                    settings.apply_env_preset(preset);
                                }
                            }
                        });
                        ui.separator();
                        ui.add(
                            egui::Slider::new(&mut settings.sun_azimuth_deg, 0.0..=360.0)
                                .text("Sun Azimuth")
                                .max_decimals(0)
                                .suffix("°"),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.sun_elevation_deg, 3.0..=85.0)
                                .text("Sun Elevation")
                                .max_decimals(0)
                                .suffix("°"),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.exposure, 0.4..=2.2)
                                .text("Exposure")
                                .max_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.ao_strength, 0.0..=1.5)
                                .text("Cavity AO")
                                .max_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.fog_density, 0.0..=1.5)
                                .text("Atmo Fog")
                                .max_decimals(2),
                        );
                        ui.add(
                            egui::Slider::new(&mut settings.height_scale, 0.15..=1.6)
                                .text("Height Scale")
                                .max_decimals(2),
                        );
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut settings.shadows_enabled, "Shadows");
                            ui.checkbox(&mut settings.diorama_base, "Diorama");
                            ui.checkbox(&mut settings.ground_grid, "Grid");
                        });
                        ui.separator();
                        ui.label(
                            egui::RichText::new("VIEWPORT MESH DENSITY")
                                .font(icons::semibold_font_id(10.0))
                                .color(p.text_muted),
                        );
                        ui.horizontal(|ui| {
                            for q in MeshQuality::ALL {
                                ui.selectable_value(&mut settings.mesh_quality, q, q.label());
                            }
                        });
                    });
            });

            // 4. Water Quick Toggle & Level
            flex.add_ui(item(), |ui| {
                ui.horizontal(|ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Waves,
                        settings.water_enabled,
                        "Toggle Animated Water Plane & Level",
                    )
                    .clicked()
                    {
                        settings.water_enabled = !settings.water_enabled;
                    }
                    if settings.water_enabled {
                        ui.add_sized(
                            [66.0, 18.0],
                            egui::Slider::new(&mut settings.water_level, 0.0..=0.8)
                                .show_value(false)
                                .max_decimals(2),
                        )
                        .on_hover_text(format!("Water Level: {:.2}", settings.water_level));
                    }
                });
            });

            flex.add_ui(item(), |ui| vp_divider(ui, p.border_subtle));

            // 5. Diagnostic & QA Overlays Popover
            flex.add_ui(item(), |ui| {
                let any_overlay = settings.contours
                    || settings.walkability_overlay
                    || settings.sightline_active
                    || settings.flow_overlay
                    || settings.seam_grid_overlay
                    || settings.scale_prop != ScaleRefPropKind::None;
                let ov_id = ui.make_persistent_id("vp-overlays-popup");
                let ov_open = egui::Popup::is_id_open(ui.ctx(), ov_id);
                let resp = icons::icon_button(
                    ui,
                    Icon::Layers,
                    ov_open || any_overlay,
                    "Terrain Overlays & Validators",
                );
                egui::Popup::from_toggle_button_response(&resp)
                    .id(ov_id)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        ui.set_min_width(220.0);
                        ui.checkbox(&mut settings.contours, "Elevation Contour Lines");
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut settings.walkability_overlay, "Walkability Max");
                            if settings.walkability_overlay {
                                ui.add(
                                    egui::DragValue::new(&mut settings.walkable_max_deg)
                                        .range(10.0..=60.0)
                                        .speed(0.5)
                                        .suffix("°"),
                                );
                            }
                        });
                        ui.checkbox(&mut settings.sightline_active, "2-Point Line-of-Sight");
                        ui.checkbox(&mut settings.flow_overlay, "Downhill Flow Vectors");
                        ui.horizontal(|ui| {
                            ui.checkbox(&mut settings.seam_grid_overlay, "Tile Seam Grid");
                            if settings.seam_grid_overlay {
                                ui.add(
                                    egui::DragValue::new(&mut settings.seam_tiles)
                                        .range(2..=16)
                                        .suffix("x"),
                                );
                            }
                        });
                        ui.checkbox(&mut settings.show_scatter_proxies, "3D Scatter Proxies");
                        ui.separator();
                        ui.label(
                            egui::RichText::new("SCALE REFERENCE PROP")
                                .font(icons::semibold_font_id(10.0))
                                .color(p.text_muted),
                        );
                        ui.horizontal_wrapped(|ui| {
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

            // 6. Right-aligned Inspected Node Badge + Lock + Reset Camera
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
    actions
}
