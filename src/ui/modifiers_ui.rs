use eframe::egui::{self, Color32, CornerRadius, Margin, Sense, Stroke, Vec2};
use egui_snarl::NodeId;

use crate::graph::modifiers::{eval_spline_curve, InlineModifier, ModifierCategory};
use crate::ui::icons::{self, Icon};
use crate::ui::inspector::{param_row_layout, studio_float_slider, studio_int_slider};
use crate::ui::theme;

fn cat_color(cat: ModifierCategory) -> Color32 {
    let [r, g, b] = cat.accent_color();
    Color32::from_rgb(r, g, b)
}

/// Borderless hover-pill icon button used inside modifier card headers.
fn ghost_icon_button(
    ui: &mut egui::Ui,
    icon: Icon,
    fg: Color32,
    hover_fg: Color32,
    tooltip: &str,
) -> egui::Response {
    let p = theme::palette_for_ui(ui);
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(20.0), Sense::click());
    let enabled = ui.is_enabled();
    let hovered = enabled && resp.hovered();

    if hovered {
        ui.painter().rect_filled(rect, CornerRadius::same(4), p.bg_hover);
    }

    let draw_fg = if !enabled {
        p.text_muted.gamma_multiply(0.35)
    } else if hovered {
        hover_fg
    } else {
        fg
    };

    let (family, ch) = icons::glyph(icon);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        ch,
        egui::FontId::new(11.5, egui::FontFamily::Name(family.into())),
        draw_fg,
    );

    if tooltip.is_empty() {
        resp
    } else {
        resp.on_hover_text(tooltip)
    }
}

/// Draws a live 64-bin elevation histogram silhouette inside `plot_rect`.
fn draw_histogram_backdrop(
    ui: &egui::Ui,
    painter: &egui::Painter,
    plot_rect: egui::Rect,
    elev_hist: Option<&[f32; 64]>,
    alpha_scale: f32,
) {
    let Some(hist) = elev_hist else {
        return;
    };
    let max_bin = hist.iter().copied().fold(0.0f32, f32::max);
    if max_bin <= 1e-4 {
        return;
    }

    let dark = ui.visuals().dark_mode;
    let fill_a = ((if dark { 64.0 } else { 48.0 }) * alpha_scale).clamp(4.0, 255.0) as u8;
    let line_a = ((if dark { 125.0 } else { 96.0 }) * alpha_scale).clamp(8.0, 255.0) as u8;
    let base_rgb = if dark { 208 } else { 52 };
    let fill_col = Color32::from_rgba_unmultiplied(base_rgb, base_rgb, base_rgb, fill_a);
    let line_col = Color32::from_rgba_unmultiplied(base_rgb, base_rgb, base_rgb, line_a);

    let bins = hist.len();
    let bw = plot_rect.width() / (bins - 1).max(1) as f32;
    let h_avail = (plot_rect.height() - 4.0).max(2.0);
    let mut contour = Vec::with_capacity(bins);
    let mut mesh = egui::Mesh::default();
    let uv = egui::epaint::WHITE_UV;
    for (i, &val) in hist.iter().enumerate() {
        let norm = (val / max_bin).clamp(0.0, 1.0);
        let x = plot_rect.left() + i as f32 * bw;
        let top_y = plot_rect.bottom() - norm * h_avail;
        mesh.vertices.push(egui::epaint::Vertex {
            pos: egui::pos2(x, top_y),
            uv,
            color: fill_col,
        });
        mesh.vertices.push(egui::epaint::Vertex {
            pos: egui::pos2(x, plot_rect.bottom()),
            uv,
            color: fill_col,
        });
        if i > 0 {
            let b = (i as u32 - 1) * 2;
            mesh.indices.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
        }
        contour.push(egui::pos2(x, top_y));
    }
    painter.add(egui::Shape::mesh(mesh));
    if contour.len() >= 2 {
        painter.add(egui::Shape::line(contour, Stroke::new(1.0, line_col)));
    }
}

/// Renders a zero-banding smooth vertex-interpolated grayscale gradient mesh.
fn draw_gradient_mesh(
    painter: &egui::Painter,
    rect: egui::Rect,
    steps: usize,
    eval_luma: impl Fn(f32) -> f32,
) {
    let steps = steps.max(8);
    let mut mesh = egui::Mesh::default();
    let uv = egui::epaint::WHITE_UV;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = rect.left() + t * rect.width();
        let shade = (eval_luma(t).clamp(0.0, 1.0) * 240.0 + 8.0).clamp(0.0, 255.0) as u8;
        let col = Color32::from_gray(shade);
        mesh.vertices.push(egui::epaint::Vertex {
            pos: egui::pos2(x, rect.top()),
            uv,
            color: col,
        });
        mesh.vertices.push(egui::epaint::Vertex {
            pos: egui::pos2(x, rect.bottom()),
            uv,
            color: col,
        });
        if i > 0 {
            let b = (i as u32 - 1) * 2;
            mesh.indices.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
}

/// Compact inline numeric scrub field (horizontal drag to scrub, double-click to type).
fn mini_scrub_field(
    ui: &mut egui::Ui,
    id_salt: egui::Id,
    label: &str,
    value: &mut f32,
    min: f32,
    max: f32,
    width: f32,
) -> bool {
    let p = theme::palette_for_ui(ui);
    let span = (max - min).abs().max(1e-6);
    let mut changed = false;

    let edit_id = id_salt.with("edit");
    let mut editing = ui.data(|d| d.get_temp::<Option<String>>(edit_id)).flatten();

    if let Some(mut buf) = editing.take() {
        let te_resp = ui.add_sized(
            Vec2::new(width, 22.0),
            egui::TextEdit::singleline(&mut buf).align(egui::Align2::RIGHT_CENTER),
        );
        te_resp.request_focus();
        let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
        let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
        if enter {
            if let Ok(parsed) = buf.trim().parse::<f32>() {
                let clamped = parsed.clamp(min, max);
                if (clamped - *value).abs() > 1e-6 {
                    *value = clamped;
                    changed = true;
                }
            }
            ui.data_mut(|d| d.remove_temp::<Option<String>>(edit_id));
        } else if esc || te_resp.lost_focus() {
            ui.data_mut(|d| d.remove_temp::<Option<String>>(edit_id));
        } else {
            ui.data_mut(|d| d.insert_temp(edit_id, Some(buf)));
        }
        return changed;
    }

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 22.0), Sense::click_and_drag());
    let active = resp.hovered() || resp.dragged();
    let painter = ui.painter_at(rect);

    painter.rect(
        rect,
        CornerRadius::same(4),
        p.bg_base,
        Stroke::new(1.0, if active { p.border_strong } else { p.border_subtle }),
        egui::StrokeKind::Inside,
    );

    // Subtle bottom progress hairline
    let frac = ((*value - min) / span).clamp(0.0, 1.0);
    if frac > 0.005 {
        let line_x1 = rect.left() + 3.0 + (rect.width() - 6.0) * frac;
        painter.hline(
            (rect.left() + 3.0)..=line_x1,
            rect.bottom() - 2.0,
            Stroke::new(1.5, if active { p.accent } else { p.text_muted.gamma_multiply(0.6) }),
        );
    }

    painter.text(
        egui::pos2(rect.left() + 6.0, rect.center().y - 0.5),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(10.0),
        p.text_muted,
    );
    painter.text(
        egui::pos2(rect.right() - 6.0, rect.center().y - 0.5),
        egui::Align2::RIGHT_CENTER,
        format!("{:.2}", *value),
        egui::FontId::proportional(10.5),
        p.text_primary,
    );

    if resp.double_clicked() {
        ui.data_mut(|d| d.insert_temp(edit_id, Some(format!("{:.3}", *value))));
    } else if resp.dragged() {
        let fine = if ui.input(|i| i.modifiers.shift) { 0.2 } else { 1.0 };
        let delta = resp.drag_delta().x / width.max(40.0) * span * 0.75 * fine;
        let next = (*value + delta).clamp(min, max);
        if (next - *value).abs() > 1e-5 {
            *value = next;
            changed = true;
        }
    }

    changed
}

/// Sleek pentagon/teardrop pointer handle pointing up into a gradient track.
fn draw_teardrop_handle(
    painter: &egui::Painter,
    tip_x: f32,
    tip_y: f32,
    fill: Color32,
    outline: Color32,
    active: bool,
) {
    let hw = if active { 5.2 } else { 4.5 };
    let neck_y = tip_y + 4.5;
    let bot_y = tip_y + 11.5;
    let pts = vec![
        egui::pos2(tip_x, tip_y),
        egui::pos2(tip_x + hw, neck_y),
        egui::pos2(tip_x + hw, bot_y),
        egui::pos2(tip_x - hw, bot_y),
        egui::pos2(tip_x - hw, neck_y),
    ];
    if active {
        painter.circle_filled(
            egui::pos2(tip_x, (tip_y + bot_y) * 0.5),
            9.0,
            Color32::from_rgba_unmultiplied(255, 255, 255, 28),
        );
    }
    painter.add(egui::Shape::convex_polygon(
        pts,
        fill,
        Stroke::new(if active { 1.4 } else { 1.0 }, outline),
    ));
}

/// Draws a tiny non-blocking in-canvas value readout pill at the top-left of `plot_rect`.
fn draw_corner_pill(painter: &egui::Painter, plot_rect: egui::Rect, text: &str, dark: bool) {
    let bg = if dark {
        Color32::from_rgba_unmultiplied(16, 16, 16, 205)
    } else {
        Color32::from_rgba_unmultiplied(248, 248, 248, 215)
    };
    let fg = if dark {
        Color32::from_gray(236)
    } else {
        Color32::from_gray(24)
    };
    let border = if dark {
        Color32::from_gray(72)
    } else {
        Color32::from_gray(170)
    };
    let galley = painter.layout_no_wrap(text.to_string(), egui::FontId::proportional(9.5), fg);
    let pill_size = galley.size() + Vec2::new(10.0, 4.0);
    let pill_rect = egui::Rect::from_min_size(
        egui::pos2(plot_rect.left() + 5.0, plot_rect.top() + 4.0),
        pill_size,
    );
    painter.rect(
        pill_rect,
        CornerRadius::same(4),
        bg,
        Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );
    painter.galley(pill_rect.min + Vec2::new(5.0, 2.0), galley, fg);
}

/// Full Photoshop / Lightroom / Gaea-grade Levels UI with live elevation histogram,
/// smooth continuous gradient strip, non-clipping handles, compact inline inputs, and output bar.
fn draw_levels_editor(
    ui: &mut egui::Ui,
    id_salt: egui::Id,
    in_min: &mut f32,
    in_max: &mut f32,
    gamma: &mut f32,
    out_min: &mut f32,
    out_max: &mut f32,
    elev_hist: Option<&[f32; 64]>,
) -> bool {
    let p = theme::palette_for_ui(ui);
    let dark = ui.visuals().dark_mode;
    let mut changed = false;

    let w = ui.available_width().max(130.0);
    let inset = 8.0;
    let plot_w = (w - inset * 2.0).max(80.0);

    // 1) Input Histogram + Transfer Curve + Smooth Gradient + 3 Drag Handles
    let total_h = 84.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, total_h), Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    let plot_left = rect.left() + inset;
    let plot_right = rect.right() - inset;
    let hist_rect = egui::Rect::from_min_max(
        egui::pos2(plot_left, rect.top()),
        egui::pos2(plot_right, rect.top() + 52.0),
    );
    let grad_rect = egui::Rect::from_min_max(
        egui::pos2(plot_left, hist_rect.bottom() + 3.0),
        egui::pos2(plot_right, hist_rect.bottom() + 13.0),
    );
    let handle_tip_y = grad_rect.bottom() + 1.0;

    // Histogram frame + 25/50/75% guides + live elevation histogram
    painter.rect_filled(hist_rect, CornerRadius::same(4), p.bg_base);
    for i in 1..4 {
        let gx = plot_left + (i as f32 / 4.0) * plot_w;
        painter.vline(
            gx,
            hist_rect.y_range(),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(128, 128, 128, 28)),
        );
    }
    draw_histogram_backdrop(ui, &painter, hist_rect, elev_hist, 1.0);

    let lo = (*in_min).clamp(0.0, 0.98);
    let hi = (*in_max).max(lo + 0.02).clamp(0.02, 1.0);
    let g_val = (*gamma).clamp(0.15, 3.8);
    let inv_g = 1.0 / g_val;
    let mid_t = lo + (hi - lo) * 0.5f32.powf(g_val);

    let x_for = |t: f32| plot_left + t.clamp(0.0, 1.0) * plot_w;
    let x_lo = x_for(lo);
    let x_mid = x_for(mid_t);
    let x_hi = x_for(hi);

    // Darken clipped-out regions left of Black and right of White
    let clip_scrim = if dark {
        Color32::from_rgba_unmultiplied(0, 0, 0, 105)
    } else {
        Color32::from_rgba_unmultiplied(0, 0, 0, 38)
    };
    if x_lo > plot_left + 1.0 {
        painter.rect_filled(
            egui::Rect::from_min_max(hist_rect.min, egui::pos2(x_lo, hist_rect.bottom())),
            CornerRadius {
                nw: 4,
                ne: 0,
                sw: 4,
                se: 0,
            },
            clip_scrim,
        );
    }
    if x_hi < plot_right - 1.0 {
        painter.rect_filled(
            egui::Rect::from_min_max(egui::pos2(x_hi, hist_rect.top()), hist_rect.max),
            CornerRadius {
                nw: 0,
                ne: 4,
                sw: 0,
                se: 4,
            },
            clip_scrim,
        );
    }

    // Hairlines through histogram at Black / Gamma / White
    let guide_col = Color32::from_rgba_unmultiplied(160, 160, 160, 64);
    painter.vline(x_lo, hist_rect.y_range(), Stroke::new(1.0, guide_col));
    painter.vline(x_mid, hist_rect.y_range(), Stroke::new(1.0, guide_col));
    painter.vline(x_hi, hist_rect.y_range(), Stroke::new(1.0, guide_col));

    // Transfer curve overlay inside histogram box
    let accent = cat_color(ModifierCategory::Tone);
    let curve_samples = 64usize;
    let mut curve_pts = Vec::with_capacity(curve_samples + 1);
    for i in 0..=curve_samples {
        let t = i as f32 / curve_samples as f32;
        let remapped = ((t - lo) / (hi - lo)).clamp(0.0, 1.0).powf(inv_g);
        let out_y = (*out_min + remapped * (*out_max - *out_min)).clamp(0.0, 1.0);
        curve_pts.push(egui::pos2(
            plot_left + t * plot_w,
            hist_rect.bottom() - 1.5 - out_y * (hist_rect.height() - 3.0),
        ));
    }
    painter.add(egui::Shape::line(curve_pts, Stroke::new(1.6, accent)));
    painter.rect_stroke(
        hist_rect,
        CornerRadius::same(4),
        Stroke::new(1.0, p.border_subtle),
        egui::StrokeKind::Inside,
    );

    // Smooth continuous gradient strip (vertex-interpolated Mesh)
    draw_gradient_mesh(&painter, grad_rect, 64, |t| {
        ((t - lo) / (hi - lo)).clamp(0.0, 1.0).powf(inv_g)
    });
    painter.rect_stroke(
        grad_rect,
        CornerRadius::same(2),
        Stroke::new(1.0, p.border_subtle),
        egui::StrokeKind::Inside,
    );

    // Handle interaction: 0 = in_min, 1 = gamma, 2 = in_max
    let drag_id = id_salt.with("lvl-drag");
    let mut active_handle = ui.data(|d| d.get_temp::<Option<u8>>(drag_id)).flatten();
    let pick_handle = |pos: egui::Pos2| -> u8 {
        let d_lo = (pos.x - x_lo).abs();
        let d_mid = (pos.x - x_mid).abs();
        let d_hi = (pos.x - x_hi).abs();
        if d_mid <= d_lo && d_mid <= d_hi {
            1
        } else if d_lo <= d_hi {
            0
        } else {
            2
        }
    };

    if resp.drag_started() {
        if let Some(pos) = resp.interact_pointer_pos() {
            active_handle = Some(pick_handle(pos));
            ui.data_mut(|d| d.insert_temp(drag_id, active_handle));
        }
    }
    if resp.dragged() {
        if let (Some(handle), Some(pos)) = (active_handle, resp.interact_pointer_pos()) {
            let t = ((pos.x - plot_left) / plot_w).clamp(0.0, 1.0);
            match handle {
                0 => {
                    let next = t.min(*in_max - 0.02).clamp(0.0, 0.98);
                    if (next - *in_min).abs() > 1e-4 {
                        *in_min = next;
                        changed = true;
                    }
                }
                2 => {
                    let next = t.max(*in_min + 0.02).clamp(0.02, 1.0);
                    if (next - *in_max).abs() > 1e-4 {
                        *in_max = next;
                        changed = true;
                    }
                }
                _ => {
                    let span = (*in_max - *in_min).max(0.02);
                    let frac = ((t - *in_min) / span).clamp(0.04, 0.96);
                    let next_g = (frac.ln() / 0.5f32.ln()).clamp(0.15, 3.8);
                    if (next_g - *gamma).abs() > 1e-3 {
                        *gamma = next_g;
                        changed = true;
                    }
                }
            }
        }
    }
    if resp.drag_stopped() {
        ui.data_mut(|d| d.remove_temp::<Option<u8>>(drag_id));
        active_handle = None;
    }

    let hover_handle = active_handle.or_else(|| {
        resp.hover_pos()
            .filter(|pos| pos.y >= grad_rect.top() - 4.0)
            .map(pick_handle)
    });

    // Subtle track under handles + 3 teardrop handles
    painter.hline(
        plot_left..=plot_right,
        handle_tip_y + 11.5,
        Stroke::new(1.0, p.border_subtle),
    );
    draw_teardrop_handle(
        &painter,
        x_lo,
        handle_tip_y,
        Color32::from_gray(24),
        Color32::from_gray(210),
        hover_handle == Some(0),
    );
    draw_teardrop_handle(
        &painter,
        x_mid,
        handle_tip_y,
        Color32::from_gray(138),
        Color32::WHITE,
        hover_handle == Some(1),
    );
    draw_teardrop_handle(
        &painter,
        x_hi,
        handle_tip_y,
        Color32::from_gray(244),
        Color32::from_gray(42),
        hover_handle == Some(2),
    );

    if let Some(h) = hover_handle {
        let msg = match h {
            0 => format!("Black {:.2}", *in_min),
            1 => format!("Gamma {:.2}", *gamma),
            _ => format!("White {:.2}", *in_max),
        };
        draw_corner_pill(&painter, hist_rect, &msg, dark);
    }

    ui.add_space(4.0);

    // 2) Compact 3-Column Inline Scrubbable Inputs: Blk | Gam | Wht
    let col_gap = 4.0;
    let col_w = ((w - col_gap * 2.0) / 3.0).max(40.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = col_gap;
        if mini_scrub_field(ui, id_salt.with("blk"), "Blk", in_min, 0.0, 0.98, col_w) {
            if *in_max < *in_min + 0.02 {
                *in_max = (*in_min + 0.02).min(1.0);
            }
            changed = true;
        }
        changed |= mini_scrub_field(ui, id_salt.with("gam"), "Gam", gamma, 0.15, 3.8, col_w);
        if mini_scrub_field(ui, id_salt.with("wht"), "Wht", in_max, 0.02, 1.0, col_w) {
            if *in_min > *in_max - 0.02 {
                *in_min = (*in_max - 0.02).max(0.0);
            }
            changed = true;
        }
    });

    ui.add_space(6.0);

    // 3) Compact Output Range Bar + 2-Column Inline Scrubbable Readout
    ui.label(
        egui::RichText::new("OUTPUT RANGE")
            .font(icons::semibold_font_id(10.0))
            .color(p.text_muted),
    );
    ui.add_space(2.0);

    let (out_rect, out_resp) = ui.allocate_exact_size(Vec2::new(w, 24.0), Sense::click_and_drag());
    let out_painter = ui.painter_at(out_rect);
    let out_grad_rect = egui::Rect::from_min_max(
        egui::pos2(out_rect.left() + inset, out_rect.top()),
        egui::pos2(out_rect.right() - inset, out_rect.top() + 9.0),
    );
    let out_tip_y = out_grad_rect.bottom() + 1.0;

    draw_gradient_mesh(&out_painter, out_grad_rect, 48, |t| t);
    out_painter.rect_stroke(
        out_grad_rect,
        CornerRadius::same(2),
        Stroke::new(1.0, p.border_subtle),
        egui::StrokeKind::Inside,
    );

    let ox_for = |v: f32| out_grad_rect.left() + v.clamp(0.0, 1.0) * out_grad_rect.width();
    let ox_min = ox_for(*out_min);
    let ox_max = ox_for((*out_max).clamp(0.0, 1.0));

    let out_drag_id = id_salt.with("lvl-out-drag");
    let mut out_active = ui.data(|d| d.get_temp::<Option<u8>>(out_drag_id)).flatten();
    let pick_out = |pos: egui::Pos2| -> u8 {
        if (pos.x - ox_min).abs() <= (pos.x - ox_max).abs() {
            0
        } else {
            1
        }
    };
    if out_resp.drag_started() {
        if let Some(pos) = out_resp.interact_pointer_pos() {
            out_active = Some(pick_out(pos));
            ui.data_mut(|d| d.insert_temp(out_drag_id, out_active));
        }
    }
    if out_resp.dragged() {
        if let (Some(h), Some(pos)) = (out_active, out_resp.interact_pointer_pos()) {
            let t = ((pos.x - out_grad_rect.left()) / out_grad_rect.width().max(1.0))
                .clamp(0.0, 1.0);
            if h == 0 {
                if (t - *out_min).abs() > 1e-4 {
                    *out_min = t;
                    changed = true;
                }
            } else if (t - *out_max).abs() > 1e-4 {
                *out_max = t;
                changed = true;
            }
        }
    }
    if out_resp.drag_stopped() {
        ui.data_mut(|d| d.remove_temp::<Option<u8>>(out_drag_id));
        out_active = None;
    }

    let out_hover = out_active.or_else(|| out_resp.hover_pos().map(pick_out));
    draw_teardrop_handle(
        &out_painter,
        ox_min,
        out_tip_y,
        Color32::from_gray(24),
        Color32::from_gray(210),
        out_hover == Some(0),
    );
    draw_teardrop_handle(
        &out_painter,
        ox_max,
        out_tip_y,
        Color32::from_gray(244),
        Color32::from_gray(42),
        out_hover == Some(1),
    );

    ui.add_space(3.0);
    let out_col_w = ((w - col_gap) / 2.0).max(52.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = col_gap;
        changed |= mini_scrub_field(ui, id_salt.with("omin"), "Out Min", out_min, 0.0, 1.0, out_col_w);
        changed |= mini_scrub_field(ui, id_salt.with("omax"), "Out Max", out_max, 0.0, 1.5, out_col_w);
    });

    changed
}

/// Interactive multi-point Spline Curve editor with live histogram backdrop, inset plot,
/// monotone cubic interpolation, presets, and non-blocking corner telemetry.
fn draw_spline_curve_editor(
    ui: &mut egui::Ui,
    id_salt: egui::Id,
    points: &mut Vec<[f32; 2]>,
    elev_hist: Option<&[f32; 64]>,
) -> bool {
    let p = theme::palette_for_ui(ui);
    let dark = ui.visuals().dark_mode;
    let mut changed = false;

    if points.len() < 2 {
        *points = vec![[0.0, 0.0], [1.0, 1.0]];
        changed = true;
    }

    // One-click shaping presets across full width
    let presets: [(&str, &[[f32; 2]]); 6] = [
        ("Linear", &[[0.0, 0.0], [1.0, 1.0]]),
        ("S", &[[0.0, 0.0], [0.28, 0.14], [0.72, 0.86], [1.0, 1.0]]),
        ("In", &[[0.0, 0.0], [0.45, 0.18], [0.78, 0.55], [1.0, 1.0]]),
        ("Out", &[[0.0, 0.0], [0.22, 0.48], [0.55, 0.84], [1.0, 1.0]]),
        ("Plat", &[[0.0, 0.0], [0.35, 0.72], [0.72, 0.74], [1.0, 0.96]]),
        ("Ridge", &[[0.0, 0.0], [0.5, 0.98], [1.0, 0.05]]),
    ];
    let avail_w = ui.available_width().max(120.0);
    let gap = 3.0;
    let btn_w = ((avail_w - gap * (presets.len() as f32 - 1.0)) / presets.len() as f32).max(24.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(gap, 3.0);
        for (name, pts) in presets {
            if ui
                .add(
                    egui::Button::new(egui::RichText::new(name).size(10.0).color(p.text_primary))
                        .fill(p.bg_base)
                        .stroke(Stroke::new(1.0, p.border_subtle))
                        .corner_radius(CornerRadius::same(4))
                        .min_size(Vec2::new(btn_w, 20.0)),
                )
                .clicked()
            {
                *points = pts.to_vec();
                changed = true;
            }
        }
    });
    ui.add_space(5.0);

    let outer_w = ui.available_width().max(120.0);
    let outer_h = 128.0;
    let (outer_rect, resp) =
        ui.allocate_exact_size(Vec2::new(outer_w, outer_h), Sense::click_and_drag());
    let painter = ui.painter_at(outer_rect);

    painter.rect(
        outer_rect,
        CornerRadius::same(5),
        p.bg_base,
        Stroke::new(1.0, p.border_subtle),
        egui::StrokeKind::Inside,
    );

    // Inset inner plotting bounds so endpoint handles at [0,0] and [1,1] never clip
    let plot_rect = outer_rect.shrink(6.0);
    let to_screen = |pt: [f32; 2]| {
        egui::pos2(
            plot_rect.left() + pt[0].clamp(0.0, 1.0) * plot_rect.width(),
            plot_rect.bottom() - pt[1].clamp(0.0, 1.0) * plot_rect.height(),
        )
    };
    let to_norm = |pos: egui::Pos2| {
        [
            ((pos.x - plot_rect.left()) / plot_rect.width().max(1.0)).clamp(0.0, 1.0),
            ((plot_rect.bottom() - pos.y) / plot_rect.height().max(1.0)).clamp(0.0, 1.0),
        ]
    };

    // Soft elevation histogram behind grid
    draw_histogram_backdrop(ui, &painter, plot_rect, elev_hist, 0.72);

    // 4x4 grid + diagonal identity reference
    for i in 1..4 {
        let t = i as f32 / 4.0;
        let x = plot_rect.left() + t * plot_rect.width();
        let y = plot_rect.top() + t * plot_rect.height();
        let col = Color32::from_rgba_unmultiplied(128, 128, 128, 34);
        painter.vline(x, plot_rect.y_range(), Stroke::new(1.0, col));
        painter.hline(plot_rect.x_range(), y, Stroke::new(1.0, col));
    }
    painter.line_segment(
        [plot_rect.left_bottom(), plot_rect.right_top()],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(140, 140, 140, 56)),
    );

    // Curve polyline + subtle fill
    let samples = 72usize;
    let accent = cat_color(ModifierCategory::Shape);
    let mut curve_pts = Vec::with_capacity(samples + 1);
    for i in 0..=samples {
        let x = i as f32 / samples as f32;
        let y = eval_spline_curve(points, x);
        curve_pts.push(to_screen([x, y]));
    }
    let fill_col = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 26);
    let mut fill_mesh = egui::Mesh::default();
    let uv = egui::epaint::WHITE_UV;
    for (i, &sp) in curve_pts.iter().enumerate() {
        fill_mesh.vertices.push(egui::epaint::Vertex {
            pos: sp,
            uv,
            color: fill_col,
        });
        fill_mesh.vertices.push(egui::epaint::Vertex {
            pos: egui::pos2(sp.x, plot_rect.bottom()),
            uv,
            color: Color32::TRANSPARENT,
        });
        if i > 0 {
            let b = (i as u32 - 1) * 2;
            fill_mesh
                .indices
                .extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
        }
    }
    painter.add(egui::Shape::mesh(fill_mesh));
    painter.add(egui::Shape::line(curve_pts, Stroke::new(2.0, accent)));

    // Drag / click / remove control point interaction
    let drag_id = id_salt.with("curve-drag");
    let mut dragged_idx = ui.data(|d| d.get_temp::<Option<usize>>(drag_id)).flatten();

    let hit_radius = 10.0;
    let nearest_pt = |pos: egui::Pos2, pts: &[[f32; 2]]| -> Option<(usize, f32)> {
        pts.iter()
            .enumerate()
            .map(|(i, &pt)| (i, to_screen(pt).distance(pos)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    };

    if resp.drag_started() {
        if let Some(pos) = resp.interact_pointer_pos() {
            if let Some((idx, dist)) = nearest_pt(pos, points) {
                if dist <= hit_radius {
                    dragged_idx = Some(idx);
                    ui.data_mut(|d| d.insert_temp(drag_id, dragged_idx));
                }
            }
        }
    }
    if resp.dragged() {
        if let (Some(idx), Some(pos)) = (dragged_idx, resp.interact_pointer_pos()) {
            let mut np = to_norm(pos);
            let n = points.len();
            if idx == 0 {
                np[0] = np[0]
                    .min(points.get(1).map(|pt| pt[0] - 0.02).unwrap_or(0.0))
                    .max(0.0);
            } else if idx + 1 == n {
                np[0] = np[0].max(points[idx - 1][0] + 0.02).min(1.0);
            } else {
                np[0] = np[0].clamp(points[idx - 1][0] + 0.02, points[idx + 1][0] - 0.02);
            }
            if (points[idx][0] - np[0]).abs() > 1e-4 || (points[idx][1] - np[1]).abs() > 1e-4 {
                points[idx] = np;
                changed = true;
            }
        }
    }
    if resp.drag_stopped() {
        ui.data_mut(|d| d.remove_temp::<Option<usize>>(drag_id));
        dragged_idx = None;
    }

    if resp.secondary_clicked() || resp.double_clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            if let Some((idx, dist)) = nearest_pt(pos, points) {
                if dist <= hit_radius && idx > 0 && idx + 1 < points.len() && points.len() > 2 {
                    points.remove(idx);
                    changed = true;
                }
            }
        }
    } else if resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let hit_existing = nearest_pt(pos, points)
                .map(|(_, d)| d <= hit_radius)
                .unwrap_or(false);
            if !hit_existing && points.len() < 12 {
                let np = to_norm(pos);
                points.push(np);
                points.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
                changed = true;
            }
        }
    }

    // Draw control handles + track active handle for non-blocking pill
    let hover_pos = resp.hover_pos();
    let mut active_pt: Option<[f32; 2]> = None;
    for (i, &pt) in points.iter().enumerate() {
        let sp = to_screen(pt);
        let is_active = dragged_idx == Some(i)
            || hover_pos.map(|hp| hp.distance(sp) <= hit_radius).unwrap_or(false);
        if is_active {
            active_pt = Some(pt);
            painter.circle_filled(
                sp,
                7.5,
                Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 72),
            );
        }
        painter.circle_filled(sp, if is_active { 4.8 } else { 3.8 }, Color32::WHITE);
        painter.circle_stroke(sp, if is_active { 4.8 } else { 3.8 }, Stroke::new(1.5, accent));
    }

    if let Some(pt) = active_pt {
        draw_corner_pill(
            &painter,
            plot_rect,
            &format!("{:.2} -> {:.2}", pt[0], pt[1]),
            dark,
        );
    }

    ui.add_space(3.0);
    ui.label(
        egui::RichText::new("Click empty to add · Double/Right-click to remove")
            .size(9.5)
            .color(p.text_muted),
    );
    changed
}

/// Interactive Clamp range editor with live histogram clip zones & compact inline fields.
fn draw_clamp_editor(
    ui: &mut egui::Ui,
    id_salt: egui::Id,
    min_v: &mut f32,
    max_v: &mut f32,
    elev_hist: Option<&[f32; 64]>,
) -> bool {
    let p = theme::palette_for_ui(ui);
    let dark = ui.visuals().dark_mode;
    let accent = cat_color(ModifierCategory::Tone);
    let mut changed = false;

    let w = ui.available_width().max(120.0);
    let inset = 8.0;
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 34.0), Sense::click_and_drag());
    let painter = ui.painter_at(rect);

    let plot_rect = egui::Rect::from_min_max(
        egui::pos2(rect.left() + inset, rect.top()),
        egui::pos2(rect.right() - inset, rect.bottom()),
    );
    painter.rect_filled(plot_rect, CornerRadius::same(4), p.bg_base);
    draw_histogram_backdrop(ui, &painter, plot_rect, elev_hist, 0.9);

    let lo = (*min_v).clamp(0.0, 1.0);
    let hi = (*max_v).max(lo).clamp(0.0, 1.0);
    let x_lo = plot_rect.left() + lo * plot_rect.width();
    let x_hi = plot_rect.left() + hi * plot_rect.width();

    let scrim = if dark {
        Color32::from_rgba_unmultiplied(0, 0, 0, 110)
    } else {
        Color32::from_rgba_unmultiplied(0, 0, 0, 40)
    };
    if x_lo > plot_rect.left() + 1.0 {
        painter.rect_filled(
            egui::Rect::from_min_max(plot_rect.min, egui::pos2(x_lo, plot_rect.bottom())),
            CornerRadius {
                nw: 4,
                ne: 0,
                sw: 4,
                se: 0,
            },
            scrim,
        );
    }
    if x_hi < plot_rect.right() - 1.0 {
        painter.rect_filled(
            egui::Rect::from_min_max(egui::pos2(x_hi, plot_rect.top()), plot_rect.max),
            CornerRadius {
                nw: 0,
                ne: 4,
                sw: 0,
                se: 4,
            },
            scrim,
        );
    }

    let drag_id = id_salt.with("clamp-drag");
    let mut active = ui.data(|d| d.get_temp::<Option<u8>>(drag_id)).flatten();
    let pick = |pos: egui::Pos2| -> u8 {
        if (pos.x - x_lo).abs() <= (pos.x - x_hi).abs() {
            0
        } else {
            1
        }
    };
    if resp.drag_started() {
        if let Some(pos) = resp.interact_pointer_pos() {
            active = Some(pick(pos));
            ui.data_mut(|d| d.insert_temp(drag_id, active));
        }
    }
    if resp.dragged() {
        if let (Some(h), Some(pos)) = (active, resp.interact_pointer_pos()) {
            let t = ((pos.x - plot_rect.left()) / plot_rect.width().max(1.0)).clamp(0.0, 1.0);
            if h == 0 {
                let next = t.min(*max_v);
                if (next - *min_v).abs() > 1e-4 {
                    *min_v = next;
                    changed = true;
                }
            } else {
                let next = t.max(*min_v);
                if (next - *max_v).abs() > 1e-4 {
                    *max_v = next;
                    changed = true;
                }
            }
        }
    }
    if resp.drag_stopped() {
        ui.data_mut(|d| d.remove_temp::<Option<u8>>(drag_id));
        active = None;
    }

    let hover = active.or_else(|| resp.hover_pos().map(pick));
    painter.vline(
        x_lo,
        plot_rect.y_range(),
        Stroke::new(if hover == Some(0) { 2.2 } else { 1.5 }, accent),
    );
    painter.vline(
        x_hi,
        plot_rect.y_range(),
        Stroke::new(if hover == Some(1) { 2.2 } else { 1.5 }, accent),
    );
    painter.rect_stroke(
        plot_rect,
        CornerRadius::same(4),
        Stroke::new(1.0, p.border_subtle),
        egui::StrokeKind::Inside,
    );

    if let Some(h) = hover {
        let msg = if h == 0 {
            format!("Min {:.2}", *min_v)
        } else {
            format!("Max {:.2}", *max_v)
        };
        draw_corner_pill(&painter, plot_rect, &msg, dark);
    }

    ui.add_space(4.0);
    let gap = 4.0;
    let col_w = ((w - gap) / 2.0).max(52.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        if mini_scrub_field(ui, id_salt.with("cmin"), "Min", min_v, 0.0, 1.0, col_w) {
            if *max_v < *min_v {
                *max_v = *min_v;
            }
            changed = true;
        }
        if mini_scrub_field(ui, id_salt.with("cmax"), "Max", max_v, 0.0, 1.5, col_w) {
            if *min_v > *max_v {
                *min_v = (*max_v).min(1.0);
            }
            changed = true;
        }
    });

    changed
}

/// Compact non-interactive live histogram + transfer curve preview for shaping modifiers.
fn draw_transfer_preview(
    ui: &mut egui::Ui,
    elev_hist: Option<&[f32; 64]>,
    accent: Color32,
    eval_fn: impl Fn(f32) -> f32,
) {
    let p = theme::palette_for_ui(ui);
    let w = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 36.0), Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect(
        rect,
        CornerRadius::same(4),
        p.bg_base,
        Stroke::new(1.0, p.border_subtle),
        egui::StrokeKind::Inside,
    );
    let plot_rect = rect.shrink2(Vec2::new(4.0, 2.0));
    draw_histogram_backdrop(ui, &painter, plot_rect, elev_hist, 0.8);
    painter.line_segment(
        [plot_rect.left_bottom(), plot_rect.right_top()],
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(140, 140, 140, 42)),
    );

    let samples = 64usize;
    let mut pts = Vec::with_capacity(samples + 1);
    for i in 0..=samples {
        let x = i as f32 / samples as f32;
        let y = eval_fn(x).clamp(0.0, 1.0);
        pts.push(egui::pos2(
            plot_rect.left() + x * plot_rect.width(),
            plot_rect.bottom() - y * plot_rect.height(),
        ));
    }
    painter.add(egui::Shape::line(pts, Stroke::new(1.6, accent)));
}

fn schlick_bias(b: f32, x: f32) -> f32 {
    let b = b.clamp(0.001, 0.999);
    x / (((1.0 / b - 2.0) * (1.0 - x)) + 1.0)
}

fn schlick_gain(g: f32, x: f32) -> f32 {
    if x < 0.5 {
        schlick_bias(1.0 - g, 2.0 * x) * 0.5
    } else {
        1.0 - schlick_bias(1.0 - g, 2.0 - 2.0 * x) * 0.5
    }
}

pub(crate) fn draw_modifier_body(
    ui: &mut egui::Ui,
    card_id: egui::Id,
    m: &mut InlineModifier,
    elev_hist: Option<&[f32; 64]>,
) -> bool {
    let mut changed = false;
    let key = format!("{card_id:?}");
    ui.spacing_mut().item_spacing.y = 6.0;
    match m {
        InlineModifier::Levels {
            in_min,
            in_max,
            gamma,
            out_min,
            out_max,
        } => {
            changed |= draw_levels_editor(
                ui, card_id, in_min, in_max, gamma, out_min, out_max, elev_hist,
            );
        }
        InlineModifier::SplineCurve { points } => {
            changed |= draw_spline_curve_editor(ui, card_id, points, elev_hist);
        }
        InlineModifier::Clamp { min, max } => {
            changed |= draw_clamp_editor(ui, card_id, min, max, elev_hist);
        }
        InlineModifier::BiasGain { bias, gain } => {
            let b = *bias;
            let g = *gain;
            draw_transfer_preview(ui, elev_hist, cat_color(ModifierCategory::Shape), |x| {
                schlick_gain(g, schlick_bias(b, x))
            });
            changed |= studio_float_slider(
                ui,
                &format!("{key}-bias"),
                "Bias",
                bias,
                0.01,
                0.99,
                "",
                "Shifts midtone distribution lower/higher",
            );
            changed |= studio_float_slider(
                ui,
                &format!("{key}-gain"),
                "Gain",
                gain,
                0.01,
                0.99,
                "",
                "S-curve contrast steepness",
            );
        }
        InlineModifier::Terrace { steps, sharpness } => {
            let st_f = (*steps).max(2) as f32;
            let sh = (*sharpness).clamp(0.0, 1.0);
            draw_transfer_preview(ui, elev_hist, cat_color(ModifierCategory::Shape), |x| {
                let s = x * st_f;
                let base = s.floor();
                let frac = s - base;
                let shaped = if sh > 0.01 {
                    let p = 1.0 + sh * 8.0;
                    frac.powf(p)
                } else {
                    frac
                };
                ((base + shaped) / st_f).clamp(0.0, 1.0)
            });
            let mut st = *steps as i64;
            if studio_int_slider(
                ui,
                &format!("{key}-steps"),
                "Steps",
                &mut st,
                2,
                32,
                "",
                "Number of terrace ledges",
            ) {
                *steps = st.clamp(2, 32) as u32;
                changed = true;
            }
            changed |= studio_float_slider(
                ui,
                &format!("{key}-sharp"),
                "Sharpness",
                sharpness,
                0.0,
                1.0,
                "",
                "Edge sharpness & blend",
            );
        }
        InlineModifier::Smooth { radius } => {
            let mut r = *radius as i64;
            if studio_int_slider(
                ui,
                &format!("{key}-rad"),
                "Radius",
                &mut r,
                1,
                12,
                "px",
                "Box blur kernel radius",
            ) {
                *radius = r.clamp(1, 12) as u32;
                changed = true;
            }
        }
        InlineModifier::Sharpen { strength } => {
            changed |= studio_float_slider(
                ui,
                &format!("{key}-str"),
                "Strength",
                strength,
                0.0,
                4.0,
                "",
                "Unsharp mask enhancement factor",
            );
        }
        InlineModifier::Flip { flip_x, flip_y } => {
            param_row_layout(ui, "Axis", "Mirror axes", |ui, _| {
                ui.horizontal(|ui| {
                    changed |= ui.checkbox(flip_x, "X").changed();
                    changed |= ui.checkbox(flip_y, "Y").changed();
                });
            });
        }
        InlineModifier::Curve { gamma, strength } => {
            let gv = (*gamma).max(0.05);
            let sv = (*strength).clamp(0.0, 1.0);
            draw_transfer_preview(ui, elev_hist, cat_color(ModifierCategory::Shape), |x| {
                let c = x.clamp(0.0, 1.0).powf(gv);
                x + (c - x) * sv
            });
            changed |= studio_float_slider(
                ui,
                &format!("{key}-gamma"),
                "Gamma",
                gamma,
                0.15,
                4.0,
                "",
                "Power-law exponent",
            );
            changed |= studio_float_slider(
                ui,
                &format!("{key}-str"),
                "Blend",
                strength,
                0.0,
                1.0,
                "",
                "Blend with original height",
            );
        }
        InlineModifier::Equalize { strength } => {
            changed |= studio_float_slider(
                ui,
                &format!("{key}-str"),
                "Strength",
                strength,
                0.0,
                1.0,
                "",
                "Histogram equalization blend",
            );
        }
        InlineModifier::Contrast { contrast, pivot } => {
            let cv = *contrast;
            let pv = *pivot;
            draw_transfer_preview(ui, elev_hist, cat_color(ModifierCategory::Tone), |x| {
                (pv + (x - pv) * cv).clamp(0.0, 1.0)
            });
            changed |= studio_float_slider(
                ui,
                &format!("{key}-cnt"),
                "Contrast",
                contrast,
                0.0,
                4.0,
                "",
                "Multiplier around pivot",
            );
            changed |= studio_float_slider(
                ui,
                &format!("{key}-piv"),
                "Pivot",
                pivot,
                0.0,
                1.0,
                "",
                "Neutral pivot elevation",
            );
        }
        InlineModifier::HeightScale { scale, offset } => {
            changed |= studio_float_slider(
                ui,
                &format!("{key}-sc"),
                "Scale",
                scale,
                0.0,
                3.0,
                "x",
                "Vertical height multiplier",
            );
            changed |= studio_float_slider(
                ui,
                &format!("{key}-off"),
                "Offset",
                offset,
                -0.8,
                0.8,
                "",
                "Vertical additive shift",
            );
        }
        InlineModifier::Fold {
            threshold,
            strength,
        } => {
            let th = *threshold;
            let st = (*strength).clamp(0.0, 1.0);
            draw_transfer_preview(ui, elev_hist, cat_color(ModifierCategory::Shape), |x| {
                let folded = if x > th { (th - (x - th)).max(0.0) } else { x };
                x + (folded - x) * st
            });
            changed |= studio_float_slider(
                ui,
                &format!("{key}-th"),
                "Threshold",
                threshold,
                0.05,
                1.2,
                "",
                "Height above which peaks fold down",
            );
            changed |= studio_float_slider(
                ui,
                &format!("{key}-str"),
                "Blend",
                strength,
                0.0,
                1.0,
                "",
                "Fold blend strength",
            );
        }
        InlineModifier::Inflate { strength, radius } => {
            changed |= studio_float_slider(
                ui,
                &format!("{key}-str"),
                "Strength",
                strength,
                -1.0,
                1.0,
                "",
                "Positive inflates crests, negative pinches/erodes",
            );
            let mut r = *radius as i64;
            if studio_int_slider(
                ui,
                &format!("{key}-rad"),
                "Radius",
                &mut r,
                1,
                8,
                "px",
                "Morphological filter radius",
            ) {
                *radius = r.clamp(1, 8) as u32;
                changed = true;
            }
        }
        InlineModifier::Abs { pivot, invert } => {
            changed |= studio_float_slider(
                ui,
                &format!("{key}-piv"),
                "Pivot",
                pivot,
                0.0,
                1.0,
                "",
                "Mirror reflection plane elevation",
            );
            param_row_layout(ui, "Ridge Mode", "Invert folded valleys into ridges", |ui, _| {
                changed |= ui.checkbox(invert, "Invert").changed();
            });
        }
        InlineModifier::Quantize { levels, blend } => {
            let lv_f = (*levels).max(2) as f32;
            let bl = (*blend).clamp(0.0, 1.0);
            draw_transfer_preview(ui, elev_hist, cat_color(ModifierCategory::Shape), |x| {
                let q = (x * (lv_f - 1.0)).round() / (lv_f - 1.0);
                x + (q - x) * bl
            });
            let mut lv = *levels as i64;
            if studio_int_slider(
                ui,
                &format!("{key}-lv"),
                "Levels",
                &mut lv,
                2,
                64,
                "",
                "Number of discrete elevation steps",
            ) {
                *levels = lv.clamp(2, 64) as u32;
                changed = true;
            }
            changed |= studio_float_slider(
                ui,
                &format!("{key}-bl"),
                "Blend",
                blend,
                0.0,
                1.0,
                "",
                "Blend with unquantized input",
            );
        }
        InlineModifier::MicroDetail {
            amplitude,
            frequency,
            seed,
        } => {
            changed |= studio_float_slider(
                ui,
                &format!("{key}-amp"),
                "Amplitude",
                amplitude,
                0.0,
                0.25,
                "",
                "Micro-relief noise height",
            );
            changed |= studio_float_slider(
                ui,
                &format!("{key}-freq"),
                "Frequency",
                frequency,
                2.0,
                96.0,
                "",
                "Micro-relief spatial frequency",
            );
            let mut sd = *seed as i64;
            if studio_int_slider(
                ui,
                &format!("{key}-seed"),
                "Seed",
                &mut sd,
                0,
                999,
                "",
                "Noise pattern seed",
            ) {
                *seed = sd.max(0) as u32;
                changed = true;
            }
        }
        InlineModifier::EdgeFalloff {
            width,
            power,
            radial,
        } => {
            changed |= studio_float_slider(
                ui,
                &format!("{key}-w"),
                "Width",
                width,
                0.02,
                0.5,
                "",
                "Normalized margin width from edge",
            );
            changed |= studio_float_slider(
                ui,
                &format!("{key}-pw"),
                "Power",
                power,
                0.2,
                5.0,
                "",
                "Falloff curve steepness",
            );
            param_row_layout(ui, "Radial", "Circular island mask vs box border", |ui, _| {
                changed |= ui.checkbox(radial, "Circle").changed();
            });
        }
        InlineModifier::Invert | InlineModifier::AutoLevel | InlineModifier::DropToFloor => {}
    }
    changed
}

pub fn show_modifiers_section(
    ui: &mut egui::Ui,
    node_id: NodeId,
    modifiers: &mut Vec<InlineModifier>,
    muted: &mut Vec<bool>,
    elev_hist: Option<&[f32; 64]>,
) -> bool {
    let p = theme::palette_for_ui(ui);
    if muted.len() < modifiers.len() {
        muted.resize(modifiers.len(), false);
    } else if muted.len() > modifiers.len() {
        muted.truncate(modifiers.len());
    }

    let mut changed = false;
    let total = modifiers.len();
    let active_count = muted.iter().filter(|&&m| !m).count();

    let sec_open_id = ui.make_persistent_id(("mods-section-open", node_id));
    let mut section_open = ui
        .data(|d| d.get_temp::<bool>(sec_open_id))
        .unwrap_or(total > 0);

    // Header divider + section title (using Lucide Chevron icon — never raw Unicode) + count pill + Add button
    let div_r = ui.available_rect_before_wrap();
    ui.painter().hline(
        div_r.x_range(),
        div_r.top(),
        Stroke::new(1.0, p.border_subtle),
    );
    ui.add_space(8.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let chev_icon = if section_open {
            Icon::ChevronDown
        } else {
            Icon::ChevronRight
        };
        let mut toggle_section = ui
            .add(
                egui::Label::new(icons::rich(chev_icon, 13.0, p.text_muted)).sense(Sense::click()),
            )
            .clicked();
        toggle_section |= ui
            .add(
                egui::Label::new(
                    egui::RichText::new("MODIFIERS")
                        .font(icons::semibold_font_id(10.0))
                        .color(p.text_muted),
                )
                .sense(Sense::click()),
            )
            .on_hover_text("Toggle Modifiers Stack")
            .clicked();
        if toggle_section {
            section_open = !section_open;
            ui.data_mut(|d| d.insert_temp(sec_open_id, section_open));
        }

        let badge_txt = if active_count == total {
            format!("{total}")
        } else {
            format!("{active_count}/{total}")
        };
        let badge_bg = if total > 0 { p.bg_elevated } else { p.bg_base };
        egui::Frame::NONE
            .fill(badge_bg)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(6, 1))
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(badge_txt)
                        .size(10.0)
                        .color(if total > 0 { p.text_primary } else { p.text_muted }),
                );
            });

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let add_id = ui.make_persistent_id(("mods-add-popup", node_id));
            let search_id = ui.make_persistent_id(("mods-add-search", node_id));
            let add_open = egui::Popup::is_id_open(ui.ctx(), add_id);
            let add_resp = icons::icon_text_button(
                ui,
                Icon::Plus,
                "Add",
                add_open,
                "Add Inline Modifier to Stack",
            );
            egui::Popup::from_toggle_button_response(&add_resp)
                .id(add_id)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    ui.set_min_width(272.0);
                    ui.set_max_width(292.0);

                    // Top search input
                    let mut query = ui
                        .data(|d| d.get_temp::<String>(search_id))
                        .unwrap_or_default();
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(icons::rich(Icon::Search, 12.5, p.text_muted));
                        let te_w = (ui.available_width() - if query.is_empty() { 4.0 } else { 24.0 }).max(80.0);
                        let te = ui.add_sized(
                            Vec2::new(te_w, 22.0),
                            egui::TextEdit::singleline(&mut query).hint_text("Filter modifiers..."),
                        );
                        if add_resp.clicked() {
                            te.request_focus();
                        }
                        if !query.is_empty()
                            && ghost_icon_button(ui, Icon::X, p.text_muted, p.text_primary, "Clear")
                                .clicked()
                        {
                            query.clear();
                        }
                    });
                    ui.data_mut(|d| d.insert_temp(search_id, query.clone()));
                    ui.add_space(5.0);

                    let q_lower = query.trim().to_ascii_lowercase();
                    egui::ScrollArea::vertical()
                        .max_height(340.0)
                        .id_salt(("mods-add-scroll", node_id))
                        .show(ui, |ui| {
                            let catalog = InlineModifier::catalog();
                            let mut any_shown = false;
                            for &cat in ModifierCategory::ALL {
                                let matches: Vec<&(&'static str, ModifierCategory, InlineModifier)> = catalog
                                    .iter()
                                    .filter(|(lbl, entry_cat, item)| {
                                        *entry_cat == cat
                                            && (q_lower.is_empty()
                                                || lbl.to_ascii_lowercase().contains(&q_lower)
                                                || item.description().to_ascii_lowercase().contains(&q_lower))
                                    })
                                    .collect();
                                if matches.is_empty() {
                                    continue;
                                }
                                if any_shown {
                                    ui.add_space(6.0);
                                }
                                any_shown = true;

                                let cc = cat_color(cat);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    let (dot_r, _) =
                                        ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                                    ui.painter().circle_filled(dot_r.center(), 3.0, cc);
                                    ui.label(
                                        egui::RichText::new(cat.label())
                                            .font(icons::semibold_font_id(10.0))
                                            .color(p.text_muted),
                                    );
                                });
                                ui.add_space(3.0);

                                // Compact 2-column grid of modifier chips
                                let gap = 4.0;
                                let col_w = ((ui.available_width() - gap) * 0.5).max(96.0);
                                for pair in matches.chunks(2) {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = gap;
                                        for entry in pair {
                                            let (lbl, _, ref item) = **entry;
                                            let btn = ui
                                                .add(
                                                    egui::Button::new(
                                                        egui::RichText::new(lbl)
                                                            .size(11.5)
                                                            .color(p.text_primary),
                                                    )
                                                    .fill(p.bg_base)
                                                    .stroke(Stroke::new(1.0, p.border_subtle))
                                                    .corner_radius(CornerRadius::same(4))
                                                    .min_size(Vec2::new(col_w, 24.0)),
                                                )
                                                .on_hover_text(item.description());
                                            if btn.clicked() {
                                                modifiers.push(item.clone());
                                                muted.push(false);
                                                section_open = true;
                                                ui.data_mut(|d| d.insert_temp(sec_open_id, true));
                                                ui.data_mut(|d| d.remove_temp::<String>(search_id));
                                                egui::Popup::close_id(ui.ctx(), add_id);
                                                changed = true;
                                            }
                                        }
                                    });
                                    ui.add_space(2.0);
                                }
                            }
                            if !any_shown {
                                ui.label(
                                    egui::RichText::new("No matching modifiers.")
                                        .size(11.0)
                                        .color(p.text_muted),
                                );
                            }
                        });
                });
        });
    });

    if !section_open {
        return changed;
    }

    ui.add_space(6.0);
    if modifiers.is_empty() {
        ui.label(
            egui::RichText::new("No modifiers yet. Click + Add to shape this node's output.")
                .size(11.0)
                .color(p.text_muted),
        );
        return changed;
    }

    let mut action_remove: Option<usize> = None;
    let mut action_up: Option<usize> = None;
    let mut action_down: Option<usize> = None;
    let mut action_dup: Option<usize> = None;

    let count = modifiers.len();
    for idx in 0..count {
        let card_id = ui.make_persistent_id(("mod-card", node_id, idx));
        let exp_id = card_id.with("expanded");
        let has_params = modifiers[idx].has_params();
        let mut expanded = ui
            .data(|d| d.get_temp::<bool>(exp_id))
            .unwrap_or(has_params);
        let is_muted = muted[idx];
        let cat = modifiers[idx].category();
        let accent = cat_color(cat);
        let dot_col = if is_muted {
            accent.gamma_multiply(0.35)
        } else {
            accent
        };

        egui::Frame::NONE
            .fill(if is_muted { p.bg_base } else { p.bg_card })
            .stroke(Stroke::new(1.0, p.border_subtle))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::ZERO)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());

                // Header band with symmetric horizontal margins
                egui::Frame::NONE
                    .inner_margin(Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            if has_params {
                                let chev = if expanded {
                                    Icon::ChevronDown
                                } else {
                                    Icon::ChevronRight
                                };
                                if ui
                                    .add(
                                        egui::Label::new(icons::rich(chev, 12.0, p.text_muted))
                                            .sense(Sense::click()),
                                    )
                                    .clicked()
                                {
                                    expanded = !expanded;
                                    ui.data_mut(|d| d.insert_temp(exp_id, expanded));
                                }
                            }

                            let (dot_r, _) =
                                ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                            ui.painter().circle_filled(dot_r.center(), 3.0, dot_col);

                            let title_text = egui::RichText::new(modifiers[idx].label())
                                .font(icons::semibold_font_id(11.5))
                                .color(if is_muted {
                                    p.text_muted
                                } else {
                                    p.text_primary
                                });
                            let title_resp = ui
                                .add(egui::Label::new(title_text).sense(Sense::click()))
                                .on_hover_text(modifiers[idx].description());
                            if has_params && title_resp.clicked() {
                                expanded = !expanded;
                                ui.data_mut(|d| d.insert_temp(exp_id, expanded));
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 1.0;
                                if ghost_icon_button(
                                    ui,
                                    Icon::X,
                                    p.text_muted,
                                    p.danger_hover,
                                    "Remove Modifier",
                                )
                                .clicked()
                                {
                                    action_remove = Some(idx);
                                }
                                if ghost_icon_button(
                                    ui,
                                    Icon::Copy,
                                    p.text_muted,
                                    p.text_primary,
                                    "Duplicate Modifier",
                                )
                                .clicked()
                                {
                                    action_dup = Some(idx);
                                }
                                if ui
                                    .add_enabled_ui(idx + 1 < count, |ui| {
                                        ghost_icon_button(
                                            ui,
                                            Icon::ChevronDown,
                                            p.text_muted,
                                            p.text_primary,
                                            "Move Down",
                                        )
                                    })
                                    .inner
                                    .clicked()
                                {
                                    action_down = Some(idx);
                                }
                                if ui
                                    .add_enabled_ui(idx > 0, |ui| {
                                        ghost_icon_button(
                                            ui,
                                            Icon::ChevronUp,
                                            p.text_muted,
                                            p.text_primary,
                                            "Move Up",
                                        )
                                    })
                                    .inner
                                    .clicked()
                                {
                                    action_up = Some(idx);
                                }

                                let eye_icon = if is_muted { Icon::EyeOff } else { Icon::Eye };
                                let eye_fg = if is_muted {
                                    p.text_muted.gamma_multiply(0.55)
                                } else {
                                    p.text_primary
                                };
                                if ghost_icon_button(
                                    ui,
                                    eye_icon,
                                    eye_fg,
                                    p.text_primary,
                                    if is_muted {
                                        "Enable Modifier"
                                    } else {
                                        "Mute Modifier"
                                    },
                                )
                                .clicked()
                                {
                                    muted[idx] = !muted[idx];
                                    changed = true;
                                }

                                let def_mod = modifiers[idx].default_like();
                                if has_params
                                    && modifiers[idx] != def_mod
                                    && ghost_icon_button(
                                        ui,
                                        Icon::RotateCcw,
                                        p.text_muted,
                                        p.text_primary,
                                        "Reset Modifier Parameters",
                                    )
                                    .clicked()
                                {
                                    modifiers[idx] = def_mod;
                                    changed = true;
                                }
                            });
                        });
                    });

                if has_params && expanded {
                    let sep = ui.available_rect_before_wrap();
                    ui.painter().hline(
                        sep.x_range(),
                        sep.top(),
                        Stroke::new(1.0, p.border_subtle),
                    );
                    egui::Frame::NONE
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.add_enabled_ui(!is_muted, |ui| {
                                if draw_modifier_body(ui, card_id, &mut modifiers[idx], elev_hist) {
                                    changed = true;
                                }
                            });
                        });
                }
            });

        ui.add_space(5.0);
    }

    if let Some(i) = action_remove {
        modifiers.remove(i);
        muted.remove(i);
        changed = true;
    } else if let Some(i) = action_dup {
        let cloned = modifiers[i].clone();
        let m_flag = muted[i];
        modifiers.insert(i + 1, cloned);
        muted.insert(i + 1, m_flag);
        changed = true;
    } else if let Some(i) = action_up {
        if i > 0 {
            modifiers.swap(i, i - 1);
            muted.swap(i, i - 1);
            changed = true;
        }
    } else if let Some(i) = action_down {
        if i + 1 < modifiers.len() {
            modifiers.swap(i, i + 1);
            muted.swap(i, i + 1);
            changed = true;
        }
    }

    changed
}
