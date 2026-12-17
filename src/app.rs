use std::collections::HashSet;
use std::sync::Arc;

use eframe::egui::{self, ColorImage, Vec2};
use egui_dock::{DockArea, DockState, NodeIndex, TabViewer};
use egui_flex::{item, Flex, FlexAlign};
use egui_snarl::ui::SnarlStyle;
use egui_snarl::NodeId;

use crate::engine::buffers::{read_color_field, read_scalar_field, FieldFormat, GpuField};
use crate::engine::sculpt::{apply_sculpt_dab, sample_grid_bilinear, subdivide_spline_points};
use crate::engine::GpuEngine;
use crate::export::export_game_pack;
use crate::export::heightmap::compute_min_max;
use crate::graph::node::{BrushKind, SplineKind, TerrainNode};
use crate::graph::presets::{build_preset, PresetKind};
use crate::graph::viewer::{show_snarl_with_marquee, SnarlCanvasState};
use crate::graph::{
    collapse_to_group, expand_group, instantiate_macro, GraphDoc, HistoryStack, MacroDef,
};
use crate::mcp::{execute_tool, ControlBridge, ControlRequest, ToolContext};
use crate::ui::chrome::{self, ChromeAction, ChromeState};
use crate::ui::export_dialog::{show_export_dialog, ExportDialogState};
use crate::ui::inspector::{show_inspector_pane, show_preview_pane, InspectorAction, Preview2D};
use crate::ui::library::{show_node_library, NodeLibraryState};
use crate::ui::theme::{self, ThemeMode};
use crate::ui::viewport_bar::show_viewport_bar;
use crate::viewport::camera::OrbitCamera;
use crate::viewport::raycast::raycast_heightfield;
use crate::viewport::{ViewportRenderer, ViewportSettings};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StudioTab {
    Viewport3D,
    NodeGraph,
    NodeLibrary,
    Inspector,
    Preview2D,
}

impl StudioTab {
    pub const ALL: [Self; 5] = [
        Self::Viewport3D,
        Self::NodeGraph,
        Self::NodeLibrary,
        Self::Inspector,
        Self::Preview2D,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Viewport3D => "3D Viewport",
            Self::NodeGraph => "Node Graph",
            Self::NodeLibrary => "Node Library",
            Self::Inspector => "Inspector",
            Self::Preview2D => "2D Preview",
        }
    }
}

pub fn default_dock_state() -> DockState<StudioTab> {
    let mut dock = DockState::new(vec![StudioTab::Viewport3D]);
    let surface = dock.main_surface_mut();
    let [center, _lib] = surface.split_left(NodeIndex::root(), 0.17, vec![StudioTab::NodeLibrary]);
    let [center, right] = surface.split_right(center, 0.74, vec![StudioTab::Inspector]);
    let [_vp, _graph] = surface.split_below(center, 0.48, vec![StudioTab::NodeGraph]);
    let [_insp, _prev] = surface.split_below(right, 0.66, vec![StudioTab::Preview2D]);
    dock
}

struct MatGenTabViewer<'a> {
    app: &'a mut MatGenApp,
    ctx: &'a egui::Context,
    frame: &'a mut eframe::Frame,
    has_preview_tab: bool,
}

impl<'a> TabViewer for MatGenTabViewer<'a> {
    type Tab = StudioTab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::unique(("matgen-dock-tab", *tab))
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.label().into()
    }

    fn is_closeable(&self, tab: &Self::Tab) -> bool {
        !matches!(tab, StudioTab::Viewport3D | StudioTab::NodeGraph)
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match tab {
            StudioTab::Viewport3D => self.app.show_viewport_pane(ui, self.ctx, self.frame),
            StudioTab::NodeGraph => self.app.show_graph_pane(ui),
            StudioTab::NodeLibrary => self.app.show_library_pane(ui),
            StudioTab::Inspector => self.app.show_inspector_dock_pane(ui, !self.has_preview_tab),
            StudioTab::Preview2D => show_preview_pane(ui, &self.app.preview_2d),
        }
    }
}

pub struct MatGenApp {
    doc: GraphDoc,
    history: HistoryStack,
    selected_set: HashSet<NodeId>,
    active_preset: Option<PresetKind>,
    engine: GpuEngine,
    viewport: ViewportRenderer,
    camera: OrbitCamera,
    vp_settings: ViewportSettings,
    snarl_style: SnarlStyle,
    preview_2d: Preview2D,
    export_dialog: ExportDialogState,
    dock_state: DockState<StudioTab>,
    library_state: NodeLibraryState,
    canvas: SnarlCanvasState,
    quick_add_open: bool,
    quick_add_query: String,
    last_eval_ms: f32,
    dirty_eval: bool,
    status_msg: Option<String>,
    viewport_heights: Vec<f32>,
    viewport_heights_res: u32,
    flatten_target: f32,
    active_spline_handle: Option<usize>,
    theme_mode: ThemeMode,
    control: Option<ControlBridge>,
}

impl MatGenApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::new_with_control(cc, None)
    }

    pub fn new_with_control(
        cc: &eframe::CreationContext<'_>,
        control: Option<ControlBridge>,
    ) -> Self {
        let initial_theme = ThemeMode::Dark;
        theme::apply_theme(&cc.egui_ctx, initial_theme);

        if let Some(ref bridge) = control {
            if let Ok(mut guard) = bridge.repaint_ctx.lock() {
                *guard = Some(cc.egui_ctx.clone());
            }
        }

        let rs = cc
            .wgpu_render_state
            .as_ref()
            .expect("MatGen requires eframe wgpu backend");
        let device = Arc::new(rs.device.clone());
        let queue = Arc::new(rs.queue.clone());

        let engine = GpuEngine::new(device.clone(), queue.clone());
        let viewport = ViewportRenderer::new(device, queue);
        let doc = build_preset(PresetKind::AlpinePeaks);
        let mut selected_set = HashSet::new();
        if let Some(s) = doc.selected {
            selected_set.insert(s);
        }

        let mut app = Self {
            doc,
            history: HistoryStack::default(),
            selected_set,
            active_preset: Some(PresetKind::AlpinePeaks),
            engine,
            viewport,
            camera: OrbitCamera::default(),
            vp_settings: ViewportSettings::default(),
            snarl_style: theme::snarl_style(initial_theme),
            preview_2d: Preview2D::default(),
            export_dialog: ExportDialogState::default(),
            dock_state: default_dock_state(),
            library_state: NodeLibraryState::default(),
            canvas: SnarlCanvasState::default(),
            quick_add_open: false,
            quick_add_query: String::new(),
            last_eval_ms: 0.0,
            dirty_eval: true,
            status_msg: None,
            viewport_heights: Vec::new(),
            viewport_heights_res: 0,
            flatten_target: 0.0,
            active_spline_handle: None,
            theme_mode: initial_theme,
            control,
        };
        app.evaluate_and_refresh_preview(&cc.egui_ctx);
        app
    }

    fn set_theme_mode(&mut self, ctx: &egui::Context, mode: ThemeMode) {
        self.theme_mode = mode;
        self.vp_settings.light_mode = mode == ThemeMode::Light;
        self.snarl_style = theme::snarl_style(mode);
        theme::apply_theme(ctx, mode);
        ctx.request_repaint();
    }

    fn resolve_inspected_fields(&mut self) -> (Option<GpuField>, Option<GpuField>, Option<GpuField>, String) {
        self.engine.resolve_inspected_fields(&self.doc)
    }

    fn process_control_requests(&mut self, ctx: &egui::Context) {
        let requests: Vec<ControlRequest> = match &self.control {
            Some(bridge) => bridge.rx.try_iter().collect(),
            None => return,
        };
        if requests.is_empty() {
            return;
        }
        for req in requests {
            let prev_theme = self.theme_mode;
            let res = {
                let mut tool_ctx = ToolContext {
                    doc: &mut self.doc,
                    history: &mut self.history,
                    selected_set: &mut self.selected_set,
                    active_preset: &mut self.active_preset,
                    engine: &mut self.engine,
                    viewport: &mut self.viewport,
                    camera: &mut self.camera,
                    vp_settings: &mut self.vp_settings,
                    last_eval_ms: &mut self.last_eval_ms,
                    dirty_eval: &mut self.dirty_eval,
                    status_msg: &mut self.status_msg,
                    node_screen_rects: &self.canvas.node_screen_rects,
                    theme_mode: &mut self.theme_mode,
                    is_live_gui: true,
                };
                execute_tool(&mut tool_ctx, &req.tool, &req.args)
            };
            if self.theme_mode != prev_theme {
                self.set_theme_mode(ctx, self.theme_mode);
            }
            if self.dirty_eval {
                self.evaluate_and_refresh_preview(ctx);
            }
            let _ = req.reply.send(res);
            ctx.request_repaint();
        }
    }

    fn evaluate_and_refresh_preview(&mut self, ctx: &egui::Context) {
        let res = self.doc.preview_res;
        let eval = self.engine.evaluate(&self.doc, res);
        self.last_eval_ms = eval.eval_ms;
        self.dirty_eval = false;

        let (insp_h, insp_c, insp_m, label) = self.resolve_inspected_fields();
        self.preview_2d.source_label = label;

        // Refresh compact 128x128 height cache for 3D raycasting & spline gizmo projection
        if let Some(h_field) = insp_h.as_ref() {
            let vals = read_scalar_field(&self.engine.device, &self.engine.queue, h_field);
            let w = h_field.width as usize;
            let ray_n = 128usize;
            let mut down = Vec::with_capacity(ray_n * ray_n);
            for y in 0..ray_n {
                let sy = (y * w / ray_n).min(w - 1);
                for x in 0..ray_n {
                    let sx = (x * w / ray_n).min(w - 1);
                    down.push(vals[sy * w + sx]);
                }
            }
            self.viewport_heights = down;
            self.viewport_heights_res = ray_n as u32;
        } else {
            self.viewport_heights.clear();
            self.viewport_heights_res = 0;
        }

        let preview_field = insp_m
            .as_ref()
            .or(insp_c.as_ref())
            .or(insp_h.as_ref());

        if let Some(field) = preview_field {
            let thumb_n = 128usize;
            let w = field.width as usize;
            let mut pixels = vec![egui::Color32::BLACK; thumb_n * thumb_n];

            match field.format {
                FieldFormat::ScalarF32 => {
                    let vals = read_scalar_field(&self.engine.device, &self.engine.queue, field);
                    let (min_v, max_v) = compute_min_max(&vals);
                    self.preview_2d.min_val = min_v;
                    self.preview_2d.max_val = max_v;
                    let span = (max_v - min_v).max(1e-6);

                    for y in 0..thumb_n {
                        let sy = (y * w / thumb_n).min(w - 1);
                        for x in 0..thumb_n {
                            let sx = (x * w / thumb_n).min(w - 1);
                            let v = vals[sy * w + sx];
                            let t = ((v - min_v) / span).clamp(0.0, 1.0);
                            let g = (t * 255.0) as u8;
                            pixels[y * thumb_n + x] = egui::Color32::from_rgb(g, g, g);
                        }
                    }
                }
                FieldFormat::RgbaU8Packed => {
                    let rgba = read_color_field(&self.engine.device, &self.engine.queue, field);
                    self.preview_2d.min_val = 0.0;
                    self.preview_2d.max_val = 1.0;
                    for y in 0..thumb_n {
                        let sy = (y * w / thumb_n).min(w - 1);
                        for x in 0..thumb_n {
                            let sx = (x * w / thumb_n).min(w - 1);
                            let p = (sy * w + sx) * 4;
                            pixels[y * thumb_n + x] =
                                egui::Color32::from_rgb(rgba[p], rgba[p + 1], rgba[p + 2]);
                        }
                    }
                }
            }

            let image = ColorImage {
                size: [thumb_n, thumb_n],
                source_size: egui::vec2(thumb_n as f32, thumb_n as f32),
                pixels,
            };
            self.preview_2d.texture = Some(ctx.load_texture(
                "matgen-2d-preview",
                image,
                egui::TextureOptions::LINEAR,
            ));
        }
    }

    fn load_preset(&mut self, preset: PresetKind, ctx: &egui::Context) {
        self.history.push_discrete(self.doc.clone());
        self.doc = build_preset(preset);
        self.selected_set.clear();
        if let Some(s) = self.doc.selected {
            self.selected_set.insert(s);
        }
        self.active_preset = Some(preset);
        self.engine.clear_cache();
        self.dirty_eval = true;
        self.status_msg = Some(format!("Loaded preset: {}", preset.label()));
        self.evaluate_and_refresh_preview(ctx);
    }

    fn perform_undo(&mut self) {
        if self.history.undo(&mut self.doc) {
            self.selected_set.clear();
            if let Some(s) = self.doc.selected {
                self.selected_set.insert(s);
            }
            self.dirty_eval = true;
            self.status_msg = Some("Undo".to_string());
        }
    }

    fn perform_redo(&mut self) {
        if self.history.redo(&mut self.doc) {
            self.selected_set.clear();
            if let Some(s) = self.doc.selected {
                self.selected_set.insert(s);
            }
            self.dirty_eval = true;
            self.status_msg = Some("Redo".to_string());
        }
    }

    fn handle_group_action(&mut self, action: InspectorAction) {
        match action {
            InspectorAction::ExpandGroup(gid) => {
                let before = self.doc.clone();
                match expand_group(self.doc.active_snarl_mut(), gid) {
                    Ok(new_ids) => {
                        self.history.push_discrete(before);
                        self.selected_set = new_ids.iter().copied().collect();
                        self.doc.selected = new_ids.first().copied();
                        self.dirty_eval = true;
                        self.status_msg = Some("Expanded Group into nodes".to_string());
                    }
                    Err(e) => self.status_msg = Some(e),
                }
            }
            InspectorAction::SaveMacro(gid) => {
                if let Some(TerrainNode::Group { name, def_json, .. }) =
                    self.doc.active_snarl().get_node(gid)
                {
                    if let Ok(def) = serde_json::from_str::<MacroDef>(def_json) {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Orogenax Macro", &["tmacro.json", "json"])
                            .set_file_name(format!("{name}.tmacro.json"))
                            .save_file()
                        {
                            match def.save_to_file(&path) {
                                Ok(()) => self.status_msg = Some(format!("Saved macro {}", path.display())),
                                Err(e) => self.status_msg = Some(e),
                            }
                        }
                    }
                }
            }
        }
    }

    fn open_graph_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Terrain Graph", &["tgraph.json", "json"])
            .pick_file()
        {
            match GraphDoc::load_from_file(&path) {
                Ok(loaded) => {
                    self.history.push_discrete(self.doc.clone());
                    self.doc = loaded;
                    self.selected_set.clear();
                    if let Some(s) = self.doc.selected {
                        self.selected_set.insert(s);
                    }
                    self.active_preset = None;
                    self.engine.clear_cache();
                    self.dirty_eval = true;
                    self.status_msg = Some(format!("Opened {}", path.display()));
                }
                Err(e) => self.status_msg = Some(e),
            }
        }
    }

    fn save_graph_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Terrain Graph", &["tgraph.json", "json"])
            .set_file_name("terrain.tgraph.json")
            .save_file()
        {
            match self.doc.save_to_file(&path) {
                Ok(()) => self.status_msg = Some(format!("Saved {}", path.display())),
                Err(e) => self.status_msg = Some(e),
            }
        }
    }

    fn load_macro_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Orogenax Macro", &["tmacro.json", "json"])
            .pick_file()
        {
            match MacroDef::load_from_file(&path) {
                Ok(def) => {
                    let before = self.doc.clone();
                    match instantiate_macro(
                        self.doc.active_snarl_mut(),
                        &def,
                        egui::pos2(260.0, 120.0),
                    ) {
                        Ok(gid) => {
                            self.history.push_discrete(before);
                            self.selected_set.clear();
                            self.selected_set.insert(gid);
                            self.doc.selected = Some(gid);
                            self.dirty_eval = true;
                            self.status_msg = Some(format!("Loaded macro {}", def.name));
                        }
                        Err(e) => self.status_msg = Some(e),
                    }
                }
                Err(e) => self.status_msg = Some(e),
            }
        }
    }

    fn can_group_selection(&self) -> bool {
        !self.selected_set.is_empty()
            && !self
                .selected_set
                .iter()
                .any(|&id| matches!(self.doc.active_snarl().get_node(id), Some(TerrainNode::Output)))
    }

    fn group_selected_nodes(&mut self) {
        if !self.can_group_selection() {
            return;
        }
        let before = self.doc.clone();
        match collapse_to_group(
            self.doc.active_snarl_mut(),
            &self.selected_set,
            "Macro".to_string(),
        ) {
            Ok(gid) => {
                self.history.push_discrete(before);
                self.selected_set.clear();
                self.selected_set.insert(gid);
                self.doc.selected = Some(gid);
                self.dirty_eval = true;
                self.status_msg = Some("Collapsed selection into Macro group".to_string());
            }
            Err(e) => self.status_msg = Some(e),
        }
    }

    fn delete_selected_nodes(&mut self) {
        let targets: Vec<NodeId> = if !self.selected_set.is_empty() {
            self.selected_set.iter().copied().collect()
        } else {
            self.doc.selected.into_iter().collect()
        };
        let removable: Vec<NodeId> = targets
            .into_iter()
            .filter(|&id| self.doc.active_snarl().get_node(id).is_some())
            .collect();
        if !removable.is_empty() {
            let before = self.doc.clone();
            let sheet = self.doc.active_sheet;
            for id in removable {
                self.doc.active_snarl_mut().remove_node(id);
                self.selected_set.remove(&id);
                if self.doc.selected == Some(id) {
                    self.doc.selected = None;
                }
                if self.doc.inspected_sheet == sheet
                    && self.doc.inspected.map(|(iid, _)| iid == id).unwrap_or(false)
                {
                    self.doc.inspected_sheet = 0;
                    self.doc.inspected = self.doc.find_output_node().map(|oid| (oid, 0));
                }
            }
            if self.doc.selected.is_none() {
                self.doc.selected = self.selected_set.iter().copied().next();
            }
            self.history.push_discrete(before);
            self.dirty_eval = true;
        }
    }

    fn handle_chrome_actions(&mut self, ctx: &egui::Context, actions: Vec<ChromeAction>) {
        for action in actions {
            match action {
                ChromeAction::OpenGraph => self.open_graph_dialog(),
                ChromeAction::SaveGraph => self.save_graph_dialog(),
                ChromeAction::LoadMacro => self.load_macro_dialog(),
                ChromeAction::OpenExport => {
                    self.export_dialog.settings.resolution = self.doc.build_res;
                    self.export_dialog.open = true;
                }
                ChromeAction::Exit => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                ChromeAction::Undo => self.perform_undo(),
                ChromeAction::Redo => self.perform_redo(),
                ChromeAction::GroupSelected => self.group_selected_nodes(),
                ChromeAction::DeleteSelected => self.delete_selected_nodes(),
                ChromeAction::QuickAddNode => {
                    self.quick_add_open = !self.quick_add_open;
                    self.quick_add_query.clear();
                }
                ChromeAction::NewSheet => {
                    let before = self.doc.clone();
                    let next_num = self.doc.sheet_count();
                    self.doc.add_sheet(format!("Sheet {next_num}"));
                    self.history.push_discrete(before);
                    self.selected_set.clear();
                }
                ChromeAction::PinOutput => {
                    if let Some((s_idx, out_id)) = self.doc.find_output_node_global() {
                        self.doc.inspected_sheet = s_idx;
                        self.doc.inspected = Some((out_id, 0));
                        self.dirty_eval = true;
                    }
                }
                ChromeAction::ClearCache => {
                    self.engine.clear_cache();
                    self.dirty_eval = true;
                    self.status_msg = Some("Cleared GPU cache".to_string());
                }
                ChromeAction::LoadPreset(preset) => self.load_preset(preset, ctx),
                ChromeAction::SetTheme(mode) => {
                    self.set_theme_mode(ctx, mode);
                    self.status_msg = Some(format!("Theme: {} Mode", mode.label()));
                }
                ChromeAction::ToggleTab(tab) => {
                    if let Some(tab_path) = self.dock_state.find_tab(&tab) {
                        if !matches!(tab, StudioTab::Viewport3D | StudioTab::NodeGraph) {
                            self.dock_state.remove_tab(tab_path);
                        }
                    } else {
                        self.dock_state.push_to_focused_leaf(tab);
                    }
                }
                ChromeAction::ResetLayout => self.dock_state = default_dock_state(),
                ChromeAction::ResetCamera => self.camera.reset(),
                ChromeAction::SetPreviewRes(res) => {
                    self.doc.preview_res = res;
                    self.dirty_eval = true;
                }
                ChromeAction::SetBuildRes(res) => {
                    self.doc.build_res = res;
                    self.export_dialog.settings.resolution = res;
                }
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let mut do_undo = false;
        let mut do_redo = false;
        let mut do_delete = false;
        let mut do_group = false;
        let mut do_save = false;
        let mut do_open = false;

        ctx.input(|i| {
            if i.modifiers.ctrl && i.key_pressed(egui::Key::Z) {
                if i.modifiers.shift {
                    do_redo = true;
                } else {
                    do_undo = true;
                }
            } else if i.modifiers.ctrl && i.key_pressed(egui::Key::Y) {
                do_redo = true;
            } else if i.modifiers.ctrl && i.key_pressed(egui::Key::G) {
                do_group = true;
            }

            if i.key_pressed(egui::Key::Space) || i.key_pressed(egui::Key::Tab) {
                self.quick_add_open = !self.quick_add_open;
                self.quick_add_query.clear();
            }
            if i.key_pressed(egui::Key::F) {
                self.camera.reset();
            }
            if i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace) {
                do_delete = true;
            }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::S) {
                do_save = true;
            }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::O) {
                do_open = true;
            }
        });

        if do_save {
            self.save_graph_dialog();
        }
        if do_open {
            self.open_graph_dialog();
        }
        if do_undo {
            self.perform_undo();
        }
        if do_redo {
            self.perform_redo();
        }
        if do_group {
            self.group_selected_nodes();
        }
        if do_delete {
            self.delete_selected_nodes();
        }
    }

    fn show_library_pane(&mut self, ui: &mut egui::Ui) {
        if let Some(entry) = show_node_library(ui, &mut self.library_state) {
            let before = self.doc.clone();
            let offset = (self.doc.active_snarl().node_ids().count() as f32) * 28.0;
            let pos = egui::pos2(220.0 + (offset % 320.0), 80.0 + (offset % 180.0));
            let id = self.doc.active_snarl_mut().insert_node(pos, (entry.make)());
            self.history.push_discrete(before);
            self.selected_set.clear();
            self.selected_set.insert(id);
            self.doc.selected = Some(id);
            self.dirty_eval = true;
            self.status_msg = Some(format!("Added {}", entry.name));
        }
    }

    fn show_inspector_dock_pane(&mut self, ui: &mut egui::Ui, include_inline_preview: bool) {
        let before_doc = self.doc.clone();
        let portal_names = self.doc.all_portal_out_names();
        let sel = self.doc.selected;
        let scatter_count = sel.and_then(|id| {
            self.engine
                .get_scatter_points(self.doc.active_sheet, id)
                .map(|s| s.len())
        });
        let node_mut = sel.and_then(|id| self.doc.active_snarl_mut().get_node_mut(id));
        let insp_out = show_inspector_pane(
            ui,
            sel,
            node_mut,
            &portal_names,
            scatter_count,
            if include_inline_preview {
                Some(&self.preview_2d)
            } else {
                None
            },
        );
        if insp_out.params_changed {
            self.history.record_continuous(&before_doc);
            self.dirty_eval = true;
        }
        if let Some((nid, pid)) = insp_out.inspect_requested {
            if !self.vp_settings.lock_preview {
                self.doc.inspected_sheet = self.doc.active_sheet;
                self.doc.inspected = Some((nid, pid));
                self.dirty_eval = true;
            }
        }
        if let Some(action) = insp_out.action {
            self.handle_group_action(action);
        }
    }

    fn show_viewport_pane(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
    ) {
        let sel_id = self.doc.selected;
        let (has_brush_node, brush_radius) = sel_id
            .and_then(|id| self.doc.active_snarl().get_node(id))
            .map(|n| match n {
                TerrainNode::Sculpt { radius, .. } => (true, *radius),
                TerrainNode::MaskPaint { radius, .. } => (true, *radius),
                _ => (false, 0.08),
            })
            .unwrap_or((false, 0.08));

        let label = self.preview_2d.source_label.clone();
        show_viewport_bar(
            ui,
            &mut self.vp_settings,
            &mut self.camera,
            &label,
            has_brush_node,
        );
        ui.separator();

        let avail = ui.available_size();
        let ppp = ctx.pixels_per_point();
        let px_w = ((avail.x * ppp) as u32).max(64);
        let px_h = ((avail.y * ppp) as u32).max(64);

        let (insp_h, insp_c, insp_m, _) = self.resolve_inspected_fields();
        let dummy_s = self.engine.dummy_scalar_field(self.doc.preview_res);
        let dummy_c = self.engine.dummy_color_field(self.doc.preview_res);

        if let Some(rs) = frame.wgpu_render_state() {
            let tex_id = {
                let mut renderer = rs.renderer.write();
                self.viewport.texture_id(&mut renderer, [px_w, px_h])
            };

            let h_field = insp_h.as_ref().unwrap_or(&dummy_s);
            self.viewport.render(
                &self.camera,
                &self.vp_settings,
                h_field,
                insp_c.as_ref(),
                insp_m.as_ref(),
                &dummy_s,
                &dummy_c,
            );

            let resp = ui.add(
                egui::Image::new((tex_id, avail)).sense(egui::Sense::click_and_drag()),
            );

            let brush_active = has_brush_node && self.vp_settings.brush_paint_mode;
            let alt_down = ui.input(|i| i.modifiers.alt);
            let shift_down = ui.input(|i| i.modifiers.shift);
            let pointer_pos = resp
                .hover_pos()
                .or_else(|| if resp.dragged() { ui.input(|i| i.pointer.interact_pos()) } else { None });

            let mut ray_hit: Option<([f32; 2], f32)> = None;
            if let Some(pos) = pointer_pos {
                if resp.rect.contains(pos) && !self.viewport_heights.is_empty() {
                    let (ro, rd) = self.camera.ray_from_rect(pos, resp.rect);
                    ray_hit = raycast_heightfield(
                        ro,
                        rd,
                        &self.viewport_heights,
                        self.viewport_heights_res,
                        self.vp_settings.height_scale,
                    );
                }
            }

            if brush_active {
                if let Some((uv, _)) = ray_hit {
                    self.vp_settings.brush_cursor = [uv[0], uv[1], brush_radius, 1.0];
                } else {
                    self.vp_settings.brush_cursor[3] = 0.0;
                }
            } else {
                self.vp_settings.brush_cursor[3] = 0.0;
            }

            let mut spline_consumed_drag = false;
            if let Some(sid) = sel_id {
                let spline_snapshot = self.doc.active_snarl().get_node(sid).and_then(|n| {
                    if let TerrainNode::Spline {
                        kind,
                        points,
                        smoothness,
                        ..
                    } = n
                    {
                        Some((*kind, points.clone(), *smoothness))
                    } else {
                        None
                    }
                });

                if let Some((kind, points, smoothness)) = spline_snapshot {
                    let painter = ui.painter_at(resp.rect);
                    let stroke_col = match kind {
                        SplineKind::River => egui::Color32::from_rgb(34, 211, 238),
                        SplineKind::Road => egui::Color32::from_rgb(251, 191, 36),
                    };
                    let poly = subdivide_spline_points(&points, smoothness);
                    let to_world = |uv: [f32; 2]| {
                        let h = if !self.viewport_heights.is_empty() {
                            sample_grid_bilinear(
                                &self.viewport_heights,
                                self.viewport_heights_res,
                                uv[0],
                                uv[1],
                            )
                        } else {
                            0.2
                        };
                        glam::Vec3::new(
                            (uv[0] - 0.5) * 2.0,
                            h * self.vp_settings.height_scale + 0.015,
                            (uv[1] - 0.5) * 2.0,
                        )
                    };
                    let screen_poly: Vec<Option<egui::Pos2>> = poly
                        .iter()
                        .map(|&uv| self.camera.world_to_screen(to_world(uv), resp.rect))
                        .collect();
                    for w in screen_poly.windows(2) {
                        if let (Some(a), Some(b)) = (w[0], w[1]) {
                            painter.line_segment([a, b], egui::Stroke::new(2.5, stroke_col));
                        }
                    }

                    let mut screen_handles = Vec::with_capacity(points.len());
                    for (idx, &uv) in points.iter().enumerate() {
                        let sp = self.camera.world_to_screen(to_world(uv), resp.rect);
                        screen_handles.push(sp);
                        if let Some(p) = sp {
                            let active = self.active_spline_handle == Some(idx);
                            painter.circle(
                                p,
                                if active { 7.0 } else { 5.5 },
                                stroke_col,
                                egui::Stroke::new(1.5, egui::Color32::BLACK),
                            );
                        }
                    }

                    if ui.input(|i| i.pointer.primary_pressed()) && !alt_down {
                        if let Some(mpos) = pointer_pos {
                            self.active_spline_handle = screen_handles
                                .iter()
                                .enumerate()
                                .filter_map(|(idx, sp)| sp.map(|p| (idx, p.distance(mpos))))
                                .filter(|(_, d)| *d < 14.0)
                                .min_by(|a, b| a.1.total_cmp(&b.1))
                                .map(|(idx, _)| idx);
                        }
                    }
                    if !ui.input(|i| i.pointer.primary_down()) {
                        self.active_spline_handle = None;
                    }
                    if let (Some(h_idx), Some((uv, _))) = (self.active_spline_handle, ray_hit) {
                        spline_consumed_drag = true;
                        let before = self.doc.clone();
                        if let Some(TerrainNode::Spline { points, .. }) =
                            self.doc.active_snarl_mut().get_node_mut(sid)
                        {
                            if let Some(pt) = points.get_mut(h_idx) {
                                if (pt[0] - uv[0]).abs() > 1e-4 || (pt[1] - uv[1]).abs() > 1e-4 {
                                    *pt = uv;
                                    self.history.record_continuous(&before);
                                    self.dirty_eval = true;
                                }
                            }
                        }
                    } else if shift_down && resp.clicked() {
                        if let Some((uv, _)) = ray_hit {
                            let before = self.doc.clone();
                            if let Some(TerrainNode::Spline { points, .. }) =
                                self.doc.active_snarl_mut().get_node_mut(sid)
                            {
                                points.push(uv);
                                self.history.push_discrete(before);
                                self.dirty_eval = true;
                            }
                        }
                    }
                }
            }

            let mut brush_consumed_lmb = false;
            if brush_active && !alt_down && !shift_down && !spline_consumed_drag {
                let lmb_down = ui.input(|i| i.pointer.primary_down());
                let lmb_pressed = ui.input(|i| i.pointer.primary_pressed());
                if (resp.dragged_by(egui::PointerButton::Primary) || (resp.hovered() && lmb_down))
                    && ray_hit.is_some()
                {
                    brush_consumed_lmb = true;
                    let (uv, _) = ray_hit.unwrap();
                    let before = self.doc.clone();
                    if let Some(nid) = sel_id {
                        if let Some(node) = self.doc.active_snarl_mut().get_node_mut(nid) {
                            match node {
                                TerrainNode::Sculpt {
                                    grid_res,
                                    delta,
                                    revision,
                                    strength,
                                    brush,
                                    radius,
                                    falloff,
                                } => {
                                    if lmb_pressed || (*brush == BrushKind::Flatten && self.flatten_target == 0.0) {
                                        self.flatten_target =
                                            sample_grid_bilinear(delta, *grid_res, uv[0], uv[1]);
                                    }
                                    if apply_sculpt_dab(
                                        delta,
                                        *grid_res,
                                        uv,
                                        *brush,
                                        *radius,
                                        *falloff,
                                        *strength,
                                        self.flatten_target,
                                        false,
                                    ) {
                                        *revision += 1;
                                        self.history.record_continuous(&before);
                                        self.dirty_eval = true;
                                    }
                                }
                                TerrainNode::MaskPaint {
                                    grid_res,
                                    values,
                                    revision,
                                    brush,
                                    radius,
                                    falloff,
                                    strength,
                                } => {
                                    if lmb_pressed {
                                        self.flatten_target =
                                            sample_grid_bilinear(values, *grid_res, uv[0], uv[1]);
                                    }
                                    if apply_sculpt_dab(
                                        values,
                                        *grid_res,
                                        uv,
                                        *brush,
                                        *radius,
                                        *falloff,
                                        *strength,
                                        self.flatten_target,
                                        true,
                                    ) {
                                        *revision += 1;
                                        self.history.record_continuous(&before);
                                        self.dirty_eval = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }

            if !brush_consumed_lmb && !spline_consumed_drag {
                if resp.dragged_by(egui::PointerButton::Primary) {
                    let d = resp.drag_delta();
                    if shift_down {
                        self.camera.pan(d.x, d.y);
                    } else {
                        self.camera.orbit(d.x, d.y);
                    }
                }
            }
            if resp.dragged_by(egui::PointerButton::Secondary) {
                let d = resp.drag_delta();
                self.camera.orbit(d.x, d.y);
            } else if resp.dragged_by(egui::PointerButton::Middle) {
                let d = resp.drag_delta();
                self.camera.pan(d.x, d.y);
            }
            if resp.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > 0.0 {
                    self.camera.zoom(scroll);
                }
            }
        }
    }

    fn show_graph_pane(&mut self, ui: &mut egui::Ui) {
        Flex::horizontal()
            .w_full()
            .wrap(true)
            .align_items(FlexAlign::Center)
            .gap(Vec2::new(6.0, 4.0))
            .show(ui, |flex| {
                let sheet_count = self.doc.sheet_count();
                let mut switch_to = None;
                let mut remove_sheet_idx = None;
                for idx in 0..sheet_count {
                    let active = idx == self.doc.active_sheet;
                    let name = self.doc.sheet_name(idx).to_string();
                    flex.add_ui(item(), |ui| {
                        ui.horizontal(|ui| {
                            if theme::pill_button(ui, &name, active).clicked() {
                                switch_to = Some(idx);
                            }
                            if idx > 0 && ui.small_button("x").on_hover_text("Remove sheet").clicked() {
                                remove_sheet_idx = Some(idx);
                            }
                        });
                    });
                }
                if let Some(idx) = switch_to {
                    self.doc.active_sheet = idx;
                    self.doc.selected = None;
                    self.selected_set.clear();
                }
                if let Some(idx) = remove_sheet_idx {
                    let before = self.doc.clone();
                    if self.doc.remove_sheet(idx) {
                        self.history.push_discrete(before);
                        self.selected_set.clear();
                        self.dirty_eval = true;
                    }
                }
                flex.add_ui(item(), |ui| {
                    if ui.button("+ Sheet").clicked() {
                        let before = self.doc.clone();
                        let next_num = self.doc.sheet_count();
                        self.doc.add_sheet(format!("Sheet {next_num}"));
                        self.history.push_discrete(before);
                        self.selected_set.clear();
                    }
                });

                flex.add_ui(item(), |ui| {
                    if ui.button("+ Add Node (Space)").clicked() {
                        self.quick_add_open = !self.quick_add_open;
                        self.quick_add_query.clear();
                    }
                });

                let can_group = self.can_group_selection();
                flex.add_ui(item(), |ui| {
                    if ui
                        .add_enabled(
                            can_group,
                            egui::Button::new(format!("Group ({})", self.selected_set.len())),
                        )
                        .on_hover_text("Drag-box or Shift+Click nodes then group (Ctrl+G)")
                        .clicked()
                    {
                        self.group_selected_nodes();
                    }
                });

                flex.add_ui(item(), |ui| {
                    if ui.button("Load Macro").clicked() {
                        self.load_macro_dialog();
                    }
                });

                flex.add_ui(item(), |ui| {
                    if ui.button("Pin Output").clicked() {
                        if let Some((s_idx, out_id)) = self.doc.find_output_node_global() {
                            self.doc.inspected_sheet = s_idx;
                            self.doc.inspected = Some((out_id, 0));
                            self.dirty_eval = true;
                        }
                    }
                });

                flex.add_ui(item().grow(1.0), |_| {});

                flex.add_ui(item(), |ui| {
                    let muted = theme::palette(self.theme_mode).text_muted;
                    ui.label(
                        egui::RichText::new("Drag empty: box select | Middle/Alt+Drag: pan | Drag pin->empty: new node")
                            .size(11.0)
                            .color(muted),
                    );
                });
            });

        ui.separator();

        let before_graph = self.doc.clone();
        let prev_inspected = (self.doc.inspected_sheet, self.doc.inspected);
        let active_sheet = self.doc.active_sheet;
        let mut graph_changed = false;
        let mut expand_req = None;
        let mut save_macro_req = None;
        let snarl_ref = if active_sheet == 0 || active_sheet - 1 >= self.doc.extra_sheets.len() {
            &mut self.doc.snarl
        } else {
            &mut self.doc.extra_sheets[active_sheet - 1].snarl
        };
        show_snarl_with_marquee(
            ui,
            snarl_ref,
            &self.snarl_style,
            ("matgen-snarl", active_sheet),
            &mut self.doc.selected,
            &mut self.selected_set,
            active_sheet,
            &mut self.doc.inspected,
            &mut self.doc.inspected_sheet,
            &mut self.canvas,
            &mut graph_changed,
            &mut expand_req,
            &mut save_macro_req,
        );

        if self.vp_settings.lock_preview {
            self.doc.inspected_sheet = prev_inspected.0;
            self.doc.inspected = prev_inspected.1;
        } else if (self.doc.inspected_sheet, self.doc.inspected) != prev_inspected {
            self.dirty_eval = true;
        }

        if graph_changed {
            self.history.push_discrete(before_graph);
            self.dirty_eval = true;
        }
        if let Some(gid) = expand_req {
            self.handle_group_action(InspectorAction::ExpandGroup(gid));
        }
        if let Some(gid) = save_macro_req {
            self.handle_group_action(InspectorAction::SaveMacro(gid));
        }
    }
}

impl eframe::App for MatGenApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.process_control_requests(&ctx);
        let pointer_down = ctx.input(|i| i.pointer.any_down());
        self.history.flush_continuous(pointer_down);
        self.handle_shortcuts(&ctx);

        let mut open_tabs = [false; 5];
        for (idx, tab) in StudioTab::ALL.iter().enumerate() {
            open_tabs[idx] = self.dock_state.find_tab(tab).is_some();
        }
        let doc_title = self
            .active_preset
            .map(|p| p.label())
            .unwrap_or("Custom Graph");
        let active_snarl = self.doc.active_snarl();
        let node_count = active_snarl.node_ids().count();
        let wire_count = active_snarl.wires().count();
        let selected_count = if !self.selected_set.is_empty() {
            self.selected_set.len()
        } else {
            usize::from(self.doc.selected.is_some())
        };
        let chrome_state = ChromeState {
            doc_title,
            theme_mode: self.theme_mode,
            active_preset: self.active_preset,
            can_undo: self.history.can_undo(),
            can_redo: self.history.can_redo(),
            can_group: self.can_group_selection(),
            node_count,
            wire_count,
            selected_count,
            sheet_name: self.doc.sheet_name(self.doc.active_sheet),
            inspected_label: &self.preview_2d.source_label,
            preview_res: self.doc.preview_res,
            build_res: self.doc.build_res,
            eval_ms: self.last_eval_ms,
            status_msg: self.status_msg.as_deref(),
            open_tabs,
        };

        let mut chrome_actions = Vec::new();
        chrome::show_title_bar(ui, &chrome_state, &mut chrome_actions);
        chrome::show_menu_bar(ui, &chrome_state, &mut chrome_actions);
        chrome::show_status_bar(ui, &chrome_state, &mut chrome_actions);
        self.handle_chrome_actions(&ctx, chrome_actions);

        if self.dirty_eval {
            self.evaluate_and_refresh_preview(&ctx);
        }

        // Dockable Workspace (egui_dock)
        let palette = theme::palette(self.theme_mode);
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(palette.bg_base))
            .show(ui, |ui| {
                let style = theme::dock_style(ui.style(), self.theme_mode);
                let has_preview_tab = self.dock_state.find_tab(&StudioTab::Preview2D).is_some();
                let mut dock_state = std::mem::replace(&mut self.dock_state, DockState::new(vec![]));
                let mut tab_viewer = MatGenTabViewer {
                    app: self,
                    ctx: &ctx,
                    frame,
                    has_preview_tab,
                };
                DockArea::new(&mut dock_state)
                    .style(style)
                    .show_inside(ui, &mut tab_viewer);
                self.dock_state = dock_state;
            });

        // Quick-Add Search Window
        if self.quick_add_open {
            let mut open = self.quick_add_open;
            egui::Window::new("Quick Add Node")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 60.0])
                .show(&ctx, |ui| {
                    ui.set_min_width(280.0);
                    let resp = ui.text_edit_singleline(&mut self.quick_add_query);
                    resp.request_focus();

                    let q = self.quick_add_query.trim().to_lowercase();
                    ui.separator();
                    egui::ScrollArea::vertical().max_height(240.0).show(ui, |ui| {
                        for entry in TerrainNode::catalog() {
                            if !q.is_empty()
                                && !entry.name.to_lowercase().contains(&q)
                                && entry.shortcode != q
                                && !entry.category.label().to_lowercase().contains(&q)
                            {
                                continue;
                            }
                            let label = format!("{}  [{}]  —  {}", entry.name, entry.shortcode, entry.category.label());
                            if ui.button(label).clicked() {
                                let before = self.doc.clone();
                                let offset = (self.doc.active_snarl().node_ids().count() as f32) * 28.0;
                                let id = self.doc.active_snarl_mut().insert_node(
                                    egui::pos2(220.0 + (offset % 320.0), 80.0 + (offset % 180.0)),
                                    (entry.make)(),
                                );
                                self.history.push_discrete(before);
                                self.selected_set.clear();
                                self.selected_set.insert(id);
                                self.doc.selected = Some(id);
                                self.dirty_eval = true;
                                self.quick_add_open = false;
                            }
                        }
                    });
                });
            self.quick_add_open = open;
        }

        // Export Modal
        if let Some(folder) = show_export_dialog(&ctx, &mut self.export_dialog) {
            let settings = self.export_dialog.settings.clone();
            match export_game_pack(&mut self.engine, &self.doc, &folder, &settings) {
                Ok(report) => {
                    let msg = format!(
                        "Exported {} files to {} ({:.1} ms)",
                        report.files_written.len(),
                        report.output_dir.display(),
                        report.eval_ms
                    );
                    self.export_dialog.status = Some(msg.clone());
                    self.status_msg = Some(msg);
                    // Re-evaluate at preview resolution so 3D viewport stays fast
                    self.engine.clear_cache();
                    self.evaluate_and_refresh_preview(&ctx);
                }
                Err(e) => {
                    self.export_dialog.status = Some(format!("Export failed: {e}"));
                }
            }
        }

        if self.dirty_eval {
            self.evaluate_and_refresh_preview(&ctx);
        }

        chrome::handle_window_resize_and_border(&ctx, self.theme_mode);
    }
}
