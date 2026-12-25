use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use eframe::egui::{self, ColorImage, Vec2};
use egui_dock::{DockArea, DockState, NodeIndex, NodePath, SurfaceIndex, TabViewer};
use egui_flex::{item, Flex, FlexAlign};
use egui_snarl::ui::SnarlStyle;
use egui_snarl::NodeId;

use crate::core::{AppPreferences, AutosaveManager, CameraBookmark, CameraState, ProjectFile};
use crate::engine::buffers::GpuField;
use crate::engine::gameplay::{analyze_walkability, evaluate_sightline, subdivide_spline_curve};
use crate::engine::scatter::ScatterInstance;
use crate::engine::scheduler::{AsyncComputeScheduler, ComputeJobResult};
use crate::engine::sculpt::{
    apply_sculpt_dab, apply_sculpt_dab_ex, sample_grid_bilinear, BrushOptions,
};
use crate::engine::{EvalProfile, EvalProgress, GpuEngine};
use crate::export::export_game_pack;
use crate::graph::diagnostics::{validate_graph, DiagnosticSeverity, NodeDiagnostic};
use crate::graph::node::{BrushKind, SplineKind, TerrainNode};
use crate::graph::ops::{
    align_nodes, compute_paste_target, copy_nodes_with_flags, dissolve_reroute_node,
    distribute_nodes, nudge_nodes, optimize_and_arrange_snarl, paste_nodes_with_flags,
    snap_nodes_to_grid, AlignAxis, DistributeAxis, GraphClipboard,
};
use crate::graph::presets::{build_preset, PresetCategory, PresetKind};
use crate::graph::viewer::{show_snarl_with_marquee, GraphOverlayData, SnarlCanvasState};
use crate::graph::{
    collapse_to_group, expand_group, instantiate_macro, GraphBackdrop, GraphBookmark, GraphDoc,
    HistoryStack, MacroDef,
};
use crate::graph::schema::{ParamKind, ParamValue, TerrainNodeMeta};
use crate::mcp::{execute_tool, ControlBridge, ControlRequest, ToolContext};
use crate::ui::chrome::{self, ChromeAction, ChromeState};
use crate::ui::export_dialog::{show_export_dialog, ExportDialogState};
use crate::ui::icons::{self, Icon};
use crate::ui::inspector::{
    show_inspector_pane_full, show_preview_pane, InspectorAction, Preview2D,
};
use crate::ui::library::{
    show_macros_browser, show_material_slots_browser, show_node_library, NodeLibraryState,
};
use crate::ui::modifiers_ui::show_modifiers_section;
use crate::ui::seed_explorer::{
    generate_seed_mutations, populate_seed_explorer_textures, show_seed_explorer_window,
    SeedExplorerAction, SeedExplorerState,
};
use crate::ui::theme::{self, GraphWireStyle, ThemeMode};
use crate::ui::viewport_bar::show_viewport_bar;
use crate::viewport::camera::{CameraMode, OrbitCamera};
use crate::viewport::raycast::raycast_heightfield;
use crate::viewport::{ScaleRefPropKind, ShadingMode, ViewportRenderer, ViewportSettings};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StudioTab {
    Viewport3D,
    NodeGraph,
    NodeLibrary,
    Inspector,
    Preview2D,
    Outliner,
    ExportPanel,
}

impl StudioTab {
    pub const ALL: [Self; 7] = [
        Self::Viewport3D,
        Self::NodeGraph,
        Self::NodeLibrary,
        Self::Inspector,
        Self::Preview2D,
        Self::Outliner,
        Self::ExportPanel,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Viewport3D => "3D Viewport",
            Self::NodeGraph => "Node Graph",
            Self::NodeLibrary => "Node Library",
            Self::Inspector => "Inspector",
            Self::Preview2D => "2D Preview",
            Self::Outliner => "Outliner",
            Self::ExportPanel => "Export",
        }
    }

    pub fn icon(self) -> Icon {
        match self {
            Self::Viewport3D => Icon::Monitor,
            Self::NodeGraph => Icon::Workflow,
            Self::NodeLibrary => Icon::Shapes,
            Self::Inspector => Icon::Sliders,
            Self::Preview2D => Icon::Image,
            Self::Outliner => Icon::Layers,
            Self::ExportPanel => Icon::Download,
        }
    }

    pub fn tab_title(self, p: &theme::StudioPalette) -> egui::WidgetText {
        let icon = self.icon();
        let name = match self {
            Self::Viewport3D => "3D",
            Self::NodeGraph => "Graph",
            Self::NodeLibrary => "Nodes",
            Self::Inspector => "Inspector",
            Self::Preview2D => "2D",
            Self::Outliner => "Scene",
            Self::ExportPanel => "Export",
        };
        let (fam, ch) = icons::glyph(icon);
        let mut job = egui::text::LayoutJob::default();
        job.append(
            &ch.to_string(),
            0.0,
            egui::TextFormat {
                font_id: egui::FontId::new(12.0, egui::FontFamily::Name(fam.into())),
                color: p.text_primary,
                ..Default::default()
            },
        );
        job.append(
            &format!(" {name}"),
            0.0,
            egui::TextFormat {
                font_id: egui::FontId::proportional(11.5),
                color: p.text_primary,
                ..Default::default()
            },
        );
        job.into()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutPreset {
    SplitGraph3D,
    FullGraph,
    ViewportFocus,
    SideBySide,
    SculptLookdev,
    CompactSingle,
}

impl LayoutPreset {
    pub const ALL: &'static [LayoutPreset] = &[
        LayoutPreset::SplitGraph3D,
        LayoutPreset::FullGraph,
        LayoutPreset::ViewportFocus,
        LayoutPreset::SideBySide,
        LayoutPreset::SculptLookdev,
        LayoutPreset::CompactSingle,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::SplitGraph3D => "Split Graph + 3D",
            Self::FullGraph => "Full Graph Focus",
            Self::ViewportFocus => "Viewport + Inspector",
            Self::SideBySide => "Side by Side",
            Self::SculptLookdev => "Sculpt & Lookdev",
            Self::CompactSingle => "Tabbed Fullscreen",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::SplitGraph3D => "Split 3D",
            Self::FullGraph => "Full Graph",
            Self::ViewportFocus => "Viewport",
            Self::SideBySide => "Side-by-Side",
            Self::SculptLookdev => "Lookdev",
            Self::CompactSingle => "Compact",
        }
    }
}

pub fn build_dock_layout(preset: LayoutPreset) -> DockState<StudioTab> {
    match preset {
        LayoutPreset::SplitGraph3D => {
            let mut dock = DockState::new(vec![StudioTab::Viewport3D]);
            let surface = dock.main_surface_mut();
            let [center, _lib] = surface.split_left(
                NodeIndex::root(),
                0.175,
                vec![StudioTab::NodeLibrary, StudioTab::Outliner],
            );
            let [center, _right] = surface.split_right(
                center,
                0.73,
                vec![
                    StudioTab::Inspector,
                    StudioTab::Preview2D,
                    StudioTab::ExportPanel,
                ],
            );
            let [_vp, _graph] = surface.split_below(center, 0.54, vec![StudioTab::NodeGraph]);
            dock
        }
        LayoutPreset::FullGraph => {
            let mut dock = DockState::new(vec![StudioTab::NodeGraph]);
            let surface = dock.main_surface_mut();
            let [center, _lib] = surface.split_left(
                NodeIndex::root(),
                0.16,
                vec![StudioTab::NodeLibrary, StudioTab::Outliner],
            );
            let [_graph, right] = surface.split_right(center, 0.78, vec![StudioTab::Viewport3D]);
            let [_vp, _insp] = surface.split_below(
                right,
                0.38,
                vec![StudioTab::Inspector, StudioTab::Preview2D, StudioTab::ExportPanel],
            );
            dock
        }
        LayoutPreset::ViewportFocus => {
            let mut dock = DockState::new(vec![StudioTab::Viewport3D]);
            let surface = dock.main_surface_mut();
            let [vp, right] = surface.split_right(NodeIndex::root(), 0.76, vec![StudioTab::Inspector]);
            let [_vp, _graph] = surface.split_below(
                vp,
                0.78,
                vec![StudioTab::NodeGraph, StudioTab::NodeLibrary, StudioTab::Outliner],
            );
            let [_insp, _prev] = surface.split_below(
                right,
                0.62,
                vec![StudioTab::Preview2D, StudioTab::ExportPanel],
            );
            dock
        }
        LayoutPreset::SideBySide => {
            let mut dock = DockState::new(vec![StudioTab::Viewport3D]);
            let surface = dock.main_surface_mut();
            let [center, _lib] = surface.split_left(
                NodeIndex::root(),
                0.15,
                vec![StudioTab::NodeLibrary, StudioTab::Outliner],
            );
            let [mid, _right] = surface.split_right(
                center,
                0.78,
                vec![
                    StudioTab::Inspector,
                    StudioTab::Preview2D,
                    StudioTab::ExportPanel,
                ],
            );
            let [_vp, _graph] = surface.split_right(mid, 0.46, vec![StudioTab::NodeGraph]);
            dock
        }
        LayoutPreset::SculptLookdev => {
            let mut dock = DockState::new(vec![StudioTab::Viewport3D]);
            let surface = dock.main_surface_mut();
            let [rest, _insp] = surface.split_left(NodeIndex::root(), 0.23, vec![StudioTab::Inspector]);
            let [_vp, prev] = surface.split_right(rest, 0.62, vec![StudioTab::Preview2D]);
            let [_prev, _bottom] = surface.split_below(
                prev,
                0.48,
                vec![
                    StudioTab::NodeGraph,
                    StudioTab::NodeLibrary,
                    StudioTab::Outliner,
                    StudioTab::ExportPanel,
                ],
            );
            dock
        }
        LayoutPreset::CompactSingle => {
            let mut dock = DockState::new(vec![
                StudioTab::Viewport3D,
                StudioTab::NodeGraph,
                StudioTab::Preview2D,
                StudioTab::ExportPanel,
            ]);
            let surface = dock.main_surface_mut();
            let [_main, right] = surface.split_right(NodeIndex::root(), 0.76, vec![StudioTab::Inspector]);
            let [_insp, _lib] =
                surface.split_below(right, 0.66, vec![StudioTab::NodeLibrary, StudioTab::Outliner]);
            dock
        }
    }
}

pub fn default_dock_state() -> DockState<StudioTab> {
    build_dock_layout(LayoutPreset::SplitGraph3D)
}

struct MatGenTabViewer<'a> {
    app: &'a mut MatGenApp,
    ctx: &'a egui::Context,
    frame: &'a mut eframe::Frame,
    has_preview_tab: bool,
    pending_detach: Option<StudioTab>,
}

impl<'a> TabViewer for MatGenTabViewer<'a> {
    type Tab = StudioTab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::unique(("matgen-dock-tab", *tab))
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        let p = theme::palette(self.app.theme_mode);
        tab.tab_title(&p)
    }

    fn is_closeable(&self, tab: &Self::Tab) -> bool {
        !matches!(tab, StudioTab::Viewport3D | StudioTab::NodeGraph)
    }

    fn context_menu(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab, _path: NodePath) {
        let t = *tab;
        let p = theme::palette(self.app.theme_mode);
        if icons::icon_text_button(
            ui,
            Icon::ExternalLink,
            "Undock to Window",
            false,
            "Move this panel into its own OS window (supports second monitors)",
        )
        .clicked()
        {
            self.pending_detach = Some(t);
            ui.close();
        }
        ui.label(
            egui::RichText::new("Drag window to any monitor")
                .size(10.0)
                .color(p.text_muted),
        );
    }

    fn tab_style_override(
        &self,
        tab: &Self::Tab,
        global_style: &egui_dock::TabStyle,
    ) -> Option<egui_dock::TabStyle> {
        if matches!(tab, StudioTab::Viewport3D | StudioTab::NodeGraph) {
            let mut s = global_style.clone();
            s.tab_body.inner_margin = egui::Margin::ZERO;
            Some(s)
        } else {
            None
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        self.app
            .show_tab_content(ui, self.ctx, self.frame, *tab, self.has_preview_tab);
    }
}

fn detached_window_default_size(tab: StudioTab) -> [f32; 2] {
    match tab {
        StudioTab::Viewport3D => [960.0, 620.0],
        StudioTab::NodeGraph => [980.0, 620.0],
        StudioTab::Inspector => [360.0, 720.0],
        StudioTab::Preview2D => [460.0, 480.0],
        StudioTab::NodeLibrary => [320.0, 640.0],
        StudioTab::Outliner => [340.0, 560.0],
        StudioTab::ExportPanel => [400.0, 560.0],
    }
}

struct MacroEditFrame {
    parent_sheet: usize,
    group_id: NodeId,
    name: String,
    def: MacroDef,
    prev_selected: Option<NodeId>,
}

pub struct MatGenApp {
    doc: GraphDoc,
    macro_stack: Vec<MacroEditFrame>,
    history: HistoryStack,
    selected_set: HashSet<NodeId>,
    active_preset: Option<PresetKind>,
    engine: Arc<Mutex<GpuEngine>>,
    scheduler: AsyncComputeScheduler,
    viewport: ViewportRenderer,
    camera: OrbitCamera,
    camera_bookmarks: [Option<CameraBookmark>; 9],
    vp_settings: ViewportSettings,
    snarl_style: SnarlStyle,
    wire_style: GraphWireStyle,
    preview_2d: Preview2D,
    export_dialog: ExportDialogState,
    dock_state: DockState<StudioTab>,
    detached_tabs: Vec<StudioTab>,
    active_layout: LayoutPreset,
    ui_scale_pct: u16,
    library_state: NodeLibraryState,
    canvas: SnarlCanvasState,
    drag_undo_doc: Option<GraphDoc>,
    quick_add_open: bool,
    quick_add_query: String,
    command_palette_open: bool,
    command_palette_query: String,
    outliner_filter: String,
    last_eval_ms: f32,
    last_edit_time: std::time::Instant,
    idle_upgraded: bool,
    active_progress: Option<EvalProgress>,
    dirty_eval: bool,
    doc_revision: u64,
    status_msg: Option<String>,
    inspected_fields: (Option<GpuField>, Option<GpuField>, Option<GpuField>),
    compare_height: Option<GpuField>,
    hole_mask: Option<GpuField>,
    river_water_h: Option<GpuField>,
    river_flow: Option<GpuField>,
    scatter_preview: Vec<ScatterInstance>,
    node_cook_ms: HashMap<(usize, NodeId), f32>,
    node_thumb_textures: HashMap<(usize, NodeId), egui::TextureHandle>,
    non_finite_nodes: HashSet<(usize, NodeId)>,
    diagnostics: Vec<NodeDiagnostic>,
    cache_bytes: u64,
    clipboard: Option<GraphClipboard>,
    paste_count: u32,
    last_paste_target: Option<egui::Pos2>,
    dummy_scalar: GpuField,
    dummy_color: GpuField,
    viewport_heights: Vec<f32>,
    viewport_heights_res: u32,
    flatten_target: f32,
    ramp_start: Option<([f32; 2], f32)>,
    active_spline_handle: Option<usize>,
    active_sightline_handle: Option<usize>,
    dragging_sun_gizmo: bool,
    theme_mode: ThemeMode,
    prefs: AppPreferences,
    autosave: AutosaveManager,
    show_recovery_prompt: bool,
    seed_explorer: SeedExplorerState,
    templates_open: bool,
    templates_category: Option<PresetCategory>,
    new_var_name: String,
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
        let prefs = AppPreferences::load_default();
        let initial_theme = prefs.theme_mode;
        let initial_scale = prefs.ui_scale_pct.clamp(75, 200);
        cc.egui_ctx.options_mut(|o| o.zoom_with_keyboard = false);
        cc.egui_ctx.set_zoom_factor(initial_scale as f32 / 100.0);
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

        let mut raw_engine = GpuEngine::new(device.clone(), queue.clone());
        let doc = build_preset(PresetKind::AlpinePeaks);
        let dummy_scalar = raw_engine.dummy_scalar_field(doc.preview_res);
        let dummy_color = raw_engine.dummy_color_field(doc.preview_res);
        let engine = Arc::new(Mutex::new(raw_engine));
        let scheduler = AsyncComputeScheduler::new(engine.clone());
        let viewport = ViewportRenderer::new(device, queue);
        let mut selected_set = HashSet::new();
        if let Some(s) = doc.selected {
            selected_set.insert(s);
        }

        let autosave = AutosaveManager::default();
        let show_recovery_prompt = autosave.has_crash_recovery();

        let mut app = Self {
            doc,
            macro_stack: Vec::new(),
            history: HistoryStack::default(),
            selected_set,
            active_preset: Some(PresetKind::AlpinePeaks),
            engine,
            scheduler,
            viewport,
            camera: OrbitCamera::default(),
            camera_bookmarks: Default::default(),
            vp_settings: ViewportSettings::default(),
            snarl_style: theme::snarl_style(initial_theme),
            wire_style: GraphWireStyle::default(),
            preview_2d: Preview2D::default(),
            export_dialog: ExportDialogState::default(),
            dock_state: default_dock_state(),
            detached_tabs: Vec::new(),
            active_layout: LayoutPreset::SplitGraph3D,
            ui_scale_pct: initial_scale,
            library_state: NodeLibraryState::default(),
            canvas: SnarlCanvasState::default(),
            drag_undo_doc: None,
            quick_add_open: false,
            quick_add_query: String::new(),
            command_palette_open: false,
            command_palette_query: String::new(),
            outliner_filter: String::new(),
            last_eval_ms: 0.0,
            last_edit_time: std::time::Instant::now(),
            idle_upgraded: false,
            active_progress: None,
            dirty_eval: false,
            doc_revision: 0,
            status_msg: None,
            inspected_fields: (None, None, None),
            compare_height: None,
            hole_mask: None,
            river_water_h: None,
            river_flow: None,
            scatter_preview: Vec::new(),
            node_cook_ms: HashMap::new(),
            node_thumb_textures: HashMap::new(),
            non_finite_nodes: HashSet::new(),
            diagnostics: Vec::new(),
            cache_bytes: 0,
            clipboard: None,
            paste_count: 0,
            last_paste_target: None,
            dummy_scalar,
            dummy_color,
            viewport_heights: Vec::new(),
            viewport_heights_res: 0,
            flatten_target: 0.0,
            ramp_start: None,
            active_spline_handle: None,
            active_sightline_handle: None,
            dragging_sun_gizmo: false,
            theme_mode: initial_theme,
            prefs,
            autosave,
            show_recovery_prompt,
            seed_explorer: SeedExplorerState::default(),
            templates_open: false,
            templates_category: None,
            new_var_name: "var_scale".to_string(),
            control,
        };
        let init_res = app.scheduler.evaluate_sync(&app.doc, app.doc.preview_res);
        app.apply_compute_result(&cc.egui_ctx, init_res);
        app
    }

    fn build_project_file(&self) -> ProjectFile {
        ProjectFile::new(
            self.doc.clone(),
            CameraState::from_orbit(&self.camera, self.camera_bookmarks.clone()),
            self.export_dialog.settings.clone(),
            self.theme_mode,
        )
    }

    fn apply_project_file(&mut self, ctx: &egui::Context, proj: ProjectFile) {
        self.history.push_discrete(self.doc.clone());
        self.macro_stack.clear();
        self.doc = proj.graph;
        proj.camera.apply_to_orbit(&mut self.camera);
        self.camera_bookmarks = proj.camera.bookmarks;
        self.export_dialog.settings = proj.export_settings;
        self.set_theme_mode(ctx, proj.theme_mode);
        self.selected_set.clear();
        if let Some(s) = self.doc.selected {
            self.selected_set.insert(s);
        }
        self.active_preset = None;
        self.scheduler.cancel_active();
        if let Ok(mut eng) = self.engine.lock() {
            eng.clear_cache();
        }
        self.dirty_eval = true;
    }

    fn set_theme_mode(&mut self, ctx: &egui::Context, mode: ThemeMode) {
        self.theme_mode = mode;
        self.vp_settings.light_mode = mode == ThemeMode::Light;
        self.snarl_style = theme::snarl_style(mode);
        theme::apply_wire_style(&mut self.snarl_style, self.wire_style);
        theme::apply_theme(ctx, mode);
        ctx.request_repaint();
    }

    fn set_ui_scale(&mut self, ctx: &egui::Context, pct: u16) {
        let clamped = pct.clamp(75, 200);
        self.ui_scale_pct = clamped;
        ctx.set_zoom_factor(clamped as f32 / 100.0);
        self.status_msg = Some(format!("UI Scale: {clamped}%"));
        ctx.request_repaint();
    }

    fn sync_window_prefs(&mut self, ctx: &egui::Context, force_save: bool) {
        let (fs, max, inner) = ctx.input(|i| {
            let vp = i.viewport();
            (
                vp.fullscreen.unwrap_or(self.prefs.window_fullscreen),
                vp.maximized.unwrap_or(self.prefs.window_maximized),
                vp.inner_rect.map(|r| [r.width(), r.height()]),
            )
        });
        let mut changed = false;
        if self.prefs.window_fullscreen != fs {
            self.prefs.window_fullscreen = fs;
            changed = true;
        }
        if self.prefs.window_maximized != max {
            self.prefs.window_maximized = max;
            changed = true;
        }
        if !fs && !max {
            if let Some([w, h]) = inner {
                if w >= 960.0
                    && h >= 640.0
                    && ((self.prefs.window_size[0] - w).abs() >= 4.0
                        || (self.prefs.window_size[1] - h).abs() >= 4.0)
                {
                    self.prefs.window_size = [w.clamp(960.0, 3840.0), h.clamp(640.0, 2160.0)];
                    changed = true;
                }
            }
        }
        if self.prefs.theme_mode != self.theme_mode {
            self.prefs.theme_mode = self.theme_mode;
            changed = true;
        }
        if self.prefs.ui_scale_pct != self.ui_scale_pct {
            self.prefs.ui_scale_pct = self.ui_scale_pct;
            changed = true;
        }
        if changed || force_save {
            let _ = self.prefs.save_default();
        }
    }

    fn main_dock_tab_count(&self) -> usize {
        self.dock_state
            .main_surface()
            .iter()
            .map(|n| n.tabs_count())
            .sum()
    }

    fn show_tab_content(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
        tab: StudioTab,
        has_preview_tab: bool,
    ) {
        match tab {
            StudioTab::Viewport3D => self.show_viewport_pane(ui, ctx, frame),
            StudioTab::NodeGraph => self.show_graph_pane(ui),
            StudioTab::NodeLibrary => self.show_library_pane(ui),
            StudioTab::Inspector => self.show_inspector_dock_pane(ui, !has_preview_tab),
            StudioTab::Preview2D => show_preview_pane(ui, &self.preview_2d),
            StudioTab::Outliner => self.show_outliner_pane(ui),
            StudioTab::ExportPanel => self.show_export_dock_pane(ui),
        }
    }

    fn detach_tab(&mut self, tab: StudioTab) {
        if self.detached_tabs.contains(&tab) {
            return;
        }
        if self.main_dock_tab_count() <= 1 {
            self.status_msg = Some("Cannot undock the last remaining main panel".to_string());
            return;
        }
        if let Some(path) = self.dock_state.find_tab(&tab) {
            self.dock_state.remove_tab(path);
        }
        self.detached_tabs.push(tab);
        self.status_msg = Some(format!(
            "Undocked {} to window (drag to any monitor)",
            tab.label()
        ));
    }

    fn redock_tab(&mut self, tab: StudioTab) {
        self.detached_tabs.retain(|&t| t != tab);
        if self.dock_state.find_tab(&tab).is_none() {
            self.dock_state.push_to_focused_leaf(tab);
        }
        self.status_msg = Some(format!("Docked {} back into main window", tab.label()));
    }

    fn redock_all_tabs(&mut self) {
        let to_dock: Vec<StudioTab> = self.detached_tabs.drain(..).collect();
        if to_dock.is_empty() {
            return;
        }
        for tab in to_dock {
            if self.dock_state.find_tab(&tab).is_none() {
                self.dock_state.push_to_focused_leaf(tab);
            }
        }
        self.status_msg = Some("Docked all windows back into main window".to_string());
    }

    /// Promotes any floating egui_dock sub-windows created by dragging a tab out of a dock leaf
    /// into native OS viewports so users can drag them onto a second monitor.
    fn promote_floating_dock_surfaces_to_os_windows(&mut self) {
        let floating_indices: Vec<SurfaceIndex> = self
            .dock_state
            .iter_surfaces_indexed()
            .filter_map(|(idx, surface)| {
                if idx != SurfaceIndex::main() && matches!(surface, egui_dock::Surface::Window(_, _))
                {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();
        for s_idx in floating_indices {
            if let Some(surface) = self.dock_state.remove_surface(s_idx) {
                let tabs: Vec<StudioTab> = surface.iter_all_tabs().map(|(_, &t)| t).collect();
                for tab in tabs {
                    if self.main_dock_tab_count() == 0 {
                        self.dock_state.push_to_first_leaf(tab);
                    } else if !self.detached_tabs.contains(&tab) {
                        self.detached_tabs.push(tab);
                        self.status_msg = Some(format!(
                            "Undocked {} to window (drag to any monitor)",
                            tab.label()
                        ));
                    }
                }
            }
        }
    }

    fn show_detached_windows(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if self.detached_tabs.is_empty() {
            return;
        }
        let tabs = self.detached_tabs.clone();
        let has_preview_tab = self.dock_state.find_tab(&StudioTab::Preview2D).is_some()
            || self.detached_tabs.contains(&StudioTab::Preview2D);
        let mut to_redock: Vec<StudioTab> = Vec::new();
        let mode = self.theme_mode;
        let p = theme::palette(mode);

        for tab in tabs {
            let vp_id = egui::ViewportId::from_hash_of(("orogenax-detached-tab", tab));
            let mut builder = egui::ViewportBuilder::default()
                .with_title(format!("Orogenax — {}", tab.label()))
                .with_inner_size(detached_window_default_size(tab))
                .with_min_inner_size([260.0, 240.0]);
            if let Some(icon) = icons::app_icon_data() {
                builder = builder.with_icon(icon);
            }
            ctx.show_viewport_immediate(vp_id, builder, |vp_ui, _class| {
                let vp_ctx = vp_ui.ctx().clone();
                if vp_ctx.input(|i| i.viewport().close_requested()) {
                    to_redock.push(tab);
                    return;
                }
                theme::apply_theme(&vp_ctx, mode);
                egui::Panel::top(("detached-bar", tab))
                    .exact_size(28.0)
                    .frame(
                        egui::Frame::NONE
                            .fill(p.bg_chrome)
                            .inner_margin(egui::Margin::symmetric(10, 0)),
                    )
                    .show(vp_ui, |ui| {
                        let r = ui.max_rect();
                        ui.horizontal_centered(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            ui.label(icons::rich(tab.icon(), 12.5, p.text_muted));
                            ui.label(
                                egui::RichText::new(tab.label())
                                    .font(icons::semibold_font_id(11.5))
                                    .color(p.text_primary),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if icons::icon_text_button(
                                    ui,
                                    Icon::ArrowDownLeft,
                                    "Dock",
                                    false,
                                    "Dock panel back into main window",
                                )
                                .clicked()
                                {
                                    to_redock.push(tab);
                                }
                            });
                        });
                        ui.painter().hline(
                            r.x_range(),
                            r.bottom(),
                            egui::Stroke::new(1.0, p.border_subtle),
                        );
                    });

                let body_margin = if matches!(tab, StudioTab::Viewport3D | StudioTab::NodeGraph) {
                    egui::Margin::ZERO
                } else {
                    egui::Margin::same(12)
                };
                egui::CentralPanel::default()
                    .frame(
                        egui::Frame::NONE
                            .fill(p.bg_surface)
                            .inner_margin(body_margin),
                    )
                    .show(vp_ui, |ui| {
                        self.show_tab_content(ui, &vp_ctx, frame, tab, has_preview_tab);
                    });
            });
        }

        for tab in to_redock {
            self.redock_tab(tab);
        }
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
                let mut eng = self.engine.lock().expect("GpuEngine mutex poisoned");
                let mut tool_ctx = ToolContext {
                    doc: &mut self.doc,
                    history: &mut self.history,
                    selected_set: &mut self.selected_set,
                    active_preset: &mut self.active_preset,
                    engine: &mut eng,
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
                self.evaluate_sync_and_refresh(ctx);
            }
            let _ = req.reply.send(res);
            ctx.request_repaint();
        }
    }

    fn apply_compute_result(&mut self, ctx: &egui::Context, res: ComputeJobResult) {
        self.last_eval_ms = res.eval.eval_ms;
        self.active_progress = None;
        self.preview_2d.source_label = res.source_label;
        self.preview_2d.min_val = res.preview_min;
        self.preview_2d.max_val = res.preview_max;
        self.preview_2d.min_m = res.preview_min_m;
        self.preview_2d.max_m = res.preview_max_m;
        self.preview_2d.mem_bytes = res.preview_mem_bytes;
        self.preview_2d.slope_hist = res.slope_hist;
        self.preview_2d.elev_hist = res.elev_hist;
        self.inspected_fields = (res.insp_h, res.insp_c, res.insp_m);
        self.compare_height = res.compare_h;
        self.hole_mask = res.hole_h;
        self.river_water_h = res.river_water_h;
        self.river_flow = res.river_flow;
        self.scatter_preview = res.scatter_preview;
        self.vp_settings.compare_active = self.compare_height.is_some();
        self.node_cook_ms = res.node_cook_ms;
        self.non_finite_nodes = res.non_finite_nodes;
        self.cache_bytes = res.cache_bytes;
        self.diagnostics = validate_graph(
            &self.doc,
            &self.non_finite_nodes,
            self.export_dialog.settings.normalize_splatmap,
        );
        self.viewport_heights = res.raycast_heights;
        self.viewport_heights_res = res.raycast_res;

        self.node_thumb_textures.retain(|k, _| res.node_thumbs.contains_key(k));
        for ((sheet, nid), rgba) in res.node_thumbs {
            let side = 32usize;
            if rgba.len() == side * side * 4 {
                let pixels: Vec<egui::Color32> = rgba
                    .chunks_exact(4)
                    .map(|c| egui::Color32::from_rgb(c[0], c[1], c[2]))
                    .collect();
                let img = ColorImage {
                    size: [side, side],
                    source_size: egui::vec2(side as f32, side as f32),
                    pixels,
                };
                let tex = ctx.load_texture(
                    format!("node-thumb-{sheet}-{}", nid.0),
                    img,
                    egui::TextureOptions::LINEAR,
                );
                self.node_thumb_textures.insert((sheet, nid), tex);
            }
        }

        if let Some(h) = self.inspected_fields.0.as_ref() {
            if self.dummy_scalar.width != h.width {
                if let Ok(mut eng) = self.engine.try_lock() {
                    self.dummy_scalar = eng.dummy_scalar_field(h.width);
                    self.dummy_color = eng.dummy_color_field(h.width);
                }
            }
        }

        let dim = res.preview_dim as usize;
        if dim > 0 && res.preview_rgba.len() == dim * dim * 4 {
            let pixels: Vec<egui::Color32> = res
                .preview_rgba
                .chunks_exact(4)
                .map(|c| egui::Color32::from_rgb(c[0], c[1], c[2]))
                .collect();
            let image = ColorImage {
                size: [dim, dim],
                source_size: egui::vec2(dim as f32, dim as f32),
                pixels,
            };
            self.preview_2d.texture = Some(ctx.load_texture(
                "matgen-2d-preview",
                image,
                egui::TextureOptions::LINEAR,
            ));
        }
    }

    fn evaluate_sync_and_refresh(&mut self, ctx: &egui::Context) {
        self.dirty_eval = false;
        self.last_edit_time = std::time::Instant::now();
        self.idle_upgraded = false;
        let res = self.scheduler.evaluate_sync(&self.doc, self.doc.preview_res);
        self.apply_compute_result(ctx, res);
    }

    fn dispatch_async_eval(&mut self, ctx: &egui::Context) {
        self.dirty_eval = false;
        self.last_edit_time = std::time::Instant::now();
        self.idle_upgraded = false;
        self.doc_revision = self.doc_revision.wrapping_add(1);
        self.scheduler
            .submit(self.doc.clone(), EvalProfile::Preview, 4, Some(ctx.clone()));
        ctx.request_repaint();
    }

    fn active_edit_snarl(&self) -> &egui_snarl::Snarl<TerrainNode> {
        self.macro_stack
            .last()
            .map(|f| &f.def.snarl)
            .unwrap_or_else(|| self.doc.active_snarl())
    }

    fn active_edit_snarl_mut(&mut self) -> &mut egui_snarl::Snarl<TerrainNode> {
        if let Some(frame) = self.macro_stack.last_mut() {
            &mut frame.def.snarl
        } else {
            self.doc.active_snarl_mut()
        }
    }

    fn sync_macro_stack_to_parent(&mut self) {
        for idx in (0..self.macro_stack.len()).rev() {
            let (parent_sheet, group_id, name, def_json) = {
                let f = &self.macro_stack[idx];
                let Ok(json) = serde_json::to_string(&f.def) else {
                    continue;
                };
                (f.parent_sheet, f.group_id, f.name.clone(), json)
            };
            if idx == 0 {
                if let Some(TerrainNode::Group {
                    name: g_name,
                    def_json: g_json,
                    ..
                }) = self
                    .doc
                    .snarl_at_mut(parent_sheet)
                    .and_then(|s| s.get_node_mut(group_id))
                {
                    *g_name = name;
                    *g_json = def_json;
                }
            } else if let Some(TerrainNode::Group {
                name: g_name,
                def_json: g_json,
                ..
            }) = self.macro_stack[idx - 1].def.snarl.get_node_mut(group_id)
            {
                *g_name = name;
                *g_json = def_json;
            }
        }
    }

    fn enter_macro(&mut self, group_id: NodeId) {
        let extracted = self.active_edit_snarl().get_node(group_id).and_then(|n| {
            if let TerrainNode::Group { name, def_json, .. } = n {
                serde_json::from_str::<MacroDef>(def_json)
                    .ok()
                    .map(|def| (name.clone(), def))
            } else {
                None
            }
        });
        let Some((name, def)) = extracted else {
            self.status_msg = Some("Cannot open macro (invalid Group definition)".to_string());
            return;
        };
        let prev_selected = self.doc.selected;
        self.macro_stack.push(MacroEditFrame {
            parent_sheet: self.doc.active_sheet,
            group_id,
            name: name.clone(),
            def,
            prev_selected,
        });
        self.selected_set.clear();
        self.doc.selected = None;
        self.canvas.pending_fit_all = true;
        self.status_msg = Some(format!("Editing macro: {name}"));
    }

    fn exit_macro_to_depth(&mut self, target_depth: usize) {
        if target_depth >= self.macro_stack.len() {
            return;
        }
        self.sync_macro_stack_to_parent();
        let mut restore_sel = None;
        while self.macro_stack.len() > target_depth {
            if let Some(frame) = self.macro_stack.pop() {
                restore_sel = frame.prev_selected;
            }
        }
        self.selected_set.clear();
        if let Some(id) = restore_sel {
            self.selected_set.insert(id);
        }
        self.doc.selected = restore_sel;
        self.canvas.pending_fit_all = true;
        self.dirty_eval = true;
    }

    fn load_preset(&mut self, preset: PresetKind, ctx: &egui::Context) {
        self.history.push_discrete(self.doc.clone());
        self.macro_stack.clear();
        self.doc = build_preset(preset);
        self.selected_set.clear();
        if let Some(s) = self.doc.selected {
            self.selected_set.insert(s);
        }
        self.active_preset = Some(preset);
        self.scheduler.cancel_active();
        if let Ok(mut eng) = self.engine.lock() {
            eng.clear_cache();
        }
        self.doc_revision = self.doc_revision.wrapping_add(1);
        self.status_msg = Some(format!("Loaded preset: {}", preset.label()));
        self.evaluate_sync_and_refresh(ctx);
    }

    fn perform_undo(&mut self) {
        if self.history.undo(&mut self.doc) {
            self.macro_stack.clear();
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
            self.macro_stack.clear();
            self.selected_set.clear();
            if let Some(s) = self.doc.selected {
                self.selected_set.insert(s);
            }
            self.dirty_eval = true;
            self.status_msg = Some("Redo".to_string());
        }
    }

    fn refresh_seed_explorer(&mut self, ctx: &egui::Context) {
        let Some(nid) = self.seed_explorer.target_node else {
            return;
        };
        let sheet = self.seed_explorer.target_sheet;
        let nonce = self.seed_explorer.batch_nonce;
        let thumb_res = 64u32;
        let raw = {
            let mut eng = self.engine.lock().expect("GpuEngine mutex poisoned");
            generate_seed_mutations(&mut eng, &self.doc, sheet, nid, 9, thumb_res, nonce)
        };
        populate_seed_explorer_textures(ctx, &mut self.seed_explorer, raw, thumb_res);
    }

    fn handle_group_action(&mut self, action: InspectorAction, ctx: &egui::Context) {
        match action {
            InspectorAction::OpenSeedExplorer(gid) => {
                let sheet = self.doc.active_sheet;
                let title = self
                    .doc
                    .active_snarl()
                    .get_node(gid)
                    .map(|n| n.display_title())
                    .unwrap_or_else(|| "Node".to_string());
                self.seed_explorer.open = true;
                self.seed_explorer.target_sheet = sheet;
                self.seed_explorer.target_node = Some(gid);
                self.seed_explorer.node_label = title;
                self.seed_explorer.batch_nonce = self.seed_explorer.batch_nonce.wrapping_add(1);
                self.refresh_seed_explorer(ctx);
            }
            InspectorAction::DiveGroup(gid) => {
                self.enter_macro(gid);
            }
            InspectorAction::ExpandGroup(gid) => {
                let before = self.doc.clone();
                match expand_group(self.active_edit_snarl_mut(), gid) {
                    Ok(new_ids) => {
                        self.sync_macro_stack_to_parent();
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
                    self.active_edit_snarl().get_node(gid)
                {
                    if let Ok(def) = serde_json::from_str::<MacroDef>(def_json) {
                        let macro_dir = crate::graph::macro_def::user_macros_dir();
                        let _ = std::fs::create_dir_all(&macro_dir);
                        if let Some(path) = rfd::FileDialog::new()
                            .set_directory(&macro_dir)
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

    fn optimize_and_arrange_active_sheet(&mut self) {
        let before = self.doc.clone();
        let sizes = self.canvas.node_graph_sizes();
        let step = self.canvas.grid_step;
        let stats = optimize_and_arrange_snarl(self.doc.active_snarl_mut(), &sizes, step);
        if stats.nodes_arranged > 0 || stats.reroutes_cleaned > 0 {
            self.history.push_discrete(before);
            if stats.reroutes_cleaned > 0 {
                self.selected_set
                    .retain(|id| self.doc.active_snarl().get_node(*id).is_some());
                if self
                    .doc
                    .selected
                    .is_some_and(|id| self.doc.active_snarl().get_node(id).is_none())
                {
                    self.doc.selected = None;
                }
                self.dirty_eval = true;
            }
            self.status_msg = Some(if stats.reroutes_cleaned > 0 {
                format!(
                    "Arranged {} nodes · cleaned {} reroutes",
                    stats.nodes_arranged, stats.reroutes_cleaned
                )
            } else {
                format!("Arranged {} nodes", stats.nodes_arranged)
            });
        }
        self.canvas.pending_fit_all = true;
    }

    fn open_graph_dialog(&mut self, ctx: &egui::Context) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Terrain Graph", &["tgraph.json", "json"])
            .pick_file()
        {
            match ProjectFile::load_from_file(&path) {
                Ok(proj) => {
                    self.apply_project_file(ctx, proj);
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
            let proj = self.build_project_file();
            match proj.save_to_file(&path) {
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

    fn copy_selected_nodes(&mut self, ctx: &egui::Context) {
        let sel: HashSet<NodeId> = if !self.selected_set.is_empty() {
            self.selected_set.clone()
        } else {
            self.doc.selected.into_iter().collect()
        };
        let flags_opt = if self.macro_stack.is_empty() {
            Some(&self.doc.node_flags)
        } else {
            None
        };
        let clip = copy_nodes_with_flags(
            self.doc.active_snarl(),
            &sel,
            flags_opt,
            self.doc.active_sheet,
        );
        if !clip.nodes.is_empty() {
            if let Some(text) = clip.to_clipboard_text() {
                ctx.copy_text(text);
            }
            self.status_msg = Some(format!("Copied {} node(s)", clip.nodes.len()));
            self.clipboard = Some(clip);
            self.paste_count = 0;
            self.last_paste_target = None;
        }
    }

    fn cut_selected_nodes(&mut self, ctx: &egui::Context) {
        self.copy_selected_nodes(ctx);
        let sel: HashSet<NodeId> = if !self.selected_set.is_empty() {
            self.selected_set.clone()
        } else {
            self.doc.selected.into_iter().collect()
        };
        let removable: Vec<NodeId> = sel
            .into_iter()
            .filter(|&id| {
                self.doc
                    .active_snarl()
                    .get_node(id)
                    .map(|n| !matches!(n, TerrainNode::Output))
                    .unwrap_or(false)
            })
            .collect();
        if !removable.is_empty() {
            let before = self.doc.clone();
            for id in &removable {
                self.doc.active_snarl_mut().remove_node(*id);
                self.selected_set.remove(id);
                if self.doc.selected == Some(*id) {
                    self.doc.selected = None;
                }
            }
            self.sync_macro_stack_to_parent();
            self.history.push_discrete(before);
            self.dirty_eval = true;
            self.status_msg = Some(format!("Cut {} node(s)", removable.len()));
        }
    }

    fn paste_clipboard_nodes(
        &mut self,
        ctx: &egui::Context,
        at_graph_pos: Option<egui::Pos2>,
        external_text: Option<&str>,
    ) {
        let parsed = external_text.and_then(GraphClipboard::from_clipboard_text);
        let clip_opt = parsed.or_else(|| self.clipboard.clone());
        let Some(clip) = clip_opt else {
            return;
        };
        if clip.nodes.is_empty() {
            return;
        }
        let base_target = if let Some(pos) = at_graph_pos {
            pos
        } else {
            let pointer_screen = ctx.pointer_latest_pos();
            let node_sizes = self.canvas.node_graph_sizes();
            compute_paste_target(
                pointer_screen,
                self.canvas.last_canvas_rect,
                self.canvas.last_transform,
                self.doc.active_snarl(),
                &node_sizes,
                self.canvas.show_thumbnails,
            )
        };
        let stagger = if self
            .last_paste_target
            .is_some_and(|prev| prev.distance(base_target) < 2.0)
        {
            self.paste_count = self.paste_count.saturating_add(1);
            let d = 24.0 * self.paste_count as f32;
            egui::vec2(d, d)
        } else {
            self.paste_count = 0;
            self.last_paste_target = Some(base_target);
            egui::Vec2::ZERO
        };
        let target = base_target + stagger;
        let offset = target - clip.centroid().unwrap_or(egui::Pos2::ZERO);
        let before = self.doc.clone();
        let sheet = self.doc.active_sheet;
        let is_top_level = self.macro_stack.is_empty();
        let new_ids = if is_top_level {
            let mut flags_copy = std::mem::take(&mut self.doc.node_flags);
            let ids = paste_nodes_with_flags(
                self.doc.active_snarl_mut(),
                &clip,
                offset,
                Some(&mut flags_copy),
                sheet,
            );
            self.doc.node_flags = flags_copy;
            ids
        } else {
            paste_nodes_with_flags(self.doc.active_snarl_mut(), &clip, offset, None, sheet)
        };
        if !new_ids.is_empty() {
            self.clipboard = Some(clip);
            self.sync_macro_stack_to_parent();
            self.history.push_discrete(before);
            self.selected_set = new_ids.iter().copied().collect();
            self.doc.selected = new_ids.first().copied();
            self.dirty_eval = true;
            self.status_msg = Some(format!("Pasted {} node(s)", new_ids.len()));
        }
    }

    fn duplicate_selected_nodes(&mut self) {
        let sel: HashSet<NodeId> = if !self.selected_set.is_empty() {
            self.selected_set.clone()
        } else {
            self.doc.selected.into_iter().collect()
        };
        let flags_opt = if self.macro_stack.is_empty() {
            Some(&self.doc.node_flags)
        } else {
            None
        };
        let clip = copy_nodes_with_flags(
            self.doc.active_snarl(),
            &sel,
            flags_opt,
            self.doc.active_sheet,
        );
        if !clip.nodes.is_empty() {
            let before = self.doc.clone();
            let sheet = self.doc.active_sheet;
            let is_top_level = self.macro_stack.is_empty();
            let new_ids = if is_top_level {
                let mut flags_copy = std::mem::take(&mut self.doc.node_flags);
                let ids = paste_nodes_with_flags(
                    self.doc.active_snarl_mut(),
                    &clip,
                    egui::vec2(48.0, 48.0),
                    Some(&mut flags_copy),
                    sheet,
                );
                self.doc.node_flags = flags_copy;
                ids
            } else {
                paste_nodes_with_flags(
                    self.doc.active_snarl_mut(),
                    &clip,
                    egui::vec2(48.0, 48.0),
                    None,
                    sheet,
                )
            };
            if !new_ids.is_empty() {
                self.sync_macro_stack_to_parent();
                self.history.push_discrete(before);
                self.selected_set = new_ids.iter().copied().collect();
                self.doc.selected = new_ids.first().copied();
                self.dirty_eval = true;
                self.status_msg = Some(format!("Duplicated {} node(s)", new_ids.len()));
            }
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
                if !dissolve_reroute_node(self.doc.active_snarl_mut(), id) {
                    self.doc.active_snarl_mut().remove_node(id);
                }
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
                ChromeAction::OpenGraph => self.open_graph_dialog(ctx),
                ChromeAction::SaveGraph => self.save_graph_dialog(),
                ChromeAction::LoadMacro => self.load_macro_dialog(),
                ChromeAction::OpenExport => {
                    self.export_dialog.settings.resolution = self.doc.build_res;
                    self.export_dialog.open = true;
                }
                ChromeAction::Exit => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                ChromeAction::Undo => self.perform_undo(),
                ChromeAction::Redo => self.perform_redo(),
                ChromeAction::CopySelected => self.copy_selected_nodes(ctx),
                ChromeAction::CutSelected => self.cut_selected_nodes(ctx),
                ChromeAction::PasteNodes => self.paste_clipboard_nodes(ctx, None, None),
                ChromeAction::DuplicateSelected => self.duplicate_selected_nodes(),
                ChromeAction::GroupSelected => self.group_selected_nodes(),
                ChromeAction::DeleteSelected => self.delete_selected_nodes(),
                ChromeAction::QuickAddNode => {
                    self.quick_add_open = !self.quick_add_open;
                    self.quick_add_query.clear();
                }
                ChromeAction::OpenCommandPalette => {
                    self.command_palette_open = !self.command_palette_open;
                    self.command_palette_query.clear();
                }
                ChromeAction::SelectAllNodes => {
                    let ids: Vec<NodeId> = self
                        .doc
                        .active_snarl()
                        .node_ids()
                        .map(|(id, _)| id)
                        .collect();
                    self.selected_set = ids.iter().copied().collect();
                    self.doc.selected = ids.first().copied();
                }
                ChromeAction::SnapToGrid => {
                    let before = self.doc.clone();
                    let sel = self.selected_set.clone();
                    let grid_step = self.canvas.grid_step;
                    let moved = snap_nodes_to_grid(self.doc.active_snarl_mut(), &sel, grid_step);
                    if moved > 0 {
                        self.history.push_discrete(before);
                        self.status_msg = Some(format!("Snapped {moved} node(s) to grid"));
                    }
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
                    self.scheduler.cancel_active();
                    if let Ok(mut eng) = self.engine.lock() {
                        eng.clear_cache();
                    }
                    self.dirty_eval = true;
                    self.status_msg = Some("Cleared GPU cache".to_string());
                }
                ChromeAction::LoadPreset(preset) => self.load_preset(preset, ctx),
                ChromeAction::OpenTemplates => self.templates_open = true,
                ChromeAction::SetTheme(mode) => {
                    self.set_theme_mode(ctx, mode);
                    self.status_msg = Some(format!("Theme: {} Mode", mode.label()));
                }
                ChromeAction::ToggleTab(tab) => {
                    if self.detached_tabs.contains(&tab) {
                        self.redock_tab(tab);
                    } else if let Some(tab_path) = self.dock_state.find_tab(&tab) {
                        if !matches!(tab, StudioTab::Viewport3D | StudioTab::NodeGraph) {
                            self.dock_state.remove_tab(tab_path);
                        }
                    } else {
                        self.dock_state.push_to_focused_leaf(tab);
                    }
                }
                ChromeAction::DetachTab(tab) => self.detach_tab(tab),
                ChromeAction::RedockTab(tab) => self.redock_tab(tab),
                ChromeAction::RedockAllTabs => self.redock_all_tabs(),
                ChromeAction::SetLayoutPreset(preset) => {
                    self.active_layout = preset;
                    self.dock_state = build_dock_layout(preset);
                    // Keep detached OS windows on secondary monitors intact when switching main layout
                    for &dtab in &self.detached_tabs {
                        if self.main_dock_tab_count() <= 1 {
                            break;
                        }
                        if let Some(path) = self.dock_state.find_tab(&dtab) {
                            self.dock_state.remove_tab(path);
                        }
                    }
                    self.status_msg = Some(format!("Layout: {}", preset.label()));
                }
                ChromeAction::ResetLayout => {
                    self.detached_tabs.clear();
                    self.active_layout = LayoutPreset::SplitGraph3D;
                    self.dock_state = default_dock_state();
                    self.status_msg = Some("Layout: Reset to Default".to_string());
                }
                ChromeAction::SetUiScalePct(pct) => {
                    self.set_ui_scale(ctx, pct);
                }
                ChromeAction::ResetCamera => self.camera.reset(),
                ChromeAction::SetPreviewRes(res) => {
                    self.doc.preview_res = res;
                    self.dirty_eval = true;
                }
                ChromeAction::SetBuildRes(res) => {
                    self.doc.build_res = res;
                    self.export_dialog.settings.resolution = res;
                }
                ChromeAction::CancelEval => {
                    self.scheduler.cancel_active();
                    self.active_progress = None;
                    self.status_msg = Some("Compute cancelled".to_string());
                }
            }
        }
    }

    fn capture_viewport_png(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG Image", &["png"])
            .set_file_name("orogenax_render.png")
            .save_file()
        {
            match self.viewport.save_png(&path) {
                Ok([w, h]) => {
                    self.status_msg = Some(format!("Saved viewport PNG {w}×{h} to {}", path.display()));
                }
                Err(e) => {
                    self.status_msg = Some(format!("Capture failed: {e}"));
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
        let mut do_copy = false;
        let mut do_cut = false;
        let mut do_paste = false;
        let mut pasted_text: Option<String> = None;
        let mut do_duplicate = false;
        let mut do_select_all = false;
        let mut do_escape = false;
        let mut nudge_delta = egui::Vec2::ZERO;
        let mut toggle_display = false;
        let mut toggle_pin = false;
        let mut toggle_bypass = false;
        let mut toggle_freeze = false;
        let mut toggle_export = false;
        let mut toggle_compare = false;
        let mut toggle_knife = false;
        let mut toggle_fullscreen = false;
        let mut capture_png = false;
        let mut brush_radius_delta = 0.0f32;
        let mut brush_strength_delta = 0.0f32;

        let suppress_enum_arrows =
            crate::ui::inspector::is_enum_dropdown_hovered(ctx) || egui::Popup::is_any_open(ctx);

        ctx.input(|i| {
            for ev in &i.events {
                match ev {
                    egui::Event::Copy => do_copy = true,
                    egui::Event::Cut => do_cut = true,
                    egui::Event::Paste(text) => {
                        do_paste = true;
                        pasted_text = Some(text.clone());
                    }
                    _ => {}
                }
            }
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
            } else if i.modifiers.command && i.key_pressed(egui::Key::C) {
                do_copy = true;
            } else if i.modifiers.command && i.key_pressed(egui::Key::X) {
                do_cut = true;
            } else if i.modifiers.command && i.key_pressed(egui::Key::V) {
                do_paste = true;
            } else if i.modifiers.command && i.key_pressed(egui::Key::D) {
                do_duplicate = true;
            } else if i.modifiers.ctrl && i.key_pressed(egui::Key::K) {
                self.command_palette_open = !self.command_palette_open;
                self.command_palette_query.clear();
            } else if i.modifiers.ctrl && i.key_pressed(egui::Key::A) {
                do_select_all = true;
            }
            if i.key_pressed(egui::Key::Escape) {
                do_escape = true;
            }

            let step = if i.modifiers.shift {
                64.0
            } else if i.modifiers.ctrl {
                1.0
            } else {
                self.canvas.grid_step.max(1.0)
            };
            if i.key_pressed(egui::Key::ArrowLeft) {
                nudge_delta.x -= step;
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                nudge_delta.x += step;
            }
            if !suppress_enum_arrows {
                if i.key_pressed(egui::Key::ArrowUp) {
                    nudge_delta.y -= step;
                }
                if i.key_pressed(egui::Key::ArrowDown) {
                    nudge_delta.y += step;
                }
            }

            let num_keys = [
                egui::Key::Num1,
                egui::Key::Num2,
                egui::Key::Num3,
                egui::Key::Num4,
                egui::Key::Num5,
                egui::Key::Num6,
                egui::Key::Num7,
                egui::Key::Num8,
                egui::Key::Num9,
            ];
            for (slot, key) in num_keys.iter().enumerate() {
                if i.key_pressed(*key) {
                    if i.modifiers.ctrl && i.modifiers.shift {
                        self.doc.meta.graph_bookmarks[slot] = Some(GraphBookmark {
                            name: format!("Graph {}", slot + 1),
                            sheet: self.doc.active_sheet,
                            focus_node: self.doc.selected,
                        });
                        self.status_msg = Some(format!("Saved Graph Bookmark {}", slot + 1));
                    } else if i.modifiers.ctrl {
                        self.camera_bookmarks[slot] =
                            Some(self.camera.to_bookmark(format!("Cam {}", slot + 1)));
                        self.status_msg = Some(format!("Saved Camera Bookmark {}", slot + 1));
                    } else if !i.modifiers.alt && !i.modifiers.shift {
                        if let Some(bm) = &self.camera_bookmarks[slot] {
                            self.camera.apply_bookmark(bm);
                            self.status_msg = Some(format!("Loaded Bookmark {}", bm.name));
                        }
                    }
                }
            }

            if !i.modifiers.ctrl && !i.modifiers.alt {
                if i.key_pressed(egui::Key::Space) || i.key_pressed(egui::Key::Tab) {
                    self.quick_add_open = !self.quick_add_open;
                    self.quick_add_query.clear();
                }
                if i.key_pressed(egui::Key::F) {
                    self.camera.reset();
                }
                if i.key_pressed(egui::Key::D) {
                    toggle_display = true;
                }
                if i.key_pressed(egui::Key::P) {
                    toggle_pin = true;
                }
                if i.key_pressed(egui::Key::M) {
                    toggle_bypass = true;
                }
                if i.key_pressed(egui::Key::L) {
                    toggle_freeze = true;
                }
                if i.key_pressed(egui::Key::E) {
                    toggle_export = true;
                }
                if i.key_pressed(egui::Key::C) {
                    toggle_compare = true;
                }
                if i.key_pressed(egui::Key::K) {
                    toggle_knife = true;
                }
                if i.key_pressed(egui::Key::Home) {
                    self.canvas.pending_fit_all = true;
                }
                if i.key_pressed(egui::Key::F11) {
                    toggle_fullscreen = true;
                }
                if i.key_pressed(egui::Key::F12) {
                    capture_png = true;
                }
                if i.key_pressed(egui::Key::OpenBracket) {
                    if i.modifiers.shift {
                        brush_strength_delta -= 0.05;
                    } else {
                        brush_radius_delta -= 0.01;
                    }
                }
                if i.key_pressed(egui::Key::CloseBracket) {
                    if i.modifiers.shift {
                        brush_strength_delta += 0.05;
                    } else {
                        brush_radius_delta += 0.01;
                    }
                }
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
            if i.modifiers.ctrl && (i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals)) {
                let next = [75u16, 85, 90, 100, 110, 125, 150, 175, 200]
                    .into_iter()
                    .find(|&p| p > self.ui_scale_pct)
                    .unwrap_or(200);
                self.set_ui_scale(ctx, next);
            }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::Minus) {
                let prev = [75u16, 85, 90, 100, 110, 125, 150, 175, 200]
                    .into_iter()
                    .rev()
                    .find(|&p| p < self.ui_scale_pct)
                    .unwrap_or(75);
                self.set_ui_scale(ctx, prev);
            }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::Num0) {
                self.set_ui_scale(ctx, 100);
            }
        });

        if do_save {
            self.save_graph_dialog();
        }
        if do_open {
            self.open_graph_dialog(ctx);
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
        if do_copy {
            self.copy_selected_nodes(ctx);
        }
        if do_cut {
            self.cut_selected_nodes(ctx);
        }
        if do_paste {
            self.paste_clipboard_nodes(ctx, None, pasted_text.as_deref());
        }
        if do_duplicate {
            self.duplicate_selected_nodes();
        }
        if do_select_all {
            let ids: Vec<NodeId> = self
                .doc
                .active_snarl()
                .node_ids()
                .map(|(id, _)| id)
                .collect();
            self.selected_set = ids.iter().copied().collect();
            self.doc.selected = ids.first().copied();
            self.status_msg = Some(format!("Selected {} node(s)", self.selected_set.len()));
        }
        if do_escape {
            if !self.macro_stack.is_empty() {
                self.exit_macro_to_depth(self.macro_stack.len() - 1);
            } else {
                self.selected_set.clear();
                self.doc.selected = None;
                self.canvas.knife_mode = false;
            }
        }
        if brush_radius_delta.abs() > 1e-6 || brush_strength_delta.abs() > 1e-6 {
            if let Some(sid) = self.doc.selected {
                let before = self.doc.clone();
                let mut msg = None;
                if let Some(node) = self.active_edit_snarl_mut().get_node_mut(sid) {
                    match node {
                        TerrainNode::Sculpt { radius, strength, .. }
                        | TerrainNode::MaskPaint { radius, strength, .. } => {
                            if brush_radius_delta.abs() > 1e-6 {
                                *radius = (*radius + brush_radius_delta).clamp(0.01, 0.5);
                                msg = Some(format!("Brush Radius: {:.3}", *radius));
                            }
                            if brush_strength_delta.abs() > 1e-6 {
                                *strength = (*strength + brush_strength_delta).clamp(0.02, 1.0);
                                msg = Some(format!("Brush Strength: {:.2}", *strength));
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(m) = msg {
                    self.history.record_continuous(&before);
                    self.sync_macro_stack_to_parent();
                    self.status_msg = Some(m);
                }
            }
        }
        if toggle_fullscreen {
            let is_fs = ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!is_fs));
        }
        if capture_png {
            self.capture_viewport_png();
        }
        if nudge_delta.length_sq() > 1e-6 && !self.selected_set.is_empty() {
            let before = self.doc.clone();
            let sel = self.selected_set.clone();
            if nudge_nodes(self.doc.active_snarl_mut(), &sel, nudge_delta) > 0 {
                self.history.record_continuous(&before);
            }
        }
        if toggle_display {
            if let Some(nid) = self.doc.selected {
                self.doc.inspected_sheet = self.doc.active_sheet;
                self.doc.inspected = Some((nid, 0));
                self.dirty_eval = true;
            }
        }
        if toggle_pin {
            self.vp_settings.lock_preview = !self.vp_settings.lock_preview;
        }
        if toggle_knife {
            self.canvas.knife_mode = !self.canvas.knife_mode;
            self.status_msg = Some(if self.canvas.knife_mode {
                "Knife wire-cut mode ON (drag across wires)".to_string()
            } else {
                "Knife wire-cut mode OFF".to_string()
            });
        }
        if toggle_bypass || toggle_freeze || toggle_export {
            if let Some(nid) = self.doc.selected {
                let before = self.doc.clone();
                let sheet = self.doc.active_sheet;
                let flags = self.doc.node_flags_mut(sheet, nid);
                if toggle_bypass {
                    flags.bypassed = !flags.bypassed;
                }
                if toggle_freeze {
                    flags.frozen = !flags.frozen;
                }
                if toggle_export {
                    flags.mark_export = !flags.mark_export;
                }
                self.history.push_discrete(before);
                self.dirty_eval = true;
            }
        }
        if toggle_compare {
            if let Some(nid) = self.doc.selected {
                let sheet = self.doc.active_sheet;
                let is_same = self
                    .doc
                    .compare_node
                    .map(|(s, id, _)| s == sheet && id == nid)
                    .unwrap_or(false);
                self.doc.compare_node = if is_same { None } else { Some((sheet, nid, 0)) };
                self.dirty_eval = true;
            }
        }
    }

    fn show_library_pane(&mut self, ui: &mut egui::Ui) {
        let p = theme::palette(self.theme_mode);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for (tab_idx, label, tip) in [
                (0u8, "Catalog", "Browse Terrain Nodes"),
                (1u8, "Materials", "LookDev PBR Material Slots"),
                (2u8, "Macros", "Reusable Saved Macro Library"),
            ] {
                let active = match tab_idx {
                    1 => self.library_state.show_materials_tab && !self.library_state.show_macros_tab,
                    2 => self.library_state.show_macros_tab,
                    _ => !self.library_state.show_materials_tab && !self.library_state.show_macros_tab,
                };
                let text = if active {
                    egui::RichText::new(label)
                        .font(icons::semibold_font_id(11.5))
                        .color(p.text_primary)
                } else {
                    egui::RichText::new(label)
                        .size(11.5)
                        .color(p.text_muted)
                };
                let resp = ui
                    .add(
                        egui::Button::new(text)
                            .fill(if active { p.bg_elevated } else { egui::Color32::TRANSPARENT })
                            .stroke(egui::Stroke::NONE)
                            .corner_radius(egui::CornerRadius::same(5)),
                    )
                    .on_hover_text(tip);
                if resp.clicked() {
                    self.library_state.show_materials_tab = tab_idx == 1;
                    self.library_state.show_macros_tab = tab_idx == 2;
                }
            }
        });
        ui.add_space(6.0);
        if self.library_state.show_macros_tab {
            if let Some(path) = show_macros_browser(ui) {
                match MacroDef::load_from_file(&path) {
                    Ok(def) => {
                        let before = self.doc.clone();
                        let pos = self
                            .canvas
                            .visible_center_graph_pos(self.active_edit_snarl().node_ids().count());
                        match instantiate_macro(self.active_edit_snarl_mut(), &def, pos) {
                            Ok(id) => {
                                self.sync_macro_stack_to_parent();
                                self.history.push_discrete(before);
                                self.selected_set.clear();
                                self.selected_set.insert(id);
                                self.doc.selected = Some(id);
                                self.dirty_eval = true;
                                self.status_msg = Some(format!("Inserted macro {}", def.name));
                            }
                            Err(e) => self.status_msg = Some(e),
                        }
                    }
                    Err(e) => self.status_msg = Some(e),
                }
            }
            return;
        }
        if self.library_state.show_materials_tab {
            show_material_slots_browser(ui, &mut self.vp_settings);
            return;
        }
        if let Some(entry) = show_node_library(ui, &mut self.library_state) {
            let before = self.doc.clone();
            let pos = self
                .canvas
                .visible_center_graph_pos(self.active_edit_snarl().node_ids().count());
            let id = self.active_edit_snarl_mut().insert_node(pos, (entry.make)());
            self.sync_macro_stack_to_parent();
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
        let sheet = self.doc.active_sheet;
        let sel = self.doc.selected;
        let scatter_count = sel.and_then(|id| {
            self.engine.try_lock().ok().and_then(|eng| {
                eng.get_scatter_points(sheet, id)
                    .map(|s| s.len())
                    .or_else(|| eng.get_scatter_instances(sheet, id).map(|s| s.len()))
            })
        });

        let (mut mods, mut mod_muted, numeric_keys, mut expr_entries) = if let Some(sel_id) = sel {
            let flags = self.doc.node_flags(sheet, sel_id);
            let nkeys: Vec<(&'static str, &'static str)> = self
                .doc
                .snarl_at(sheet)
                .and_then(|s| s.get_node(sel_id))
                .map(|n| {
                    n.param_schema()
                        .iter()
                        .filter(|d| {
                            matches!(
                                d.kind,
                                ParamKind::FloatRange { .. } | ParamKind::IntRange { .. }
                            )
                        })
                        .map(|d| (d.key, d.label))
                        .collect()
                })
                .unwrap_or_default();
            let exprs: Vec<(String, &'static str, String)> = nkeys
                .iter()
                .map(|&(pkey, plabel)| {
                    let fkey = crate::graph::expr::expr_key(sheet, sel_id, pkey);
                    let val = self
                        .doc
                        .meta
                        .param_exprs
                        .get(&fkey)
                        .cloned()
                        .unwrap_or_default();
                    (fkey, plabel, val)
                })
                .collect();
            (flags.modifiers, flags.modifier_muted, nkeys, exprs)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        let mut mod_changed = false;
        let mut expr_changed = false;

        let node_mut = if let Some(frame) = self.macro_stack.last_mut() {
            sel.and_then(|id| frame.def.snarl.get_node_mut(id))
        } else {
            sel.and_then(|id| self.doc.active_snarl_mut().get_node_mut(id))
        };
        let insp_out = show_inspector_pane_full(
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
            Some(&self.preview_2d),
            Some(&self.preview_2d.elev_hist),
            |ui| {
                if let Some(sel_id) = sel {
                    mod_changed = show_modifiers_section(
                        ui,
                        sel_id,
                        &mut mods,
                        &mut mod_muted,
                        Some(&self.preview_2d.elev_hist),
                    );

                    if !numeric_keys.is_empty() {
                        ui.add_space(10.0);
                        let p = theme::palette_for_ui(ui);
                        let div_r = ui.available_rect_before_wrap();
                        ui.painter().hline(
                            div_r.x_range(),
                            div_r.top(),
                            egui::Stroke::new(1.0, p.border_subtle),
                        );
                        ui.add_space(6.0);
                        let active_exprs =
                            expr_entries.iter().filter(|(_, _, v)| !v.trim().is_empty()).count();
                        egui::CollapsingHeader::new(
                            egui::RichText::new(format!("EXPRESSIONS ({active_exprs})"))
                                .font(icons::semibold_font_id(10.0))
                                .color(p.text_muted),
                        )
                        .id_salt(("inspector-fx", sel_id))
                        .default_open(active_exprs > 0)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 5.0;
                            for (_, plabel, val) in expr_entries.iter_mut() {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(format!("{plabel} ="))
                                            .size(11.5)
                                            .color(p.text_muted),
                                    );
                                    if ui
                                        .add(
                                            egui::TextEdit::singleline(val)
                                                .desired_width(f32::INFINITY),
                                        )
                                        .changed()
                                    {
                                        expr_changed = true;
                                    }
                                });
                            }
                        });
                    }
                }
            },
        );
        if insp_out.params_changed {
            self.sync_macro_stack_to_parent();
            self.history.record_continuous(&before_doc);
            self.dirty_eval = true;
        }
        if let Some((nid, pid)) = insp_out.inspect_requested {
            if !self.vp_settings.lock_preview {
                self.doc.inspected_sheet = sheet;
                self.doc.inspected = Some((nid, pid));
                self.dirty_eval = true;
            }
        }
        if let Some(action) = insp_out.action {
            self.handle_group_action(action, ui.ctx());
        }
        if let Some(sel_id) = sel {
            if mod_changed {
                let flags = self.doc.node_flags_mut(sheet, sel_id);
                flags.modifiers = mods;
                flags.modifier_muted = mod_muted;
                self.history.record_continuous(&before_doc);
                self.dirty_eval = true;
            }
            if expr_changed {
                for (fkey, _, val) in expr_entries {
                    if val.trim().is_empty() {
                        self.doc.meta.param_exprs.remove(&fkey);
                    } else {
                        self.doc.meta.param_exprs.insert(fkey, val);
                    }
                }
                self.dirty_eval = true;
            }
        }
    }

    fn show_outliner_pane(&mut self, ui: &mut egui::Ui) {
        let p = theme::palette_for_ui(ui);
        ui.horizontal(|ui| {
            ui.label(icons::rich(Icon::Search, 12.5, p.text_muted));
            ui.add(
                egui::TextEdit::singleline(&mut self.outliner_filter)
                    .hint_text("Filter nodes...")
                    .desired_width(f32::INFINITY),
            );
        });
        ui.separator();
        let q = self.outliner_filter.trim().to_lowercase();
        let sheet_count = self.doc.sheet_count();
        let mut switch_target = None;
        egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
            for s_idx in 0..sheet_count {
                let sheet_name = self.doc.sheet_name(s_idx).to_string();
                let Some(snarl) = self.doc.snarl_at(s_idx) else {
                    continue;
                };
                ui.strong(sheet_name);
                for (nid, node) in snarl.node_ids() {
                    let title = node.display_title();
                    if !q.is_empty() && !title.to_lowercase().contains(&q) {
                        continue;
                    }
                    let f = self.doc.node_flags(s_idx, nid);
                    let selected =
                        self.doc.active_sheet == s_idx && self.doc.selected == Some(nid);
                    ui.horizontal(|ui| {
                        ui.label(icons::rich(
                            icons::category_icon(node.category()),
                            11.5,
                            node.category().header_color(),
                        ));
                        if ui.selectable_label(selected, title).clicked() {
                            switch_target = Some((s_idx, nid));
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if f.mark_export {
                                ui.label(icons::rich(Icon::Download, 11.0, p.text_muted))
                                    .on_hover_text("Marked for Export");
                            }
                            if f.frozen {
                                ui.label(icons::rich(Icon::Snowflake, 11.0, p.text_muted))
                                    .on_hover_text("Frozen");
                            }
                            if f.bypassed {
                                ui.label(icons::rich(Icon::VolumeX, 11.0, p.text_muted))
                                    .on_hover_text("Bypassed");
                            }
                        });
                    });
                }
            }
        });
        if let Some((s_idx, nid)) = switch_target {
            self.doc.active_sheet = s_idx;
            self.doc.selected = Some(nid);
            self.selected_set.clear();
            self.selected_set.insert(nid);
        }

        ui.separator();
        let cam_saved = self.camera_bookmarks.iter().filter(|b| b.is_some()).count();
        egui::CollapsingHeader::new(format!("Camera Bookmarks ({cam_saved}/9)"))
            .default_open(false)
            .show(ui, |ui| {
                for slot in 0..9 {
                    ui.horizontal(|ui| {
                        let label = self.camera_bookmarks[slot]
                            .as_ref()
                            .map(|b| format!("{}. {}", slot + 1, b.name))
                            .unwrap_or_else(|| format!("{}. Empty", slot + 1));
                        if ui
                            .add_enabled(self.camera_bookmarks[slot].is_some(), egui::Button::new(label))
                            .clicked()
                        {
                            if let Some(bm) = &self.camera_bookmarks[slot] {
                                self.camera.apply_bookmark(bm);
                            }
                        }
                        if icons::small_icon_button(ui, Icon::Bookmark, false, "Save Camera Bookmark")
                            .clicked()
                        {
                            self.camera_bookmarks[slot] =
                                Some(self.camera.to_bookmark(format!("Cam {}", slot + 1)));
                        }
                    });
                }
            });

        let graph_saved = self
            .doc
            .meta
            .graph_bookmarks
            .iter()
            .filter(|b| b.is_some())
            .count();
        egui::CollapsingHeader::new(format!("Graph Bookmarks ({graph_saved}/9)"))
            .default_open(false)
            .show(ui, |ui| {
                for slot in 0..9 {
                    ui.horizontal(|ui| {
                        let label = self.doc.meta.graph_bookmarks[slot]
                            .as_ref()
                            .map(|b| format!("{}. {} (S{})", slot + 1, b.name, b.sheet + 1))
                            .unwrap_or_else(|| format!("{}. Empty", slot + 1));
                        if ui
                            .add_enabled(
                                self.doc.meta.graph_bookmarks[slot].is_some(),
                                egui::Button::new(label),
                            )
                            .clicked()
                        {
                            if let Some(bm) = &self.doc.meta.graph_bookmarks[slot] {
                                self.doc.active_sheet = bm.sheet.min(self.doc.sheet_count() - 1);
                                self.doc.selected = bm.focus_node;
                                self.selected_set = bm.focus_node.into_iter().collect();
                            }
                        }
                        if icons::small_icon_button(ui, Icon::Bookmark, false, "Save Graph Bookmark")
                            .clicked()
                        {
                            self.doc.meta.graph_bookmarks[slot] = Some(GraphBookmark {
                                name: format!("Branch {}", slot + 1),
                                sheet: self.doc.active_sheet,
                                focus_node: self.doc.selected,
                            });
                        }
                    });
                }
            });

        let var_count = self.doc.meta.variables.len();
        egui::CollapsingHeader::new(format!("Variables ({var_count})"))
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.text_edit_singleline(&mut self.new_var_name);
                    if icons::small_icon_button(ui, Icon::Plus, false, "Add Variable").clicked()
                        && !self.new_var_name.trim().is_empty()
                    {
                        self.doc
                            .meta
                            .variables
                            .entry(self.new_var_name.trim().to_string())
                            .or_insert(1.0);
                        self.dirty_eval = true;
                    }
                });
                let var_keys: Vec<String> = self.doc.meta.variables.keys().cloned().collect();
                for k in var_keys {
                    ui.horizontal(|ui| {
                        ui.label(&k);
                        if let Some(v) = self.doc.meta.variables.get_mut(&k) {
                            if ui.add(egui::DragValue::new(v).speed(0.5)).changed() {
                                self.dirty_eval = true;
                            }
                        }
                    });
                }
            });

        if !self.diagnostics.is_empty() {
            ui.separator();
            ui.strong(format!("Diagnostics ({})", self.diagnostics.len()));
            for diag in self.diagnostics.clone() {
                if ui
                    .selectable_label(false, format!("[{}] {}", diag.code, diag.message))
                    .clicked()
                {
                    self.doc.active_sheet = diag.sheet.min(self.doc.sheet_count() - 1);
                    self.doc.selected = Some(diag.node);
                    self.selected_set.clear();
                    self.selected_set.insert(diag.node);
                }
            }
        }
    }

    fn show_export_dock_pane(&mut self, ui: &mut egui::Ui) {
        let p = theme::palette_for_ui(ui);
        ui.horizontal(|ui| {
            ui.label(icons::rich(Icon::Monitor, 13.0, p.text_muted));
            ui.label(format!(
                "Preview {} · Build {}",
                icons::res_short_label(self.doc.preview_res),
                icons::res_short_label(self.doc.build_res)
            ));
        });
        ui.add_space(4.0);
        if icons::icon_text_button(
            ui,
            Icon::Download,
            "Export Game Pack...",
            true,
            "Configure and export terrain maps, meshes & presets",
        )
        .clicked()
        {
            self.export_dialog.settings.resolution = self.doc.build_res;
            self.export_dialog.open = true;
        }
        ui.separator();
        ui.strong("Marked Outputs");
        let mut toggle_unmark = None;
        let sheet_count = self.doc.sheet_count();
        egui::ScrollArea::vertical().show(ui, |ui| {
            let mut any = false;
            for s_idx in 0..sheet_count {
                let Some(snarl) = self.doc.snarl_at(s_idx) else {
                    continue;
                };
                for (nid, node) in snarl.node_ids() {
                    if self.doc.node_flags(s_idx, nid).mark_export {
                        any = true;
                        ui.horizontal(|ui| {
                            ui.label(icons::rich(
                                icons::category_icon(node.category()),
                                12.0,
                                node.category().header_color(),
                            ));
                            ui.label(node.display_title());
                            if icons::small_icon_button(ui, Icon::X, false, "Unmark Node").clicked()
                            {
                                toggle_unmark = Some((s_idx, nid));
                            }
                        });
                    }
                }
            }
            if !any {
                ui.weak("Press E on a selected node to mark it for batch export.");
            }
        });
        if let Some((s_idx, nid)) = toggle_unmark {
            self.doc.node_flags_mut(s_idx, nid).mark_export = false;
        }
    }

    fn show_viewport_pane(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        frame: &mut eframe::Frame,
    ) {
        let sel_id = self.doc.selected;
        let (has_brush_node, brush_radius, brush_is_sub, tool_pill_text) = sel_id
            .and_then(|id| self.doc.active_snarl().get_node(id))
            .map(|n| match n {
                TerrainNode::Sculpt { brush, radius, strength, .. } => {
                    let is_sub = matches!(brush, BrushKind::Lower | BrushKind::Erase);
                    (
                        true,
                        *radius,
                        is_sub,
                        Some(format!(
                            "Sculpt ({brush:?})  ·  R {radius:.2}  ·  S {strength:.2}  ·  [ / ] Size  ·  Alt+LMB Orbit"
                        )),
                    )
                }
                TerrainNode::MaskPaint { brush, radius, strength, .. } => {
                    let is_sub = matches!(brush, BrushKind::Lower | BrushKind::Erase);
                    (
                        true,
                        *radius,
                        is_sub,
                        Some(format!(
                            "Mask Paint ({brush:?})  ·  R {radius:.2}  ·  S {strength:.2}  ·  [ / ] Size  ·  Alt+LMB Orbit"
                        )),
                    )
                }
                TerrainNode::Spline { kind, points, .. } => (
                    false,
                    0.08,
                    false,
                    Some(format!(
                        "{kind:?} Spline  ·  {} pts  ·  Drag Point  ·  Shift+Click Add  ·  Alt+Click Remove",
                        points.len()
                    )),
                ),
                TerrainNode::Stamp { scale, rotation_deg, .. } => (
                    false,
                    0.08,
                    false,
                    Some(format!(
                        "Stamp  ·  Scale {scale:.2}  ·  Rot {rotation_deg:.0}°  ·  Drag Move  ·  Shift+Drag Scale/Rot"
                    )),
                ),
                _ => (false, 0.08, false, None),
            })
            .unwrap_or((false, 0.08, false, None));

        let label = self.preview_2d.source_label.clone();
        let p_bar = theme::palette(self.theme_mode);
        let bar_inner = egui::Frame::NONE
            .fill(p_bar.bg_base)
            .inner_margin(egui::Margin::symmetric(12, 5))
            .show(ui, |ui| {
                show_viewport_bar(
                    ui,
                    &mut self.vp_settings,
                    &mut self.camera,
                    &label,
                    has_brush_node,
                )
            });
        let bar_resp = bar_inner.response;
        if bar_inner.inner.capture_png {
            self.capture_viewport_png();
        }
        ui.painter().hline(
            bar_resp.rect.x_range(),
            bar_resp.rect.bottom(),
            egui::Stroke::new(1.0, p_bar.border_subtle),
        );

        let (time_sec, stable_dt) = ui.input(|i| (i.time as f32, i.stable_dt));
        self.vp_settings.elapsed_sec = time_sec;
        if self.vp_settings.water_enabled || self.river_water_h.is_some() {
            ui.ctx().request_repaint();
        }
        self.viewport.set_mesh_quality(self.vp_settings.mesh_quality);

        let avail = ui.available_size();
        let ppp = ui.ctx().pixels_per_point();
        let px_w = ((avail.x * ppp) as u32).max(64);
        let px_h = ((avail.y * ppp) as u32).max(64);

        let (insp_h, insp_c, insp_m) = self.inspected_fields.clone();
        let dummy_s = self.dummy_scalar.clone();
        let dummy_c = self.dummy_color.clone();

        if let Some(rs) = frame.wgpu_render_state() {
            let tex_id = {
                let mut renderer = rs.renderer.write();
                self.viewport.texture_id(&mut renderer, [px_w, px_h])
            };

            let h_field = insp_h.as_ref().unwrap_or(&dummy_s);
            self.viewport.render_full(
                &self.camera,
                &self.vp_settings,
                h_field,
                insp_c.as_ref(),
                insp_m.as_ref(),
                self.compare_height.as_ref(),
                self.hole_mask.as_ref(),
                self.river_water_h.as_ref(),
                self.river_flow.as_ref(),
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
                    let signed_r = if brush_is_sub {
                        -brush_radius
                    } else {
                        brush_radius
                    };
                    self.vp_settings.brush_cursor = [uv[0], uv[1], signed_r, 1.0];
                } else {
                    self.vp_settings.brush_cursor[3] = 0.0;
                }
            } else {
                self.vp_settings.brush_cursor[3] = 0.0;
            }

            if let Some(ref tool_txt) = tool_pill_text {
                let tp = ui.painter_at(resp.rect);
                let pw = (tool_txt.len() as f32 * 5.8 + 26.0).clamp(180.0, resp.rect.width() - 24.0);
                let pr = egui::Rect::from_center_size(
                    egui::pos2(resp.rect.center().x, resp.rect.top() + 24.0),
                    egui::vec2(pw, 24.0),
                );
                tp.rect(
                    pr,
                    6.0,
                    egui::Color32::from_rgba_unmultiplied(18, 18, 22, 212),
                    egui::Stroke::new(0.8, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 42)),
                    egui::StrokeKind::Inside,
                );
                tp.text(
                    pr.center(),
                    egui::Align2::CENTER_CENTER,
                    tool_txt,
                    egui::FontId::proportional(10.5),
                    egui::Color32::from_gray(232),
                );
            }

            let mut spline_consumed_drag = false;
            if let Some(sid) = sel_id {
                let spline_snapshot = self.doc.active_snarl().get_node(sid).and_then(|n| {
                    if let TerrainNode::Spline {
                        kind,
                        points,
                        smoothness,
                        curve_mode,
                        closed,
                        point_attrs,
                        ..
                    } = n
                    {
                        Some((
                            *kind,
                            points.clone(),
                            *smoothness,
                            *curve_mode,
                            *closed,
                            point_attrs.clone(),
                        ))
                    } else {
                        None
                    }
                });

                if let Some((kind, points, smoothness, curve_mode, closed, point_attrs)) =
                    spline_snapshot
                {
                    let painter = ui.painter_at(resp.rect);
                    let stroke_col = match kind {
                        SplineKind::River => egui::Color32::from_rgb(34, 211, 238),
                        SplineKind::Road => egui::Color32::from_rgb(251, 191, 36),
                    };
                    let poly: Vec<[f32; 2]> =
                        subdivide_spline_curve(&points, &point_attrs, curve_mode, closed, smoothness)
                            .into_iter()
                            .map(|(pt, _)| pt)
                            .collect();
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

                    if ui.input(|i| i.pointer.primary_pressed()) && alt_down && points.len() > 2 {
                        if let Some(mpos) = pointer_pos {
                            if let Some((rm_idx, _)) = screen_handles
                                .iter()
                                .enumerate()
                                .filter_map(|(idx, sp)| sp.map(|p| (idx, p.distance(mpos))))
                                .filter(|(_, d)| *d < 14.0)
                                .min_by(|a, b| a.1.total_cmp(&b.1))
                            {
                                let before = self.doc.clone();
                                if let Some(TerrainNode::Spline { points, .. }) =
                                    self.doc.active_snarl_mut().get_node_mut(sid)
                                {
                                    points.remove(rm_idx);
                                    self.history.push_discrete(before);
                                    self.dirty_eval = true;
                                }
                            }
                        }
                    } else if ui.input(|i| i.pointer.primary_pressed()) && !alt_down {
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

            let mut stamp_consumed_drag = false;
            if let Some(nid) = sel_id {
                let stamp_snap = self.doc.active_snarl().get_node(nid).and_then(|n| {
                    if let TerrainNode::Stamp { center, scale, rotation_deg, .. } = n {
                        Some((*center, *scale, *rotation_deg))
                    } else {
                        None
                    }
                });
                if let Some((center, scale, rot_deg)) = stamp_snap {
                    let painter = ui.painter_at(resp.rect);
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
                            h * self.vp_settings.height_scale + 0.02,
                            (uv[1] - 0.5) * 2.0,
                        )
                    };
                    let mut ring_pts = Vec::with_capacity(25);
                    for i in 0..=24 {
                        let a = (i as f32 / 24.0) * std::f32::consts::TAU + rot_deg.to_radians();
                        let uv = [
                            (center[0] + a.cos() * scale * 0.5).clamp(0.0, 1.0),
                            (center[1] + a.sin() * scale * 0.5).clamp(0.0, 1.0),
                        ];
                        ring_pts.push(self.camera.world_to_screen(to_world(uv), resp.rect));
                    }
                    for w in ring_pts.windows(2) {
                        if let (Some(a), Some(b)) = (w[0], w[1]) {
                            painter.line_segment(
                                [a, b],
                                egui::Stroke::new(2.0, egui::Color32::from_rgb(245, 158, 11)),
                            );
                        }
                    }
                    if let Some(sc) = self.camera.world_to_screen(to_world(center), resp.rect) {
                        painter.circle_filled(sc, 6.0, egui::Color32::from_rgb(245, 158, 11));
                    }
                    if !alt_down && resp.dragged_by(egui::PointerButton::Primary) {
                        if let Some((uv, _)) = ray_hit {
                            stamp_consumed_drag = true;
                            let before = self.doc.clone();
                            if let Some(TerrainNode::Stamp {
                                center: c_mut,
                                scale: s_mut,
                                rotation_deg: r_mut,
                                ..
                            }) = self.doc.active_snarl_mut().get_node_mut(nid)
                            {
                                if shift_down {
                                    let d = resp.drag_delta();
                                    *s_mut = (*s_mut + d.y * -0.002).clamp(0.05, 1.2);
                                    *r_mut = (*r_mut + d.x * 0.5).clamp(-180.0, 180.0);
                                } else {
                                    *c_mut = uv;
                                }
                                self.history.record_continuous(&before);
                                self.dirty_eval = true;
                            }
                        }
                    }
                }
            }

            let mut brush_consumed_lmb = false;
            if brush_active && !alt_down && !shift_down && !spline_consumed_drag && !stamp_consumed_drag {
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
                                    symmetry,
                                    target_height,
                                    min_height_lock,
                                    max_height_lock,
                                    max_slope_lock_deg,
                                } => {
                                    if lmb_pressed || (*brush == BrushKind::Flatten && self.flatten_target == 0.0) {
                                        self.flatten_target =
                                            sample_grid_bilinear(delta, *grid_res, uv[0], uv[1]);
                                    }
                                    if lmb_pressed && *brush == BrushKind::Ramp {
                                        self.ramp_start = Some((uv, self.flatten_target));
                                    }
                                    let opts = BrushOptions {
                                        symmetry: *symmetry,
                                        target_height: *target_height,
                                        ramp_start: self.ramp_start,
                                        min_height_lock: *min_height_lock,
                                        max_height_lock: *max_height_lock,
                                        max_slope_lock_deg: *max_slope_lock_deg,
                                        seed: *revision as u32,
                                    };
                                    if apply_sculpt_dab_ex(
                                        delta,
                                        *grid_res,
                                        uv,
                                        *brush,
                                        *radius,
                                        *falloff,
                                        *strength,
                                        self.flatten_target,
                                        false,
                                        opts,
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

            // Walkability HUD summary + Interactive Sightline + Scale Reference Prop overlays
            if self.vp_settings.walkability_overlay && !self.viewport_heights.is_empty() {
                let rep = analyze_walkability(
                    &self.viewport_heights,
                    self.viewport_heights_res as usize,
                    &self.doc.world_bounds,
                    self.vp_settings.walkable_max_deg,
                    self.vp_settings.walkable_max_deg + 13.0,
                );
                let hud_rect = egui::Rect::from_min_size(
                    resp.rect.left_top() + egui::vec2(10.0, 10.0),
                    egui::vec2(265.0, 24.0),
                );
                let p_hud = ui.painter_at(resp.rect);
                p_hud.rect_filled(hud_rect, 4.0, egui::Color32::from_black_alpha(180));
                p_hud.text(
                    hud_rect.left_center() + egui::vec2(8.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    format!(
                        "Walkable: {:.0}%  Steep: {:.0}%  Cliff: {:.0}%",
                        rep.walkable_pct, rep.steep_pct, rep.cliff_pct
                    ),
                    egui::FontId::monospace(11.0),
                    egui::Color32::from_rgb(220, 230, 225),
                );
            }

            let mut sightline_consumed_drag = false;
            if self.vp_settings.sightline_active {
                let painter = ui.painter_at(resp.rect);
                let sample_world = |uv: [f32; 2], y_off_m: f32| {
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
                    let y_off_norm =
                        y_off_m / self.doc.world_bounds.elevation_range_m().max(1.0);
                    glam::Vec3::new(
                        (uv[0] - 0.5) * 2.0,
                        (h + y_off_norm) * self.vp_settings.height_scale + 0.015,
                        (uv[1] - 0.5) * 2.0,
                    )
                };
                let los = evaluate_sightline(
                    &self.viewport_heights,
                    self.viewport_heights_res as usize,
                    &self.doc.world_bounds,
                    self.vp_settings.sightline_a,
                    self.vp_settings.sightline_b,
                    1.7,
                );
                let los_col = if los.visible {
                    egui::Color32::from_rgb(52, 211, 153)
                } else {
                    egui::Color32::from_rgb(248, 113, 113)
                };
                let sa = self
                    .camera
                    .world_to_screen(sample_world(self.vp_settings.sightline_a, 1.7), resp.rect);
                let sb = self
                    .camera
                    .world_to_screen(sample_world(self.vp_settings.sightline_b, 1.7), resp.rect);
                if let (Some(a), Some(b)) = (sa, sb) {
                    painter.line_segment([a, b], egui::Stroke::new(2.2, los_col));
                }
                for (idx, sp) in [sa, sb].into_iter().enumerate() {
                    if let Some(p) = sp {
                        painter.circle_filled(p, 6.5, los_col);
                        painter.circle_stroke(
                            p,
                            6.5,
                            egui::Stroke::new(1.5, egui::Color32::BLACK),
                        );
                        painter.text(
                            p + egui::vec2(8.0, -8.0),
                            egui::Align2::LEFT_BOTTOM,
                            if idx == 0 { "A" } else { "B" },
                            egui::FontId::monospace(11.0),
                            los_col,
                        );
                    }
                }
                if ui.input(|i| i.pointer.primary_pressed()) && !alt_down {
                    if let Some(mpos) = pointer_pos {
                        let d_a = sa.map(|p| p.distance(mpos)).unwrap_or(f32::INFINITY);
                        let d_b = sb.map(|p| p.distance(mpos)).unwrap_or(f32::INFINITY);
                        if d_a < 16.0 || d_b < 16.0 {
                            self.active_sightline_handle =
                                Some(if d_a <= d_b { 0 } else { 1 });
                        }
                    }
                }
                if !ui.input(|i| i.pointer.primary_down()) {
                    self.active_sightline_handle = None;
                }
                if let (Some(h_idx), Some((uv, _))) = (self.active_sightline_handle, ray_hit) {
                    sightline_consumed_drag = true;
                    if h_idx == 0 {
                        self.vp_settings.sightline_a = uv;
                    } else {
                        self.vp_settings.sightline_b = uv;
                    }
                }
                // Compact Elevation Profile HUD Card
                let card_rect = egui::Rect::from_min_size(
                    resp.rect.right_bottom() - egui::vec2(236.0, 82.0),
                    egui::vec2(224.0, 72.0),
                );
                painter.rect_filled(card_rect, 4.0, egui::Color32::from_black_alpha(190));
                painter.text(
                    card_rect.left_top() + egui::vec2(8.0, 6.0),
                    egui::Align2::LEFT_TOP,
                    format!(
                        "LOS: {}  {:.0}m  MaxGrade {:.0}%",
                        if los.visible { "CLEAR" } else { "BLOCKED" },
                        los.distance_m,
                        los.max_grade_pct
                    ),
                    egui::FontId::monospace(10.5),
                    los_col,
                );
                let plot_r = egui::Rect::from_min_max(
                    card_rect.left_top() + egui::vec2(8.0, 24.0),
                    card_rect.right_bottom() - egui::vec2(8.0, 6.0),
                );
                if los.profile.len() >= 2 {
                    let h_min = los
                        .profile
                        .iter()
                        .map(|(_, y)| *y)
                        .fold(f32::INFINITY, f32::min);
                    let h_max = los
                        .profile
                        .iter()
                        .map(|(_, y)| *y)
                        .fold(f32::NEG_INFINITY, f32::max);
                    let span = (h_max - h_min).max(1.0);
                    let pts: Vec<egui::Pos2> = los
                        .profile
                        .iter()
                        .enumerate()
                        .map(|(i, &(_, elev))| {
                            let tx = i as f32 / (los.profile.len() - 1) as f32;
                            let ty = ((elev - h_min) / span).clamp(0.0, 1.0);
                            egui::pos2(
                                plot_r.left() + tx * plot_r.width(),
                                plot_r.bottom() - ty * plot_r.height(),
                            )
                        })
                        .collect();
                    for w in pts.windows(2) {
                        painter.line_segment(
                            [w[0], w[1]],
                            egui::Stroke::new(1.5, egui::Color32::from_gray(220)),
                        );
                    }
                }
            }

            if self.vp_settings.scale_prop != ScaleRefPropKind::None {
                let painter = ui.painter_at(resp.rect);
                let uv = self.vp_settings.scale_prop_uv;
                let base_h = if !self.viewport_heights.is_empty() {
                    sample_grid_bilinear(
                        &self.viewport_heights,
                        self.viewport_heights_res,
                        uv[0],
                        uv[1],
                    )
                } else {
                    0.2
                };
                let (wx_m, wy_m, wz_m, prop_col) = match self.vp_settings.scale_prop {
                    ScaleRefPropKind::Mannequin18m => {
                        (0.6, 1.8, 0.5, egui::Color32::from_rgb(56, 189, 248))
                    }
                    ScaleRefPropKind::Vehicle45m => {
                        (2.0, 1.6, 4.5, egui::Color32::from_rgb(250, 204, 21))
                    }
                    ScaleRefPropKind::Building10m => {
                        (10.0, 6.0, 10.0, egui::Color32::from_rgb(244, 114, 182))
                    }
                    ScaleRefPropKind::None => (0.0, 0.0, 0.0, egui::Color32::WHITE),
                };
                let sx = (wx_m / self.doc.world_bounds.size_xz_m[0].max(10.0)).max(0.008);
                let sz = (wz_m / self.doc.world_bounds.size_xz_m[1].max(10.0)).max(0.008);
                let sy = (wy_m / self.doc.world_bounds.elevation_range_m().max(10.0))
                    * self.vp_settings.height_scale;
                let cx = (uv[0] - 0.5) * 2.0;
                let cy = base_h * self.vp_settings.height_scale;
                let cz = (uv[1] - 0.5) * 2.0;
                let corners = [
                    glam::Vec3::new(cx - sx, cy, cz - sz),
                    glam::Vec3::new(cx + sx, cy, cz - sz),
                    glam::Vec3::new(cx + sx, cy, cz + sz),
                    glam::Vec3::new(cx - sx, cy, cz + sz),
                    glam::Vec3::new(cx - sx, cy + sy, cz - sz),
                    glam::Vec3::new(cx + sx, cy + sy, cz - sz),
                    glam::Vec3::new(cx + sx, cy + sy, cz + sz),
                    glam::Vec3::new(cx - sx, cy + sy, cz + sz),
                ];
                let sc: Vec<Option<egui::Pos2>> = corners
                    .iter()
                    .map(|&p| self.camera.world_to_screen(p, resp.rect))
                    .collect();
                const EDGES: [(usize, usize); 12] = [
                    (0, 1), (1, 2), (2, 3), (3, 0),
                    (4, 5), (5, 6), (6, 7), (7, 4),
                    (0, 4), (1, 5), (2, 6), (3, 7),
                ];
                for (i, j) in EDGES {
                    if let (Some(a), Some(b)) = (sc[i], sc[j]) {
                        painter.line_segment([a, b], egui::Stroke::new(1.8, prop_col));
                    }
                }
            }

            if self.vp_settings.show_scatter_proxies && !self.scatter_preview.is_empty() {
                let painter = ui.painter_at(resp.rect);
                for inst in self.scatter_preview.iter().take(600) {
                    let base = glam::Vec3::new(
                        inst.pos_xyz[0],
                        inst.pos_xyz[1] * self.vp_settings.height_scale,
                        inst.pos_xyz[2],
                    );
                    let top = base + glam::Vec3::new(0.0, 0.045 * inst.scale_xyz[1], 0.0);
                    if let (Some(sb), Some(st)) = (
                        self.camera.world_to_screen(base, resp.rect),
                        self.camera.world_to_screen(top, resp.rect),
                    ) {
                        let c = egui::Color32::from_rgb(
                            (inst.color_tint[0] * 255.0) as u8,
                            (inst.color_tint[1] * 255.0) as u8,
                            (inst.color_tint[2] * 255.0) as u8,
                        );
                        painter.line_segment([sb, st], egui::Stroke::new(1.6, c));
                        painter.circle_filled(st, 2.8, c);
                    }
                }
            }

            // Flow Vector / Streamline Overlay (16x16 sampled gradient descent vectors)
            if self.vp_settings.flow_overlay
                && self.viewport_heights_res >= 4
                && !self.viewport_heights.is_empty()
            {
                let painter = ui.painter_at(resp.rect);
                let step_n = 14usize;
                for iy in 1..step_n {
                    for ix in 1..step_n {
                        let u = ix as f32 / step_n as f32;
                        let v = iy as f32 / step_n as f32;
                        let eps = 0.025;
                        let h0 = sample_grid_bilinear(
                            &self.viewport_heights,
                            self.viewport_heights_res,
                            u,
                            v,
                        );
                        let hl = sample_grid_bilinear(
                            &self.viewport_heights,
                            self.viewport_heights_res,
                            (u - eps).max(0.0),
                            v,
                        );
                        let hr = sample_grid_bilinear(
                            &self.viewport_heights,
                            self.viewport_heights_res,
                            (u + eps).min(1.0),
                            v,
                        );
                        let hd = sample_grid_bilinear(
                            &self.viewport_heights,
                            self.viewport_heights_res,
                            u,
                            (v - eps).max(0.0),
                        );
                        let hu = sample_grid_bilinear(
                            &self.viewport_heights,
                            self.viewport_heights_res,
                            u,
                            (v + eps).min(1.0),
                        );
                        let mut dx = -(hr - hl);
                        let mut dz = -(hu - hd);
                        let mag = (dx * dx + dz * dz).sqrt();
                        if mag > 0.004 {
                            dx /= mag;
                            dz /= mag;
                            let len = (mag * 0.4).clamp(0.02, 0.07);
                            let p0 = glam::Vec3::new(
                                (u - 0.5) * 2.0,
                                h0 * self.vp_settings.height_scale + 0.02,
                                (v - 0.5) * 2.0,
                            );
                            let p1 = p0 + glam::Vec3::new(dx * len, 0.0, dz * len);
                            if let (Some(s0), Some(s1)) = (
                                self.camera.world_to_screen(p0, resp.rect),
                                self.camera.world_to_screen(p1, resp.rect),
                            ) {
                                painter.line_segment(
                                    [s0, s1],
                                    egui::Stroke::new(1.5, egui::Color32::from_rgb(56, 189, 248)),
                                );
                            }
                        }
                    }
                }
            }

            // Interactive 3D Orientation Axis Gizmo + Sun & Sky Compass + Floating Telemetry HUD
            let mut gizmo_consumed = false;
            {
                let painter = ui.painter_at(resp.rect);
                let hud_bg = egui::Color32::from_rgba_unmultiplied(12, 14, 18, 195);
                let hud_border = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 28);

                // --- 1. Top-Right 3D Orientation Axis Gizmo ---
                let axis_center = resp.rect.right_top() + egui::vec2(-42.0, 42.0);
                let axis_rad = 26.0;
                painter.circle_filled(axis_center, axis_rad, hud_bg);
                painter.circle_stroke(axis_center, axis_rad, egui::Stroke::new(1.0, hud_border));

                let view = self.camera.view_matrix();
                #[derive(Clone, Copy)]
                struct AxisHandle {
                    dir: glam::Vec3,
                    label: &'static str,
                    color: egui::Color32,
                    primary: bool,
                    yaw: f32,
                    pitch: f32,
                }
                let mut handles = [
                    AxisHandle {
                        dir: glam::Vec3::X,
                        label: "X",
                        color: egui::Color32::from_rgb(239, 68, 68),
                        primary: true,
                        yaw: 0.0,
                        pitch: 0.14,
                    },
                    AxisHandle {
                        dir: glam::Vec3::NEG_X,
                        label: "",
                        color: egui::Color32::from_rgba_unmultiplied(239, 68, 68, 130),
                        primary: false,
                        yaw: std::f32::consts::PI,
                        pitch: 0.14,
                    },
                    AxisHandle {
                        dir: glam::Vec3::Y,
                        label: "Y",
                        color: egui::Color32::from_rgb(34, 197, 94),
                        primary: true,
                        yaw: 0.0,
                        pitch: 1.50,
                    },
                    AxisHandle {
                        dir: glam::Vec3::Z,
                        label: "Z",
                        color: egui::Color32::from_rgb(59, 130, 246),
                        primary: true,
                        yaw: std::f32::consts::FRAC_PI_2,
                        pitch: 0.14,
                    },
                    AxisHandle {
                        dir: glam::Vec3::NEG_Z,
                        label: "",
                        color: egui::Color32::from_rgba_unmultiplied(59, 130, 246, 130),
                        primary: false,
                        yaw: -std::f32::consts::FRAC_PI_2,
                        pitch: 0.14,
                    },
                ];
                handles.sort_by(|a, b| {
                    let za = (view.transform_vector3(a.dir)).z;
                    let zb = (view.transform_vector3(b.dir)).z;
                    za.partial_cmp(&zb).unwrap_or(std::cmp::Ordering::Equal)
                });
                let arm = axis_rad - 7.5;
                let mut axis_pts: Vec<(egui::Pos2, AxisHandle)> = Vec::with_capacity(handles.len());
                for h in handles {
                    let v = view.transform_vector3(h.dir);
                    let pt = axis_center + egui::vec2(v.x, -v.y) * arm;
                    if h.primary {
                        painter.line_segment([axis_center, pt], egui::Stroke::new(1.6, h.color));
                        painter.circle_filled(pt, 5.5, h.color);
                        painter.text(
                            pt,
                            egui::Align2::CENTER_CENTER,
                            h.label,
                            egui::FontId::proportional(8.5),
                            egui::Color32::WHITE,
                        );
                    } else {
                        painter.circle_filled(pt, 3.2, h.color);
                    }
                    axis_pts.push((pt, h));
                }
                painter.circle_filled(axis_center, 2.5, egui::Color32::from_gray(200));

                let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
                if primary_pressed && !alt_down {
                    if let Some(mpos) = pointer_pos {
                        if axis_center.distance(mpos) <= axis_rad + 2.0 {
                            gizmo_consumed = true;
                            if axis_center.distance(mpos) <= 5.5 {
                                self.camera.snap_orbit(0.72, 0.48);
                            } else if let Some((_, hit_h)) = axis_pts
                                .iter()
                                .rev()
                                .find(|(pt, _)| pt.distance(mpos) <= 8.0)
                            {
                                self.camera.snap_orbit(hit_h.yaw, hit_h.pitch);
                            }
                        }
                    }
                }

                // --- 2. Sun & Sky Compass directly below Orientation Gizmo ---
                let sun_center = resp.rect.right_top() + egui::vec2(-42.0, 108.0);
                let sun_rad = 22.0;
                painter.circle_filled(sun_center, sun_rad, hud_bg);
                painter.circle_stroke(sun_center, sun_rad, egui::Stroke::new(1.0, hud_border));
                painter.circle_stroke(
                    sun_center,
                    sun_rad * 0.52,
                    egui::Stroke::new(0.8, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 16)),
                );
                for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                    let p0 = sun_center + egui::vec2(dx, dy) * (sun_rad - 3.5);
                    let p1 = sun_center + egui::vec2(dx, dy) * (sun_rad - 0.5);
                    painter.line_segment(
                        [p0, p1],
                        egui::Stroke::new(1.0, egui::Color32::from_gray(115)),
                    );
                }

                let az_rad = self.vp_settings.sun_azimuth_deg.to_radians();
                let el_t =
                    (1.0 - (self.vp_settings.sun_elevation_deg - 3.0) / 82.0).clamp(0.12, 0.90);
                let sun_pt =
                    sun_center + egui::vec2(az_rad.cos(), az_rad.sin()) * (sun_rad * el_t);
                painter.line_segment(
                    [sun_center, sun_pt],
                    egui::Stroke::new(1.8, egui::Color32::from_rgb(251, 191, 36)),
                );
                painter.circle_filled(
                    sun_pt,
                    5.5,
                    egui::Color32::from_rgba_unmultiplied(253, 224, 71, 60),
                );
                painter.circle_filled(sun_pt, 3.6, egui::Color32::from_rgb(253, 224, 71));

                if primary_pressed && !alt_down && !gizmo_consumed {
                    if let Some(mpos) = pointer_pos {
                        if sun_center.distance(mpos) <= sun_rad + 4.0 {
                            self.dragging_sun_gizmo = true;
                        }
                    }
                }
                if !ui.input(|i| i.pointer.primary_down()) {
                    self.dragging_sun_gizmo = false;
                }
                if self.dragging_sun_gizmo {
                    gizmo_consumed = true;
                    if let Some(mpos) = pointer_pos {
                        let d = mpos - sun_center;
                        self.vp_settings.sun_azimuth_deg =
                            d.y.atan2(d.x).to_degrees().rem_euclid(360.0);
                        let norm_r = (d.length() / sun_rad).clamp(0.1, 1.0);
                        self.vp_settings.sun_elevation_deg =
                            (3.0 + (1.0 - norm_r) * 82.0).clamp(3.0, 85.0);
                    }
                }
                if self.dragging_sun_gizmo
                    || pointer_pos
                        .map(|m| sun_center.distance(m) <= sun_rad + 3.0)
                        .unwrap_or(false)
                {
                    let sun_txt = format!(
                        "{:.0}° Az · {:.0}° El",
                        self.vp_settings.sun_azimuth_deg, self.vp_settings.sun_elevation_deg
                    );
                    let badge = egui::Rect::from_center_size(
                        sun_center + egui::vec2(-32.0, sun_rad + 14.0),
                        egui::vec2(104.0, 18.0),
                    );
                    painter.rect_filled(badge, 4.0, hud_bg);
                    painter.text(
                        badge.center(),
                        egui::Align2::CENTER_CENTER,
                        sun_txt,
                        egui::FontId::proportional(10.0),
                        egui::Color32::from_gray(225),
                    );
                }

                // --- 3. Bottom-Left Live Terrain Telemetry Pill ---
                let world_m = self.export_dialog.settings.world_size_meters;
                let max_elev_m = self.export_dialog.settings.height_scale_meters;
                let telem_text = if let Some((uv, h)) = ray_hit {
                    let wx = (uv[0] - 0.5) * world_m;
                    let wz = (uv[1] - 0.5) * world_m;
                    let elev_m = h * max_elev_m;
                    let slope_deg = if self.viewport_heights_res >= 4
                        && !self.viewport_heights.is_empty()
                    {
                        let e = 1.0 / self.viewport_heights_res as f32;
                        let hl = sample_grid_bilinear(
                            &self.viewport_heights,
                            self.viewport_heights_res,
                            (uv[0] - e).clamp(0.0, 1.0),
                            uv[1],
                        );
                        let hr = sample_grid_bilinear(
                            &self.viewport_heights,
                            self.viewport_heights_res,
                            (uv[0] + e).clamp(0.0, 1.0),
                            uv[1],
                        );
                        let hd = sample_grid_bilinear(
                            &self.viewport_heights,
                            self.viewport_heights_res,
                            uv[0],
                            (uv[1] - e).clamp(0.0, 1.0),
                        );
                        let hu = sample_grid_bilinear(
                            &self.viewport_heights,
                            self.viewport_heights_res,
                            uv[0],
                            (uv[1] + e).clamp(0.0, 1.0),
                        );
                        let gx = (hr - hl) * self.vp_settings.height_scale / (4.0 * e);
                        let gz = (hu - hd) * self.vp_settings.height_scale / (4.0 * e);
                        gx.hypot(gz).atan().to_degrees()
                    } else {
                        0.0
                    };
                    format!(
                        "X {wx:+.0}m  Z {wz:+.0}m   |   Elev {elev_m:.1}m   |   Slope {slope_deg:.1}°"
                    )
                } else {
                    format!(
                        "{}  ·  {}  ·  {:.0}m World",
                        self.vp_settings.env_preset.label(),
                        self.vp_settings.shading.label(),
                        world_m
                    )
                };
                let pill_w = (telem_text.len() as f32 * 6.2 + 24.0).clamp(172.0, 360.0);
                let pill_rect = egui::Rect::from_min_size(
                    resp.rect.left_bottom() + egui::vec2(14.0, -38.0),
                    egui::vec2(pill_w, 24.0),
                );
                painter.rect(
                    pill_rect,
                    6.0,
                    hud_bg,
                    egui::Stroke::new(0.8, hud_border),
                    egui::StrokeKind::Inside,
                );
                painter.text(
                    pill_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    telem_text,
                    egui::FontId::proportional(10.5),
                    egui::Color32::from_gray(220),
                );

                // --- 4. Bottom-Right Quality + Turntable Toggle Pill ---
                let status_txt = format!("{}² · 4x MSAA", self.vp_settings.mesh_quality.subdivisions());
                let br_rect = egui::Rect::from_min_size(
                    resp.rect.right_bottom() + egui::vec2(-132.0, -38.0),
                    egui::vec2(118.0, 24.0),
                );
                painter.rect(
                    br_rect,
                    6.0,
                    hud_bg,
                    egui::Stroke::new(0.8, hud_border),
                    egui::StrokeKind::Inside,
                );
                painter.text(
                    egui::pos2(br_rect.left() + 10.0, br_rect.center().y),
                    egui::Align2::LEFT_CENTER,
                    status_txt,
                    egui::FontId::proportional(10.0),
                    egui::Color32::from_gray(215),
                );
                let tt_icon = if self.vp_settings.turntable {
                    Icon::Pause
                } else {
                    Icon::Play
                };
                let (_, tt_ch) = icons::glyph(tt_icon);
                painter.text(
                    egui::pos2(br_rect.right() - 12.0, br_rect.center().y),
                    egui::Align2::CENTER_CENTER,
                    tt_ch,
                    icons::font_id(tt_icon, 11.0),
                    if self.vp_settings.turntable {
                        egui::Color32::from_rgb(253, 224, 71)
                    } else {
                        egui::Color32::from_gray(215)
                    },
                );
                if primary_pressed && !alt_down && !gizmo_consumed {
                    if let Some(mpos) = pointer_pos {
                        if br_rect.contains(mpos) {
                            self.vp_settings.turntable = !self.vp_settings.turntable;
                            gizmo_consumed = true;
                        }
                    }
                }
            }

            if !brush_consumed_lmb
                && !spline_consumed_drag
                && !stamp_consumed_drag
                && !sightline_consumed_drag
                && !gizmo_consumed
            {
                if resp.double_clicked() && matches!(self.camera.mode, CameraMode::Orbit) {
                    if let Some((uv, h)) = ray_hit {
                        self.camera.target = glam::Vec3::new(
                            (uv[0] - 0.5) * 2.0,
                            h * self.vp_settings.height_scale,
                            (uv[1] - 0.5) * 2.0,
                        );
                    }
                }
                if resp.dragged_by(egui::PointerButton::Primary) {
                    let d = resp.drag_delta();
                    match self.camera.mode {
                        CameraMode::Orbit => {
                            if shift_down {
                                self.camera.pan(d.x, d.y);
                            } else {
                                self.camera.orbit(d.x, d.y);
                            }
                        }
                        CameraMode::FreeFly | CameraMode::FirstPersonWalk => {
                            self.camera.look(d.x, d.y);
                        }
                    }
                } else if self.vp_settings.turntable && matches!(self.camera.mode, CameraMode::Orbit)
                {
                    self.camera
                        .turntable_step(stable_dt, self.vp_settings.turntable_speed);
                    ctx.request_repaint();
                }
            } else if self.vp_settings.turntable
                && matches!(self.camera.mode, CameraMode::Orbit)
                && !resp.dragged_by(egui::PointerButton::Primary)
                && !resp.dragged_by(egui::PointerButton::Secondary)
            {
                self.camera
                    .turntable_step(stable_dt, self.vp_settings.turntable_speed);
                ctx.request_repaint();
            }
            if resp.dragged_by(egui::PointerButton::Secondary) {
                let d = resp.drag_delta();
                match self.camera.mode {
                    CameraMode::Orbit => self.camera.orbit(d.x, d.y),
                    CameraMode::FreeFly | CameraMode::FirstPersonWalk => self.camera.look(d.x, d.y),
                }
            } else if resp.dragged_by(egui::PointerButton::Middle) {
                let d = resp.drag_delta();
                self.camera.pan(d.x, d.y);
            }
            if resp.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll.abs() > 0.0 {
                    self.camera.zoom(scroll);
                }
                if !matches!(self.camera.mode, CameraMode::Orbit) && !ui.ctx().egui_wants_keyboard_input() {
                    let (fwd, right, up, sprint, dt) = ui.input(|i| {
                        let f = f32::from(i.key_down(egui::Key::W))
                            - f32::from(i.key_down(egui::Key::S));
                        let r = f32::from(i.key_down(egui::Key::D))
                            - f32::from(i.key_down(egui::Key::A));
                        let u = f32::from(i.key_down(egui::Key::E))
                            - f32::from(i.key_down(egui::Key::Q));
                        (f, r, u, i.modifiers.shift, i.stable_dt)
                    });
                    if fwd.abs() > 0.0 || right.abs() > 0.0 || up.abs() > 0.0 {
                        self.camera.move_wasd(fwd, right, up, dt, sprint);
                        ui.ctx().request_repaint();
                    }
                }
            }
            if matches!(self.camera.mode, CameraMode::FirstPersonWalk) {
                self.camera.clamp_walk_height(
                    &self.viewport_heights,
                    self.viewport_heights_res,
                    self.vp_settings.height_scale,
                    self.export_dialog.settings.world_size_meters,
                );
            }
        }
    }

    fn show_graph_pane(&mut self, ui: &mut egui::Ui) {
        let p_bar = theme::palette(self.theme_mode);
        let gbar_resp = egui::Frame::NONE
            .fill(p_bar.bg_base)
            .inner_margin(egui::Margin::symmetric(12, 5))
            .show(ui, |ui| {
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
                            if idx > 0
                                && icons::small_icon_button(ui, Icon::X, false, "Remove Sheet")
                                    .clicked()
                            {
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
                    if icons::small_icon_button(ui, Icon::Plus, false, "New Sheet").clicked() {
                        let before = self.doc.clone();
                        let next_num = self.doc.sheet_count();
                        self.doc.add_sheet(format!("Sheet {next_num}"));
                        self.history.push_discrete(before);
                        self.selected_set.clear();
                    }
                });

                flex.add_ui(item(), |ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Plus,
                        self.quick_add_open,
                        "Quick Add Node (Space / Tab)",
                    )
                    .clicked()
                    {
                        self.quick_add_open = !self.quick_add_open;
                        self.quick_add_query.clear();
                    }
                });

                let can_group = self.can_group_selection();
                flex.add_ui(item(), |ui| {
                    let tip = if can_group {
                        format!("Group {} Selected into Macro (Ctrl+G)", self.selected_set.len())
                    } else {
                        "Select nodes (box drag or Shift+Click) to group (Ctrl+G)".to_string()
                    };
                    if icons::icon_button_enabled(ui, can_group, Icon::Group, false, &tip).clicked()
                    {
                        self.group_selected_nodes();
                    }
                });

                flex.add_ui(item(), |ui| {
                    if icons::icon_button(ui, Icon::Package, false, "Load Macro (.tmacro.json)")
                        .clicked()
                    {
                        self.load_macro_dialog();
                    }
                });

                flex.add_ui(item(), |ui| {
                    if icons::icon_button(ui, Icon::Pin, false, "Inspect Output Node in 3D")
                        .clicked()
                    {
                        if let Some((s_idx, out_id)) = self.doc.find_output_node_global() {
                            self.doc.inspected_sheet = s_idx;
                            self.doc.inspected = Some((out_id, 0));
                            self.dirty_eval = true;
                        }
                    }
                });

                flex.add_ui(item(), |ui| {
                    if icons::icon_button(
                        ui,
                        Icon::LayoutGrid,
                        false,
                        "Optimize & Arrange Nodes (Untangle wires, clean reroutes & align)",
                    )
                    .clicked()
                    {
                        self.optimize_and_arrange_active_sheet();
                    }
                });

                flex.add_ui(item(), |ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Maximize2,
                        false,
                        "Fit All Nodes to Center (Home)",
                    )
                    .clicked()
                    {
                        self.canvas.pending_fit_all = true;
                    }
                });

                flex.add_ui(item(), |ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Magnet,
                        self.canvas.snap_to_grid,
                        "Snap to Grid (16px) & Smart Guides · Hold Alt while dragging to bypass",
                    )
                    .clicked()
                    {
                        self.canvas.snap_to_grid = !self.canvas.snap_to_grid;
                        self.canvas.smart_guides = self.canvas.snap_to_grid;
                    }
                });

                flex.add_ui(item(), |ui| {
                    let can_align = self.selected_set.len() >= 2;
                    let can_distribute = self.selected_set.len() >= 3;
                    let align_id = ui.make_persistent_id("graph-align-popup");
                    let open = egui::Popup::is_id_open(ui.ctx(), align_id);
                    let resp = icons::icon_button_enabled(
                        ui,
                        can_align,
                        Icon::AlignLeft,
                        open,
                        "Align & Distribute Selected Nodes",
                    );
                    if can_align {
                        let sizes = self.canvas.node_graph_sizes();
                        let grid_step = self.canvas.grid_step;
                        egui::Popup::from_toggle_button_response(&resp)
                            .id(align_id)
                            .close_behavior(egui::PopupCloseBehavior::CloseOnClick)
                            .show(|ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    for (icon, tip, axis) in [
                                        (Icon::AlignLeft, "Align Left Edges", AlignAxis::Left),
                                        (Icon::AlignCenterH, "Align Horizontal Centers", AlignAxis::CenterX),
                                        (Icon::AlignRight, "Align Right Edges", AlignAxis::Right),
                                        (Icon::AlignTop, "Align Top Edges", AlignAxis::Top),
                                        (Icon::AlignCenterV, "Align Vertical Centers", AlignAxis::CenterY),
                                        (Icon::AlignBottom, "Align Bottom Edges", AlignAxis::Bottom),
                                    ] {
                                        if icons::icon_button(ui, icon, false, tip).clicked() {
                                            let before = self.doc.clone();
                                            let sel = self.selected_set.clone();
                                            if align_nodes(self.doc.active_snarl_mut(), &sel, &sizes, axis) > 0 {
                                                self.history.push_discrete(before);
                                            }
                                        }
                                    }
                                });
                                ui.add_space(3.0);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 3.0;
                                    if icons::icon_button_enabled(
                                        ui,
                                        can_distribute,
                                        Icon::DistributeH,
                                        false,
                                        "Distribute Horizontally (3+ nodes)",
                                    )
                                    .clicked()
                                    {
                                        let before = self.doc.clone();
                                        let sel = self.selected_set.clone();
                                        if distribute_nodes(
                                            self.doc.active_snarl_mut(),
                                            &sel,
                                            &sizes,
                                            DistributeAxis::Horizontal,
                                        ) > 0
                                        {
                                            self.history.push_discrete(before);
                                        }
                                    }
                                    if icons::icon_button_enabled(
                                        ui,
                                        can_distribute,
                                        Icon::DistributeV,
                                        false,
                                        "Distribute Vertically (3+ nodes)",
                                    )
                                    .clicked()
                                    {
                                        let before = self.doc.clone();
                                        let sel = self.selected_set.clone();
                                        if distribute_nodes(
                                            self.doc.active_snarl_mut(),
                                            &sel,
                                            &sizes,
                                            DistributeAxis::Vertical,
                                        ) > 0
                                        {
                                            self.history.push_discrete(before);
                                        }
                                    }
                                    if icons::icon_button(
                                        ui,
                                        Icon::Magnet,
                                        false,
                                        "Snap Selected to Grid",
                                    )
                                    .clicked()
                                    {
                                        let before = self.doc.clone();
                                        let sel = self.selected_set.clone();
                                        if snap_nodes_to_grid(self.doc.active_snarl_mut(), &sel, grid_step) > 0 {
                                            self.history.push_discrete(before);
                                        }
                                    }
                                });
                            });
                    }
                });

                flex.add_ui(item(), |ui| {
                    let wire_id = ui.make_persistent_id("graph-wire-style-popup");
                    let open = egui::Popup::is_id_open(ui.ctx(), wire_id);
                    let resp = icons::icon_button(
                        ui,
                        Icon::Spline,
                        open || self.wire_style != GraphWireStyle::Spline,
                        &format!(
                            "Wire Style: {} · Double-click any wire to add a Blueprint spline point",
                            self.wire_style.label()
                        ),
                    );
                    egui::Popup::from_toggle_button_response(&resp)
                        .id(wire_id)
                        .close_behavior(egui::PopupCloseBehavior::CloseOnClick)
                        .show(|ui| {
                            ui.label(egui::RichText::new("Wire Routing").strong().small());
                            for &ws in GraphWireStyle::ALL {
                                if ui
                                    .selectable_label(self.wire_style == ws, ws.label())
                                    .clicked()
                                {
                                    self.wire_style = ws;
                                    theme::apply_wire_style(&mut self.snarl_style, ws);
                                }
                            }
                            ui.separator();
                            ui.label(
                                egui::RichText::new(
                                    "Double-click wire: add point\nDelete point: dissolve & keep wire",
                                )
                                .small()
                                .weak(),
                            );
                        });
                });

                flex.add_ui(item(), |ui| {
                    if icons::icon_button_enabled(
                        ui,
                        !self.selected_set.is_empty(),
                        Icon::Frame,
                        false,
                        "Add Backdrop Frame Around Selection",
                    )
                    .clicked()
                    {
                        let sheet = self.doc.active_sheet;
                        let mut min_p = [f32::INFINITY, f32::INFINITY];
                        let mut max_p = [f32::NEG_INFINITY, f32::NEG_INFINITY];
                        for &nid in &self.selected_set {
                            if let Some(info) = self.doc.active_snarl().get_node_info(nid) {
                                min_p[0] = min_p[0].min(info.pos.x - 24.0);
                                min_p[1] = min_p[1].min(info.pos.y - 32.0);
                                max_p[0] = max_p[0].max(info.pos.x + 210.0);
                                max_p[1] = max_p[1].max(info.pos.y + 135.0);
                            }
                        }
                        if min_p[0].is_finite() {
                            let before = self.doc.clone();
                            self.doc.backdrops.push(GraphBackdrop {
                                title: format!("Section {}", self.doc.backdrops.len() + 1),
                                sheet,
                                min: min_p,
                                max: max_p,
                                color: [120, 140, 165],
                            });
                            self.history.push_discrete(before);
                        }
                    }
                });

                flex.add_ui(item(), |ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Scissors,
                        self.canvas.knife_mode,
                        "Knife Wire Cut Mode (K) or Alt+Shift+Drag",
                    )
                    .clicked()
                    {
                        self.canvas.knife_mode = !self.canvas.knife_mode;
                    }
                });

                flex.add_ui(item(), |ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Map,
                        self.canvas.show_minimap,
                        "Toggle Graph Minimap",
                    )
                    .clicked()
                    {
                        self.canvas.show_minimap = !self.canvas.show_minimap;
                    }
                });

                flex.add_ui(item(), |ui| {
                    if icons::icon_button(
                        ui,
                        Icon::Image,
                        self.canvas.show_thumbnails,
                        "Toggle Node Preview Thumbnails",
                    )
                    .clicked()
                    {
                        self.canvas.show_thumbnails = !self.canvas.show_thumbnails;
                    }
                });

                let err_cnt = self
                    .diagnostics
                    .iter()
                    .filter(|d| d.severity == DiagnosticSeverity::Error)
                    .count();
                let warn_cnt = self
                    .diagnostics
                    .iter()
                    .filter(|d| d.severity == DiagnosticSeverity::Warning)
                    .count();
                if err_cnt > 0 || warn_cnt > 0 {
                    flex.add_ui(item(), |ui| {
                        let (icon, col) = if err_cnt > 0 {
                            (Icon::AlertCircle, egui::Color32::from_rgb(239, 68, 68))
                        } else {
                            (Icon::AlertTriangle, egui::Color32::from_rgb(245, 158, 11))
                        };
                        let tip = self
                            .diagnostics
                            .iter()
                            .map(|d| format!("[{}] {}", d.code, d.message))
                            .collect::<Vec<_>>()
                            .join("\n");
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            ui.label(icons::rich(icon, 13.0, col));
                            ui.label(
                                egui::RichText::new(format!("{}", err_cnt + warn_cnt))
                                    .size(11.0)
                                    .strong()
                                    .color(col),
                            );
                        })
                        .response
                        .on_hover_text(tip);
                    });
                }

                flex.add_ui(item().grow(1.0), |_| {});

                flex.add_ui(item(), |ui| {
                    let muted = theme::palette(self.theme_mode).text_muted;
                    ui.label(icons::rich(Icon::HelpCircle, 13.5, muted)).on_hover_text(
                        "Drag empty: Box select · Ctrl+A: Select all · Drag selected/backdrop header: Move group\nHold Alt while dragging: Bypass 16px snap & guides · Arrow keys: Nudge · Home: Fit all nodes\nMiddle/Alt+Drag empty: Pan · Drag pin->empty: Add & wire · K: Cut wires",
                    );
                });
            });
            })
            .response;
        ui.painter().hline(
            gbar_resp.rect.x_range(),
            gbar_resp.rect.bottom(),
            egui::Stroke::new(1.0, p_bar.border_subtle),
        );

        let mut exit_to_depth: Option<usize> = None;
        if !self.macro_stack.is_empty() {
            let bc_resp = egui::Frame::NONE
                .fill(p_bar.bg_surface)
                .inner_margin(egui::Margin::symmetric(12, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if icons::small_icon_button(ui, Icon::ChevronLeft, false, "Exit Macro (Esc)")
                            .clicked()
                        {
                            exit_to_depth = Some(self.macro_stack.len().saturating_sub(1));
                        }
                        let root_name = self.doc.sheet_name(self.doc.active_sheet).to_string();
                        if ui
                            .button(egui::RichText::new(root_name).size(11.0).color(p_bar.text_muted))
                            .clicked()
                        {
                            exit_to_depth = Some(0);
                        }
                        for (idx, frame) in self.macro_stack.iter().enumerate() {
                            ui.label(
                                egui::RichText::new("›")
                                    .size(12.0)
                                    .color(p_bar.text_muted),
                            );
                            let is_last = idx + 1 == self.macro_stack.len();
                            let lbl = egui::RichText::new(&frame.name).size(11.0).color(if is_last {
                                p_bar.text_primary
                            } else {
                                p_bar.text_muted
                            });
                            if is_last {
                                ui.label(lbl.strong());
                            } else if ui.button(lbl).clicked() {
                                exit_to_depth = Some(idx + 1);
                            }
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new("Editing inside Macro · Esc to go up")
                                    .size(10.5)
                                    .color(p_bar.text_muted),
                            );
                        });
                    });
                })
                .response;
            ui.painter().hline(
                bc_resp.rect.x_range(),
                bc_resp.rect.bottom(),
                egui::Stroke::new(1.0, p_bar.border_subtle),
            );
        }

        let before_graph = self.doc.clone();
        let was_dragging = self.canvas.is_dragging_nodes();
        let prev_inspected = (self.doc.inspected_sheet, self.doc.inspected);
        let active_sheet = self.doc.active_sheet;
        let macro_depth = self.macro_stack.len();
        let mut graph_changed = false;
        let mut expand_req = None;
        let mut save_macro_req = None;
        let mut thumb_ids: HashMap<(usize, NodeId), egui::TextureId> =
            HashMap::with_capacity(self.node_thumb_textures.len());
        for (k, tex) in &self.node_thumb_textures {
            thumb_ids.insert(*k, tex.id());
        }
        let show_thumbs = self.canvas.show_thumbnails;
        let mut node_flags = std::mem::take(&mut self.doc.node_flags);
        let mut backdrops = std::mem::take(&mut self.doc.backdrops);
        let mut compare_node = self.doc.compare_node;
        {
            let snarl_ref: &mut egui_snarl::Snarl<TerrainNode> =
                if let Some(frame) = self.macro_stack.last_mut() {
                    &mut frame.def.snarl
                } else if active_sheet == 0 || active_sheet - 1 >= self.doc.extra_sheets.len() {
                    &mut self.doc.snarl
                } else {
                    &mut self.doc.extra_sheets[active_sheet - 1].snarl
                };
            let ov = GraphOverlayData {
                node_flags: &mut node_flags,
                compare_node: &mut compare_node,
                diagnostics: &self.diagnostics,
                cook_ms: &self.node_cook_ms,
                thumbnails: &thumb_ids,
                backdrops: &mut backdrops,
                show_thumbnails: show_thumbs,
            };
            show_snarl_with_marquee(
                ui,
                snarl_ref,
                &self.snarl_style,
                ("matgen-snarl", active_sheet, macro_depth),
                &mut self.doc.selected,
                &mut self.selected_set,
                active_sheet,
                &mut self.doc.inspected,
                &mut self.doc.inspected_sheet,
                &mut self.canvas,
                &mut graph_changed,
                &mut expand_req,
                &mut save_macro_req,
                Some(ov),
            );
        }
        self.doc.node_flags = node_flags;
        self.doc.backdrops = backdrops;
        self.doc.compare_node = compare_node;
        let dive_req = self.canvas.pending_dive_group.take();
        let req_copy = std::mem::take(&mut self.canvas.pending_copy);
        let req_cut = std::mem::take(&mut self.canvas.pending_cut);
        let req_paste_pos = self.canvas.pending_paste_pos.take();
        let req_dup = std::mem::take(&mut self.canvas.pending_duplicate);

        let is_dragging = self.canvas.is_dragging_nodes();
        if !was_dragging && is_dragging {
            self.drag_undo_doc = Some(before_graph.clone());
        }

        if self.vp_settings.lock_preview {
            self.doc.inspected_sheet = prev_inspected.0;
            self.doc.inspected = prev_inspected.1;
        } else if (self.doc.inspected_sheet, self.doc.inspected) != prev_inspected {
            self.dirty_eval = true;
        }

        if graph_changed {
            self.sync_macro_stack_to_parent();
            let snap = self.drag_undo_doc.take().unwrap_or(before_graph);
            self.history.push_discrete(snap);
            self.dirty_eval = true;
        } else if self.canvas.layout_changed {
            self.sync_macro_stack_to_parent();
            let snap = self.drag_undo_doc.take().unwrap_or(before_graph);
            self.history.push_discrete(snap);
        }
        if !is_dragging {
            self.drag_undo_doc = None;
        }
        if let Some(depth) = exit_to_depth {
            self.exit_macro_to_depth(depth);
        } else if let Some(gid) = dive_req {
            self.enter_macro(gid);
        }
        if let Some(gid) = expand_req {
            self.handle_group_action(InspectorAction::ExpandGroup(gid), ui.ctx());
        }
        if req_copy {
            self.copy_selected_nodes(ui.ctx());
        }
        if req_cut {
            self.cut_selected_nodes(ui.ctx());
        }
        if let Some(pos) = req_paste_pos {
            self.paste_clipboard_nodes(ui.ctx(), Some(pos), None);
        }
        if req_dup {
            self.duplicate_selected_nodes();
        }
        if let Some(gid) = save_macro_req {
            self.handle_group_action(InspectorAction::SaveMacro(gid), ui.ctx());
        }
    }
}

impl eframe::App for MatGenApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.process_control_requests(&ctx);
        if let Some(prog) = self.scheduler.poll_progress() {
            if prog.cancelled {
                self.active_progress = None;
            } else {
                self.active_progress = Some(prog);
            }
        }
        if let Some(res) = self.scheduler.poll_result() {
            self.apply_compute_result(&ctx, res);
        }
        let pointer_down = ctx.input(|i| i.pointer.any_down());
        self.history.flush_continuous(pointer_down);
        self.handle_shortcuts(&ctx);

        let mut open_tabs = [false; 7];
        let mut detached_tabs_flags = [false; 7];
        for (idx, tab) in StudioTab::ALL.iter().enumerate() {
            open_tabs[idx] = self.dock_state.find_tab(tab).is_some();
            detached_tabs_flags[idx] = self.detached_tabs.contains(tab);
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
        let is_busy = self.scheduler.is_busy();
        if is_busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        } else if self.active_progress.is_some() {
            self.active_progress = None;
        }
        let eval_progress = if is_busy {
            self.active_progress
                .as_ref()
                .map(|p| (p.current_node.as_str(), p.percent))
                .or(Some(("Computing…", -1.0)))
        } else {
            None
        };
        let chrome_state = ChromeState {
            doc_title,
            theme_mode: self.theme_mode,
            active_preset: self.active_preset,
            can_undo: self.history.can_undo(),
            can_redo: self.history.can_redo(),
            can_paste: self.clipboard.is_some(),
            can_group: self.can_group_selection(),
            node_count,
            wire_count,
            selected_count,
            sheet_name: self.doc.sheet_name(self.doc.active_sheet),
            inspected_label: &self.preview_2d.source_label,
            preview_res: self.doc.preview_res,
            build_res: self.doc.build_res,
            active_layout: self.active_layout,
            ui_scale_pct: self.ui_scale_pct,
            eval_ms: self.last_eval_ms,
            cache_bytes: self.cache_bytes,
            eval_progress,
            status_msg: self.status_msg.as_deref(),
            open_tabs,
            detached_tabs: detached_tabs_flags,
        };

        let mut chrome_actions = Vec::new();
        chrome::show_title_bar(ui, &chrome_state, &mut chrome_actions);
        chrome::show_menu_bar(ui, &chrome_state, &mut chrome_actions);
        chrome::show_status_bar(ui, &chrome_state, &mut chrome_actions);
        self.handle_chrome_actions(&ctx, chrome_actions);

        if self.dirty_eval {
            self.dispatch_async_eval(&ctx);
        } else if !self.scheduler.is_busy()
            && !self.idle_upgraded
            && self.doc.preview_res < 1024
            && !pointer_down
            && self.last_edit_time.elapsed().as_secs_f32() >= 1.5
        {
            self.idle_upgraded = true;
            self.scheduler
                .submit_at_res(self.doc.clone(), 1024, EvalProfile::Preview, 0, Some(ctx.clone()));
        }

        // Dockable Workspace (egui_dock)
        let palette = theme::palette(self.theme_mode);
        let mut pending_detach: Option<StudioTab> = None;
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(palette.bg_base))
            .show(ui, |ui| {
                let style = theme::dock_style(ui.style(), self.theme_mode);
                let has_preview_tab = self.dock_state.find_tab(&StudioTab::Preview2D).is_some()
                    || self.detached_tabs.contains(&StudioTab::Preview2D);
                let mut dock_state = std::mem::replace(&mut self.dock_state, DockState::new(vec![]));
                let mut tab_viewer = MatGenTabViewer {
                    app: self,
                    ctx: &ctx,
                    frame,
                    has_preview_tab,
                    pending_detach: None,
                };
                DockArea::new(&mut dock_state)
                    .style(style)
                    .show_leaf_collapse_buttons(false)
                    .show_leaf_close_all_buttons(false)
                    .show_close_buttons(false)
                    .show_inside(ui, &mut tab_viewer);
                pending_detach = tab_viewer.pending_detach;
                self.dock_state = dock_state;
            });
        if let Some(tab) = pending_detach {
            self.detach_tab(tab);
        }
        self.promote_floating_dock_surfaces_to_os_windows();
        self.show_detached_windows(&ctx, frame);

        // Quick-Add Search Window
        if self.quick_add_open {
            let mut open = self.quick_add_open;
            let mut pick_entry = None;
            egui::Window::new("Quick Add Node")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 60.0])
                .show(&ctx, |ui| {
                    ui.set_min_width(320.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.quick_add_query)
                            .hint_text("Search node, category, or shortcode..."),
                    );
                    resp.request_focus();
                    let enter_pressed = ui.input(|i| i.key_pressed(egui::Key::Enter));

                    let q = self.quick_add_query.trim().to_lowercase();
                    let mut matches: Vec<_> = TerrainNode::catalog()
                        .iter()
                        .filter(|entry| {
                            q.is_empty()
                                || entry.name.to_lowercase().contains(&q)
                                || entry.shortcode.eq_ignore_ascii_case(&q)
                                || entry.category.label().to_lowercase().contains(&q)
                        })
                        .collect();
                    if !q.is_empty() {
                        matches.sort_by_key(|e| {
                            if e.shortcode.eq_ignore_ascii_case(&q) {
                                0u8
                            } else if e.name.to_lowercase().starts_with(&q) {
                                1u8
                            } else {
                                2u8
                            }
                        });
                    }
                    if enter_pressed {
                        pick_entry = matches.first().copied().copied();
                    }

                    ui.separator();
                    egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                        for entry in matches {
                            ui.horizontal(|ui| {
                                let cat_col = entry.category.header_color();
                                ui.label(icons::rich(
                                    icons::category_icon(entry.category),
                                    12.0,
                                    cat_col,
                                ));
                                let label = format!("{}  [{}]", entry.name, entry.shortcode);
                                if ui.button(label).on_hover_text(entry.description).clicked() {
                                    pick_entry = Some(*entry);
                                }
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(
                                        egui::RichText::new(entry.category.label())
                                            .size(10.0)
                                            .color(cat_col.gamma_multiply(0.85)),
                                    );
                                });
                            });
                        }
                    });
                });
            if let Some(entry) = pick_entry {
                let before = self.doc.clone();
                let pos = self
                    .canvas
                    .visible_center_graph_pos(self.active_edit_snarl().node_ids().count());
                let id = self.active_edit_snarl_mut().insert_node(pos, (entry.make)());
                self.sync_macro_stack_to_parent();
                self.history.push_discrete(before);
                self.selected_set.clear();
                self.selected_set.insert(id);
                self.doc.selected = Some(id);
                self.dirty_eval = true;
                self.quick_add_open = false;
                self.status_msg = Some(format!("Added {}", entry.name));
            } else {
                self.quick_add_open = open;
            }
        }

        // Global Command Palette (Ctrl+K)
        if self.command_palette_open {
            let mut open = self.command_palette_open;
            let mut close_after = false;
            egui::Window::new("Command Palette  (Ctrl+K)")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, -40.0])
                .show(&ctx, |ui| {
                    ui.set_min_width(340.0);
                    let resp = ui.text_edit_singleline(&mut self.command_palette_query);
                    resp.request_focus();
                    let q = self.command_palette_query.trim().to_lowercase();
                    ui.separator();
                    egui::ScrollArea::vertical().max_height(280.0).show(ui, |ui| {
                        for &preset in LayoutPreset::ALL {
                            let label = format!("Layout: {}", preset.label());
                            if (q.is_empty() || label.to_lowercase().contains(&q))
                                && ui.button(label).clicked()
                            {
                                self.active_layout = preset;
                                self.dock_state = build_dock_layout(preset);
                                close_after = true;
                            }
                        }
                        for pct in [85u16, 100, 125, 150] {
                            let label = format!("Tools: UI Scale {pct}%");
                            if (q.is_empty() || label.to_lowercase().contains(&q))
                                && ui.button(label).clicked()
                            {
                                self.set_ui_scale(&ctx, pct);
                                close_after = true;
                            }
                        }
                        for tab in StudioTab::ALL {
                            let is_det = self.detached_tabs.contains(&tab);
                            let label = if is_det {
                                format!("Window: Dock {}", tab.label())
                            } else {
                                format!("Window: Undock {}", tab.label())
                            };
                            if (q.is_empty() || label.to_lowercase().contains(&q))
                                && ui.button(label).clicked()
                            {
                                if is_det {
                                    self.redock_tab(tab);
                                } else {
                                    self.detach_tab(tab);
                                }
                                close_after = true;
                            }
                        }
                        if !self.detached_tabs.is_empty()
                            && (q.is_empty() || "window: dock all windows".contains(&q))
                            && ui.button("Window: Dock All Windows").clicked()
                        {
                            self.redock_all_tabs();
                            close_after = true;
                        }
                        for mode in ShadingMode::ALL {
                            let label = format!("Shading: {}", mode.label());
                            if (q.is_empty() || label.to_lowercase().contains(&q))
                                && ui.button(label).clicked()
                            {
                                self.vp_settings.shading = mode;
                                close_after = true;
                            }
                        }
                        for cmode in [
                            CameraMode::Orbit,
                            CameraMode::FreeFly,
                            CameraMode::FirstPersonWalk,
                        ] {
                            let label = format!("Camera: {}", cmode.label());
                            if (q.is_empty() || label.to_lowercase().contains(&q))
                                && ui.button(label).clicked()
                            {
                                self.camera.set_mode(cmode);
                                close_after = true;
                            }
                        }
                        let builtins: [(&str, fn(&mut Self, &egui::Context)); 9] = [
                            ("Action: Export Game Pack...", |app, _| {
                                app.export_dialog.open = true;
                            }),
                            ("Action: Capture Viewport PNG (F12)", |app, _| {
                                app.capture_viewport_png();
                            }),
                            ("Action: Toggle Fullscreen (F11)", |_, ctx| {
                                let is_fs = ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));
                                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!is_fs));
                            }),
                            ("Action: Optimize & Arrange Nodes", |app, _| {
                                app.optimize_and_arrange_active_sheet();
                            }),
                            ("Action: Fit All Nodes to Center (Home)", |app, _| {
                                app.canvas.pending_fit_all = true;
                            }),
                            ("Action: Snap Nodes to Grid", |app, _| {
                                let before = app.doc.clone();
                                let sel = app.selected_set.clone();
                                let step = app.canvas.grid_step;
                                if snap_nodes_to_grid(app.doc.active_snarl_mut(), &sel, step) > 0 {
                                    app.history.push_discrete(before);
                                }
                            }),
                            ("Action: Select All Nodes (Ctrl+A)", |app, _| {
                                let ids: Vec<NodeId> = app
                                    .doc
                                    .active_snarl()
                                    .node_ids()
                                    .map(|(id, _)| id)
                                    .collect();
                                app.selected_set = ids.iter().copied().collect();
                                app.doc.selected = ids.first().copied();
                            }),
                            ("Action: Toggle Light / Dark Theme", |app, ctx| {
                                let next = app.theme_mode.toggle();
                                app.set_theme_mode(ctx, next);
                            }),
                            ("Action: Reset 3D Camera (F)", |app, _| {
                                app.camera.reset();
                            }),
                        ];
                        for (label, exec) in builtins {
                            if (q.is_empty() || label.to_lowercase().contains(&q))
                                && ui.button(label).clicked()
                            {
                                exec(self, &ctx);
                                close_after = true;
                            }
                        }
                        for entry in TerrainNode::catalog() {
                            let label = format!("Add Node: {} [{}]", entry.name, entry.shortcode);
                            if (q.is_empty()
                                || label.to_lowercase().contains(&q)
                                || entry.shortcode == q)
                                && ui.button(label).clicked()
                            {
                                let before = self.doc.clone();
                                let pos = self.canvas.visible_center_graph_pos(
                                    self.doc.active_snarl().node_ids().count(),
                                );
                                let id = self
                                    .doc
                                    .active_snarl_mut()
                                    .insert_node(pos, (entry.make)());
                                self.history.push_discrete(before);
                                self.selected_set.clear();
                                self.selected_set.insert(id);
                                self.doc.selected = Some(id);
                                self.dirty_eval = true;
                                close_after = true;
                            }
                        }
                    });
                });
            if close_after {
                self.command_palette_open = false;
            } else {
                self.command_palette_open = open;
            }
        }

        // Seed Explorer (3x3 Mutate Matrix)
        if let Some(action) = show_seed_explorer_window(&ctx, &mut self.seed_explorer) {
            match action {
                SeedExplorerAction::Regenerate => {
                    self.refresh_seed_explorer(&ctx);
                }
                SeedExplorerAction::Promote {
                    local_seed,
                    world_seed,
                } => {
                    if let Some(nid) = self.seed_explorer.target_node {
                        let sheet = self.seed_explorer.target_sheet;
                        let before = self.doc.clone();
                        let updated_local = self
                            .doc
                            .snarl_at_mut(sheet)
                            .and_then(|s| s.get_node_mut(nid))
                            .map(|n| n.set_param("seed", ParamValue::Seed(local_seed)))
                            .unwrap_or(false);
                        if !updated_local {
                            self.doc.world_seed = world_seed;
                        }
                        self.history.push_discrete(before);
                        self.dirty_eval = true;
                        self.seed_explorer.open = false;
                        self.status_msg = Some(format!("Promoted seed {local_seed}"));
                    }
                }
            }
        }

        // Starter Graph Templates Gallery Modal
        if self.templates_open {
            let mut open = self.templates_open;
            let mut picked = None;
            let pal = theme::palette(self.theme_mode);
            egui::Window::new(format!("Starter Graph Templates ({})", PresetKind::all().len()))
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .fixed_size([740.0, 540.0])
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(&ctx, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let all_active = self.templates_category.is_none();
                        if ui
                            .selectable_label(all_active, format!("All ({})", PresetKind::all().len()))
                            .clicked()
                        {
                            self.templates_category = None;
                        }
                        for &cat in PresetCategory::ALL {
                            let count = PresetKind::all()
                                .iter()
                                .filter(|p| p.category() == cat)
                                .count();
                            let active = self.templates_category == Some(cat);
                            if ui
                                .selectable_label(active, format!("{} ({count})", cat.label()))
                                .clicked()
                            {
                                self.templates_category = Some(cat);
                            }
                        }
                    });
                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(4.0);

                    let filtered: Vec<PresetKind> = PresetKind::all()
                        .iter()
                        .copied()
                        .filter(|p| {
                            self.templates_category
                                .map(|c| p.category() == c)
                                .unwrap_or(true)
                        })
                        .collect();

                    egui::ScrollArea::vertical()
                        .id_salt("template-gallery-scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let card_inner_w = 322.0_f32;
                            for pair in filtered.chunks(2) {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 10.0;
                                    for &preset in pair {
                                        let is_active = self.active_preset == Some(preset);
                                        let stroke_col = if is_active {
                                            pal.accent_fill
                                        } else {
                                            pal.border_subtle
                                        };
                                        let resp = egui::Frame::NONE
                                            .fill(if is_active {
                                                pal.bg_elevated
                                            } else {
                                                pal.bg_surface
                                            })
                                            .stroke(egui::Stroke::new(
                                                if is_active { 1.4 } else { 1.0 },
                                                stroke_col,
                                            ))
                                            .corner_radius(egui::CornerRadius::same(6))
                                            .inner_margin(egui::Margin::same(10))
                                            .show(ui, |ui| {
                                                ui.set_min_width(card_inner_w);
                                                ui.set_max_width(card_inner_w);
                                                ui.set_min_height(72.0);
                                                ui.vertical(|ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.label(
                                                            egui::RichText::new(preset.label())
                                                                .strong()
                                                                .color(pal.text_primary),
                                                        );
                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                ui.label(
                                                                    egui::RichText::new(
                                                                        preset.category().label(),
                                                                    )
                                                                    .size(9.5)
                                                                    .color(pal.text_muted),
                                                                );
                                                            },
                                                        );
                                                    });
                                                    ui.add_space(3.0);
                                                    ui.label(
                                                        egui::RichText::new(preset.description())
                                                            .size(11.0)
                                                            .color(pal.text_muted),
                                                    );
                                                    ui.add_space(4.0);
                                                    ui.label(
                                                        egui::RichText::new(preset.highlights())
                                                            .monospace()
                                                            .size(9.5)
                                                            .color(pal.text_muted.gamma_multiply(0.85)),
                                                    );
                                                });
                                            })
                                            .response
                                            .interact(egui::Sense::click());
                                        if resp.hovered() {
                                            ui.painter().rect_stroke(
                                                resp.rect,
                                                egui::CornerRadius::same(6),
                                                egui::Stroke::new(1.2, pal.accent_fill),
                                                egui::StrokeKind::Inside,
                                            );
                                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                        }
                                        if resp.clicked() {
                                            picked = Some(preset);
                                        }
                                    }
                                });
                                ui.add_space(8.0);
                            }
                        });
                });
            if let Some(p) = picked {
                self.load_preset(p, &ctx);
                self.templates_open = false;
            } else {
                self.templates_open = open;
            }
        }

        // Export Modal (keep pre-bake node stats synced)
        {
            let est = crate::engine::budget::estimate_graph_bake_budget(
                &self.doc,
                &self.export_dialog.settings,
            );
            self.export_dialog.graph_node_count = est.node_count;
            self.export_dialog.graph_heavy_nodes = self
                .doc
                .active_snarl()
                .node_ids()
                .filter(|(_, n)| {
                    matches!(
                        n,
                        TerrainNode::HydraulicErosion { .. }
                            | TerrainNode::ThermalErosion { .. }
                            | TerrainNode::DropletErosion { .. }
                            | TerrainNode::RiversLakes { .. }
                            | TerrainNode::AmbientOcclusion { .. }
                    )
                })
                .count();
        }
        if let Some(folder) = show_export_dialog(&ctx, &mut self.export_dialog) {
            self.scheduler.cancel_active();
            let settings = self.export_dialog.settings.clone();
            let export_res = {
                let mut eng = self.engine.lock().expect("GpuEngine mutex poisoned");
                export_game_pack(&mut eng, &self.doc, &folder, &settings)
            };
            match export_res {
                Ok(report) => {
                    let msg = format!(
                        "Exported {} files to {} ({:.1} ms)",
                        report.files_written.len(),
                        report.output_dir.display(),
                        report.eval_ms
                    );
                    self.export_dialog.status = Some(msg.clone());
                    self.status_msg = Some(msg);
                    if let Ok(mut eng) = self.engine.lock() {
                        eng.clear_cache();
                    }
                    self.dirty_eval = true;
                }
                Err(e) => {
                    self.export_dialog.status = Some(format!("Export failed: {e}"));
                }
            }
        }

        // Crash Recovery Prompt
        if self.show_recovery_prompt {
            let mut recover_clicked = false;
            let mut dismiss_clicked = false;
            egui::Window::new("Crash Recovery")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(&ctx, |ui| {
                    ui.label("Orogenax detected an unsaved session autosave.");
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button("Recover Autosave").clicked() {
                            recover_clicked = true;
                        }
                        if ui.button("Dismiss").clicked() {
                            dismiss_clicked = true;
                        }
                    });
                });
            if recover_clicked {
                match self.autosave.load_recovery() {
                    Ok(proj) => {
                        self.apply_project_file(&ctx, proj);
                        self.status_msg = Some("Recovered autosaved project".to_string());
                    }
                    Err(e) => {
                        self.status_msg = Some(format!("Recovery failed: {e}"));
                    }
                }
                self.show_recovery_prompt = false;
            } else if dismiss_clicked {
                self.autosave.dismiss_recovery();
                self.show_recovery_prompt = false;
            }
        }

        if self.dirty_eval {
            self.dispatch_async_eval(&ctx);
        } else if !self.scheduler.is_busy()
            && !self.idle_upgraded
            && self.doc.preview_res < 1024
            && !pointer_down
            && self.last_edit_time.elapsed().as_secs_f32() >= 1.5
        {
            self.idle_upgraded = true;
            self.scheduler
                .submit_at_res(self.doc.clone(), 1024, EvalProfile::Preview, 0, Some(ctx.clone()));
        }

        let doc = &self.doc;
        let camera = &self.camera;
        let bookmarks = &self.camera_bookmarks;
        let export_settings = &self.export_dialog.settings;
        let theme_mode = self.theme_mode;
        self.autosave.maybe_autosave(self.doc_revision, || {
            ProjectFile::new(
                doc.clone(),
                CameraState::from_orbit(camera, bookmarks.clone()),
                export_settings.clone(),
                theme_mode,
            )
        });

        self.sync_window_prefs(&ctx, false);
        chrome::handle_window_resize_and_border(&ctx, self.theme_mode);
    }

    fn on_exit(&mut self) {
        self.prefs.theme_mode = self.theme_mode;
        self.prefs.ui_scale_pct = self.ui_scale_pct;
        let _ = self.prefs.save_default();
        self.scheduler.cancel_active();
        self.autosave.mark_clean_exit();
    }
}
