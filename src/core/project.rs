use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::export::ExportSettings;
use crate::graph::GraphDoc;
use crate::ui::theme::ThemeMode;
use crate::viewport::camera::OrbitCamera;

pub const CURRENT_SCHEMA_VERSION: u32 = 2;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraBookmark {
    pub name: String,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: [f32; 3],
    pub fov_y_rad: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraState {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: [f32; 3],
    pub fov_y_rad: f32,
    pub bookmarks: [Option<CameraBookmark>; 9],
}

impl Default for CameraState {
    fn default() -> Self {
        let cam = OrbitCamera::default();
        Self {
            yaw: cam.yaw,
            pitch: cam.pitch,
            distance: cam.distance,
            target: cam.target.to_array(),
            fov_y_rad: cam.fov_y_rad,
            bookmarks: Default::default(),
        }
    }
}

impl CameraState {
    pub fn from_orbit(cam: &OrbitCamera, bookmarks: [Option<CameraBookmark>; 9]) -> Self {
        Self {
            yaw: cam.yaw,
            pitch: cam.pitch,
            distance: cam.distance,
            target: cam.target.to_array(),
            fov_y_rad: cam.fov_y_rad,
            bookmarks,
        }
    }

    pub fn apply_to_orbit(&self, cam: &mut OrbitCamera) {
        cam.yaw = self.yaw;
        cam.pitch = self.pitch;
        cam.distance = self.distance;
        cam.target = glam::Vec3::from_array(self.target);
        cam.fov_y_rad = self.fov_y_rad;
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ProjectFile {
    pub schema_version: u32,
    #[serde(default)]
    pub app_version: String,
    pub graph: GraphDoc,
    #[serde(default)]
    pub camera: CameraState,
    #[serde(default)]
    pub export_settings: ExportSettings,
    #[serde(default)]
    pub theme_mode: ThemeMode,
}

impl ProjectFile {
    pub fn new(
        graph: GraphDoc,
        camera: CameraState,
        export_settings: ExportSettings,
        theme_mode: ThemeMode,
    ) -> Self {
        Self {
            schema_version: CURRENT_SCHEMA_VERSION,
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            graph,
            camera,
            export_settings,
            theme_mode,
        }
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize project: {e}"))?;
        atomic_write_string(path, &json)
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&data)
            .map_err(|e| format!("Failed to parse {}: {e}", path.display()))?;
        migrate_project_value(val)
    }
}

pub fn migrate_project_value(mut val: serde_json::Value) -> Result<ProjectFile, String> {
    let Some(obj) = val.as_object_mut() else {
        return Err("Project JSON root must be an object".to_string());
    };

    if let Some(v) = obj.get("schema_version").and_then(|v| v.as_u64()) {
        let v = v as u32;
        if v == CURRENT_SCHEMA_VERSION {
            return serde_json::from_value(val)
                .map_err(|e| format!("Failed to decode v{v} project: {e}"));
        }
        if v == 1 {
            obj.insert(
                "schema_version".to_string(),
                serde_json::Value::from(CURRENT_SCHEMA_VERSION),
            );
            return serde_json::from_value(val)
                .map_err(|e| format!("Failed to migrate v1 project: {e}"));
        }
        return Err(format!(
            "Unsupported project schema_version {v} (max supported: {CURRENT_SCHEMA_VERSION})"
        ));
    }

    if obj.contains_key("snarl") {
        let graph: GraphDoc = serde_json::from_value(val)
            .map_err(|e| format!("Failed to parse legacy v1 graph: {e}"))?;
        return Ok(ProjectFile::new(
            graph,
            CameraState::default(),
            ExportSettings::default(),
            ThemeMode::Dark,
        ));
    }

    Err("Unrecognized project file format (missing schema_version or snarl)".to_string())
}

fn atomic_write_string(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
        }
    }
    let tmp_name = format!(
        "{}.tmp",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("orogenax_project")
    );
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, content)
        .map_err(|e| format!("Failed to write temp file {}: {e}", tmp_path.display()))?;

    match std::fs::rename(&tmp_path, path) {
        Ok(()) => Ok(()),
        Err(_) => {
            if path.exists() {
                let _ = std::fs::remove_file(path);
            }
            std::fs::rename(&tmp_path, path)
                .map_err(|e| format!("Failed to finalize {}: {e}", path.display()))
        }
    }
}

pub struct AutosaveManager {
    autosave_path: PathBuf,
    lock_path: PathBuf,
    interval: Duration,
    last_saved_rev: u64,
    last_save: Instant,
    dirty_recovery: bool,
}

impl Default for AutosaveManager {
    fn default() -> Self {
        let dir = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("Orogenax");
        Self::new_in_dir(dir, Duration::from_secs(60))
    }
}

impl AutosaveManager {
    pub fn new_in_dir(dir: PathBuf, interval: Duration) -> Self {
        let _ = std::fs::create_dir_all(&dir);
        let autosave_path = dir.join("autosave.tgraph.json");
        let lock_path = dir.join("session.lock");
        let dirty_recovery = lock_path.exists() && autosave_path.exists();
        let _ = std::fs::write(&lock_path, b"active");

        Self {
            autosave_path,
            lock_path,
            interval,
            last_saved_rev: 0,
            last_save: Instant::now(),
            dirty_recovery,
        }
    }

    pub fn has_crash_recovery(&self) -> bool {
        self.dirty_recovery
    }

    pub fn load_recovery(&mut self) -> Result<ProjectFile, String> {
        let proj = ProjectFile::load_from_file(&self.autosave_path)?;
        self.dirty_recovery = false;
        Ok(proj)
    }

    pub fn dismiss_recovery(&mut self) {
        self.dirty_recovery = false;
    }

    pub fn maybe_autosave(
        &mut self,
        revision: u64,
        build_project: impl FnOnce() -> ProjectFile,
    ) -> bool {
        if revision == self.last_saved_rev || self.last_save.elapsed() < self.interval {
            return false;
        }
        let project = build_project();
        let path = self.autosave_path.clone();
        self.last_saved_rev = revision;
        self.last_save = Instant::now();
        std::thread::spawn(move || {
            let _ = project.save_to_file(&path);
        });
        true
    }

    pub fn save_sync(&mut self, revision: u64, project: &ProjectFile) -> Result<(), String> {
        project.save_to_file(&self.autosave_path)?;
        self.last_saved_rev = revision;
        self.last_save = Instant::now();
        Ok(())
    }

    pub fn mark_clean_exit(&mut self) {
        let _ = std::fs::remove_file(&self.lock_path);
        self.dirty_recovery = false;
    }

    pub fn autosave_path(&self) -> &Path {
        &self.autosave_path
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppPreferences {
    pub window_maximized: bool,
    pub window_fullscreen: bool,
    pub window_size: [f32; 2],
    pub theme_mode: ThemeMode,
    pub ui_scale_pct: u16,
}

impl Default for AppPreferences {
    fn default() -> Self {
        Self {
            window_maximized: true,
            window_fullscreen: false,
            window_size: [1320.0, 760.0],
            theme_mode: ThemeMode::Dark,
            ui_scale_pct: 100,
        }
    }
}

impl AppPreferences {
    pub fn default_path() -> PathBuf {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("Orogenax")
            .join("preferences.json")
    }

    pub fn load_from_path(path: &Path) -> Self {
        let Ok(data) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        let mut prefs: Self = serde_json::from_str(&data).unwrap_or_default();
        prefs.window_size[0] = prefs.window_size[0].clamp(960.0, 3840.0);
        prefs.window_size[1] = prefs.window_size[1].clamp(640.0, 2160.0);
        prefs.ui_scale_pct = prefs.ui_scale_pct.clamp(75, 200);
        prefs
    }

    pub fn save_to_path(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize preferences: {e}"))?;
        atomic_write_string(path, &json)
    }

    pub fn load_default() -> Self {
        Self::load_from_path(&Self::default_path())
    }

    pub fn save_default(&self) -> Result<(), String> {
        self.save_to_path(&Self::default_path())
    }
}
