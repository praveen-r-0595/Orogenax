use eframe::egui;
use glam::{Mat4, Vec3, Vec4};

#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub fov_y_rad: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.72,
            pitch: 0.48,
            distance: 2.55,
            target: Vec3::new(0.0, 0.18, 0.0),
            fov_y_rad: 45.0_f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn orbit(&mut self, delta_x: f32, delta_y: f32) {
        self.yaw += delta_x * 0.008;
        self.pitch = (self.pitch + delta_y * 0.007).clamp(0.08, 1.48);
    }

    pub fn pan(&mut self, delta_x: f32, delta_y: f32) {
        let forward = (self.target - self.eye_pos()).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let scale = self.distance * 0.0014;
        self.target -= right * (delta_x * scale);
        self.target += up * (delta_y * scale);
    }

    pub fn zoom(&mut self, scroll_y: f32) {
        let factor = (1.0 - scroll_y * 0.0015).clamp(0.7, 1.3);
        self.distance = (self.distance * factor).clamp(0.6, 8.0);
    }

    pub fn eye_pos(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        self.target + Vec3::new(cp * cy, sp, cp * sy) * self.distance
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let eye = self.eye_pos();
        let view = glam::camera::rh::view::look_at_mat4(eye, self.target, Vec3::Y);
        let proj = glam::camera::rh::proj::directx::perspective(
            self.fov_y_rad,
            aspect.max(0.1),
            0.05,
            50.0,
        );
        proj * view
    }

    pub fn screen_ray(&self, ndc_x: f32, ndc_y: f32, aspect: f32) -> (Vec3, Vec3) {
        let inv = self.view_proj(aspect).inverse();
        let near_h = inv * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let near = near_h.truncate() / near_h.w.max(1e-6);
        let far = far_h.truncate() / far_h.w.max(1e-6);
        (near, (far - near).normalize_or_zero())
    }

    pub fn ray_from_rect(&self, pos: egui::Pos2, rect: egui::Rect) -> (Vec3, Vec3) {
        let w = rect.width().max(1.0);
        let h = rect.height().max(1.0);
        let ndc_x = ((pos.x - rect.left()) / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((pos.y - rect.top()) / h) * 2.0;
        self.screen_ray(ndc_x, ndc_y, w / h)
    }

    pub fn world_to_screen(&self, world: Vec3, rect: egui::Rect) -> Option<egui::Pos2> {
        let w = rect.width().max(1.0);
        let h = rect.height().max(1.0);
        let clip = self.view_proj(w / h) * Vec4::new(world.x, world.y, world.z, 1.0);
        if clip.w <= 1e-5 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.z < 0.0 || ndc.z > 1.0 {
            return None;
        }
        Some(egui::pos2(
            rect.left() + (ndc.x * 0.5 + 0.5) * w,
            rect.top() + (0.5 - ndc.y * 0.5) * h,
        ))
    }
}
