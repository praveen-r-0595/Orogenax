use eframe::egui;
use glam::{Mat4, Vec3, Vec4};

use crate::core::CameraBookmark;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CameraMode {
    #[default]
    Orbit,
    FreeFly,
    FirstPersonWalk,
}

impl CameraMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Orbit => "Orbit",
            Self::FreeFly => "Free-Fly",
            Self::FirstPersonWalk => "Walk 1.7m",
        }
    }
}

#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub fov_y_rad: f32,
    pub mode: CameraMode,
    pub fly_pos: Vec3,
    pub fly_yaw: f32,
    pub fly_pitch: f32,
    pub move_speed: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.72,
            pitch: 0.48,
            distance: 2.55,
            target: Vec3::new(0.0, 0.18, 0.0),
            fov_y_rad: 45.0_f32.to_radians(),
            mode: CameraMode::Orbit,
            fly_pos: Vec3::new(1.7, 1.35, 1.5),
            fly_yaw: -2.4,
            fly_pitch: -0.45,
            move_speed: 1.25,
        }
    }
}

impl OrbitCamera {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn set_mode(&mut self, mode: CameraMode) {
        if self.mode == mode {
            return;
        }
        if matches!(self.mode, CameraMode::Orbit) {
            let eye = self.eye_pos();
            let dir = (self.target - eye).normalize_or_zero();
            self.fly_pos = eye;
            self.fly_yaw = dir.z.atan2(dir.x);
            self.fly_pitch = dir.y.clamp(-0.98, 0.98).asin();
        } else if matches!(mode, CameraMode::Orbit) {
            let forward = self.fly_forward();
            self.target = self.fly_pos + forward * self.distance.max(0.8);
            let offset = self.fly_pos - self.target;
            let dist = offset.length().max(0.6);
            self.distance = dist.clamp(0.6, 8.0);
            self.pitch = (offset.y / dist).clamp(-0.98, 0.98).asin().clamp(0.08, 1.48);
            self.yaw = offset.z.atan2(offset.x);
        }
        self.mode = mode;
    }

    pub fn fly_forward(&self) -> Vec3 {
        let cp = self.fly_pitch.cos();
        Vec3::new(cp * self.fly_yaw.cos(), self.fly_pitch.sin(), cp * self.fly_yaw.sin())
            .normalize_or_zero()
    }

    pub fn orbit(&mut self, delta_x: f32, delta_y: f32) {
        self.yaw += delta_x * 0.008;
        self.pitch = (self.pitch + delta_y * 0.007).clamp(0.02, 1.52);
    }

    pub fn snap_orbit(&mut self, yaw: f32, pitch: f32) {
        self.mode = CameraMode::Orbit;
        self.yaw = yaw;
        self.pitch = pitch.clamp(0.02, 1.52);
    }

    pub fn turntable_step(&mut self, dt: f32, speed_rad_s: f32) {
        if matches!(self.mode, CameraMode::Orbit) {
            self.yaw = (self.yaw + speed_rad_s * dt.clamp(0.0, 0.1)) % std::f32::consts::TAU;
        }
    }

    pub fn look(&mut self, delta_x: f32, delta_y: f32) {
        self.fly_yaw += delta_x * 0.006;
        self.fly_pitch = (self.fly_pitch - delta_y * 0.006).clamp(-1.45, 1.45);
    }

    pub fn move_wasd(&mut self, forward_in: f32, right_in: f32, up_in: f32, dt: f32, sprint: bool) {
        let speed = self.move_speed * if sprint { 2.5 } else { 1.0 } * dt.clamp(0.001, 0.1);
        let fwd = match self.mode {
            CameraMode::FirstPersonWalk => Vec3::new(self.fly_yaw.cos(), 0.0, self.fly_yaw.sin())
                .normalize_or_zero(),
            _ => self.fly_forward(),
        };
        let right = fwd.cross(Vec3::Y).normalize_or_zero();
        self.fly_pos += fwd * (forward_in * speed) + right * (right_in * speed);
        if matches!(self.mode, CameraMode::FreeFly) {
            self.fly_pos.y += up_in * speed;
        }
    }

    pub fn clamp_walk_height(
        &mut self,
        heights: &[f32],
        res: u32,
        height_scale: f32,
        world_size_m: f32,
    ) {
        self.fly_pos.x = self.fly_pos.x.clamp(-1.95, 1.95);
        self.fly_pos.z = self.fly_pos.z.clamp(-1.95, 1.95);
        let u = (self.fly_pos.x / 4.0 + 0.5).clamp(0.0, 1.0);
        let v = (self.fly_pos.z / 4.0 + 0.5).clamp(0.0, 1.0);
        let ground_h = if res >= 2 && heights.len() >= (res as usize) * (res as usize) {
            let max_i = (res - 1) as f32;
            let px = u * max_i;
            let py = v * max_i;
            let x0 = (px.floor() as usize).min(res as usize - 1);
            let y0 = (py.floor() as usize).min(res as usize - 1);
            let x1 = (x0 + 1).min(res as usize - 1);
            let y1 = (y0 + 1).min(res as usize - 1);
            let fx = px - x0 as f32;
            let fy = py - y0 as f32;
            let r = res as usize;
            let h00 = heights[y0 * r + x0];
            let h10 = heights[y0 * r + x1];
            let h01 = heights[y1 * r + x0];
            let h11 = heights[y1 * r + x1];
            let hx0 = h00 * (1.0 - fx) + h10 * fx;
            let hx1 = h01 * (1.0 - fx) + h11 * fx;
            (hx0 * (1.0 - fy) + hx1 * fy) * height_scale
        } else {
            0.0
        };
        let eye_offset = 1.7 * (4.0 / world_size_m.max(1.0));
        self.fly_pos.y = ground_h + eye_offset.max(0.015);
    }

    pub fn adjust_speed(&mut self, scroll_y: f32) {
        let factor = (1.0 + scroll_y * 0.0015).clamp(0.7, 1.35);
        self.move_speed = (self.move_speed * factor).clamp(0.15, 12.0);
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
        if !matches!(self.mode, CameraMode::Orbit) {
            self.adjust_speed(scroll_y);
            return;
        }
        let factor = (1.0 - scroll_y * 0.0015).clamp(0.7, 1.3);
        self.distance = (self.distance * factor).clamp(0.35, 9.0);
    }

    pub fn view_matrix(&self) -> Mat4 {
        let eye = self.eye_pos();
        let look_target = match self.mode {
            CameraMode::Orbit => self.target,
            CameraMode::FreeFly | CameraMode::FirstPersonWalk => eye + self.fly_forward(),
        };
        glam::camera::rh::view::look_at_mat4(eye, look_target, Vec3::Y)
    }

    pub fn eye_pos(&self) -> Vec3 {
        match self.mode {
            CameraMode::Orbit => {
                let cp = self.pitch.cos();
                let sp = self.pitch.sin();
                let cy = self.yaw.cos();
                let sy = self.yaw.sin();
                self.target + Vec3::new(cp * cy, sp, cp * sy) * self.distance
            }
            CameraMode::FreeFly | CameraMode::FirstPersonWalk => self.fly_pos,
        }
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = self.view_matrix();
        let proj = glam::camera::rh::proj::directx::perspective(
            self.fov_y_rad,
            aspect.max(0.1),
            0.02,
            60.0,
        );
        proj * view
    }

    pub fn view_proj_top_down(&self, aspect: f32) -> Mat4 {
        let half_h = 2.15f32;
        let half_w = half_h * aspect.max(0.1);
        let view = glam::camera::rh::view::look_at_mat4(
            Vec3::new(0.0, 12.0, 0.0),
            Vec3::ZERO,
            Vec3::NEG_Z,
        );
        let proj = glam::camera::rh::proj::directx::orthographic(
            -half_w, half_w, -half_h, half_h, 0.05, 40.0,
        );
        proj * view
    }

    pub fn to_bookmark(&self, name: String) -> CameraBookmark {
        CameraBookmark {
            name,
            yaw: self.yaw,
            pitch: self.pitch,
            distance: self.distance,
            target: self.target.to_array(),
            fov_y_rad: self.fov_y_rad,
        }
    }

    pub fn apply_bookmark(&mut self, bm: &CameraBookmark) {
        self.mode = CameraMode::Orbit;
        self.yaw = bm.yaw;
        self.pitch = bm.pitch;
        self.distance = bm.distance;
        self.target = Vec3::from_array(bm.target);
        self.fov_y_rad = bm.fov_y_rad;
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
