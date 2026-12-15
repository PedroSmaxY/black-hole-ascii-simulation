//! Parallel Geodesic Raycaster with CPU (Rayon, f64) and GPU (wgpu WGSL, f32) backends
//! plus HDR Post-Processing.

use crate::physics::black_hole::{BlackHole, OrbitingPlanet, TraceOutcome};
use crate::render::buffer::{FrameBuffer, RenderMode};
use crate::render::camera::Camera;
use crate::render::disk_shader::DiskShader;
use crate::render::galactic_sky::GalacticSky;
use crate::render::gpu_raycaster::{GpuFrameProfile, GpuRaycaster};
use crate::render::planet_shader::PlanetShader;
use crate::render::post_process::PostProcessor;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderBackend {
    /// Prefer GPU when a compatible adapter is available; fall back to CPU with explicit reason.
    Auto,
    /// Force CPU Rayon (`f64`) reference renderer.
    Cpu,
    /// Request GPU (`wgpu` WGSL `f32`); fall back to CPU with explicit error if unavailable/fails.
    Gpu,
}

impl RenderBackend {
    pub fn from_args(args: &[String]) -> Self {
        for w in args.windows(2) {
            if w[0] == "--backend" {
                return match w[1].to_ascii_lowercase().as_str() {
                    "cpu" => RenderBackend::Cpu,
                    "gpu" => RenderBackend::Gpu,
                    _ => RenderBackend::Auto,
                };
            }
        }
        if args.iter().any(|a| a == "--cpu") {
            return RenderBackend::Cpu;
        }
        if args.iter().any(|a| a == "--gpu") {
            return RenderBackend::Gpu;
        }
        RenderBackend::Auto
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveBackend {
    Cpu,
    Gpu,
}

pub struct Raycaster {
    pub post: PostProcessor,
    pub bloom_enabled: bool,
    pub show_stars: bool,
    pub samples_per_pixel: u32,
    requested_backend: RenderBackend,
    gpu: Option<GpuRaycaster>,
    fallback_reason: Option<String>,
}

impl Raycaster {
    /// Preserve default CPU behavior for existing callers.
    pub fn new(cols: usize, v_height: usize) -> Self {
        Self::with_backend(cols, v_height, RenderBackend::Cpu)
    }

    pub fn with_backend(cols: usize, v_height: usize, backend: RenderBackend) -> Self {
        Self::with_gpu_initializer(cols, v_height, backend, GpuRaycaster::try_new)
    }

    /// Testable constructor allowing custom GPU initialization (e.g. simulating missing adapters).
    pub fn with_gpu_initializer<F>(
        cols: usize,
        v_height: usize,
        backend: RenderBackend,
        init_gpu: F,
    ) -> Self
    where
        F: FnOnce(usize) -> Result<GpuRaycaster, String>,
    {
        let (gpu, fallback_reason) = match backend {
            RenderBackend::Cpu => (None, None),
            RenderBackend::Auto | RenderBackend::Gpu => match init_gpu(cols * v_height) {
                Ok(g) => (Some(g), None),
                Err(reason) => (None, Some(reason)),
            },
        };

        Self {
            post: PostProcessor::new(cols, v_height),
            bloom_enabled: true,
            show_stars: true,
            samples_per_pixel: 1,
            requested_backend: backend,
            gpu,
            fallback_reason,
        }
    }

    pub fn set_samples_per_pixel(&mut self, samples: u32) {
        self.samples_per_pixel = match samples {
            0 | 1 => 1,
            2 | 3 => 2,
            _ => 4,
        };
    }

    pub fn active_backend(&self) -> ActiveBackend {
        if self.gpu.is_some() {
            ActiveBackend::Gpu
        } else {
            ActiveBackend::Cpu
        }
    }

    pub fn requested_backend(&self) -> RenderBackend {
        self.requested_backend
    }

    /// Explicit reason why GPU is not active (initialization failure or runtime error).
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Human-readable active backend label for HUD/logs.
    pub fn backend_label(&self) -> String {
        match &self.gpu {
            Some(g) => format!("GPU ({})", g.backend_name()),
            None => "CPU".to_string(),
        }
    }

    pub fn gpu_adapter_info(&self) -> Option<(&str, &'static str)> {
        self.gpu
            .as_ref()
            .map(|g| (g.adapter_name(), g.backend_name()))
    }

    /// Render HDR linear buffer on the active backend (falling back to CPU on GPU runtime error)
    /// and resolve bloom + ACES tone mapping into `FrameBuffer`.
    pub fn render_frame(
        &mut self,
        buffer: &mut FrameBuffer,
        camera: &Camera,
        bh: &BlackHole,
        planet: &OrbitingPlanet,
        tick: u64,
        elapsed: f64,
    ) {
        let cols = buffer.cols;
        let v_height = buffer.virtual_height();
        let mode = buffer.mode;
        self.post.resize(cols, v_height);

        let mut rendered_on_gpu = false;
        if let Some(gpu) = self.gpu.as_mut() {
            let params = GpuRaycaster::build_params(
                cols,
                v_height,
                mode,
                camera,
                bh,
                planet,
                self.show_stars,
                tick,
                elapsed,
                self.samples_per_pixel,
            );
            match gpu.render_hdr(&params, &mut self.post.hdr) {
                Ok(()) => rendered_on_gpu = true,
                Err(err) => {
                    // Explicit runtime fallback: never hide GPU execution failures.
                    self.fallback_reason = Some(format!("GPU runtime failure (fell back to CPU): {err}"));
                    self.gpu = None;
                }
            }
        }

        if !rendered_on_gpu {
            self.render_cpu_hdr(cols, v_height, mode, camera, bh, planet, tick, elapsed);
        }

        self.post.resolve_to_buffer(buffer, self.bloom_enabled);
    }

    /// Profiled GPU render for benchmarks (returns `Err` if GPU is inactive or fails).
    pub fn render_frame_gpu_profiled(
        &mut self,
        buffer: &mut FrameBuffer,
        camera: &Camera,
        bh: &BlackHole,
        planet: &OrbitingPlanet,
        tick: u64,
        elapsed: f64,
    ) -> Result<GpuFrameProfile, String> {
        let cols = buffer.cols;
        let v_height = buffer.virtual_height();
        let mode = buffer.mode;
        self.post.resize(cols, v_height);

        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| "GPU backend is not active".to_string())?;
        let params = GpuRaycaster::build_params(
            cols,
            v_height,
            mode,
            camera,
            bh,
            planet,
            self.show_stars,
            tick,
            elapsed,
            self.samples_per_pixel,
        );
        let profile = gpu.render_hdr_profiled(&params, &mut self.post.hdr)?;
        self.post.resolve_to_buffer(buffer, self.bloom_enabled);
        Ok(profile)
    }

    fn render_cpu_hdr(
        &mut self,
        cols: usize,
        v_height: usize,
        mode: RenderMode,
        camera: &Camera,
        bh: &BlackHole,
        planet: &OrbitingPlanet,
        tick: u64,
        elapsed: f64,
    ) {
        let basis = camera.basis();
        let beta = camera.camera_beta(bh);
        let cam_r = basis.0.length();
        let cam_dilation = bh.time_dilation_at(basis.0).max(0.15) as f32;
        let cam_blueshift = if cam_dilation < 0.85 {
            (0.85 / cam_dilation).min(2.6)
        } else {
            1.0
        };
        let bs_r = 1.0 + (cam_blueshift - 1.0) * 0.20;
        let bs_g = 1.0 + (cam_blueshift - 1.0) * 0.35;
        let bs_b = 1.0 + (cam_blueshift - 1.0) * 0.65;
        let apply_blueshift = cam_blueshift > 1.01;
        let escape_r = (cam_r * 1.65).clamp(45.0, 220.0);
        let show_stars = self.show_stars;
        let planet_opt = if planet.enabled { Some(planet) } else { None };
        let evaporated = bh.is_evaporated();
        let hawking = bh.hawking_glow();
        let flash = bh.flash_intensity;
        let to_center = (-basis.0).normalize();
        let spp = self.samples_per_pixel.max(1);

        let sample_offsets: &[(f64, f64)] = match spp {
            1 => &[(0.5, 0.5)],
            2 => &[(0.25, 0.25), (0.75, 0.75)],
            _ => &[(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)],
        };
        let inv_spp = 1.0 / sample_offsets.len() as f32;

        self.post
            .hdr
            .par_chunks_mut(cols)
            .enumerate()
            .for_each(|(v, row)| {
                for u in 0..cols {
                    let mut total = [0.0_f32; 3];
                    for &(ox, oy) in sample_offsets {
                        let ray = if spp == 1 {
                            camera.generate_ray(u, v, cols, v_height, mode, basis, beta)
                        } else {
                            camera.generate_ray_offset(u, v, ox, oy, cols, v_height, mode, basis, beta)
                        };

                        if evaporated {
                            let mut accum = if show_stars {
                                GalacticSky::sample_hdr(ray.dir, tick)
                            } else {
                                [0.0, 0.0, 0.0]
                            };
                            if flash > 0.01 {
                                let cos_th = ray.dir.dot(to_center).clamp(-1.0, 1.0);
                                let angle = cos_th.acos() as f32;
                                // Expanding spherical gamma-ray shockwave ring as flash decays
                                let wave_r = ((3.8 - flash).max(0.0) * 0.14).clamp(0.0, 0.6);
                                let ring = (-((angle - wave_r) * 18.0).powi(2)).exp();
                                let core = cos_th.max(0.0).powf(24.0) as f32;
                                let burst = flash * (0.15 + 1.4 * core + 1.6 * ring);
                                accum[0] += burst * 0.82;
                                accum[1] += burst * 0.96;
                                accum[2] += burst * 1.45;
                            }
                            total[0] += accum[0];
                            total[1] += accum[1];
                            total[2] += accum[2];
                            continue;
                        }

                        let mut accum = [0.0_f32; 3];
                        let mut transmittance = 1.0_f32;

                        let outcome = bh.trace_ray(
                            ray.origin,
                            ray.dir,
                            escape_r,
                            planet_opt,
                            |hit| {
                                let (rgb, alpha) = DiskShader::sample(bh, hit, elapsed);
                                if alpha > 0.001 {
                                    let w = transmittance * alpha;
                                    accum[0] += rgb[0] * w;
                                    accum[1] += rgb[1] * w;
                                    accum[2] += rgb[2] * w;
                                    transmittance *= 1.0 - alpha;
                                }
                                transmittance < 0.02
                            },
                        );

                        match outcome {
                            TraceOutcome::Captured => {
                                accum[0] += hawking[0] * transmittance;
                                accum[1] += hawking[1] * transmittance;
                                accum[2] += hawking[2] * transmittance;
                            }
                            TraceOutcome::HitPlanet(hit) => {
                                let pl_rgb = PlanetShader::shade(hit, elapsed);
                                accum[0] += pl_rgb[0] * transmittance;
                                accum[1] += pl_rgb[1] * transmittance;
                                accum[2] += pl_rgb[2] * transmittance;
                            }
                            TraceOutcome::Escaped { final_dir } => {
                                if show_stars && transmittance > 0.01 {
                                    let star = GalacticSky::sample_hdr(final_dir, tick);
                                    accum[0] += star[0] * transmittance;
                                    accum[1] += star[1] * transmittance;
                                    accum[2] += star[2] * transmittance;
                                }
                            }
                        }

                        if apply_blueshift {
                            accum[0] *= bs_r;
                            accum[1] *= bs_g;
                            accum[2] *= bs_b;
                        }

                        total[0] += accum[0];
                        total[1] += accum[1];
                        total[2] += accum[2];
                    }

                    row[u] = [total[0] * inv_spp, total[1] * inv_spp, total[2] * inv_spp];
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::black_hole::{DopplerMode, MetricModel};
    use crate::render::camera::CameraPreset;

    fn make_camera(preset: CameraPreset) -> Camera {
        let mut cam = Camera::new();
        cam.zen_mode = false;
        cam.intro_active = false;
        let (az, el, dist) = preset.target();
        cam.azimuth = az;
        cam.elevation = el;
        cam.distance_rs = dist;
        cam
    }

    struct AccuracyMetrics {
        hdr_mae: f64,
        srgb_mae: f64,
        pct_within_3_levels: f64,
        srgb_p99_diff: u8,
    }

    fn compare_gpu_vs_cpu(
        cols: usize,
        lines: usize,
        metric: MetricModel,
        preset: CameraPreset,
        planet_enabled: bool,
        samples: u32,
    ) -> Option<AccuracyMetrics> {
        let mut fb_cpu = FrameBuffer::new(cols, lines, RenderMode::HalfBlock);
        let mut fb_gpu = FrameBuffer::new(cols, lines, RenderMode::HalfBlock);
        let vh = fb_cpu.virtual_height();

        let mut rc_cpu = Raycaster::with_backend(cols, vh, RenderBackend::Cpu);
        let mut rc_gpu = Raycaster::with_backend(cols, vh, RenderBackend::Gpu);
        if rc_gpu.active_backend() != ActiveBackend::Gpu {
            return None;
        }
        rc_cpu.set_samples_per_pixel(samples);
        rc_gpu.set_samples_per_pixel(samples);

        let cam = make_camera(preset);
        let mut bh = BlackHole::new();
        bh.metric = metric;
        bh.doppler_mode = DopplerMode::Physical;
        bh.sync_disk_inner();

        let mut planet = OrbitingPlanet::s2_star();
        planet.enabled = planet_enabled;

        rc_cpu.render_frame(&mut fb_cpu, &cam, &bh, &planet, 42, 1.25);
        rc_gpu.render_frame(&mut fb_gpu, &cam, &bh, &planet, 42, 1.25);

        let n = rc_cpu.post.hdr.len();
        let mut hdr_abs_sum = 0.0_f64;
        for (c, g) in rc_cpu.post.hdr.iter().zip(rc_gpu.post.hdr.iter()) {
            for ch in 0..3 {
                assert!(g[ch].is_finite() && g[ch] >= 0.0, "GPU produced non-finite/negative HDR");
                hdr_abs_sum += (c[ch] - g[ch]).abs() as f64;
            }
        }
        let hdr_mae = hdr_abs_sum / (n * 3) as f64;

        let mut srgb_abs_sum = 0u64;
        let mut within_3 = 0usize;
        let mut diffs = Vec::with_capacity(n);
        for (pc, pg) in fb_cpu.pixels.iter().zip(fb_gpu.pixels.iter()) {
            let dr = pc.r.abs_diff(pg.r);
            let dg = pc.g.abs_diff(pg.g);
            let db = pc.b.abs_diff(pg.b);
            let max_c = dr.max(dg).max(db);
            srgb_abs_sum += dr as u64 + dg as u64 + db as u64;
            if max_c <= 3 {
                within_3 += 1;
            }
            diffs.push(max_c);
        }
        diffs.sort_unstable();
        let p99_idx = ((n as f64) * 0.99).floor() as usize;
        let srgb_p99_diff = diffs[p99_idx.min(n - 1)];

        Some(AccuracyMetrics {
            hdr_mae,
            srgb_mae: srgb_abs_sum as f64 / (n * 3) as f64,
            pct_within_3_levels: (within_3 as f64 / n as f64) * 100.0,
            srgb_p99_diff,
        })
    }

    #[test]
    fn test_backend_cli_arg_parsing() {
        assert_eq!(RenderBackend::from_args(&["bin".into()]), RenderBackend::Auto);
        assert_eq!(
            RenderBackend::from_args(&["bin".into(), "--backend".into(), "cpu".into()]),
            RenderBackend::Cpu
        );
        assert_eq!(
            RenderBackend::from_args(&["bin".into(), "--backend".into(), "gpu".into()]),
            RenderBackend::Gpu
        );
        assert_eq!(
            RenderBackend::from_args(&["bin".into(), "--cpu".into()]),
            RenderBackend::Cpu
        );
        assert_eq!(
            RenderBackend::from_args(&["bin".into(), "--gpu".into()]),
            RenderBackend::Gpu
        );
    }

    #[test]
    fn test_explicit_fallback_when_gpu_unavailable() {
        let cols = 32;
        let lines = 16;
        let mut fb_fallback = FrameBuffer::new(cols, lines, RenderMode::HalfBlock);
        let mut fb_cpu = FrameBuffer::new(cols, lines, RenderMode::HalfBlock);
        let vh = fb_cpu.virtual_height();

        let mut rc_fallback = Raycaster::with_gpu_initializer(
            cols,
            vh,
            RenderBackend::Gpu,
            |_| Err("simulated missing adapter".to_string()),
        );
        assert_eq!(rc_fallback.active_backend(), ActiveBackend::Cpu);
        assert_eq!(
            rc_fallback.fallback_reason(),
            Some("simulated missing adapter")
        );

        let mut rc_cpu = Raycaster::with_backend(cols, vh, RenderBackend::Cpu);
        let cam = make_camera(CameraPreset::EdgeOn);
        let bh = BlackHole::new();
        let planet = OrbitingPlanet::s2_star();

        rc_fallback.render_frame(&mut fb_fallback, &cam, &bh, &planet, 7, 0.5);
        rc_cpu.render_frame(&mut fb_cpu, &cam, &bh, &planet, 7, 0.5);
        assert_eq!(fb_fallback.pixels, fb_cpu.pixels);
    }

    #[test]
    fn test_gpu_matches_cpu_schwarzschild_and_kerr_including_critical_regions() {
        let cases = [
            ("Schwarzschild EdgeOn", MetricModel::Schwarzschild, CameraPreset::EdgeOn, false, 1),
            ("Schwarzschild PhotonRing", MetricModel::Schwarzschild, CameraPreset::PhotonRing, false, 1),
            ("Schwarzschild CloseHorizon", MetricModel::Schwarzschild, CameraPreset::CloseHorizon, false, 1),
            ("Kerr-0.90 EdgeOn", MetricModel::KerrSchild { spin: 0.90 }, CameraPreset::EdgeOn, false, 1),
            ("Kerr-0.90 PhotonRing", MetricModel::KerrSchild { spin: 0.90 }, CameraPreset::PhotonRing, false, 1),
            ("Kerr-0.90 CloseHorizon", MetricModel::KerrSchild { spin: 0.90 }, CameraPreset::CloseHorizon, false, 1),
            ("Kerr-0.99 CloseHorizon", MetricModel::KerrSchild { spin: 0.99 }, CameraPreset::CloseHorizon, false, 1),
            ("Kerr-0.90 PolarView + Star", MetricModel::KerrSchild { spin: 0.90 }, CameraPreset::PolarView, true, 1),
            ("Kerr-0.90 PhotonRing 4x SSAA", MetricModel::KerrSchild { spin: 0.90 }, CameraPreset::PhotonRing, false, 4),
        ];

        for (label, metric, preset, planet, spp) in cases {
            let Some(m) = compare_gpu_vs_cpu(80, 24, metric, preset, planet, spp) else {
                // On headless CI without a GPU adapter, fallback test covers CPU path.
                eprintln!("Skipping GPU accuracy check ({label}): no GPU adapter available");
                return;
            };
            eprintln!(
                "[accuracy] {:<30} | HDR MAE={:.5} | sRGB MAE={:.3}/255 | <=3 lvl: {:.2}% | p99 diff={}",
                label, m.hdr_mae, m.srgb_mae, m.pct_within_3_levels, m.srgb_p99_diff
            );
            // Tight numerical agreement between WGSL f32 and Rust f64 across the full frame:
            assert!(
                m.srgb_mae < 0.25,
                "{label}: sRGB MAE too high ({:.3}/255)",
                m.srgb_mae
            );
            assert!(
                m.pct_within_3_levels >= 99.0,
                "{label}: too many pixels diverged (>3 sRGB levels): only {:.2}% within 3",
                m.pct_within_3_levels
            );
        }
    }
}
