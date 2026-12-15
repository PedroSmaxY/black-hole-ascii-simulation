//! Portable GPU compute backend for geodesic raymarching using `wgpu` + WGSL (`f32`).
//! Keeps camera/input/HUD/ANSI on CPU and offloads per-pixel geodesic integration + shading.

use crate::physics::black_hole::{BlackHole, DopplerMode, MetricModel, OrbitingPlanet};
use crate::render::buffer::RenderMode;
use crate::render::camera::Camera;
use bytemuck::{Pod, Zeroable};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const FLAG_KERR: u32 = 1;
const FLAG_PHYSICAL_DOPPLER: u32 = 2;
const FLAG_SHOW_STARS: u32 = 4;
const FLAG_PLANET_ENABLED: u32 = 8;
const FLAG_EVAPORATED: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuParams {
    pub cam_pos: [f32; 4],
    pub cam_forward: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_beta: [f32; 4],
    pub to_center: [f32; 4],
    pub hawking_glow: [f32; 4],
    pub blueshift: [f32; 4],
    pub disk_params: [f32; 4],
    pub bh_derived: [f32; 4],
    pub planet_pos_rad: [f32; 4],
    pub dims: [u32; 4],
    pub extra: [u32; 4],
}

/// Detailed GPU timing breakdown for honest benchmarking.
#[derive(Clone, Copy, Debug)]
pub struct GpuFrameProfile {
    /// Time for compute pass submission + GPU execution sync (without readback copy/map).
    pub compute_ms: f64,
    /// Time for storage->staging copy + map_async + sync + copy into CPU HDR buffer.
    pub readback_ms: f64,
    /// Combined single-submit end-to-end time (what production rendering actually pays).
    pub combined_ms: f64,
}

pub struct GpuRaycaster {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    storage_buffer: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    capacity_pixels: usize,
    adapter_info: wgpu::AdapterInfo,
    last_device_error: Arc<Mutex<Option<String>>>,
}

impl GpuRaycaster {
    /// Initialize a headless `wgpu` compute device. Returns an explicit error string on failure.
    pub fn try_new(initial_pixels: usize) -> Result<Self, String> {
        pollster::block_on(Self::try_new_async(initial_pixels.max(1)))
    }

    async fn try_new_async(initial_pixels: usize) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| format!("No compatible GPU adapter found: {e}"))?;

        let adapter_info = adapter.get_info();
        Self::validate_adapter_device_type(adapter_info.device_type, &adapter_info.name)?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("black-hole-gpu-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                ..Default::default()
            })
            .await
            .map_err(|e| format!("Failed to create GPU device ({}): {e}", adapter_info.name))?;

        let last_device_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let err_slot = Arc::clone(&last_device_error);
        device.on_uncaptured_error(Arc::new(move |err| {
            if let Ok(mut guard) = err_slot.lock() {
                *guard = Some(format!("GPU uncaptured error: {err}"));
            }
        }));

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("geodesic-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("geodesic.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("geodesic-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("geodesic-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("geodesic-compute-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("geodesic-uniforms"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (storage_buffer, staging_buffer, bind_group) =
            Self::allocate_pixel_buffers(&device, &bind_group_layout, &uniform_buffer, initial_pixels);

        let gpu = Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            uniform_buffer,
            storage_buffer,
            staging_buffer,
            bind_group,
            capacity_pixels: initial_pixels,
            adapter_info,
            last_device_error,
        };
        gpu.take_device_error()?;
        Ok(gpu)
    }

    fn allocate_pixel_buffers(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        pixel_count: usize,
    ) -> (wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup) {
        let byte_len = (pixel_count.max(1) * 4 * std::mem::size_of::<f32>()) as u64;
        let storage_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("geodesic-hdr-storage"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("geodesic-hdr-staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("geodesic-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: storage_buffer.as_entire_binding(),
                },
            ],
        });
        (storage_buffer, staging_buffer, bind_group)
    }

    fn ensure_capacity(&mut self, pixel_count: usize) {
        if pixel_count > self.capacity_pixels {
            let (storage, staging, bg) = Self::allocate_pixel_buffers(
                &self.device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                pixel_count,
            );
            self.storage_buffer = storage;
            self.staging_buffer = staging;
            self.bind_group = bg;
            self.capacity_pixels = pixel_count;
        }
    }

    pub fn validate_adapter_device_type(
        device_type: wgpu::DeviceType,
        name: &str,
    ) -> Result<(), String> {
        if device_type == wgpu::DeviceType::Cpu {
            return Err(format!(
                "Software/CPU adapter detected ({name}); falling back to native Rayon CPU backend"
            ));
        }
        Ok(())
    }

    fn take_device_error(&self) -> Result<(), String> {
        if let Ok(mut guard) = self.last_device_error.lock() {
            if let Some(err) = guard.take() {
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_info.name
    }

    pub fn backend_name(&self) -> &'static str {
        match self.adapter_info.backend {
            wgpu::Backend::Metal => "Metal",
            wgpu::Backend::Vulkan => "Vulkan",
            wgpu::Backend::Dx12 => "DX12",
            wgpu::Backend::Gl => "OpenGL",
            wgpu::Backend::BrowserWebGpu => "WebGPU",
            wgpu::Backend::Noop => "Noop",
        }
    }

    /// Build `GpuParams` on CPU in `f64` before narrowing to `f32` for the WGSL uniform.
    pub fn build_params(
        cols: usize,
        v_height: usize,
        mode: RenderMode,
        camera: &Camera,
        bh: &BlackHole,
        planet: &OrbitingPlanet,
        show_stars: bool,
        tick: u64,
        elapsed: f64,
        samples_per_pixel: u32,
    ) -> GpuParams {
        let (pos, forward, right, up) = camera.basis();
        let beta = camera.camera_beta(bh);
        let cam_r = pos.length();
        let cam_dilation = bh.time_dilation_at(pos).max(0.15) as f32;
        let cam_blueshift = if cam_dilation < 0.85 {
            (0.85 / cam_dilation).min(2.6)
        } else {
            1.0
        };
        let bs_r = 1.0 + (cam_blueshift - 1.0) * 0.20;
        let bs_g = 1.0 + (cam_blueshift - 1.0) * 0.35;
        let bs_b = 1.0 + (cam_blueshift - 1.0) * 0.65;
        let apply_blueshift = if cam_blueshift > 1.01 { 1.0 } else { 0.0 };

        let escape_r = (cam_r * 1.65).clamp(45.0, 220.0);
        let char_aspect = match mode {
            RenderMode::Ascii => 2.0,
            RenderMode::HalfBlock => 1.0,
        };
        let aspect = (cols as f64) / (v_height as f64 * char_aspect).max(1.0);
        let half_h = (0.5 * camera.fov_y_rad).tan();
        let half_w = half_h * aspect;

        let to_center = (-pos).normalize();
        let hawking = bh.hawking_glow();

        let mut flags = 0u32;
        if matches!(bh.metric, MetricModel::KerrSchild { .. }) {
            flags |= FLAG_KERR;
        }
        if bh.doppler_mode == DopplerMode::Physical {
            flags |= FLAG_PHYSICAL_DOPPLER;
        }
        if show_stars {
            flags |= FLAG_SHOW_STARS;
        }
        if planet.enabled {
            flags |= FLAG_PLANET_ENABLED;
        }
        if bh.is_evaporated() {
            flags |= FLAG_EVAPORATED;
        }

        GpuParams {
            cam_pos: [pos.x as f32, pos.y as f32, pos.z as f32, escape_r as f32],
            cam_forward: [forward.x as f32, forward.y as f32, forward.z as f32, half_w as f32],
            cam_right: [right.x as f32, right.y as f32, right.z as f32, half_h as f32],
            cam_up: [up.x as f32, up.y as f32, up.z as f32, elapsed as f32],
            cam_beta: [beta.x as f32, beta.y as f32, beta.z as f32, bh.r_s as f32],
            to_center: [to_center.x as f32, to_center.y as f32, to_center.z as f32, bh.flash_intensity],
            hawking_glow: [hawking[0], hawking[1], hawking[2], bh.mass_scale as f32],
            blueshift: [bs_r, bs_g, bs_b, apply_blueshift],
            disk_params: [
                bh.disk_inner as f32,
                bh.disk_outer as f32,
                bh.spin_chi() as f32,
                bh.spin_dir as f32,
            ],
            bh_derived: [
                bh.mass() as f32,
                bh.spin_a() as f32,
                bh.event_horizon() as f32,
                bh.photon_sphere() as f32,
            ],
            planet_pos_rad: [
                planet.pos.x as f32,
                planet.pos.y as f32,
                planet.pos.z as f32,
                planet.radius as f32,
            ],
            dims: [cols as u32, v_height as u32, tick as u32, flags],
            extra: [samples_per_pixel.clamp(1, 4), (tick >> 32) as u32, 0, 0],
        }
    }

    fn readback_staging(&self, pixel_count: usize, out_hdr: &mut [[f32; 3]]) -> Result<(), String> {
        let byte_len = (pixel_count * 4 * std::mem::size_of::<f32>()) as u64;
        let slice = self.staging_buffer.slice(0..byte_len);

        let map_res: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>> =
            Arc::new(Mutex::new(None));
        let map_slot = Arc::clone(&map_res);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            if let Ok(mut guard) = map_slot.lock() {
                *guard = Some(res);
            }
        });

        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| format!("GPU device poll failed: {e}"))?;

        let status = map_res
            .lock()
            .map_err(|_| "GPU readback mutex poisoned".to_string())?
            .take()
            .ok_or_else(|| "GPU staging buffer map callback did not fire".to_string())?;
        status.map_err(|e| format!("GPU staging buffer map failed: {e}"))?;

        {
            let data = slice
                .get_mapped_range()
                .map_err(|e| format!("GPU mapped range failed: {e}"))?;
            let floats: &[[f32; 4]] = bytemuck::cast_slice(&data);
            for (dst, src) in out_hdr.iter_mut().zip(floats.iter()) {
                *dst = [src[0], src[1], src[2]];
            }
        }
        self.staging_buffer.unmap();
        self.take_device_error()
    }

    /// Execute compute shader + staging copy + readback in a single GPU submission.
    pub fn render_hdr(
        &mut self,
        params: &GpuParams,
        out_hdr: &mut [[f32; 3]],
    ) -> Result<(), String> {
        let cols = params.dims[0] as usize;
        let v_height = params.dims[1] as usize;
        let pixel_count = cols * v_height;
        if pixel_count == 0 || out_hdr.len() < pixel_count {
            return Ok(());
        }

        self.ensure_capacity(pixel_count);
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(params));

        let byte_len = (pixel_count * 4 * std::mem::size_of::<f32>()) as u64;
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("geodesic-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("geodesic-compute-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                (cols as u32).div_ceil(8),
                (v_height as u32).div_ceil(8),
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&self.storage_buffer, 0, &self.staging_buffer, 0, byte_len);

        let sub_idx = self.queue.submit(std::iter::once(encoder.finish()));
        let _ = sub_idx;
        self.readback_staging(pixel_count, &mut out_hdr[..pixel_count])
    }

    /// Profiled execution for benchmarks: measures compute-only sync, readback-only, and single-submit total.
    pub fn render_hdr_profiled(
        &mut self,
        params: &GpuParams,
        out_hdr: &mut [[f32; 3]],
    ) -> Result<GpuFrameProfile, String> {
        let cols = params.dims[0] as usize;
        let v_height = params.dims[1] as usize;
        let pixel_count = cols * v_height;
        if pixel_count == 0 || out_hdr.len() < pixel_count {
            return Ok(GpuFrameProfile {
                compute_ms: 0.0,
                readback_ms: 0.0,
                combined_ms: 0.0,
            });
        }
        self.ensure_capacity(pixel_count);
        let byte_len = (pixel_count * 4 * std::mem::size_of::<f32>()) as u64;

        // 1. Measure compute-only (upload uniform + dispatch + GPU wait)
        let t_compute = Instant::now();
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(params));
        let mut enc_compute = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("geodesic-compute-only"),
            });
        {
            let mut pass = enc_compute.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("geodesic-compute-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                (cols as u32).div_ceil(8),
                (v_height as u32).div_ceil(8),
                1,
            );
        }
        let sub_c = self.queue.submit(std::iter::once(enc_compute.finish()));
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: sub_c,
                timeout: None,
            })
            .map_err(|e| format!("GPU compute poll failed: {e}"))?;
        let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;

        // 2. Measure readback-only (storage -> staging copy + map_async + sync + copy to CPU)
        let t_readback = Instant::now();
        let mut enc_copy = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("geodesic-copy-only"),
            });
        enc_copy.copy_buffer_to_buffer(&self.storage_buffer, 0, &self.staging_buffer, 0, byte_len);
        self.queue.submit(std::iter::once(enc_copy.finish()));
        self.readback_staging(pixel_count, &mut out_hdr[..pixel_count])?;
        let readback_ms = t_readback.elapsed().as_secs_f64() * 1000.0;

        // 3. Measure actual single-submit production path
        let t_combined = Instant::now();
        self.render_hdr(params, out_hdr)?;
        let combined_ms = t_combined.elapsed().as_secs_f64() * 1000.0;

        Ok(GpuFrameProfile {
            compute_ms,
            readback_ms,
            combined_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rejects_software_cpu_adapter_and_accepts_hardware_gpus() {
        let err = GpuRaycaster::validate_adapter_device_type(
            wgpu::DeviceType::Cpu,
            "llvmpipe (LLVM 19.1.0)",
        )
        .unwrap_err();
        assert!(err.contains("Software/CPU adapter"));

        assert!(GpuRaycaster::validate_adapter_device_type(
            wgpu::DeviceType::IntegratedGpu,
            "Apple M2"
        )
        .is_ok());
        assert!(GpuRaycaster::validate_adapter_device_type(
            wgpu::DeviceType::DiscreteGpu,
            "NVIDIA RTX"
        )
        .is_ok());
    }
}
