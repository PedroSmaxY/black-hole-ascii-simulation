//! CPU vs GPU rendering benchmark across terminal resolutions, metrics, and SSAA.
//! Separates GPU compute time, staging readback cost, and full end-to-end frame time.
//! Run with: `cargo run --release --example bench`

use black_hole_ascii::physics::black_hole::{BlackHole, MetricModel, OrbitingPlanet};
use black_hole_ascii::render::buffer::{FrameBuffer, RenderMode};
use black_hole_ascii::render::camera::Camera;
use black_hole_ascii::render::raycaster::{ActiveBackend, Raycaster, RenderBackend};
use std::time::Instant;

fn make_scene(metric: MetricModel) -> (Camera, BlackHole, OrbitingPlanet) {
    let mut camera = Camera::new();
    camera.zen_mode = false;
    camera.intro_active = false;

    let mut bh = BlackHole::new();
    bh.metric = metric;
    bh.sync_disk_inner();

    let planet = OrbitingPlanet::s2_star();
    (camera, bh, planet)
}

fn bench_cpu(cols: usize, lines: usize, metric: MetricModel, samples: u32) -> f64 {
    let mut buffer = FrameBuffer::new(cols, lines, RenderMode::HalfBlock);
    let mut raycaster = Raycaster::with_backend(cols, buffer.virtual_height(), RenderBackend::Cpu);
    raycaster.set_samples_per_pixel(samples);
    let (camera, bh, planet) = make_scene(metric);

    for i in 0..3 {
        raycaster.render_frame(&mut buffer, &camera, &bh, &planet, i, i as f64 * 0.03);
        let _ = buffer.flush_to_bytes();
    }

    let frames = 20;
    let mut total_ms = 0.0;
    for i in 0..frames {
        let t0 = Instant::now();
        raycaster.render_frame(
            &mut buffer,
            &camera,
            &bh,
            &planet,
            i as u64,
            i as f64 * 0.03,
        );
        let _ = buffer.flush_to_bytes();
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }
    total_ms / frames as f64
}

struct GpuBenchResult {
    compute_ms: f64,
    readback_ms: f64,
    gpu_combined_ms: f64,
    full_frame_ms: f64,
}

fn bench_gpu(
    raycaster: &mut Raycaster,
    cols: usize,
    lines: usize,
    metric: MetricModel,
    samples: u32,
) -> Result<GpuBenchResult, String> {
    let mut buffer = FrameBuffer::new(cols, lines, RenderMode::HalfBlock);
    raycaster.set_samples_per_pixel(samples);
    let (camera, bh, planet) = make_scene(metric);

    // Warmup
    for i in 0..5 {
        raycaster.render_frame(&mut buffer, &camera, &bh, &planet, i, i as f64 * 0.03);
        let _ = buffer.flush_to_bytes();
    }

    let frames = 20;
    let mut full_ms = 0.0;
    for i in 0..frames {
        let t0 = Instant::now();
        raycaster.render_frame(
            &mut buffer,
            &camera,
            &bh,
            &planet,
            i as u64,
            i as f64 * 0.03,
        );
        let _ = buffer.flush_to_bytes();
        full_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }

    let mut compute_sum = 0.0;
    let mut readback_sum = 0.0;
    let mut combined_sum = 0.0;
    for i in 0..frames {
        let p = raycaster.render_frame_gpu_profiled(
            &mut buffer,
            &camera,
            &bh,
            &planet,
            i as u64,
            i as f64 * 0.03,
        )?;
        compute_sum += p.compute_ms;
        readback_sum += p.readback_ms;
        combined_sum += p.combined_ms;
    }

    Ok(GpuBenchResult {
        compute_ms: compute_sum / frames as f64,
        readback_ms: readback_sum / frames as f64,
        gpu_combined_ms: combined_sum / frames as f64,
        full_frame_ms: full_ms / frames as f64,
    })
}

fn run_suite(
    title: &str,
    metric: MetricModel,
    samples: u32,
    sizes: &[(usize, usize)],
    gpu_rc: &mut Option<Raycaster>,
) {
    println!("\n--- {title} ({samples} spp) ---");
    println!(
        "{:<16} | {:>10} | {:>10} | {:>9} | {:>10} | {:>10} | {:>10} | {:>7}",
        "Resolution", "Pixels", "CPU (ms)", "GPU comp", "GPU readb", "GPU 1-sub", "GPU total", "Speedup"
    );
    println!("{}", "-".repeat(102));

    for &(cols, lines) in sizes {
        let pixels = cols * lines * 2;
        let cpu_ms = bench_cpu(cols, lines, metric, samples);
        let res_str = format!("{cols}x{lines}");

        if let Some(rc) = gpu_rc.as_mut() {
            match bench_gpu(rc, cols, lines, metric, samples) {
                Ok(g) => {
                    let speedup = cpu_ms / g.full_frame_ms;
                    println!(
                        "{:<16} | {:>10} | {:>10.2} | {:>9.2} | {:>10.2} | {:>10.2} | {:>10.2} | {:>6.2}x",
                        res_str,
                        pixels,
                        cpu_ms,
                        g.compute_ms,
                        g.readback_ms,
                        g.gpu_combined_ms,
                        g.full_frame_ms,
                        speedup
                    );
                }
                Err(e) => {
                    println!("{:<16} | {:>10} | {:>10.2} | GPU error: {}", res_str, pixels, cpu_ms, e);
                }
            }
        } else {
            println!(
                "{:<16} | {:>10} | {:>10.2} | {:>9} | {:>10} | {:>10} | {:>10} | {:>7}",
                res_str, pixels, cpu_ms, "N/A", "N/A", "N/A", "N/A", "N/A"
            );
        }
    }
}

fn main() {
    println!("=== Black Hole Geodesic Raycaster Benchmark: CPU (f64 Rayon) vs GPU (f32 wgpu WGSL) ===");
    println!("Mode: HalfBlock + Separable 2D Bloom + ACES + GalacticSky + ANSI flush");

    let probe = Raycaster::with_backend(80, 48, RenderBackend::Gpu);
    let mut gpu_rc = if probe.active_backend() == ActiveBackend::Gpu {
        if let Some((name, backend)) = probe.gpu_adapter_info() {
            println!("GPU Adapter: {name} ({backend})");
        }
        Some(probe)
    } else {
        println!(
            "GPU Unavailable: {}",
            probe.fallback_reason().unwrap_or("unknown reason")
        );
        None
    };

    let sizes = [(60, 20), (80, 24), (120, 40), (180, 50), (220, 65), (300, 90)];

    run_suite("Schwarzschild (a=0)", MetricModel::Schwarzschild, 1, &sizes, &mut gpu_rc);
    run_suite(
        "Kerr-Schild (a=0.90M)",
        MetricModel::KerrSchild { spin: 0.90 },
        1,
        &sizes,
        &mut gpu_rc,
    );
    run_suite(
        "Kerr-Schild (a=0.90M) — 4x SSAA Quality Mode",
        MetricModel::KerrSchild { spin: 0.90 },
        4,
        &[(120, 40), (180, 50), (220, 65)],
        &mut gpu_rc,
    );
}
