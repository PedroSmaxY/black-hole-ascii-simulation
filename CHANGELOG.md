# Changelog

All notable changes to this project will be documented in this file.

## [1.1.0] - 2026-12-15

### Added
- **Portable GPU Compute Backend (`wgpu` + WGSL)**: Offloads per-pixel geodesic RK4 integration (Schwarzschild and Cartesian Kerr-Schild) and disk/star/planet shading to Metal, Vulkan, and DX12 — achieving **19.3×** speedup in Kerr-Schild `220×65` (2.00 ms / ~500 FPS on Apple M2) and **36.0×** in 4× SSAA (4.25 ms).
- **Explicit Backend Selection & Automatic CPU Fallback**: Added `--backend auto|gpu|cpu` (`--gpu`, `--cpu`) CLI flags, HUD backend indicator, and automatic fallback to the `f64` Rayon CPU reference renderer when no hardware GPU is available (explicitly rejecting software adapters such as `llvmpipe`/WARP) or on runtime errors.
- **Configurable Supersampling (`--samples 1|2|4`)**: Optional subpixel SSAA to reduce aliasing on the thin photon ring and stars without altering the physical model.
- **Accuracy, Fallback & Profiled Benchmark Suite**: Added GPU (`f32`) vs CPU (`f64`) accuracy tests across Schwarzschild, Kerr-Schild (`a = 0.90M` and `0.99M`), `PhotonRing`, `CloseHorizon`, and 4× SSAA (`99.79%–100.00%` within `≤ 3` sRGB levels), plus compute vs. readback timing breakdown in `examples/bench.rs`.

### Changed
- **Minimum Supported Rust Version**: Updated from Rust 1.80+ to Rust 1.87+ (required by `wgpu` 31).

## [1.0.0] - 2026-11-18

### Added
- **Windows Executable Icon**: Embedded `256x256` Kerr black hole `.ico` via `build.rs` and `winres`.
- **Refined Visual Showcase**: 100% Half-Block `demo.gif`, 5×7 bitmap `ascii_mode.png`, and final Hawking shockwave `hawking_evap.png`.

## [0.1.0] - 2026-11-17

### Added
- **4D Cartesian Kerr-Schild Geodesic Raymarcher**: RK4 Hamiltonian integration for null geodesics ($\mathcal{H} = 0$), with real-time toggle to Schwarzschild (`[K]`).
- **Relativistic Accretion Disk**: Keplerian differential rotation, polar plasma turbulence, blackbody emission, and toggleable Physical vs. Cinematic Doppler beaming (`[V]`).
- **Exact Relativistic Telemetry**: ZAMO lapse time dilation ($\alpha$), Bardeen-Press-Teukolsky ISCO, frame-dragging near the ergosphere, and live `You` vs `Earth` dual clocks.
- **Lorentz Aberration & Gravitational Blueshift**: Real-time Special Relativistic aberration (`aberrate_ray`) and blueshift when diving close to the horizon.
- **Hawking Evaporation & Time Rewind (`[E]`)**: Accelerated cosmological warp ($M(\tau) = (1 - \tau)^{1/3}$), blackbody horizon heating, spherical gamma-ray shockwave, and automatic time rewind.
- **Dual-Mode Terminal Rendering**: 24-bit TrueColor `Half-Block` (`▀`) and classic `ASCII` (`[M]`), with separable 2D HDR Bloom, ACES Filmic Tone Mapping, and DEC Mode 2026 synchronized output.
- **Cross-Platform Auto-Localization (PT/EN)**: Automatic OS locale detection across Windows, macOS, and Linux (`--lang pt|en` override).
- **CI/CD & Benchmarks**: GitHub Actions CI + 6-target release pipeline and `examples/bench.rs`.
