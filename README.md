# black-hole-ascii

> **Real-Time 4D Kerr-Schild Relativistic Black Hole Simulator in Pure Rust**  
> *Rendered directly in your terminal using 24-bit TrueColor ANSI Half-Block & ASCII Geodesic Raymarching — portable GPU compute (`wgpu` WGSL) with automatic `f64` CPU Rayon reference & fallback.*

[![Rust](https://img.shields.io/badge/rust-1.87%2B-orange.svg?style=flat-square&logo=rust)](https://www.rust-lang.org)
[![Release](https://img.shields.io/badge/release-v1.0.0-blue.svg?style=flat-square)](https://github.com/PedroSmaxY/black-hole-ascii/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)
[![Platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg?style=flat-square)]()
[![Terminal](https://img.shields.io/badge/terminal-TrueColor%2024--bit-purple.svg?style=flat-square)]()

---

## Visual Showcase

<p align="center">
  <img src="assets/screenshots/demo.gif" alt="Intro Dive & Zen Mode in Half-Block" width="85%" />
  <br />
  <em>Startup Intro Dive and Zen Mode autopilot in 24-bit TrueColor Half-Block mode (<code>▀</code>).</em>
</p>

<p align="center">
  <img src="assets/screenshots/kerr_edge_on.png" alt="Kerr Edge-On Physical Doppler" width="48%" />
  <img src="assets/screenshots/photon_ring.png" alt="Photon Ring Close-Up" width="48%" />
  <br />
  <em>Left: Kerr-Schild spinning black hole (a = 0.90M) with Physical relativistic Doppler beaming and asymmetric D-shaped shadow.<br />Right: Photon Ring close-up showing primary and secondary lensed accretion disk halos (<code>[V]</code> Cinematic mode).</em>
</p>

<p align="center">
  <img src="assets/screenshots/hawking_evap.png" alt="Hawking Evaporation" width="48%" />
  <img src="assets/screenshots/ascii_mode.png" alt="Classic TrueColor ASCII Mode" width="48%" />
  <br />
  <em>Left: Hawking Evaporation Warp (<code>[E]</code>) — contracting event horizon &amp; dissipating accretion disk before final collapse.<br />Right: Classic Monospace ASCII Mode (<code>[M]</code>), halving pixel count for maximum frame rate.</em>
</p>

### Classic ASCII Output (`--ascii` or `[M]`)

```text
             :                                                          
                                                  =                     
                                                                        
                                                                        
                                    ...                                 
                               .:=-::::-==:.                            
                           ..::-=-*%%%%%x=-=--:.                        
                          :=:+=%**%xxxxx#x*#++:=:                       
                        :-:=-%=*x%:      x%#*#-+--:                     
                    ::.-:=++x+%#-         .%#x%x:*-=.: ..               
       ... .....:=--=*+-=x+:*#%*           %##%*x**x*:-=: :-:..:..      
 .     ::-:::--=:-:===--==***xxx+*xxxx**x%%%#%++=***-::-==-:::---:: ... 
 .... ...:::--::::..:---::----+*=:-------=+x%%++++=---:::--:--:..    ...
      .....:.............::::-+=%*-::::--=%*%+-......x   ..::..::..     
     :                    ....=-x+*%*xxxx+%=-:.....               ..    
                                -:+==*+-=-=:.                           
                                   .                                    
```

---

## Relativistic Physics & Mathematics

Unlike rasterized 3D engines that use straight lines, every pixel in this simulator integrates a **curved null geodesic** through curved spacetime using 4th-order Runge-Kutta (**RK4**) with adaptive step sizing.

### 1. 4D Cartesian Kerr-Schild Metric
To avoid the coordinate singularities of Boyer-Lindquist coordinates at the poles ($\sin\theta \to 0$) and at the event horizon, light rays are integrated in **Cartesian Kerr-Schild coordinates**:

$$g_{\mu\nu} = \eta_{\mu\nu} + 2H\,\ell_\mu \ell_\nu, \qquad H = \frac{M r^3}{r^4 + a^2 y^2}$$

where $\ell_\mu = (1, l_x, l_y, l_z)$ is the ingoing null vector and $r$ solves $r^4 - (|\mathbf{x}|^2 - a^2)r^2 - a^2 y^2 = 0$. The null geodesic Hamiltonian $\mathcal{H} = \frac{1}{2}g^{\mu\nu}p_\mu p_\nu = 0$ is evolved directly via Hamilton's equations, naturally producing:
- **Asymmetric D-shaped shadow** and **frame-dragging** of light for spin $a = 0.90M$.
- **Photon sphere & multiple lensed images** of the back of the accretion disk bending over and under the shadow.
- **Schwarzschild Mode (`[K]`):** Switches to the exact reduced 3D Schwarzschild Binet equation $\frac{d^2\mathbf{x}}{d\lambda^2} = -\frac{3}{2}r_s\frac{|\mathbf{h}|^2}{|\mathbf{x}|^5}\mathbf{x}$ for 2.5x–3x higher FPS.

### 2. Time Dilation, Frame-Dragging & Lorentz Aberration
- **Exact ZAMO Lapse ($\alpha$):** Local clock rate relative to a distant observer on Earth:
  $$\alpha(r, \theta) = \sqrt{\frac{\Delta \Sigma}{(r^2 + a^2)^2 - a^2 \Delta \sin^2\theta}}, \qquad \Delta = r^2 - r_s r + a^2$$
- **Lorentz Aberration:** Near the horizon ($r < 6.5\,r_s$), incoming photon directions undergo exact Special Relativistic Lorentz aberration for the camera's local velocity $\vec{\beta} = \vec{v}/c$, alongside gravitational blueshift ($1/\alpha$).

### 3. Relativistic Accretion Disk & Doppler Beaming
- **ISCO:** Inner disk edge follows the exact prograde **Bardeen–Press–Teukolsky** Innermost Stable Circular Orbit $r_{\text{isco}}(a)$.
- **Doppler Shift (`[V]`):** Approaching plasma is blueshifted and beamed ($I_{\text{obs}} \propto g^{3.5}$, $T_{\text{obs}} = g\,T_{\text{emit}}$) where $g = \frac{\alpha}{\gamma(1 - \vec{\beta}\cdot\hat{n})}$.

### 4. Hawking Evaporation & Time Rewind (`[E]`)
Fast-forwards cosmological eras along the semi-classical Hawking mass-loss curve:

$$\frac{dM}{dt} \propto -\frac{1}{M^2} \implies M(\tau) = M_0 (1 - \tau)^{1/3}, \qquad T_H \propto \frac{1}{M}$$

As $M \to 0$, the event horizon contracts, blackbody Hawking radiation heats from invisible ($10^{-14}\text{ K}$) through deep red to blinding blue-white, erupts in a spherical gamma-ray shockwave, and then automatically **rewinds time** back to $M_0$.

---

## Installation & Running

### Option 1: Pre-built Binaries (Recommended)
Download the latest release for **Windows**, **macOS (Apple Silicon / Intel)**, or **Linux (x64 / ARM64)** from the [Releases](https://github.com/PedroSmaxY/black-hole-ascii/releases) page and run it in any 24-bit TrueColor terminal (Windows Terminal, iTerm2, Ghostty, Kitty, WezTerm, Alacritty).

### Option 2: Build from Source (Rust 1.87+)
```bash
git clone https://github.com/PedroSmaxY/black-hole-ascii.git
cd black-hole-ascii
cargo run --release
```

#### CLI Flags
- `--backend auto|gpu|cpu` (or shorthand `--gpu`, `--cpu`) — Select rendering backend (default: `auto`, which uses GPU when available and falls back explicitly to CPU with a diagnostic message on `stderr` if no compatible adapter is found or a GPU runtime error occurs).
- `--samples 1|2|4` — Subpixel supersampling (SSAA) per pixel (default: `1`; `4` enables 2×2 SSAA to reduce aliasing on the thin photon ring and stars without altering the physical model).
- `--ascii` — Start directly in Classic Monospace ASCII mode.
- `--lang pt` or `--lang en` — Override automatic OS language detection (auto-detects Portuguese/English on Windows, macOS, and Linux).

### GPU & CPU Backends, Precision, and Limitations
- **GPU Compute (`wgpu` + WGSL `f32`)**: Offloads per-pixel geodesic RK4 integration (both Schwarzschild and Cartesian Kerr-Schild) and disk/star/planet shading to Metal (macOS), Vulkan (Linux/Windows), or DX12 (Windows). Camera setup, input, HUD, separable bloom/ACES post-processing, and ANSI output remain on the CPU.
- **CPU Reference (`Rayon` + `f64`)**: Always preserved as the reference implementation (`--cpu`) and automatic fallback.
- **Numerical Precision**: Portable WGSL does not support `f64` (`wgpu::Features::SHADER_F64` is Vulkan/SPIR-V only and unavailable on Metal/DX12/WebGPU). Camera basis/aberration parameters are computed in `f64` on the CPU, and the WGSL Kerr-Schild integrator uses cancellation-safe `r²` and split `h_denom` formulations in `f32`. Measured against CPU `f64` across Schwarzschild and Kerr-Schild (`a = 0.90M` and `a = 0.99M`), including `PhotonRing` and `CloseHorizon` presets: **99.79%–100.00%** of pixels stay within `≤ 3` sRGB levels (`p99 diff = 0`, `HDR MAE ≤ 5e-5`).
- **When GPU may not be faster**: Because each frame requires GPU command submission and staging-buffer readback (`~0.2–0.35 ms` on Apple Silicon unified memory; higher over discrete PCIe), very small terminal grids (`≤ 60×20` in Schwarzschild) see little benefit or can be faster on CPU. Use `--cpu` when running headless without a GPU driver or on tiny terminals.

---

## Controls

| Key | Action | Description |
| :--- | :--- | :--- |
| `W/A/S/D` / `Arrows` / `Mouse Drag` | Orbit Camera | Rotate around the black hole (pauses Zen Mode) |
| `I` / `O` / `+` / `-` / `Scroll` | Zoom / Dive | Dive down to $1.05\,r_+$ near the event horizon |
| `1` `2` `3` `4` | Camera Presets | Smooth 1.1s flight: Edge-On, Photon Ring, Polar, Close Horizon |
| `Z` | Zen Dive | Contemplative autopilot orbiting and diving to $5.0\,r_s$ |
| `E` | Hawking Evap | Fast-forward Hawking evaporation to gamma-ray burst & rewind |
| `K` | Metric / +FPS | Toggle Kerr (Spinning, Real) vs. Schwarzschild (Lite, +FPS) |
| `M` | Render Mode | Toggle HD Half-Block (`▀`) vs. Classic ASCII (+FPS) |
| `V` | Light Mode | Toggle Physical Doppler (Blue/Dark) vs. Cinematic (Gold) |
| `P` | Companion Star | Toggle distant orbiting star outside the disk ($24\,r_s$) |
| `U` | Clean Mode | Hide/show HUD overlays |
| `?` / `/` / `H` | Help Modal | Show interactive controls (localized PT/EN) |
| `Space` / `Q` / `Esc` | Pause / Quit | Pause simulation or exit cleanly |

---

## CPU vs GPU Benchmark

Measured with `cargo run --release --example bench` on **Apple M2** (8-core CPU / 8-core Metal GPU, 16 GB unified memory, macOS), Half-Block + Separable 2D HDR Bloom + ACES Tone Mapping + GalacticSky + ANSI flush (`20` frames averaged after warmup; `GPU comp` = compute-only sync, `GPU readb` = staging copy + map + CPU copy, `GPU total` = full single-submit frame including post-processing and ANSI flush):

### Schwarzschild (`a = 0`, 1 spp)

| Resolution | Pixels | CPU (`f64`) | GPU comp | GPU readback | GPU total (`f32`) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `60x20` | 2,400 | 1.31 ms | 0.47 ms | 0.22 ms | 0.88 ms | **1.50×** |
| `80x24` | 3,840 | 1.89 ms | 0.37 ms | 0.21 ms | 0.86 ms | **2.19×** |
| `120x40` | 9,600 | 4.37 ms | 0.41 ms | 0.18 ms | 1.04 ms | **4.20×** |
| `180x50` | 18,000 | 7.90 ms | 0.49 ms | 0.20 ms | 1.55 ms | **5.11×** |
| `220x65` | 28,600 | 12.09 ms | 0.63 ms | 0.20 ms | 1.49 ms | **8.13×** |
| `300x90` | 54,000 | 25.12 ms | 1.05 ms | 0.27 ms | 1.94 ms | **12.92×** |

### Kerr-Schild (`a = 0.90M`, 1 spp)

| Resolution | Pixels | CPU (`f64`) | GPU comp | GPU readback | GPU total (`f32`) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `60x20` | 2,400 | 3.64 ms | 0.61 ms | 0.18 ms | 1.45 ms | **2.52×** |
| `80x24` | 3,840 | 5.87 ms | 0.50 ms | 0.35 ms | 1.17 ms | **5.01×** |
| `120x40` | 9,600 | 14.57 ms | 0.73 ms | 0.23 ms | 1.42 ms | **10.29×** |
| `180x50` | 18,000 | 27.90 ms | 0.88 ms | 0.29 ms | 1.41 ms | **19.73×** |
| `220x65` | 28,600 | 38.68 ms | 1.21 ms | 0.25 ms | 2.00 ms | **19.31×** |
| `300x90` | 54,000 | 72.40 ms | 1.91 ms | 0.27 ms | 3.07 ms | **23.56×** |

### Kerr-Schild (`a = 0.90M`, 4× SSAA Quality Mode — `--samples 4`)

| Resolution | Pixels | CPU (`f64`) | GPU comp | GPU readback | GPU total (`f32`) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `120x40` | 9,600 | 52.38 ms | 1.82 ms | 0.21 ms | 2.09 ms | **25.03×** |
| `180x50` | 18,000 | 95.08 ms | 2.55 ms | 0.22 ms | 2.95 ms | **32.19×** |
| `220x65` | 28,600 | 152.90 ms | 3.79 ms | 0.22 ms | 4.25 ms | **36.01×** |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
