// Relativistic geodesic raymarcher compute shader (Schwarzschild + Cartesian Kerr-Schild).
// Mirrors src/physics/black_hole.rs, src/render/disk_shader.rs,
// src/render/planet_shader.rs, and src/render/galactic_sky.rs in portable WGSL f32.

struct GpuParams {
    // xyz = camera pos, w = escape_r
    cam_pos: vec4<f32>,
    // xyz = forward, w = half_w
    cam_forward: vec4<f32>,
    // xyz = right, w = half_h
    cam_right: vec4<f32>,
    // xyz = up, w = elapsed
    cam_up: vec4<f32>,
    // xyz = camera beta, w = r_s
    cam_beta: vec4<f32>,
    // xyz = to_center, w = flash_intensity
    to_center: vec4<f32>,
    // xyz = hawking_glow, w = mass_scale
    hawking_glow: vec4<f32>,
    // xyz = (bs_r, bs_g, bs_b), w = apply_blueshift (> 0.5)
    blueshift: vec4<f32>,
    // x = disk_inner, y = disk_outer, z = spin_chi, w = spin_dir
    disk_params: vec4<f32>,
    // x = mass, y = spin_a, z = event_horizon, w = photon_sphere
    bh_derived: vec4<f32>,
    // xyz = planet_pos, w = planet_radius
    planet_pos_rad: vec4<f32>,
    // x = cols, y = v_height, z = tick_lo, w = flags
    dims: vec4<u32>,
    // x = samples_per_pixel, y = tick_hi, z = 0, w = 0
    extra: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: GpuParams;
@group(0) @binding(1) var<storage, read_write> out_hdr: array<vec4<f32>>;

const FLAG_KERR: u32 = 1u;
const FLAG_PHYSICAL_DOPPLER: u32 = 2u;
const FLAG_SHOW_STARS: u32 = 4u;
const FLAG_PLANET_ENABLED: u32 = 8u;
const FLAG_EVAPORATED: u32 = 16u;

const TWO_PI: f32 = 6.283185307179586;

struct KerrFields {
    r: f32,
    h: f32,
    l: vec3<f32>,
};

struct KerrRhs {
    dx: vec3<f32>,
    dp: vec3<f32>,
    r: f32,
};

struct StepResult {
    pos: vec3<f32>,
    mom: vec3<f32>,
    r: f32,
};

struct TraceAccum {
    rgb: vec3<f32>,
    transmittance: f32,
    outcome: u32, // 0 = Captured, 1 = HitPlanet, 2 = Escaped
    hit_pos: vec3<f32>,
    hit_normal: vec3<f32>,
    final_dir: vec3<f32>,
};

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let len = length(v);
    if (len > 1e-12) {
        return v / len;
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn aberrate_ray(dir: vec3<f32>, beta: vec3<f32>) -> vec3<f32> {
    let b2 = dot(beta, beta);
    if (b2 < 1e-10) {
        return dir;
    }
    let gamma = 1.0 / sqrt(max(1.0 - b2, 1e-4));
    let bd = dot(beta, dir);
    let factor = ((gamma - 1.0) / b2) * bd + gamma;
    return safe_normalize((dir + beta * factor) / max(gamma * (1.0 + bd), 1e-4));
}

fn kerr_fields(pos: vec3<f32>, m: f32, a: f32) -> KerrFields {
    let a2 = a * a;
    let big_r2 = dot(pos, pos);
    let diff = big_r2 - a2;
    let y2 = pos.y * pos.y;
    let disc = sqrt(diff * diff + 4.0 * a2 * y2);
    // Avoid catastrophic cancellation when diff < 0
    let r2_raw = select(
        0.5 * (diff + disc),
        (2.0 * a2 * y2) / max(disc - diff, 1e-12),
        diff < 0.0
    );
    let r2 = max(r2_raw, 1e-12);
    let r = sqrt(r2);
    let denom = r2 + a2;

    let l = vec3<f32>(
        (r * pos.x + a * pos.z) / denom,
        pos.y / r,
        (r * pos.z - a * pos.x) / denom
    );
    let h_denom = max(r2 * r2 + a2 * y2, 1e-12);
    let h = (m * r2 * r) / h_denom;
    return KerrFields(r, h, l);
}

fn time_dilation_equatorial(r: f32) -> f32 {
    let m = params.bh_derived.x;
    let a = params.bh_derived.y;
    let r_h = params.bh_derived.z;
    let r_s = params.cam_beta.w;
    if (abs(a) < 1e-6) {
        if (r <= r_s) {
            return 0.0;
        }
        return sqrt(max(1.0 - r_s / r, 0.0));
    }
    let kf = kerr_fields(vec3<f32>(r, 0.0, 0.0), m, a);
    if (kf.r <= r_h) {
        return 0.0;
    }
    let r2 = kf.r * kf.r;
    let a2 = a * a;
    let sigma = r2;
    let delta = max(r2 - r_s * kf.r + a2, 0.0);
    let r2_a2 = r2 + a2;
    let big_a = r2_a2 * r2_a2 - a2 * delta;
    return sqrt(clamp((delta * sigma) / max(big_a, 1e-12), 0.0, 1.0));
}

fn orbital_beta(r: f32) -> f32 {
    let r_h = params.bh_derived.z;
    let r_s = params.cam_beta.w;
    if (r <= 1.55 * r_h) {
        return 0.72;
    }
    return min(sqrt(r_s / (2.0 * (r - r_h))), 0.88);
}

fn kepler_omega(r: f32) -> f32 {
    let r_clamped = max(r, params.disk_params.x * 0.8);
    return 1.4 / (r_clamped * sqrt(r_clamped));
}

fn doppler_factor(pos: vec3<f32>, ray_dir: vec3<f32>, r: f32) -> f32 {
    let beta = orbital_beta(r);
    let gamma_inv = sqrt(max(1.0 - beta * beta, 1e-4));
    let grav_redshift = max(time_dilation_equatorial(r), 0.05);
    let tangent = safe_normalize(vec3<f32>(-pos.z, 0.0, pos.x)) * params.disk_params.w;
    let to_observer = -safe_normalize(ray_dir);
    let cos_alpha = clamp(dot(tangent, to_observer), -1.0, 1.0);
    return (grav_redshift * gamma_inv) / max(1.0 - beta * cos_alpha, 0.1);
}

fn plasma_turbulence(r: f32, phi: f32) -> f32 {
    let omega = kepler_omega(r);
    let sheared_phi = phi - omega * params.cam_up.w * params.disk_params.w;

    let c1 = cos(sheared_phi);
    let s1 = sin(sheared_phi);
    let ang2 = 2.0 * sheared_phi + r * 0.65;
    let c2 = cos(ang2);
    let s2 = sin(ang2);

    let rings = sin(r * 3.8 + c1 * 0.9 + s2 * 0.45) * 0.5 + 0.5;
    let fine_rings = cos(r * 11.5 - s1 * 1.4) * 0.5 + 0.5;
    let spiral = sin(3.0 * sheared_phi + r * 1.35 + c2 * 0.8) * 0.5 + 0.5;
    let micro = cos(5.0 * sheared_phi - r * 4.2 + s2 * 1.2) * 0.5 + 0.5;

    return clamp(0.42 * rings + 0.28 * spiral + 0.18 * fine_rings + 0.12 * micro, 0.0, 1.0);
}

fn blackbody_rgb(temp_k: f32) -> vec3<f32> {
    let t = clamp(temp_k / 100.0, 10.0, 220.0);

    var r: f32 = 1.0;
    if (t > 66.0) {
        let x = t - 60.0;
        r = clamp(1.292936 * pow(x, -0.13320475), 0.0, 1.0);
    }

    var g: f32;
    if (t <= 66.0) {
        g = clamp(0.39008157 * log(t) - 0.63184144, 0.0, 1.0);
    } else {
        let x = t - 60.0;
        g = clamp(1.12989086 * pow(x, -0.07551484), 0.0, 1.0);
    }

    var b: f32 = 1.0;
    if (t <= 19.0) {
        b = 0.0;
    } else if (t < 66.0) {
        let x = t - 10.0;
        b = clamp(0.54320678 * log(x) - 1.19625408, 0.0, 1.0);
    }

    return vec3<f32>(pow(r, 2.2), pow(g, 2.2), pow(b, 2.2));
}

fn rem_euclid_two_pi(x: f32) -> f32 {
    let r = x - floor(x / TWO_PI) * TWO_PI;
    return r;
}

fn disk_sample(pos: vec3<f32>, dir: vec3<f32>, r: f32, phi: f32) -> vec4<f32> {
    let disk_inner = params.disk_params.x;
    let disk_outer = params.disk_params.y;
    let t_norm = clamp((r - disk_inner) / (disk_outer - disk_inner), 0.0, 1.0);

    let inner_fade_raw = clamp((r - disk_inner) / 0.55, 0.0, 1.0);
    let inner_fade = inner_fade_raw * inner_fade_raw * (3.0 - 2.0 * inner_fade_raw);
    let outer_fade = pow(1.0 - t_norm, 1.8);

    let turb = plasma_turbulence(r, phi);
    let density = inner_fade * outer_fade * (0.38 + 0.82 * turb) * clamp(params.hawking_glow.w, 0.0, 1.0);
    if (density <= 0.002) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let base_temp_k = 1900.0 + 4800.0 * pow(disk_inner / r, 0.85);
    let g = doppler_factor(pos, dir, r);

    var eff_temp: f32;
    var beaming: f32;
    var tint: vec3<f32>;
    if ((params.dims.w & FLAG_PHYSICAL_DOPPLER) != 0u) {
        beaming = pow(clamp(g, 0.18, 3.2), 3.5);
        eff_temp = base_temp_k * g;
        tint = vec3<f32>(1.0, 1.0, 1.0);
    } else {
        let g_soft = 1.0 + (g - 1.0) * 0.36;
        beaming = pow(clamp(g_soft, 0.35, 2.2), 2.2);
        eff_temp = base_temp_k * (0.85 + 0.30 * g_soft);
        tint = vec3<f32>(1.05, 0.94, 0.80);
    }

    let base_rgb = blackbody_rgb(eff_temp);
    let radial_boost = 1.0 + 3.2 * pow(disk_inner / r, 2.4);

    let hs_r = disk_inner * 1.32;
    let hs_omega = kepler_omega(hs_r);
    let hs_angle = hs_omega * params.cam_up.w * params.disk_params.w;
    let hs_phi1 = rem_euclid_two_pi(hs_angle);
    let hs_phi2 = rem_euclid_two_pi(hs_angle + 2.6);
    let dphi1 = abs(sin(phi - hs_phi1));
    let dphi2 = abs(sin(phi - hs_phi2));
    let dr = abs(r - hs_r);
    let hotspot = (exp(-dr * dr * 2.2 - dphi1 * dphi1 * 18.0)
        + 0.7 * exp(-dr * dr * 1.8 - dphi2 * dphi2 * 14.0)) * 1.45;

    let intensity = density * beaming * (radial_boost + hotspot) * (0.65 + 0.7 * turb);
    let hdr = base_rgb * tint * intensity;
    let alpha = clamp(density * 1.15, 0.0, 0.94);
    return vec4<f32>(hdr, alpha);
}

fn planet_shade(hit_pos: vec3<f32>, hit_normal: vec3<f32>, ray_dir: vec3<f32>) -> vec3<f32> {
    let v = -safe_normalize(ray_dir);
    let mu = clamp(dot(hit_normal, v), 0.0, 1.0);
    let elapsed = params.cam_up.w;
    let gran = sin(hit_pos.x * 16.0 + elapsed * 1.8) * cos(hit_pos.y * 16.0 - elapsed * 1.4) * 0.08;
    let core = max(0.45 + 0.55 * pow(mu, 0.6) + gran, 0.2);
    return vec3<f32>(core * 1.65, core * 2.05, core * 2.95);
}

fn hash3(ix: i32, iy: i32, iz: i32) -> f32 {
    var n: u32 = bitcast<u32>(ix) * 374761393u
        + bitcast<u32>(iy) * 668265263u
        + bitcast<u32>(iz) * 2147483647u;
    n = (n ^ (n >> 13u)) * 1274126177u;
    n = n ^ (n >> 16u);
    return f32(n) / 4294967295.0;
}

fn galactic_sky_sample(dir: vec3<f32>) -> vec3<f32> {
    let d = safe_normalize(dir);
    let ax = abs(d.x);
    let ay = abs(d.y);
    let az = abs(d.z);

    var face: i32;
    var u: f32;
    var v: f32;
    if (ax >= ay && ax >= az) {
        if (d.x > 0.0) {
            face = 0; u = -d.z / ax; v = d.y / ax;
        } else {
            face = 1; u = d.z / ax; v = d.y / ax;
        }
    } else if (ay >= ax && ay >= az) {
        if (d.y > 0.0) {
            face = 2; u = d.x / ay; v = -d.z / ay;
        } else {
            face = 3; u = d.x / ay; v = d.z / ay;
        }
    } else if (d.z > 0.0) {
        face = 4; u = d.x / az; v = d.y / az;
    } else {
        face = 5; u = -d.x / az; v = d.y / az;
    }

    let grid_n: f32 = 80.0;
    let density: f32 = 0.015;
    let inv_r2: f32 = 48.0;
    let gain: f32 = 2.0;

    let gx = (u * 0.5 + 0.5) * grid_n;
    let gy = (v * 0.5 + 0.5) * grid_n;
    let cx = i32(floor(gx));
    let cy = i32(floor(gy));
    let tick_f = f32(params.dims.z);

    var acc = vec3<f32>(0.0, 0.0, 0.0);
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let nx = cx + dx;
            let ny = cy + dy;
            let h = hash3(nx + face * 1024, ny, face * 313 + 7);
            if (h < 1.0 - density) {
                continue;
            }
            let jx = 0.2 + 0.6 * hash3(nx + 17, ny + face * 97, 13);
            let jy = 0.2 + 0.6 * hash3(nx - 23, ny + 41, face * 53);

            let px = f32(nx) + jx - gx;
            let py = f32(ny) + jy - gy;
            let dist2 = px * px + py * py;
            let core = exp(-dist2 * inv_r2);
            if (core < 0.02) {
                continue;
            }

            let temp_seed = hash3(nx + 7, ny - 11, face * 19);
            let twinkle = 0.90 + 0.10 * sin(tick_f * 0.14 + h * 40.0);
            let mag = 0.35 + 0.65 * ((h - (1.0 - density)) / density);
            let b = mag * gain * core * twinkle;

            if (temp_seed > 0.72) {
                acc += vec3<f32>(b * 0.75, b * 0.90, b * 1.35);
            } else if (temp_seed > 0.40) {
                acc += vec3<f32>(b * 1.05, b * 1.05, b * 1.10);
            } else if (temp_seed > 0.16) {
                acc += vec3<f32>(b * 1.22, b * 0.98, b * 0.70);
            } else {
                acc += vec3<f32>(b * 1.25, b * 0.60, b * 0.35);
            }
        }
    }
    return acc;
}

fn schw_accel(pos: vec3<f32>, h2: f32) -> vec3<f32> {
    let r2 = dot(pos, pos);
    let r5 = r2 * r2 * sqrt(r2);
    if (r5 < 1e-18) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return pos * (-1.5 * params.cam_beta.w * h2 / r5);
}

fn rk4_step_schw(pos: vec3<f32>, vel: vec3<f32>, h2: f32, dt: f32) -> StepResult {
    let k1_x = vel;
    let k1_v = schw_accel(pos, h2);

    let p2 = pos + k1_x * (0.5 * dt);
    let v2 = vel + k1_v * (0.5 * dt);
    let k2_x = v2;
    let k2_v = schw_accel(p2, h2);

    let p3 = pos + k2_x * (0.5 * dt);
    let v3 = vel + k2_v * (0.5 * dt);
    let k3_x = v3;
    let k3_v = schw_accel(p3, h2);

    let p4 = pos + k3_x * dt;
    let v4 = vel + k3_v * dt;
    let k4_x = v4;
    let k4_v = schw_accel(p4, h2);

    let next_pos = pos + (k1_x + k2_x * 2.0 + k3_x * 2.0 + k4_x) * (dt / 6.0);
    let next_vel = vel + (k1_v + k2_v * 2.0 + k3_v * 2.0 + k4_v) * (dt / 6.0);
    return StepResult(next_pos, next_vel, length(pos));
}

fn kerr_hamilton_rhs(pos: vec3<f32>, p: vec3<f32>, e: f32, m: f32, a: f32) -> KerrRhs {
    let a2 = a * a;
    let big_r2 = dot(pos, pos);
    let diff = big_r2 - a2;
    let y2 = pos.y * pos.y;
    let disc = max(sqrt(diff * diff + 4.0 * a2 * y2), 1e-12);
    let inv_disc = 1.0 / disc;
    let r2_raw = select(
        0.5 * (diff + disc),
        (2.0 * a2 * y2) / max(disc - diff, 1e-12),
        diff < 0.0
    );
    let r2 = max(r2_raw, 1e-12);
    let r = sqrt(r2);
    let inv_r = 1.0 / r;
    let inv_r2 = 1.0 / r2;
    let denom = r2 + a2;
    let inv_d = 1.0 / denom;
    let inv_d2 = inv_d * inv_d;

    let l = vec3<f32>(
        (r * pos.x + a * pos.z) * inv_d,
        pos.y * inv_r,
        (r * pos.z - a * pos.x) * inv_d
    );
    let r4 = r2 * r2;
    let h_denom = max(r4 + a2 * y2, 1e-12);
    let inv_hd = 1.0 / h_denom;
    let h = (m * r2 * r) * inv_hd;
    let lp = e + dot(l, p);

    let dx = p - l * (2.0 * h * lp);

    let grad_r = vec3<f32>(
        (r * pos.x) * inv_disc,
        (r * pos.y + a2 * pos.y * inv_r) * inv_disc,
        (r * pos.z) * inv_disc
    );

    // Split inv_hd * inv_hd to avoid squaring large h_denom in f32
    let dh_dr = ((m * r2) * inv_hd) * ((3.0 * a2 * y2 - r4) * inv_hd);
    var grad_h = grad_r * dh_dr;
    grad_h.y -= ((2.0 * m * r2 * r) * inv_hd) * ((a2 * pos.y) * inv_hd);

    let dlx_dr = (pos.x * denom - (r * pos.x + a * pos.z) * 2.0 * r) * inv_d2;
    let dly_dr = -pos.y * inv_r2;
    let dlz_dr = (pos.z * denom - (r * pos.z - a * pos.x) * 2.0 * r) * inv_d2;
    let p_dot_dl_dr = p.x * dlx_dr + p.y * dly_dr + p.z * dlz_dr;

    let p_dot_dl_explicit = vec3<f32>(
        (p.x * r - p.z * a) * inv_d,
        p.y * inv_r,
        (p.x * a + p.z * r) * inv_d
    );
    let grad_l_dot_p = grad_r * p_dot_dl_dr + p_dot_dl_explicit;

    let dp = grad_h * (lp * lp) + grad_l_dot_p * (2.0 * h * lp);
    return KerrRhs(dx, dp, r);
}

fn rk4_step_kerr(pos: vec3<f32>, p: vec3<f32>, e: f32, m: f32, a: f32, horizon_r: f32) -> StepResult {
    let k1 = kerr_hamilton_rhs(pos, p, e, m, a);
    let r = k1.r;
    let dt_max = select(1.5, 3.2, r > 18.0);
    let dt = clamp(0.078 * (r - 0.85 * horizon_r), 0.015, dt_max);
    let k2 = kerr_hamilton_rhs(pos + k1.dx * (0.5 * dt), p + k1.dp * (0.5 * dt), e, m, a);
    let k3 = kerr_hamilton_rhs(pos + k2.dx * (0.5 * dt), p + k2.dp * (0.5 * dt), e, m, a);
    let k4 = kerr_hamilton_rhs(pos + k3.dx * dt, p + k3.dp * dt, e, m, a);

    let next_pos = pos + (k1.dx + k2.dx * 2.0 + k3.dx * 2.0 + k4.dx) * (dt / 6.0);
    let next_p = p + (k1.dp + k2.dp * 2.0 + k3.dp * 2.0 + k4.dp) * (dt / 6.0);
    return StepResult(next_pos, next_p, r);
}

fn intersect_segment_sphere(p0: vec3<f32>, p1: vec3<f32>, center: vec3<f32>, radius: f32) -> f32 {
    let seg = p1 - p0;
    let len2 = dot(seg, seg);
    if (len2 < 1e-18) {
        return -1.0;
    }
    let oc = p0 - center;
    let b = dot(oc, seg);
    let c = dot(oc, oc) - radius * radius;
    let disc = b * b - len2 * c;
    if (disc < 0.0) {
        return -1.0;
    }
    let t = (-b - sqrt(disc)) / len2;
    if (t >= 0.0 && t <= 1.0) {
        return t;
    }
    return -1.0;
}

fn check_segment(
    prev_pos: vec3<f32>,
    next_pos: vec3<f32>,
    fallback_dir: vec3<f32>,
    state: ptr<function, TraceAccum>,
) -> bool {
    if ((params.dims.w & FLAG_PLANET_ENABLED) != 0u) {
        let t_pl = intersect_segment_sphere(prev_pos, next_pos, params.planet_pos_rad.xyz, params.planet_pos_rad.w);
        if (t_pl >= 0.0) {
            let hit_pos = mix(prev_pos, next_pos, t_pl);
            (*state).outcome = 1u;
            (*state).hit_pos = hit_pos;
            (*state).hit_normal = safe_normalize(hit_pos - params.planet_pos_rad.xyz);
            (*state).final_dir = safe_normalize(next_pos - prev_pos);
            return true;
        }
    }

    if ((prev_pos.y > 0.0 && next_pos.y <= 0.0) || (prev_pos.y < 0.0 && next_pos.y >= 0.0)) {
        let denom = prev_pos.y - next_pos.y;
        var t: f32 = 0.5;
        if (abs(denom) > 1e-12) {
            t = clamp(prev_pos.y / denom, 0.0, 1.0);
        }
        let hit_pos = mix(prev_pos, next_pos, t);
        let hit_r = sqrt(hit_pos.x * hit_pos.x + hit_pos.z * hit_pos.z);
        if (hit_r >= params.disk_params.x && hit_r <= params.disk_params.y) {
            let phi = atan2(hit_pos.z, hit_pos.x);
            let seg_dir = next_pos - prev_pos;
            var norm_dir: vec3<f32>;
            if (dot(seg_dir, seg_dir) > 1e-18) {
                norm_dir = safe_normalize(seg_dir);
            } else {
                norm_dir = safe_normalize(fallback_dir);
            }
            let sample_val = disk_sample(hit_pos, norm_dir, hit_r, phi);
            if (sample_val.w > 0.001) {
                let w = (*state).transmittance * sample_val.w;
                (*state).rgb += sample_val.xyz * w;
                (*state).transmittance *= (1.0 - sample_val.w);
            }
            if ((*state).transmittance < 0.02) {
                (*state).outcome = 0u;
                return true;
            }
        }
    }
    return false;
}

fn trace_sample(ray_dir: vec3<f32>) -> vec3<f32> {
    let flags = params.dims.w;
    let show_stars = (flags & FLAG_SHOW_STARS) != 0u;

    if ((flags & FLAG_EVAPORATED) != 0u) {
        var accum = vec3<f32>(0.0, 0.0, 0.0);
        if (show_stars) {
            accum = galactic_sky_sample(ray_dir);
        }
        let flash = params.to_center.w;
        if (flash > 0.01) {
            let cos_th = clamp(dot(ray_dir, params.to_center.xyz), -1.0, 1.0);
            let angle = acos(cos_th);
            let wave_r = clamp(max(3.8 - flash, 0.0) * 0.14, 0.0, 0.6);
            let ring = exp(-pow((angle - wave_r) * 18.0, 2.0));
            let core = pow(max(cos_th, 0.0), 24.0);
            let burst = flash * (0.15 + 1.4 * core + 1.6 * ring);
            accum += vec3<f32>(burst * 0.82, burst * 0.96, burst * 1.45);
        }
        return accum;
    }

    var state = TraceAccum(
        vec3<f32>(0.0, 0.0, 0.0),
        1.0,
        0u,
        vec3<f32>(0.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        ray_dir,
    );

    let origin = params.cam_pos.xyz;
    let escape_r = params.cam_pos.w;

    if ((flags & FLAG_KERR) == 0u) {
        // Schwarzschild geodesic integration
        var pos = origin;
        var vel = safe_normalize(ray_dir);
        let h_vec = cross(pos, vel);
        let h2 = dot(h_vec, h_vec);
        let r_s = params.cam_beta.w;
        let horizon_r = r_s * 1.02;
        var finished = false;

        for (var step: i32 = 0; step < 220; step = step + 1) {
            let r = length(pos);
            if (r <= horizon_r) {
                state.outcome = 0u;
                finished = true;
                break;
            }
            if (r > escape_r && dot(pos, vel) > 0.0) {
                state.outcome = 2u;
                state.final_dir = safe_normalize(vel);
                finished = true;
                break;
            }
            let dt_max = select(1.5, 3.2, r > 18.0);
            let dt = clamp(0.078 * (r - 0.85 * r_s), 0.015, dt_max);
            let prev_pos = pos;
            let res = rk4_step_schw(pos, vel, h2, dt);

            if (check_segment(prev_pos, res.pos, vel, &state)) {
                finished = true;
                break;
            }
            pos = res.pos;
            vel = res.mom;
        }
        if (!finished) {
            if (length(pos) <= params.bh_derived.w * 1.1) {
                state.outcome = 0u;
            } else {
                state.outcome = 2u;
                state.final_dir = safe_normalize(vel);
            }
        }
    } else {
        // Cartesian Kerr-Schild geodesic integration
        let m = params.bh_derived.x;
        let a = params.bh_derived.y * params.disk_params.w;
        let horizon_r = params.bh_derived.z * 1.03;

        var pos = origin;
        var p = safe_normalize(ray_dir);

        let kf0 = kerr_fields(pos, m, a);
        let lp0 = dot(kf0.l, p);
        let qa = 1.0 + 2.0 * kf0.h;
        let qb = -4.0 * kf0.h * lp0;
        let qc = 2.0 * kf0.h * lp0 * lp0 - dot(p, p);
        let disc = max(qb * qb - 4.0 * qa * qc, 0.0);
        let e = (-qb + sqrt(disc)) / (2.0 * qa);

        var finished = false;
        for (var step: i32 = 0; step < 220; step = step + 1) {
            let prev_pos = pos;
            let res = rk4_step_kerr(pos, p, e, m, a, horizon_r);
            if (res.r <= horizon_r) {
                state.outcome = 0u;
                finished = true;
                break;
            }
            if (res.r > escape_r && dot(pos, p) > 0.0) {
                state.outcome = 2u;
                state.final_dir = safe_normalize(p);
                finished = true;
                break;
            }
            if (check_segment(prev_pos, res.pos, p, &state)) {
                finished = true;
                break;
            }
            pos = res.pos;
            p = res.mom;
        }
        if (!finished) {
            if (length(pos) <= horizon_r * 1.4) {
                state.outcome = 0u;
            } else {
                state.outcome = 2u;
                state.final_dir = safe_normalize(p);
            }
        }
    }

    var accum = state.rgb;
    if (state.outcome == 0u) {
        accum += params.hawking_glow.xyz * state.transmittance;
    } else if (state.outcome == 1u) {
        accum += planet_shade(state.hit_pos, state.hit_normal, state.final_dir) * state.transmittance;
    } else if (show_stars && state.transmittance > 0.01) {
        accum += galactic_sky_sample(state.final_dir) * state.transmittance;
    }

    if (params.blueshift.w > 0.5) {
        accum *= params.blueshift.xyz;
    }
    return accum;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cols = params.dims.x;
    let v_height = params.dims.y;
    if (gid.x >= cols || gid.y >= v_height) {
        return;
    }

    let spp = max(params.extra.x, 1u);
    let cols_f = f32(cols);
    let vh_f = f32(v_height);
    let u_base = f32(gid.x);
    let v_base = f32(gid.y);
    let half_w = params.cam_forward.w;
    let half_h = params.cam_right.w;

    var total = vec3<f32>(0.0, 0.0, 0.0);

    for (var s: u32 = 0u; s < spp; s = s + 1u) {
        var ox: f32 = 0.5;
        var oy: f32 = 0.5;
        if (spp == 2u) {
            ox = select(0.25, 0.75, s == 1u);
            oy = select(0.25, 0.75, s == 1u);
        } else if (spp >= 4u) {
            ox = select(0.25, 0.75, (s & 1u) != 0u);
            oy = select(0.25, 0.75, (s & 2u) != 0u);
        }

        let nx = (2.0 * (u_base + ox) / cols_f) - 1.0;
        let ny = 1.0 - (2.0 * (v_base + oy) / vh_f);
        let raw_dir = safe_normalize(
            params.cam_forward.xyz
                + params.cam_right.xyz * (nx * half_w)
                + params.cam_up.xyz * (ny * half_h)
        );
        let ray_dir = aberrate_ray(raw_dir, params.cam_beta.xyz);
        total += trace_sample(ray_dir);
    }

    let avg = total / f32(spp);
    out_hdr[gid.y * cols + gid.x] = vec4<f32>(avg, 1.0);
}
