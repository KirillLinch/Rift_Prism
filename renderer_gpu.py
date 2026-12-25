# Rift Prism Engine
# Copyright (c) 2026 Yokai Nine-tailed fox
# Licensed under the MIT License. See LICENSE for details.

import math
import numpy as np

try:
    import moderngl
except ImportError:
    moderngl = None

from config import GRAPHICS_SETTINGS
from registry import BLOCKS
from lighting import compute_sky_and_light

_VERT_SHADER = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_FRAG_SHADER = """
#version 330 core
layout(location = 0) out vec4 out_color;
layout(location = 1) out float out_depth;

uniform sampler3D u_world3d;
uniform sampler2D u_atlas_top, u_atlas_side, u_mesh_atlas, u_tile_lut;
uniform ivec3 u_world_size;
uniform ivec2 u_view_size;
uniform vec3 u_eye, u_fwd, u_right, u_up, u_light;
uniform vec3 u_sun_dir, u_sky_horizon, u_sky_zenith;
uniform vec3 u_dir_light_col, u_ambient_col, u_bounce_col;
uniform float u_night_factor;
uniform float u_focal, u_max_dist, u_inv_layer_th, u_layer_th;
uniform int u_contours, u_flip_cv, u_draw_gpu_entities;
uniform int u_use_mipmap, u_use_fog, u_use_lod, u_cull_tiny;

uniform int u_num_cubes, u_num_projs, u_num_lights;
uniform vec4 u_cube_pos_yaw[48];
uniform vec4 u_cube_meta[48];
uniform vec4 u_cube_col[48];
uniform vec4 u_proj_pos[32];
uniform vec4 u_pt_pos[24];
uniform vec4 u_pt_col[24];
uniform vec4 u_tint;

vec2 atlas_uv(float tile, vec2 uv, float mip) {
    float tile_sz = 0.0625;
    vec2 base = vec2(mod(tile, 16.0), floor(tile / 16.0)) * tile_sz;
    float pad = (0.5 * exp2(clamp(mip, 0.0, 3.0))) / 512.0;
    vec2 inner = clamp(fract(uv), 0.0, 1.0) * (tile_sz - 2.0 * pad) + pad;
    return base + inner;
}

vec3 sample_atlas(sampler2D atlas, float tile, vec2 uv, float dist) {
    float mip = u_use_mipmap != 0 ? clamp(log2(max(1.0, dist * 0.14)), 0.0, 3.0) : 0.0;
    if (u_use_lod != 0 && dist > 28.0) {
        mip = min(3.0, mip + smoothstep(28.0, 56.0, dist) * 1.25);
    }
    return textureLod(atlas, atlas_uv(tile, uv, mip), mip).rgb;
}

vec3 eval_sky(vec3 ray) {
    float sky_t = clamp(ray.z * 0.5 + 0.5, 0.0, 1.0);
    vec3 sky = mix(u_sky_horizon, u_sky_zenith, sky_t);

    if (u_night_factor > 0.02 && ray.z > 0.0) {
        vec3 sp = floor(ray * 140.0);
        float h = fract(sin(dot(sp, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
        if (h > 0.992) {
            float star_b = smoothstep(0.0, 0.25, ray.z) * u_night_factor * ((h - 0.992) / 0.008);
            sky += vec3(0.85, 0.90, 1.0) * star_b * 0.95;
        }
    }

    float s_dot = dot(ray, u_sun_dir);
    if (u_sun_dir.z > -0.20) {
        float vis = smoothstep(-0.18, 0.05, u_sun_dir.z);
        float halo = pow(max(1e-4, s_dot), 28.0) * 0.45 * vis;
        float disc = smoothstep(0.9965, 0.9985, s_dot) * vis;
        sky += vec3(1.0, 0.72, 0.38) * halo + vec3(1.0, 0.95, 0.80) * disc * 1.4;
    }

    float m_dot = dot(ray, -u_sun_dir);
    if (-u_sun_dir.z > -0.15) {
        float m_vis = smoothstep(-0.14, 0.08, -u_sun_dir.z);
        float m_halo = pow(max(1e-4, m_dot), 48.0) * 0.22 * m_vis;
        float m_disc = smoothstep(0.9975, 0.9990, m_dot) * m_vis;
        sky += vec3(0.50, 0.65, 0.95) * m_halo + vec3(0.85, 0.92, 1.0) * m_disc * 1.1;
    }

    return clamp(sky, 0.0, 1.0);
}

vec3 compute_lighting(vec3 hp, vec3 n, vec3 albedo, float dmg, float dist_dim, bool is_emissive) {
    float ndotl = max(0.0, dot(n, u_light));
    vec3 sky_bounce = mix(u_bounce_col, u_sky_horizon * 0.30, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
    vec3 light_sum = u_ambient_col * 0.72 + sky_bounce * 0.32 + u_dir_light_col * (0.14 + ndotl * 0.62);

    vec3 pt_sum = vec3(0.0);
    for (int k = 0; k < 24; k++) {
        if (k >= u_num_lights) break;
        vec4 lp = u_pt_pos[k];
        vec3 to_l = lp.xyz - hp;
        float d2 = dot(to_l, to_l);
        float r2 = lp.w * lp.w;
        if (d2 < r2) {
            float d = sqrt(max(1e-4, d2));
            float att = clamp(1.0 - d / lp.w, 0.0, 1.0);
            att = att * att;
            float n_fac = clamp(0.28 + 0.72 * max(0.0, dot(n, to_l / d)), 0.28, 1.0);
            pt_sum += u_pt_col[k].rgb * (att * n_fac * 0.85);
        }
    }
    light_sum += pt_sum / (1.0 + pt_sum * 0.75);

    vec3 lit = albedo * light_sum * dist_dim * dmg;
    if (is_emissive) {
        lit = max(albedo * 0.95 * dmg, min(lit, albedo * 1.15 * dmg));
    }
    return clamp(lit, 0.0, 1.0);
}

vec4 intersect_box(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax, float t_max_v) {
    vec3 inv_rd = vec3(
        abs(rd.x) > 1e-7 ? 1.0 / rd.x : 1e9,
        abs(rd.y) > 1e-7 ? 1.0 / rd.y : 1e9,
        abs(rd.z) > 1e-7 ? 1.0 / rd.z : 1e9
    );
    vec3 t1 = (bmin - ro) * inv_rd;
    vec3 t2 = (bmax - ro) * inv_rd;
    vec3 tmn = min(t1, t2);
    vec3 tmx = max(t1, t2);
    float tn = max(tmn.x, max(tmn.y, tmn.z));
    float tx = min(tmx.x, min(tmx.y, tmx.z));
    if (tx < 0.0 || tn > tx || tn > t_max_v) return vec4(-1.0);
    if (tn < 0.0) return vec4(0.0, 0.0, 0.0, 1.0);
    if (tmn.x >= tmn.y && tmn.x >= tmn.z) return vec4(tn, rd.x > 0.0 ? -1.0 : 1.0, 0.0, 0.0);
    if (tmn.y >= tmn.z) return vec4(tn, 0.0, rd.y > 0.0 ? -1.0 : 1.0, 0.0);
    return vec4(tn, 0.0, 0.0, rd.z > 0.0 ? -1.0 : 1.0);
}

void main() {
    float cu = (gl_FragCoord.x - float(u_view_size.x) * 0.5) / u_focal;
    float cv = u_flip_cv != 0
        ? (gl_FragCoord.y - float(u_view_size.y) * 0.5) / u_focal
        : (float(u_view_size.y) * 0.5 - gl_FragCoord.y) / u_focal;
    vec3 ray = normalize(u_fwd + u_right * cu + u_up * cv);

    vec3 sky_bg = eval_sky(ray);
    vec3 best_col = sky_bg;
    float best_t = u_max_dist;

    vec3 eye = u_eye;
    float max_z_m = float(u_world_size.z) * u_layer_th;
    float t_enter = 0.0;
    bool skip_dda = false;

    if (eye.z >= max_z_m) {
        if (ray.z >= -1e-6) skip_dda = true;
        else t_enter = (max_z_m - 1e-4 - eye.z) / ray.z;
    } else if (eye.z < 0.0) {
        if (ray.z <= 1e-6) skip_dda = true;
        else t_enter = (1e-4 - eye.z) / ray.z;
    }

    if (!skip_dda && t_enter < u_max_dist) {
        vec3 p0 = eye + t_enter * ray;
        ivec3 g = ivec3(int(floor(p0.x)), int(floor(p0.y)), int(floor(p0.z * u_inv_layer_th)));
        ivec3 step_dir = ivec3(ray.x >= 0.0 ? 1 : -1, ray.y >= 0.0 ? 1 : -1, ray.z >= 0.0 ? 1 : -1);
        vec3 inv_d = vec3(
            1.0 / max(abs(ray.x), 1e-7),
            1.0 / max(abs(ray.y), 1e-7),
            u_layer_th / max(abs(ray.z), 1e-7)
        );
        vec3 t_max = vec3(
            t_enter + (ray.x >= 0.0 ? (float(g.x) + 1.0 - p0.x) * inv_d.x : (p0.x - float(g.x)) * inv_d.x),
            t_enter + (ray.y >= 0.0 ? (float(g.y) + 1.0 - p0.y) * inv_d.y : (p0.y - float(g.y)) * inv_d.y),
            t_enter + (abs(ray.z) > 1e-7
                ? (ray.z >= 0.0 ? (float(g.z + 1) * u_layer_th - p0.z) / ray.z : (p0.z - float(g.z) * u_layer_th) / (-ray.z))
                : 1e9)
        );

        int max_steps = int(u_max_dist * 2.5) + 24;
        int entered_axis = 2;
        int inside_fluid_bid = 0;
        vec3 accum_col = vec3(0.0);
        float transmittance = 1.0;
        float first_hit_t = -1.0;

        for (int step = 0; step < 340; step++) {
            if (step >= max_steps || t_enter >= u_max_dist) break;
            if (g.x < 0 || g.x >= u_world_size.x || g.y < 0 || g.y >= u_world_size.y || g.z < 0 || g.z >= u_world_size.z) break;

            vec4 cell = texelFetch(u_world3d, g, 0);
            int bid = int(cell.r * 255.0 + 0.5);
            float t_exit = min(t_max.x, min(t_max.y, t_max.z));

            if (bid != inside_fluid_bid) {
                inside_fluid_bid = 0;
            }

            if (bid > 0) {
                int st = int(cell.b * 255.0 + 0.5);
                vec4 meta_top = texelFetch(u_tile_lut, ivec2(bid, 0), 0);
                vec4 meta_side = texelFetch(u_tile_lut, ivec2(bid, 1), 0);
                int shape = int(meta_top.b * 255.0 + 0.5);
                bool is_emissive = meta_side.b > 0.5;
                bool is_fluid = meta_side.a > 0.5;
                float dmg = is_fluid ? 1.0 : (0.55 + 0.45 * clamp(cell.g, 0.25, 1.0));
                bool hit = false;
                float t_hit = t_enter;
                vec3 hit_n = vec3(0.0, 0.0, 1.0);

                if (is_fluid) {
                    if (step == 0 && t_enter <= 0.0) {
                        inside_fluid_bid = bid;
                    } else if (bid != inside_fluid_bid) {
                        bool above_same = false;
                        if (g.z + 1 < u_world_size.z) {
                            vec4 above_cell = texelFetch(u_world3d, ivec3(g.x, g.y, g.z + 1), 0);
                            above_same = (int(above_cell.r * 255.0 + 0.5) == bid);
                        }
                        if (above_same) {
                            hit = true;
                            hit_n = (entered_axis == 0) ? vec3(-float(step_dir.x), 0.0, 0.0)
                                  : ((entered_axis == 1) ? vec3(0.0, -float(step_dir.y), 0.0)
                                                         : vec3(0.0, 0.0, -float(step_dir.z)));
                        } else {
                            float max_lvl = max(1.0, floor(meta_side.r * 255.0 + 0.5));
                            float h_frac = mix(0.92, 0.24, clamp(float(st) / max_lvl, 0.0, 1.0));
                            vec3 ro = vec3(eye.x - float(g.x), eye.y - float(g.y), eye.z * u_inv_layer_th - float(g.z));
                            vec3 rd = vec3(ray.x, ray.y, ray.z * u_inv_layer_th);
                            vec4 res = intersect_box(ro, rd, vec3(0.0), vec3(1.0, 1.0, h_frac), t_exit + 1e-4);
                            if (res.x >= 0.0) {
                                hit = true;
                                t_hit = res.x;
                                hit_n = res.yzw;
                            }
                        }
                    }
                } else if (shape == 0) {
                    hit = true;
                    hit_n = (entered_axis == 0) ? vec3(-float(step_dir.x), 0.0, 0.0)
                          : ((entered_axis == 1) ? vec3(0.0, -float(step_dir.y), 0.0)
                                                 : vec3(0.0, 0.0, -float(step_dir.z)));
                } else {
                    vec3 ro = vec3(eye.x - float(g.x), eye.y - float(g.y), eye.z * u_inv_layer_th - float(g.z));
                    vec3 rd = vec3(ray.x, ray.y, ray.z * u_inv_layer_th);
                    if (shape == 1) {
                        vec3 bmin = vec3(0.0), bmax = vec3(1.0);
                        int s = st % 6;
                        if (s == 0) bmax.z = 0.5;
                        else if (s == 1) bmin.z = 0.5;
                        else if (s == 2) bmax.x = 0.5;
                        else if (s == 3) bmin.x = 0.5;
                        else if (s == 4) bmax.y = 0.5;
                        else bmin.y = 0.5;
                        vec4 res = intersect_box(ro, rd, bmin, bmax, t_exit + 1e-4);
                        if (res.x >= 0.0) {
                            hit = true;
                            t_hit = res.x;
                            hit_n = res.yzw;
                        }
                    } else if (shape == 3) {
                        float hw = clamp(0.18 + float(st % 6) * 0.06, 0.18, 0.50);
                        vec4 res = intersect_box(ro, rd, vec3(0.5 - hw, 0.5 - hw, 0.0), vec3(0.5 + hw, 0.5 + hw, 1.0), t_exit + 1e-4);
                        if (res.x >= 0.0) { hit = true; t_hit = res.x; hit_n = res.yzw; }
                    } else if (shape == 4) {
                        float best_lt = t_exit + 1e-4;
                        vec4 r0 = intersect_box(ro, rd, vec3(0.42, 0.42, 0.0), vec3(0.58, 0.58, 0.36), best_lt);
                        if (r0.x >= 0.0 && r0.x < best_lt) { hit = true; best_lt = r0.x; t_hit = r0.x; hit_n = r0.yzw; }
                        vec4 r1 = intersect_box(ro, rd, vec3(0.26, 0.26, 0.32), vec3(0.74, 0.74, 0.66), best_lt);
                        if (r1.x >= 0.0 && r1.x < best_lt) { hit = true; best_lt = r1.x; t_hit = r1.x; hit_n = r1.yzw; }
                        vec4 r2 = intersect_box(ro, rd, vec3(0.36, 0.36, 0.64), vec3(0.64, 0.64, 0.88), best_lt);
                        if (r2.x >= 0.0 && r2.x < best_lt) { hit = true; best_lt = r2.x; t_hit = r2.x; hit_n = r2.yzw; }
                    } else if (shape == 5) {
                        float best_lt = t_exit + 1e-4;
                        vec4 r0 = intersect_box(ro, rd, vec3(0.10, 0.10, 0.0), vec3(0.90, 0.90, 0.38), best_lt);
                        if (r0.x >= 0.0 && r0.x < best_lt) { hit = true; best_lt = r0.x; t_hit = r0.x; hit_n = r0.yzw; }
                        vec4 r1 = intersect_box(ro, rd, vec3(0.20, 0.20, 0.34), vec3(0.80, 0.80, 0.58), best_lt);
                        if (r1.x >= 0.0 && r1.x < best_lt) { hit = true; best_lt = r1.x; t_hit = r1.x; hit_n = r1.yzw; }
                    } else {
                        int d = st % 4;
                        bool ud = (st % 8) >= 4;
                        float best_lt = 1e9;
                        for (int k = 0; k < 4; k++) {
                            float s0 = float(k) * 0.25;
                            float s1 = float(k + 1) * 0.25;
                            vec3 bmin = vec3(0.0), bmax = vec3(1.0);
                            if (d == 0)      { bmin.x = s0; bmax.x = s1; }
                            else if (d == 1) { bmin.x = 1.0 - s1; bmax.x = 1.0 - s0; }
                            else if (d == 2) { bmin.y = s0; bmax.y = s1; }
                            else             { bmin.y = 1.0 - s1; bmax.y = 1.0 - s0; }
                            if (ud) { bmin.z = 1.0 - s1; bmax.z = 1.0; }
                            else    { bmin.z = 0.0;      bmax.z = s1;  }
                            vec4 res = intersect_box(ro, rd, bmin, bmax, min(best_lt, t_exit + 1e-4));
                            if (res.x >= 0.0 && res.x < best_lt) {
                                hit = true;
                                best_lt = res.x;
                                t_hit = res.x;
                                hit_n = res.yzw;
                            }
                        }
                    }
                }

                if (hit) {
                    vec3 hp = eye + t_hit * ray;
                    float dist_dim = u_use_fog != 0 ? 1.0 : clamp(1.0 - t_hit / u_max_dist * 0.55, 0.45, 1.0);
                    vec3 hit_rgb;
                    if (abs(hit_n.z) > 0.5) {
                        vec2 uv_t = fract(hp.xy);
                        float tile = floor(meta_top.r * 255.0 + 0.5);
                        float under_dim = (hit_n.z < 0.0) ? 0.78 : 1.0;
                        vec3 tex_c = sample_atlas(u_atlas_top, tile, uv_t, t_hit);
                        float h_boost = is_fluid ? 1.0 : (0.94 + min(hp.z, 12.0) * 0.008);
                        hit_rgb = compute_lighting(hp, hit_n, tex_c, dmg * under_dim * h_boost, dist_dim, is_emissive);
                        if (!is_fluid && u_contours != 0 && t_hit < 24.0) {
                            float edge = min(min(uv_t.x, 1.0 - uv_t.x), min(uv_t.y, 1.0 - uv_t.y));
                            if (edge < 0.025) {
                                float cf = 1.0 - smoothstep(10.0, 24.0, t_hit);
                                hit_rgb *= mix(1.0, 0.94, cf);
                            }
                        }
                    } else {
                        float u_f = fract(abs(hit_n.x) > 0.5 ? hp.y : hp.x);
                        float v_f = fract(hp.z * u_inv_layer_th);
                        float tile = floor(meta_side.g * 255.0 + 0.5);
                        vec3 tex_c = sample_atlas(u_atlas_side, tile, vec2(u_f, v_f), t_hit);
                        hit_rgb = compute_lighting(hp, hit_n, tex_c, dmg, dist_dim, is_emissive);
                        if (!is_fluid && u_contours != 0 && t_hit < 24.0) {
                            bool on_edge = (shape < 3) && (v_f < 0.028 || v_f > 0.972 || (shape != 0 && (u_f < 0.028 || u_f > 0.972)));
                            if (on_edge) {
                                float cf = 1.0 - smoothstep(10.0, 24.0, t_hit);
                                hit_rgb *= mix(1.0, 0.92, cf);
                            }
                        }
                    }

                    if (is_fluid) {
                        inside_fluid_bid = bid;
                        float alpha = clamp(meta_top.a > 0.01 ? meta_top.a : 0.72, 0.15, 0.98);
                        accum_col += clamp(hit_rgb, 0.0, 1.0) * (alpha * transmittance);
                        transmittance *= (1.0 - alpha);
                        if (first_hit_t < 0.0) first_hit_t = t_hit;
                        if (transmittance < 0.05) {
                            best_col = accum_col;
                            best_t = first_hit_t;
                            transmittance = 0.0;
                            break;
                        }
                    } else {
                        best_col = clamp(hit_rgb, 0.0, 1.0);
                        best_t = (first_hit_t >= 0.0) ? first_hit_t : t_hit;
                        break;
                    }
                }
            }

            if (t_max.x <= t_max.y && t_max.x <= t_max.z) {
                t_enter = t_max.x; t_max.x += inv_d.x; g.x += step_dir.x; entered_axis = 0;
            } else if (t_max.y <= t_max.z) {
                t_enter = t_max.y; t_max.y += inv_d.y; g.y += step_dir.y; entered_axis = 1;
            } else {
                t_enter = t_max.z; t_max.z += inv_d.z; g.z += step_dir.z; entered_axis = 2;
            }
        }

        if (transmittance > 0.0 && transmittance < 1.0) {
            best_col = clamp(accum_col + best_col * transmittance, 0.0, 1.0);
            if (first_hit_t >= 0.0) best_t = first_hit_t;
        }
    }

    if (u_draw_gpu_entities != 0) {
        for (int i = 0; i < 48; i++) {
            if (i >= u_num_cubes) break;
            vec4 cp = u_cube_pos_yaw[i];
            vec4 cm = u_cube_meta[i];
            if (u_cull_tiny != 0 && cm.z < 0.5 && length(eye - cp.xyz) > 22.0) continue;
            float cf = cos(cp.w), sf = sin(cp.w);
            vec3 ow = eye - cp.xyz;
            vec3 ox = vec3(ow.x * cf + ow.y * sf, -ow.x * sf + ow.y * cf, ow.z);
            vec3 dl = vec3(ray.x * cf + ray.y * sf, -ray.x * sf + ray.y * cf, ray.z);
            vec3 safe_dl = vec3(abs(dl.x) > 1e-6 ? dl.x : 1e-6, abs(dl.y) > 1e-6 ? dl.y : 1e-6, abs(dl.z) > 1e-6 ? dl.z : 1e-6);
            vec3 inv_l = 1.0 / safe_dl;
            vec3 hsz = vec3(cm.x, cm.x, cm.y);
            vec3 t1 = (-hsz - ox) * inv_l;
            vec3 t2 = (hsz - ox) * inv_l;
            vec3 tmn = min(t1, t2);
            vec3 tmx = max(t1, t2);
            float te = max(max(tmn.x, tmn.y), tmn.z);
            float tx = min(min(tmx.x, tmx.y), tmx.z);
            if (tx > te && te > 0.2 && te < best_t) {
                best_t = te;
                bool is_z = (tmn.z >= tmn.x) && (tmn.z >= tmn.y);
                bool is_x = (!is_z) && (tmn.x >= tmn.y);
                bool is_y = (!is_z) && (!is_x);
                vec3 ln = vec3(is_x ? (dl.x > 0.0 ? -1.0 : 1.0) : 0.0, is_y ? (dl.y > 0.0 ? -1.0 : 1.0) : 0.0, is_z ? (dl.z > 0.0 ? -1.0 : 1.0) : 0.0);
                vec3 wn = vec3(ln.x * cf - ln.y * sf, ln.x * sf + ln.y * cf, ln.z);
                vec3 hp = ox + te * dl;
                vec3 wp = eye + te * ray;
                vec3 albedo;
                if (cm.w > -0.5) {
                    vec2 muv;
                    if (is_z) muv = vec2(hp.x / (2.0 * cm.x) + 0.5, hp.y / (2.0 * cm.x) + 0.5);
                    else if (is_x) muv = vec2(hp.y / (2.0 * cm.x) + 0.5, hp.z / (2.0 * cm.y) + 0.5);
                    else muv = vec2(hp.x / (2.0 * cm.x) + 0.5, hp.z / (2.0 * cm.y) + 0.5);
                    albedo = textureLod(u_mesh_atlas, atlas_uv(cm.w, muv, 0.0), 0.0).rgb;
                } else {
                    albedo = u_cube_col[i].rgb;
                }
                vec3 col = compute_lighting(wp, wn, albedo, 1.0, 1.0, false);
                float b = min(0.045, cm.x * 0.16);
                if (((abs(hp.x) > cm.x - b) && !is_x) || ((abs(hp.y) > cm.x - b) && !is_y) || ((abs(hp.z) > cm.y - b) && !is_z)) col *= 0.68;
                if (cm.z > 0.5 && is_x && ln.x > 0.0 && hp.z > 0.0 && hp.z < cm.y * 0.5 && abs(hp.y) < cm.x * 0.7) col = vec3(35.0, 90.0, 150.0) / 255.0;
                best_col = clamp(col, 0.0, 1.0);
            }
        }

        for (int j = 0; j < 32; j++) {
            if (j >= u_num_projs) break;
            vec4 pr = u_proj_pos[j];
            if (u_cull_tiny != 0 && length(eye - pr.xyz) > 28.0) continue;
            vec3 oc = eye - pr.xyz;
            float b = dot(oc, ray);
            float c = dot(oc, oc) - pr.w * pr.w;
            float disc = b * b - c;
            if (disc > 0.0) {
                float ts = -b - sqrt(disc);
                if (ts > 0.2 && ts < best_t) {
                    best_t = ts;
                    best_col = vec3(1.0, 0.52, 0.28);
                }
            }
        }
    }

    if (u_use_fog != 0 && best_t < u_max_dist) {
        float fog_f = smoothstep(u_max_dist * 0.42, u_max_dist, best_t);
        best_col = mix(best_col, sky_bg, fog_f);
    }

    if (u_tint.a > 0.001) {
        best_col = mix(best_col, u_tint.rgb, u_tint.a);
    }
    out_color = vec4(best_col, 1.0);
    out_depth = best_t;
}
"""

_BLIT_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 out_color;
uniform sampler2D u_tex;
uniform int u_flip_y;
void main() {
    vec2 uv = u_flip_y != 0 ? vec2(v_uv.x, 1.0 - v_uv.y) : v_uv;
    out_color = texture(u_tex, uv);
}
"""

ATLAS_SIZE = 512
_SHAPE_CODE = {"full": 0, "slab": 1, "stairs": 2, "trunk": 3, "sapling": 4, "bush": 5}


def _set_u(prog, name, val):
    if name in prog:
        prog[name].value = val


class GPURenderer:
    def __init__(self, world, ctx=None):
        if moderngl is None:
            raise RuntimeError("moderngl не установлен")
        self.owns_ctx = (ctx is None)
        if ctx is None:
            last_err = None
            for kwargs in ({}, {"require": 330}, {"backend": "egl"}):
                try:
                    ctx = moderngl.create_standalone_context(**kwargs)
                    break
                except Exception as exc:
                    last_err = exc
            if ctx is None:
                raise last_err
        self.ctx = ctx

        self.renderer_name = self.ctx.info.get("GL_RENDERER", "OpenGL GPU")
        self.prog = self.ctx.program(vertex_shader=_VERT_SHADER, fragment_shader=_FRAG_SHADER)
        self.blit_prog = self.ctx.program(vertex_shader=_VERT_SHADER, fragment_shader=_BLIT_FRAG)

        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.vbo = self.ctx.buffer(quad.tobytes())
        self.vao = self.ctx.vertex_array(self.prog, [(self.vbo, "2f", "in_pos")])
        self.blit_vao = self.ctx.vertex_array(self.blit_prog, [(self.vbo, "2f", "in_pos")])

        dummy = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 3), dtype=np.uint8)
        self.atlas_top = self.ctx.texture((ATLAS_SIZE, ATLAS_SIZE), 3, dummy.tobytes(), alignment=1, dtype="f1")
        self.atlas_side = self.ctx.texture((ATLAS_SIZE, ATLAS_SIZE), 3, dummy.tobytes(), alignment=1, dtype="f1")
        self.mesh_atlas = self.ctx.texture((ATLAS_SIZE, ATLAS_SIZE), 3, dummy.tobytes(), alignment=1, dtype="f1")
        for tex in (self.atlas_top, self.atlas_side, self.mesh_atlas):
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.NEAREST)
            tex.repeat_x = tex.repeat_y = False

        self.tile_lut = self.ctx.texture((256, 2), 4, alignment=1, dtype="f1")
        self.tile_lut.filter = (moderngl.NEAREST, moderngl.NEAREST)

        self.world_tex = self.ctx.texture3d((world.w, world.h, world.MAX_Z), 4, alignment=1, dtype="f1")
        self.world_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.world_tex.repeat_x = self.world_tex.repeat_y = self.world_tex.repeat_z = False

        self.fbo = None
        self.scene_tex = None
        self.dep_tex = None
        self.fbo_size = (0, 0)

        self._cube_pos_buf = np.zeros((48, 4), dtype=np.float32)
        self._cube_meta_buf = np.zeros((48, 4), dtype=np.float32)
        self._cube_col_buf = np.zeros((48, 4), dtype=np.float32)
        self._proj_buf = np.zeros((32, 4), dtype=np.float32)
        self._pt_pos_buf = np.zeros((24, 4), dtype=np.float32)
        self._pt_col_buf = np.zeros((24, 4), dtype=np.float32)
        self._rgba_buf = np.empty((world.MAX_Z, world.h, world.w, 4), dtype=np.uint8)
        self._hp_tmp = np.empty((world.MAX_Z, world.h, world.w), dtype=np.float32)

        self._tex_version = -1
        self.sync_world(world)
        self._ensure_fbo(GRAPHICS_SETTINGS["view_w"], GRAPHICS_SETTINGS["view_h"])

    def _upload_textures(self, tl):
        for tex, data in (
            (self.atlas_top, tl.top_atlas),
            (self.atlas_side, tl.side_atlas),
            (self.mesh_atlas, tl.mesh_atlas),
        ):
            tex.write(data.tobytes())
            try:
                tex.build_mipmaps(max_level=3)
            except TypeError:
                tex.build_mipmaps()
        lut = np.zeros((2, 256, 4), dtype=np.uint8)
        for bid, t in tl.block_top_tile.items():
            if 0 <= bid < 256:
                lut[0, bid, 0] = min(255, int(t))
        for bid, t in tl.block_side_tile.items():
            if 0 <= bid < 256:
                lut[1, bid, 1] = min(255, int(t))
        for bid, b in BLOCKS.items():
            if 0 <= bid < 256:
                lut[0, bid, 2] = _SHAPE_CODE.get(b.shape, 0)
                lut[0, bid, 3] = int(round(max(0.0, min(1.0, getattr(b, "opacity", 1.0))) * 255.0))
                lut[1, bid, 0] = min(255, max(1, int(b.max_states) - 1))
                lut[1, bid, 2] = 255 if b.emit_radius > 0.0 else 0
                lut[1, bid, 3] = 255 if getattr(b, "is_fluid", False) else 0
        self.tile_lut.write(lut.tobytes())

    def _ensure_fbo(self, vw, vh):
        if self.fbo_size != (vw, vh):
            if self.fbo is not None:
                self.fbo.release()
                self.scene_tex.release()
                self.dep_tex.release()
            self.scene_tex = self.ctx.texture((vw, vh), 4, alignment=1, dtype="f1")
            self.scene_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.dep_tex = self.ctx.texture((vw, vh), 1, alignment=1, dtype="f4")
            self.fbo = self.ctx.framebuffer(color_attachments=[self.scene_tex, self.dep_tex])
            self.fbo_size = (vw, vh)

    def sync_world(self, world):
        if getattr(world, "lut_dirty", False):
            world.lut_dirty = False

        tl = getattr(world, "tex_lib", None)
        if tl is not None and getattr(tl, "version", 0) != self._tex_version:
            self._upload_textures(tl)
            self._tex_version = tl.version

        if world.gpu_dirty:
            shape3d = (world.MAX_Z, world.h, world.w)
            if self._hp_tmp.shape != shape3d:
                self._hp_tmp = np.empty(shape3d, dtype=np.float32)
                self._rgba_buf = np.empty((*shape3d, 4), dtype=np.uint8)
            buf = self._rgba_buf
            buf[:, :, :, 0] = world.block_ids
            np.maximum(0.1, world.max_hp, out=self._hp_tmp)
            np.divide(world.hp, self._hp_tmp, out=self._hp_tmp)
            np.clip(self._hp_tmp, 0.0, 1.0, out=self._hp_tmp)
            self._hp_tmp *= 255.0
            self._hp_tmp += 0.5
            buf[:, :, :, 1] = self._hp_tmp.astype(np.uint8)
            buf[:, :, :, 2] = world.block_states
            buf[:, :, :, 3] = 255
            self.world_tex.write(buf)

            world.gpu_dirty = False
            world.dirty_voxels.clear()
        elif world.dirty_voxels:
            for lx, ly, gz in set(world.dirty_voxels):
                if 0 <= lx < world.w and 0 <= ly < world.h and 0 <= gz < world.MAX_Z:
                    bid = int(world.block_ids[gz, ly, lx])
                    hp_r = min(1.0, max(0.0, float(world.hp[gz, ly, lx]) / max(0.1, float(world.max_hp[gz, ly, lx]))))
                    hp_u8 = int(hp_r * 255.0 + 0.5)
                    st = int(world.block_states[gz, ly, lx])
                    self.world_tex.write(bytes((bid, hp_u8, st, 255)), viewport=(int(lx), int(ly), int(gz), 1, 1, 1))
            world.dirty_voxels.clear()

    def _set_uniforms(self, world, eye_local, fwd, right, up, focal, vw, vh, max_dist, contours, light, flip_cv, engine_for_entities=None, sky_state=None, point_lights=None, tint=None):
        self.world_tex.use(0)
        self.atlas_top.use(1)
        self.atlas_side.use(2)
        self.mesh_atlas.use(3)
        self.tile_lut.use(4)

        p = self.prog
        _set_u(p, "u_world3d", 0)
        _set_u(p, "u_atlas_top", 1)
        _set_u(p, "u_atlas_side", 2)
        _set_u(p, "u_mesh_atlas", 3)
        _set_u(p, "u_tile_lut", 4)

        _set_u(p, "u_world_size", (world.w, world.h, world.MAX_Z))
        _set_u(p, "u_view_size", (vw, vh))
        _set_u(p, "u_eye", tuple(map(float, eye_local)))
        _set_u(p, "u_fwd", tuple(map(float, fwd)))
        _set_u(p, "u_right", tuple(map(float, right)))
        _set_u(p, "u_up", tuple(map(float, up)))
        _set_u(p, "u_focal", float(focal))
        _set_u(p, "u_max_dist", float(max_dist))
        _set_u(p, "u_inv_layer_th", 1.0 / world.layer_thickness)
        _set_u(p, "u_layer_th", world.layer_thickness)
        _set_u(p, "u_contours", 1 if contours else 0)
        _set_u(p, "u_flip_cv", 1 if flip_cv else 0)
        _set_u(p, "u_use_mipmap", 1 if GRAPHICS_SETTINGS["mipmaps"] else 0)
        _set_u(p, "u_use_fog", 1 if GRAPHICS_SETTINGS["fog"] else 0)
        _set_u(p, "u_use_lod", 1 if GRAPHICS_SETTINGS["lod_far"] else 0)
        _set_u(p, "u_cull_tiny", 1 if GRAPHICS_SETTINGS["cull_tiny"] else 0)

        sky = sky_state if sky_state is not None else (engine_for_entities.get_sky_state() if engine_for_entities is not None else compute_sky_and_light(12.0))
        _set_u(p, "u_light", tuple(map(float, sky["light_dir"])))
        _set_u(p, "u_sun_dir", tuple(map(float, sky["sun_dir"])))
        _set_u(p, "u_sky_horizon", tuple(map(float, sky["sky_horizon"])))
        _set_u(p, "u_sky_zenith", tuple(map(float, sky["sky_zenith"])))
        _set_u(p, "u_dir_light_col", tuple(map(float, sky["dir_light_col"])))
        _set_u(p, "u_ambient_col", tuple(map(float, sky["ambient_col"])))
        _set_u(p, "u_bounce_col", tuple(map(float, sky["bounce_col"])))
        _set_u(p, "u_night_factor", float(sky["night_factor"]))
        if tint is not None:
            _set_u(p, "u_tint", tuple(float(v) for v in tint))
        elif engine_for_entities is not None and hasattr(engine_for_entities, "get_screen_tint"):
            _set_u(p, "u_tint", tuple(float(v) for v in engine_for_entities.get_screen_tint()))
        else:
            _set_u(p, "u_tint", (0.0, 0.0, 0.0, 0.0))

        if engine_for_entities is not None:
            e = engine_for_entities
            _set_u(p, "u_draw_gpu_entities", 1)

            cubes, projs = e.get_gpu_render_data()
            nc = min(48, len(cubes))
            for i in range(nc):
                self._cube_pos_buf[i] = cubes[i][0]
                self._cube_meta_buf[i] = cubes[i][1]
                self._cube_col_buf[i] = cubes[i][2]
            np_cnt = min(32, len(projs))
            for j in range(np_cnt):
                self._proj_buf[j] = projs[j]

            _set_u(p, "u_num_cubes", nc)
            _set_u(p, "u_num_projs", np_cnt)
            if nc > 0:
                if "u_cube_pos_yaw" in p: p["u_cube_pos_yaw"].write(self._cube_pos_buf.tobytes())
                if "u_cube_meta" in p: p["u_cube_meta"].write(self._cube_meta_buf.tobytes())
                if "u_cube_col" in p: p["u_cube_col"].write(self._cube_col_buf.tobytes())
            if np_cnt > 0 and "u_proj_pos" in p:
                p["u_proj_pos"].write(self._proj_buf.tobytes())

        else:
            _set_u(p, "u_draw_gpu_entities", 0)
            _set_u(p, "u_num_cubes", 0)
            _set_u(p, "u_num_projs", 0)

        if point_lights is not None:
            pt_pos, pt_col = point_lights
        elif engine_for_entities is not None:
            pt_pos, pt_col = engine_for_entities.get_point_lights()
        else:
            pt_pos, pt_col = (), ()
        nl = min(24, len(pt_pos))
        for k in range(nl):
            self._pt_pos_buf[k] = pt_pos[k]
            self._pt_col_buf[k] = pt_col[k]
        _set_u(p, "u_num_lights", nl)
        if nl > 0:
            if "u_pt_pos" in p: p["u_pt_pos"].write(self._pt_pos_buf.tobytes())
            if "u_pt_col" in p: p["u_pt_col"].write(self._pt_col_buf.tobytes())

    def render_to_screen(self, engine, vw, vh, cw, ch, max_dist, contours, fov_deg, hud_tex=None):
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, cw, ch)
        if not engine.map_open:
            self._ensure_fbo(vw, vh)
            self.sync_world(engine.world)

            focal = (vw * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
            ex, ey, ez = engine.get_camera()
            ex_l, ey_l = ex - engine.world.origin_x, ey - engine.world.origin_y
            if abs(ex_l - round(ex_l)) < 1e-4: ex_l += 1e-4
            if abs(ey_l - round(ey_l)) < 1e-4: ey_l += 1e-4
            fwd, right, up = engine.get_basis()

            self.fbo.use()
            self.ctx.disable(moderngl.BLEND)
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.ctx.disable(moderngl.CULL_FACE)
            self.ctx.viewport = (0, 0, vw, vh)
            self._set_uniforms(engine.world, (ex_l, ey_l, ez), fwd, right, up, focal, vw, vh, max_dist, contours, engine.light, flip_cv=True, engine_for_entities=engine)
            self.vao.render(moderngl.TRIANGLE_STRIP)

            self.ctx.screen.use()
            self.ctx.viewport = (0, 0, cw, ch)
            self.scene_tex.use(0)
            self.blit_prog["u_tex"].value = 0
            self.blit_prog["u_flip_y"].value = 0
            self.blit_vao.render(moderngl.TRIANGLE_STRIP)
        else:
            self.ctx.disable(moderngl.BLEND)
            self.ctx.clear(0.05, 0.06, 0.09, 1.0)

        if hud_tex is not None:
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            hud_tex.use(0)
            self.blit_prog["u_tex"].value = 0
            self.blit_prog["u_flip_y"].value = 1
            self.blit_vao.render(moderngl.TRIANGLE_STRIP)
            self.ctx.disable(moderngl.BLEND)

    def render(self, world, eye_local, fwd, right, up, focal, vw, vh, max_dist, contours, light, sky_state=None, point_lights=None, tint=None):
        self._ensure_fbo(vw, vh)
        self.sync_world(world)
        self.fbo.use()
        self.ctx.disable(moderngl.BLEND)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.viewport = (0, 0, vw, vh)
        self._set_uniforms(world, eye_local, fwd, right, up, focal, vw, vh, max_dist, contours, light, flip_cv=False, engine_for_entities=None, sky_state=sky_state, point_lights=point_lights, tint=tint)
        self.vao.render(moderngl.TRIANGLE_STRIP)
        raw_rgba = self.fbo.read(components=4, attachment=0, alignment=1, dtype="f1")
        raw_dep = self.fbo.read(components=1, attachment=1, alignment=1, dtype="f4")
        return np.frombuffer(raw_rgba, dtype=np.uint8).reshape(vh, vw, 4)[:, :, :3].copy(), np.frombuffer(raw_dep, dtype=np.float32).copy()

    def release(self):
        try:
            if self.fbo is not None:
                self.fbo.release()
                self.scene_tex.release()
                self.dep_tex.release()
            objs = [self.world_tex, self.atlas_top, self.atlas_side,
                    self.mesh_atlas, self.tile_lut,
                    self.vao, self.blit_vao, self.vbo, self.prog, self.blit_prog]
            if self.owns_ctx:
                objs.append(self.ctx)
            for obj in objs:
                obj.release()
        except Exception:
            pass