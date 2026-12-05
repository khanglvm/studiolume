#!/usr/bin/env python3
"""
StudioLume GPU Studio HDRI Synthesizer (PyTorch CUDA / CPU fallback).
Physically synthesizes 24 art-directed 32-bit Radiance (.hdr) studio product-shot
lighting domes in 1K (1024x512), 2K (2048x1024), and 4K (4096x2048), plus
ACES-filmic tonemapped equirectangular previews and 3-sphere PBR reference cards
(mirror chrome, brushed titanium, and satin dielectric).

License: MIT (generator script); commercial HDRI vault packs licensed separately.
"""

import json
import math
import os
import struct
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[StudioLume] Running on device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)


def write_radiance_hdr(path: Path, rgb: np.ndarray) -> None:
    """Write float32 HxWx3 linear RGB array as standard Radiance 32-bit RGBE (.hdr)."""
    h, w, c = rgb.shape
    assert c == 3
    img = np.clip(rgb.astype(np.float32), 0.0, 1e6)
    max_c = np.max(img, axis=2)
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    mask = max_c > 1e-32
    mant, exp = np.frexp(max_c[mask])
    scale = (mant * 256.0) / max_c[mask]
    rgbe[mask, 0] = np.clip(img[mask, 0] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 1] = np.clip(img[mask, 1] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 2] = np.clip(img[mask, 2] * scale, 0, 255).astype(np.uint8)
    rgbe[mask, 3] = np.clip(exp + 128, 0, 255).astype(np.uint8)

    # Use standard uncompressed RGBE scanlines (100% compatible with Three.js RGBELoader, Blender, Unreal, ImageMagick)
    header = (
        f"#?RADIANCE\n"
        f"# StudioLume Physically-Synthesized Studio HDRI\n"
        f"FORMAT=32-bit_rle_rgbe\n"
        f"EXPOSURE=1.0\n\n"
        f"-Y {h} +X {w}\n"
    ).encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(rgbe.tobytes())


def aces_tonemap(linear_rgb: torch.Tensor, exposure: float = 1.0) -> np.ndarray:
    x = torch.clamp(linear_rgb * exposure, min=0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = torch.clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    srgb = torch.pow(mapped, 1.0 / 2.2)
    return (srgb.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def direction_grid(w: int, h: int) -> torch.Tensor:
    """Return HxWx3 unit direction vectors for equirectangular projection (Y-up)."""
    u = (torch.arange(w, device=DEVICE, dtype=torch.float32) + 0.5) / w
    v = (torch.arange(h, device=DEVICE, dtype=torch.float32) + 0.5) / h
    phi = (u - 0.5) * (2.0 * math.pi)          # azimuth [-pi, pi]
    theta = v * math.pi                        # polar [0 (zenith), pi (nadir)]
    sin_t = torch.sin(theta)[:, None]
    cos_t = torch.cos(theta)[:, None]
    x = sin_t * torch.cos(phi)[None, :]
    y = cos_t.expand(h, w)
    z = sin_t * torch.sin(phi)[None, :]
    return torch.stack([x, y, z], dim=-1)      # [H, W, 3]


def _basis_from_az_el(az_deg: float, el_deg: float):
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    center = torch.tensor([
        math.cos(el) * math.cos(az),
        math.sin(el),
        math.cos(el) * math.sin(az),
    ], device=DEVICE, dtype=torch.float32)
    up = torch.tensor([0.0, 1.0, 0.0], device=DEVICE, dtype=torch.float32)
    if abs(center[1].item()) > 0.96:
        up = torch.tensor([0.0, 0.0, 1.0], device=DEVICE, dtype=torch.float32)
    right = torch.cross(up, center, dim=0)
    right = right / (torch.norm(right) + 1e-8)
    tangent_up = torch.cross(center, right, dim=0)
    tangent_up = tangent_up / (torch.norm(tangent_up) + 1e-8)
    return center, right, tangent_up


def add_softbox(img: torch.Tensor, dirs: torch.Tensor, az: float, el: float,
                width_deg: float, height_deg: float, color, intensity: float,
                edge_soft: float = 0.14, roll_deg: float = 0.0, shape: str = "rect",
                gradient_y: float = 0.0, grid_stripes: int = 0) -> None:
    """Project a physically feathered 3D studio softbox, parabolic disc, or ring onto the HDR dome."""
    center, right, tup = _basis_from_az_el(az, el)
    if roll_deg != 0.0:
        rr = math.radians(roll_deg)
        c, s = math.cos(rr), math.sin(rr)
        right, tup = c * right + s * tup, -s * right + c * tup

    denom = torch.sum(dirs * center, dim=-1)
    front = denom > 0.08
    safe_denom = torch.where(front, denom, torch.ones_like(denom))
    # Gnomonic projection onto the tangent plane of the softbox
    px = torch.sum(dirs * right, dim=-1) / safe_denom
    py = torch.sum(dirs * tup, dim=-1) / safe_denom

    hw = math.tan(math.radians(width_deg * 0.5))
    hh = math.tan(math.radians(height_deg * 0.5))
    nx = px / max(hw, 1e-4)
    ny = py / max(hh, 1e-4)

    if shape == "disc":
        dist = torch.sqrt(nx * nx + ny * ny)
        mask = torch.clamp((1.0 - dist) / max(edge_soft, 1e-3), 0.0, 1.0)
        mask = mask * mask * (3.0 - 2.0 * mask)
        hotspot = 0.72 + 0.28 * torch.exp(-1.4 * dist * dist)
    elif shape == "ring":
        dist = torch.sqrt(nx * nx + ny * ny)
        band = torch.abs(dist - 0.82)
        mask = torch.clamp((0.20 - band) / max(edge_soft, 1e-3), 0.0, 1.0)
        mask = mask * mask * (3.0 - 2.0 * mask)
        hotspot = 1.0
    else:
        # Rounded studio softbox rectangle with realistic center diffuser falloff
        dx = torch.clamp(torch.abs(nx) - 0.86, min=0.0)
        dy = torch.clamp(torch.abs(ny) - 0.86, min=0.0)
        rdist = torch.sqrt(dx * dx + dy * dy) - 0.14
        mask = torch.clamp(-rdist / max(edge_soft, 1e-3), 0.0, 1.0)
        mask = mask * mask * (3.0 - 2.0 * mask)
        hotspot = 0.68 + 0.32 * torch.exp(-0.65 * (nx * nx + ny * ny))

    if gradient_y != 0.0:
        hotspot = hotspot * torch.clamp(1.0 + gradient_y * ny, 0.25, 1.6)

    if grid_stripes > 0:
        stripe = 0.5 + 0.5 * torch.cos(nx * math.pi * grid_stripes * 2.0)
        mask = mask * torch.clamp((stripe - 0.25) * 4.0, 0.0, 1.0)

    # Soft specular halo spill around every high-energy lamp
    halo_dist = torch.sqrt(nx * nx + ny * ny)
    halo = 0.035 * torch.exp(-0.9 * halo_dist * halo_dist) * torch.clamp(denom, min=0.0)

    contrib = torch.where(front, mask * hotspot + halo, torch.zeros_like(mask))
    col = torch.tensor(color, device=DEVICE, dtype=torch.float32) * intensity
    img += contrib[..., None] * col


def synthesize_rig(rig: dict, w: int, h: int) -> torch.Tensor:
    dirs = direction_grid(w, h)
    y = dirs[..., 1]

    # Studio cyclorama base ambient (ceiling / horizon / floor bounce)
    top_col = torch.tensor(rig["sky"], device=DEVICE, dtype=torch.float32)
    hor_col = torch.tensor(rig["horizon"], device=DEVICE, dtype=torch.float32)
    flr_col = torch.tensor(rig["floor"], device=DEVICE, dtype=torch.float32)

    t_up = torch.clamp(y, 0.0, 1.0).pow(0.65)[..., None]
    t_dn = torch.clamp(-y, 0.0, 1.0).pow(0.55)[..., None]
    up_grad = hor_col * (1.0 - t_up) + top_col * t_up
    dn_grad = hor_col * (1.0 - t_dn) + flr_col * t_dn
    img = torch.where((y >= 0.0)[..., None], up_grad, dn_grad)

    # Optional subtle studio horizon band
    if rig.get("horizon_glow"):
        hg_col, hg_int, hg_pow = rig["horizon_glow"]
        band = torch.exp(-((y * hg_pow) ** 2))[..., None]
        img = img + band * torch.tensor(hg_col, device=DEVICE, dtype=torch.float32) * hg_int

    for lp in rig["lamps"]:
        add_softbox(img, dirs, **lp)

    return img


def sample_equirect(hdr: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Bilinear sample equirectangular HDR [H, W, 3] for unit direction tensor [..., 3]."""
    h, w, _ = hdr.shape
    phi = torch.atan2(d[..., 2], d[..., 0])                  # [-pi, pi]
    theta = torch.acos(torch.clamp(d[..., 1], -1.0, 1.0))    # [0, pi]
    u = ((phi / (2.0 * math.pi)) + 0.5) * (w - 1)
    v = (theta / math.pi) * (h - 1)
    x0 = torch.floor(u).long() % w
    y0 = torch.clamp(torch.floor(v).long(), 0, h - 1)
    x1 = (x0 + 1) % w
    y1 = torch.clamp(y0 + 1, 0, h - 1)
    fx = (u - torch.floor(u))[..., None]
    fy = (v - torch.floor(v))[..., None]
    c00 = hdr[y0, x0]
    c10 = hdr[y0, x1]
    c01 = hdr[y1, x0]
    c11 = hdr[y1, x1]
    return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def render_material_card(hdr_2k: torch.Tensor, out_w: int = 960, out_h: int = 540) -> np.ndarray:
    """
    GPU-render a 3-sphere PBR material proof card directly illuminated by the HDRI:
    Left: Mirror Chrome | Center: Brushed Satin Gold/Titanium | Right: Glossy Clearcoat Obsidian
    """
    yy, xx = torch.meshgrid(
        torch.linspace(1.0, -1.0, out_h, device=DEVICE),
        torch.linspace(-out_w / out_h, out_w / out_h, out_w, device=DEVICE),
        indexing="ij",
    )
    # Soft darkened backdrop blurred from the HDRI itself
    bg_dir = torch.stack([xx * 0.45, yy * 0.45, torch.ones_like(xx)], dim=-1)
    bg_dir = bg_dir / torch.norm(bg_dir, dim=-1, keepdim=True)
    canvas = sample_equirect(hdr_2k, bg_dir) * 0.26 + 0.012

    # Compute low-res diffuse irradiance approximation via 32 Fibonacci samples on hemisphere
    fib_n = 28
    idx = torch.arange(fib_n, device=DEVICE, dtype=torch.float32) + 0.5
    golden = math.pi * (3.0 - math.sqrt(5.0))
    fy = 1.0 - 2.0 * idx / fib_n
    fr = torch.sqrt(torch.clamp(1.0 - fy * fy, min=0.0))
    fdirs = torch.stack([fr * torch.cos(golden * idx), fy, fr * torch.sin(golden * idx)], dim=-1)  # [N, 3]
    fcols = sample_equirect(hdr_2k, fdirs)  # [N, 3]

    spheres = [
        # (cx, cy, radius, mode)
        (-0.92, -0.02, 0.46, "chrome"),
        (0.0,   -0.02, 0.50, "satin_metal"),
        (0.92,  -0.02, 0.46, "clearcoat"),
    ]
    view = torch.tensor([0.0, 0.0, 1.0], device=DEVICE)

    for cx, cy, rad, mode in spheres:
        dx = (xx - cx) / rad
        dy = (yy - cy) / rad
        r2 = dx * dx + dy * dy
        hit = r2 <= 1.0
        nz = torch.sqrt(torch.clamp(1.0 - r2, min=0.0))
        n = torch.stack([dx, dy, nz], dim=-1)
        n = n / (torch.norm(n, dim=-1, keepdim=True) + 1e-8)

        ndotv = torch.clamp(n[..., 2], 0.0, 1.0)
        refl = 2.0 * ndotv[..., None] * n - view
        refl = refl / (torch.norm(refl, dim=-1, keepdim=True) + 1e-8)

        if mode == "chrome":
            fres = 0.88 + 0.12 * torch.pow(1.0 - ndotv, 5.0)[..., None]
            col = sample_equirect(hdr_2k, refl) * fres
        elif mode == "satin_metal":
            # 9-tap glossy roughness blur in tangent frame
            acc = torch.zeros_like(canvas)
            offsets = [(-0.08, -0.08), (0.0, -0.10), (0.08, -0.08), (-0.10, 0.0), (0.0, 0.0),
                       (0.10, 0.0), (-0.08, 0.08), (0.0, 0.10), (0.08, 0.08)]
            for ox, oy in offsets:
                d_j = refl + torch.tensor([ox, oy, 0.0], device=DEVICE)
                d_j = d_j / (torch.norm(d_j, dim=-1, keepdim=True) + 1e-8)
                acc = acc + sample_equirect(hdr_2k, d_j)
            acc = acc / len(offsets)
            tint = torch.tensor([0.92, 0.86, 0.78], device=DEVICE)
            col = acc * tint
        else:
            # Clearcoat obsidian ceramic: diffuse hemisphere + Fresnel mirror coat
            dots = torch.clamp(torch.einsum("hwc,nc->hwn", n, fdirs), min=0.0)
            diff = torch.einsum("hwn,nc->hwc", dots, fcols) / (fib_n * 0.5)
            fres = 0.04 + 0.96 * torch.pow(1.0 - ndotv, 5.0)[..., None]
            spec = sample_equirect(hdr_2k, refl)
            base = torch.tensor([0.05, 0.06, 0.08], device=DEVICE)
            col = base * diff * (1.0 - fres) + spec * fres

        # Smooth antialiased sphere edge
        aa = torch.clamp((1.0 - torch.sqrt(torch.clamp(r2, min=0.0))) * rad * out_h * 0.35, 0.0, 1.0)[..., None]
        canvas = torch.where(hit[..., None], canvas * (1.0 - aa) + col * aa, canvas)

    return aces_tonemap(canvas, exposure=0.95)


# 24 Art-Directed Studio Product-Shot Lighting Rigs across 6 Categories
RIGS = [
    # --- 01 Dark SaaS ---
    {
        "id": "01-obsidian-rim", "pack": "01-dark-saas", "name": "Obsidian Rim", "starter": True,
        "summary": "Crisp cool-white overhead strip with deep obsidian floor and subtle slate rim fill for dark SaaS heroes.",
        "sky": (0.015, 0.02, 0.03), "horizon": (0.03, 0.04, 0.06), "floor": (0.008, 0.01, 0.015),
        "lamps": [
            {"az": 0, "el": 62, "width_deg": 95, "height_deg": 14, "color": (0.94, 0.97, 1.0), "intensity": 14.0, "edge_soft": 0.10},
            {"az": -125, "el": 22, "width_deg": 24, "height_deg": 65, "color": (0.55, 0.78, 1.0), "intensity": 9.5, "edge_soft": 0.14},
            {"az": 135, "el": 18, "width_deg": 18, "height_deg": 55, "color": (0.85, 0.92, 1.0), "intensity": 6.5, "edge_soft": 0.16},
        ],
    },
    {
        "id": "02-linear-indigo-strip", "pack": "01-dark-saas", "name": "Linear Indigo Strip", "starter": False,
        "summary": "Minimalist indigo-tinted linear key strip paired with a sharp icy backlight for glass and anodized metal UI objects.",
        "sky": (0.012, 0.014, 0.032), "horizon": (0.028, 0.032, 0.068), "floor": (0.006, 0.008, 0.016),
        "lamps": [
            {"az": -32, "el": 48, "width_deg": 82, "height_deg": 12, "color": (0.72, 0.78, 1.0), "intensity": 15.0, "edge_soft": 0.10},
            {"az": 148, "el": 26, "width_deg": 38, "height_deg": 16, "color": (0.58, 0.64, 1.0), "intensity": 10.5, "edge_soft": 0.12},
            {"az": 42, "el": 10, "width_deg": 28, "height_deg": 48, "color": (0.96, 0.97, 1.0), "intensity": 4.2, "edge_soft": 0.22},
        ],
    },
    {
        "id": "03-vercel-mono-softbox", "pack": "01-dark-saas", "name": "Monochrome Softbox", "starter": False,
        "summary": "Pure neutral 5600K high-contrast key and kicker softboxes with zero chromatic cast.",
        "sky": (0.018, 0.018, 0.018), "horizon": (0.035, 0.035, 0.035), "floor": (0.01, 0.01, 0.01),
        "lamps": [
            {"az": -40, "el": 42, "width_deg": 48, "height_deg": 36, "color": (1.0, 1.0, 1.0), "intensity": 12.5, "edge_soft": 0.12},
            {"az": 130, "el": 30, "width_deg": 22, "height_deg": 62, "color": (1.0, 1.0, 1.0), "intensity": 8.5, "edge_soft": 0.10},
            {"az": 50, "el": -12, "width_deg": 75, "height_deg": 24, "color": (0.9, 0.9, 0.9), "intensity": 1.6, "edge_soft": 0.35},
        ],
    },
    {
        "id": "04-graphite-dual-edge", "pack": "01-dark-saas", "name": "Graphite Dual Edge", "starter": False,
        "summary": "Twin vertical studio strip boxes flanking a dark graphite stage to sculpt crisp product silhouettes.",
        "sky": (0.02, 0.022, 0.026), "horizon": (0.035, 0.038, 0.045), "floor": (0.01, 0.012, 0.015),
        "lamps": [
            {"az": -85, "el": 18, "width_deg": 16, "height_deg": 82, "color": (0.92, 0.96, 1.0), "intensity": 13.5, "edge_soft": 0.10},
            {"az": 85, "el": 18, "width_deg": 16, "height_deg": 82, "color": (0.80, 0.90, 1.0), "intensity": 11.5, "edge_soft": 0.10},
            {"az": 0, "el": 78, "width_deg": 46, "height_deg": 46, "color": (0.95, 0.97, 1.0), "intensity": 5.5, "edge_soft": 0.25, "shape": "disc"},
        ],
    },

    # --- 02 Luxury Chrome ---
    {
        "id": "05-titanium-watch-box", "pack": "02-luxury-chrome", "name": "Titanium Watch Box", "starter": True,
        "summary": "Precision horology light tent with gradient-feathered overhead baffle and dual warm/cool reflector cards.",
        "sky": (0.04, 0.045, 0.055), "horizon": (0.08, 0.085, 0.095), "floor": (0.02, 0.022, 0.026),
        "lamps": [
            {"az": 0, "el": 74, "width_deg": 86, "height_deg": 52, "color": (1.0, 0.99, 0.97), "intensity": 11.0, "edge_soft": 0.14, "gradient_y": 0.45},
            {"az": -65, "el": 20, "width_deg": 32, "height_deg": 54, "color": (1.0, 0.95, 0.88), "intensity": 8.0, "edge_soft": 0.16, "gradient_y": -0.35},
            {"az": 72, "el": 24, "width_deg": 28, "height_deg": 50, "color": (0.86, 0.94, 1.0), "intensity": 7.2, "edge_soft": 0.16},
        ],
    },
    {
        "id": "06-champagne-reflector", "pack": "02-luxury-chrome", "name": "Champagne Reflector", "starter": False,
        "summary": "Warm champagne key parabola with dark negative-fill flanks engineered for jewelry and brushed brass.",
        "sky": (0.035, 0.03, 0.025), "horizon": (0.07, 0.058, 0.048), "floor": (0.022, 0.018, 0.015),
        "lamps": [
            {"az": -35, "el": 44, "width_deg": 44, "height_deg": 44, "color": (1.0, 0.91, 0.78), "intensity": 13.5, "edge_soft": 0.14, "shape": "disc"},
            {"az": 118, "el": 26, "width_deg": 24, "height_deg": 66, "color": (1.0, 0.96, 0.90), "intensity": 9.0, "edge_soft": 0.12},
            {"az": 20, "el": -18, "width_deg": 90, "height_deg": 26, "color": (0.95, 0.82, 0.65), "intensity": 2.1, "edge_soft": 0.30},
        ],
    },
    {
        "id": "07-obsidian-gold-halo", "pack": "02-luxury-chrome", "name": "Obsidian Gold Halo", "starter": False,
        "summary": "Overhead golden ring light suspended above a jet-black stage for high-drama metallic highlights.",
        "sky": (0.012, 0.01, 0.01), "horizon": (0.025, 0.02, 0.018), "floor": (0.008, 0.007, 0.007),
        "lamps": [
            {"az": 0, "el": 82, "width_deg": 78, "height_deg": 78, "color": (1.0, 0.86, 0.58), "intensity": 16.0, "edge_soft": 0.08, "shape": "ring"},
            {"az": -115, "el": 16, "width_deg": 18, "height_deg": 52, "color": (1.0, 0.94, 0.84), "intensity": 7.5, "edge_soft": 0.14},
            {"az": 65, "el": 22, "width_deg": 26, "height_deg": 26, "color": (0.88, 0.93, 1.0), "intensity": 5.0, "edge_soft": 0.20, "shape": "disc"},
        ],
    },
    {
        "id": "08-liquid-mercury-arch", "pack": "02-luxury-chrome", "name": "Liquid Mercury Arch", "starter": False,
        "summary": "Sweeping curved studio overhead light arch casting continuous liquid-chrome specular ribbons.",
        "sky": (0.028, 0.032, 0.038), "horizon": (0.055, 0.06, 0.07), "floor": (0.016, 0.018, 0.022),
        "lamps": [
            {"az": -50, "el": 52, "width_deg": 115, "height_deg": 13, "color": (0.96, 0.98, 1.0), "intensity": 14.5, "edge_soft": 0.10, "roll_deg": 18},
            {"az": 130, "el": 34, "width_deg": 95, "height_deg": 11, "color": (0.82, 0.92, 1.0), "intensity": 10.5, "edge_soft": 0.10, "roll_deg": -15},
        ],
    },

    # --- 03 Frosted Glass ---
    {
        "id": "09-arctic-prism-dome", "pack": "03-frosted-glass", "name": "Arctic Prism Dome", "starter": True,
        "summary": "High-key bright frosted studio dome with crisp ice-blue specular strips for glassmorphism and refractions.",
        "sky": (0.28, 0.34, 0.42), "horizon": (0.42, 0.48, 0.56), "floor": (0.18, 0.21, 0.26),
        "lamps": [
            {"az": -25, "el": 55, "width_deg": 72, "height_deg": 42, "color": (0.96, 0.99, 1.0), "intensity": 10.5, "edge_soft": 0.18},
            {"az": 140, "el": 24, "width_deg": 28, "height_deg": 66, "color": (0.68, 0.90, 1.0), "intensity": 9.5, "edge_soft": 0.14},
            {"az": 55, "el": 35, "width_deg": 32, "height_deg": 32, "color": (0.92, 0.96, 1.0), "intensity": 6.5, "edge_soft": 0.22, "shape": "disc"},
        ],
    },
    {
        "id": "10-opal-diffuser-bay", "pack": "03-frosted-glass", "name": "Opal Diffuser Bay", "starter": False,
        "summary": "Soft gallery-white diffuser cyclorama with subtle rose-quartz and sky-blue bounce panels.",
        "sky": (0.35, 0.36, 0.39), "horizon": (0.48, 0.46, 0.49), "floor": (0.24, 0.23, 0.25),
        "lamps": [
            {"az": 0, "el": 70, "width_deg": 92, "height_deg": 64, "color": (1.0, 0.99, 0.98), "intensity": 7.5, "edge_soft": 0.24},
            {"az": -95, "el": 20, "width_deg": 44, "height_deg": 56, "color": (1.0, 0.85, 0.92), "intensity": 5.5, "edge_soft": 0.24},
            {"az": 95, "el": 20, "width_deg": 44, "height_deg": 56, "color": (0.82, 0.92, 1.0), "intensity": 5.5, "edge_soft": 0.24},
        ],
    },
    {
        "id": "11-iridescent-edge-ring", "pack": "03-frosted-glass", "name": "Iridescent Edge Ring", "starter": False,
        "summary": "Tri-chromatic rim softboxes around a clean translucent ring to drive prismatic dispersion in glass shaders.",
        "sky": (0.04, 0.045, 0.06), "horizon": (0.07, 0.075, 0.10), "floor": (0.025, 0.028, 0.036),
        "lamps": [
            {"az": 0, "el": 45, "width_deg": 60, "height_deg": 60, "color": (0.98, 0.99, 1.0), "intensity": 12.0, "edge_soft": 0.10, "shape": "ring"},
            {"az": -110, "el": 22, "width_deg": 22, "height_deg": 68, "color": (0.45, 0.92, 1.0), "intensity": 11.0, "edge_soft": 0.12},
            {"az": 110, "el": 22, "width_deg": 22, "height_deg": 68, "color": (1.0, 0.52, 0.88), "intensity": 11.0, "edge_soft": 0.12},
        ],
    },
    {
        "id": "12-vapor-studio-vault", "pack": "03-frosted-glass", "name": "Vapor Studio Vault", "starter": False,
        "summary": "Airy neutral studio vault with gentle misty horizon lift for clean white-background e-commerce renders.",
        "sky": (0.42, 0.44, 0.48), "horizon": (0.58, 0.60, 0.64), "floor": (0.34, 0.35, 0.38),
        "horizon_glow": ((0.95, 0.97, 1.0), 0.35, 5.0),
        "lamps": [
            {"az": -40, "el": 56, "width_deg": 66, "height_deg": 48, "color": (1.0, 1.0, 1.0), "intensity": 8.0, "edge_soft": 0.24},
            {"az": 125, "el": 40, "width_deg": 48, "height_deg": 40, "color": (0.94, 0.97, 1.0), "intensity": 6.0, "edge_soft": 0.24},
        ],
    },

    # --- 04 Automotive Cyclorama ---
    {
        "id": "13-showroom-overhead-grid", "pack": "04-automotive-cyclorama", "name": "Showroom Overhead Grid", "starter": True,
        "summary": "Architectural automotive bay featuring a segmented overhead LED louver array and dark wet-concrete floor.",
        "sky": (0.025, 0.028, 0.032), "horizon": (0.055, 0.06, 0.068), "floor": (0.015, 0.016, 0.018),
        "lamps": [
            {"az": 0, "el": 78, "width_deg": 110, "height_deg": 65, "color": (0.97, 0.99, 1.0), "intensity": 14.5, "edge_soft": 0.08, "grid_stripes": 5},
            {"az": -90, "el": 16, "width_deg": 85, "height_deg": 10, "color": (0.90, 0.95, 1.0), "intensity": 9.0, "edge_soft": 0.08},
            {"az": 90, "el": 16, "width_deg": 85, "height_deg": 10, "color": (0.90, 0.95, 1.0), "intensity": 9.0, "edge_soft": 0.08},
        ],
    },
    {
        "id": "14-tunnel-light-bars", "pack": "04-automotive-cyclorama", "name": "Tunnel Light Bars", "starter": False,
        "summary": "Parallel longitudinal light tubes wrapping overhead like a futuristic wind tunnel.",
        "sky": (0.016, 0.02, 0.028), "horizon": (0.04, 0.048, 0.062), "floor": (0.01, 0.012, 0.016),
        "lamps": [
            {"az": 0, "el": 64, "width_deg": 120, "height_deg": 10, "color": (0.92, 0.97, 1.0), "intensity": 15.0, "edge_soft": 0.07},
            {"az": 0, "el": 34, "width_deg": 120, "height_deg": 8, "color": (0.72, 0.88, 1.0), "intensity": 11.0, "edge_soft": 0.08},
            {"az": 180, "el": 44, "width_deg": 115, "height_deg": 9, "color": (0.95, 0.98, 1.0), "intensity": 12.0, "edge_soft": 0.08},
        ],
    },
    {
        "id": "15-sunset-horizon-bay", "pack": "04-automotive-cyclorama", "name": "Sunset Horizon Bay", "starter": False,
        "summary": "Warm amber horizon slit under a cool dusk studio canopy for dramatic car paint clearcoat contrast.",
        "sky": (0.03, 0.045, 0.085), "horizon": (0.28, 0.14, 0.08), "floor": (0.02, 0.018, 0.024),
        "horizon_glow": ((1.0, 0.45, 0.18), 1.4, 8.5),
        "lamps": [
            {"az": -20, "el": 12, "width_deg": 80, "height_deg": 14, "color": (1.0, 0.62, 0.30), "intensity": 14.0, "edge_soft": 0.16},
            {"az": 140, "el": 58, "width_deg": 85, "height_deg": 24, "color": (0.58, 0.76, 1.0), "intensity": 8.5, "edge_soft": 0.20},
        ],
    },
    {
        "id": "16-carbon-pit-lane", "pack": "04-automotive-cyclorama", "name": "Carbon Pit Lane", "starter": False,
        "summary": "Industrial motorsport garage lighting with crisp overhead halogen strips and subtle crimson pit accent.",
        "sky": (0.022, 0.022, 0.025), "horizon": (0.045, 0.042, 0.046), "floor": (0.012, 0.012, 0.014),
        "lamps": [
            {"az": -30, "el": 68, "width_deg": 92, "height_deg": 14, "color": (1.0, 0.96, 0.90), "intensity": 14.0, "edge_soft": 0.09},
            {"az": 150, "el": 68, "width_deg": 92, "height_deg": 14, "color": (0.94, 0.97, 1.0), "intensity": 12.0, "edge_soft": 0.09},
            {"az": 95, "el": 14, "width_deg": 42, "height_deg": 10, "color": (1.0, 0.24, 0.22), "intensity": 9.0, "edge_soft": 0.12},
        ],
    },

    # --- 05 Warm Editorial ---
    {
        "id": "17-golden-hour-window", "pack": "05-warm-editorial", "name": "Golden Hour Window", "starter": True,
        "summary": "Warm late-afternoon architectural window light with crisp mullions and soft cream plaster fill.",
        "sky": (0.08, 0.068, 0.058), "horizon": (0.14, 0.11, 0.085), "floor": (0.045, 0.036, 0.028),
        "lamps": [
            {"az": -48, "el": 28, "width_deg": 52, "height_deg": 62, "color": (1.0, 0.80, 0.54), "intensity": 13.5, "edge_soft": 0.10, "grid_stripes": 2},
            {"az": 122, "el": 34, "width_deg": 68, "height_deg": 52, "color": (0.84, 0.90, 1.0), "intensity": 4.2, "edge_soft": 0.28},
        ],
    },
    {
        "id": "18-amber-cyclorama", "pack": "05-warm-editorial", "name": "Amber Cyclorama", "starter": False,
        "summary": "Rich tungsten key disc and warm honey bounce engineered for cosmetics, ceramics, and leather.",
        "sky": (0.055, 0.04, 0.03), "horizon": (0.12, 0.082, 0.055), "floor": (0.04, 0.028, 0.02),
        "lamps": [
            {"az": -35, "el": 48, "width_deg": 54, "height_deg": 54, "color": (1.0, 0.84, 0.62), "intensity": 12.0, "edge_soft": 0.18, "shape": "disc"},
            {"az": 115, "el": 22, "width_deg": 38, "height_deg": 60, "color": (1.0, 0.94, 0.86), "intensity": 6.5, "edge_soft": 0.22},
        ],
    },
    {
        "id": "19-ceramic-north-light", "pack": "05-warm-editorial", "name": "Ceramic North Light", "starter": False,
        "summary": "Balanced painter's north-facing skylight giving gentle modeling on matte clay and wood materials.",
        "sky": (0.22, 0.24, 0.26), "horizon": (0.30, 0.29, 0.28), "floor": (0.12, 0.11, 0.10),
        "lamps": [
            {"az": -55, "el": 52, "width_deg": 74, "height_deg": 58, "color": (0.94, 0.97, 1.0), "intensity": 8.5, "edge_soft": 0.24},
            {"az": 110, "el": 18, "width_deg": 56, "height_deg": 44, "color": (1.0, 0.93, 0.84), "intensity": 3.5, "edge_soft": 0.30},
        ],
    },
    {
        "id": "20-terracotta-bounce", "pack": "05-warm-editorial", "name": "Terracotta Bounce", "starter": False,
        "summary": "Sunlit overhead key balanced by a warm terracotta floor reflection for editorial packaging shots.",
        "sky": (0.10, 0.08, 0.07), "horizon": (0.20, 0.13, 0.10), "floor": (0.14, 0.065, 0.042),
        "lamps": [
            {"az": -25, "el": 64, "width_deg": 62, "height_deg": 48, "color": (1.0, 0.94, 0.86), "intensity": 11.5, "edge_soft": 0.18},
            {"az": 145, "el": 20, "width_deg": 32, "height_deg": 50, "color": (1.0, 0.72, 0.56), "intensity": 6.0, "edge_soft": 0.24},
        ],
    },

    # --- 06 Cyber Neon ---
    {
        "id": "21-cyan-magenta-split", "pack": "06-cyber-neon", "name": "Cyan Magenta Split", "starter": True,
        "summary": "High-contrast dual neon gel strips (electric cyan left, vivid magenta right) on a pitch-dark stage.",
        "sky": (0.012, 0.014, 0.024), "horizon": (0.025, 0.022, 0.042), "floor": (0.008, 0.008, 0.014),
        "lamps": [
            {"az": -78, "el": 22, "width_deg": 24, "height_deg": 78, "color": (0.15, 0.92, 1.0), "intensity": 15.0, "edge_soft": 0.10},
            {"az": 78, "el": 22, "width_deg": 24, "height_deg": 78, "color": (1.0, 0.20, 0.78), "intensity": 15.0, "edge_soft": 0.10},
            {"az": 0, "el": 78, "width_deg": 56, "height_deg": 14, "color": (0.94, 0.96, 1.0), "intensity": 7.5, "edge_soft": 0.14},
        ],
    },
    {
        "id": "22-emerald-laser-strip", "pack": "06-cyber-neon", "name": "Emerald Laser Strip", "starter": False,
        "summary": "Fintech-grade emerald rim bar paired with a clean white key softbox for hardware wallets and AI devices.",
        "sky": (0.01, 0.022, 0.018), "horizon": (0.018, 0.042, 0.034), "floor": (0.006, 0.012, 0.010),
        "lamps": [
            {"az": -35, "el": 52, "width_deg": 56, "height_deg": 24, "color": (0.95, 1.0, 0.98), "intensity": 12.0, "edge_soft": 0.12},
            {"az": 128, "el": 24, "width_deg": 22, "height_deg": 76, "color": (0.12, 1.0, 0.56), "intensity": 15.5, "edge_soft": 0.10},
            {"az": -128, "el": 14, "width_deg": 18, "height_deg": 54, "color": (0.20, 0.85, 0.72), "intensity": 8.0, "edge_soft": 0.14},
        ],
    },
    {
        "id": "23-cobalt-horizon-ring", "pack": "06-cyber-neon", "name": "Cobalt Horizon Ring", "starter": False,
        "summary": "Deep cobalt studio ring light with crisp white specular horizon slash for futuristic product reveals.",
        "sky": (0.012, 0.02, 0.055), "horizon": (0.025, 0.045, 0.12), "floor": (0.008, 0.012, 0.028),
        "horizon_glow": ((0.22, 0.56, 1.0), 0.9, 10.0),
        "lamps": [
            {"az": 0, "el": 64, "width_deg": 74, "height_deg": 74, "color": (0.35, 0.68, 1.0), "intensity": 14.5, "edge_soft": 0.09, "shape": "ring"},
            {"az": -110, "el": 26, "width_deg": 22, "height_deg": 58, "color": (0.95, 0.98, 1.0), "intensity": 9.5, "edge_soft": 0.12},
        ],
    },
    {
        "id": "24-ultraviolet-rim-bay", "pack": "06-cyber-neon", "name": "Ultraviolet Rim Bay", "starter": False,
        "summary": "Electric violet overhead strip and amber kicker delivering bold complementary contrast.",
        "sky": (0.02, 0.012, 0.036), "horizon": (0.042, 0.022, 0.072), "floor": (0.01, 0.008, 0.018),
        "lamps": [
            {"az": 0, "el": 66, "width_deg": 96, "height_deg": 15, "color": (0.68, 0.34, 1.0), "intensity": 15.0, "edge_soft": 0.10},
            {"az": -115, "el": 20, "width_deg": 24, "height_deg": 66, "color": (1.0, 0.62, 0.20), "intensity": 11.5, "edge_soft": 0.12},
            {"az": 115, "el": 24, "width_deg": 24, "height_deg": 62, "color": (0.88, 0.82, 1.0), "intensity": 8.5, "edge_soft": 0.14},
        ],
    },
]


def main():
    out_root = Path(os.environ.get("STUDIOLUME_OUT", "./studiolume_out"))
    out_root.mkdir(parents=True, exist_ok=True)
    for sub in ["hdr-1k", "hdr-2k", "hdr-4k", "previews", "cards", "zips"]:
        (out_root / sub).mkdir(exist_ok=True)

    manifest = []
    for i, rig in enumerate(RIGS, 1):
        rid = rig["id"]
        print(f"[{i:02d}/24] Synthesizing {rid} ({rig['name']})...", flush=True)

        hdr_1k = synthesize_rig(rig, 1024, 512)
        hdr_2k = synthesize_rig(rig, 2048, 1024)
        hdr_4k = synthesize_rig(rig, 4096, 2048)

        write_radiance_hdr(out_root / "hdr-1k" / f"{rid}-1k.hdr", hdr_1k.cpu().numpy())
        write_radiance_hdr(out_root / "hdr-2k" / f"{rid}-2k.hdr", hdr_2k.cpu().numpy())
        write_radiance_hdr(out_root / "hdr-4k" / f"{rid}-4k.hdr", hdr_4k.cpu().numpy())

        # Save tonemapped equirectangular preview + 3-sphere GPU material proof card
        eq_img = Image.fromarray(aces_tonemap(hdr_1k, exposure=0.85))
        eq_img.resize((768, 384), Image.LANCZOS).save(out_root / "previews" / f"{rid}-env.webp", quality=86)

        card_arr = render_material_card(hdr_2k, 960, 540)
        Image.fromarray(card_arr).save(out_root / "cards" / f"{rid}-card.webp", quality=88)

        max_ev = float(hdr_1k.max().item())
        manifest.append({
            "id": rid,
            "pack": rig["pack"],
            "name": rig["name"],
            "summary": rig["summary"],
            "starter": rig["starter"],
            "peakRadiance": round(max_ev, 2),
            "previewEnv": f"assets/{rid}-env.webp",
            "previewCard": f"assets/{rid}-card.webp",
            "starterHdr": f"starter-hdr/{rid}-1k.hdr" if rig["starter"] else None,
        })

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Package 6 per-category Pro ZIPs (each contains 1K + 2K + 4K .hdr + material cards)
    # Plus 1 Starter MIT ZIP + 1 Web-Assets Bundle ZIP for easy download from Colab
    packs = sorted({r["pack"] for r in RIGS})
    for pack in packs:
        zpath = out_root / "zips" / f"studiolume-{pack}.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for r in RIGS:
                if r["pack"] != pack:
                    continue
                rid = r["id"]
                zf.write(out_root / "hdr-1k" / f"{rid}-1k.hdr", f"{pack}/1K-web/{rid}-1k.hdr")
                zf.write(out_root / "hdr-2k" / f"{rid}-2k.hdr", f"{pack}/2K-realtime/{rid}-2k.hdr")
                zf.write(out_root / "hdr-4k" / f"{rid}-4k.hdr", f"{pack}/4K-cinema/{rid}-4k.hdr")
                zf.write(out_root / "cards" / f"{rid}-card.webp", f"{pack}/previews/{rid}-card.webp")
        print(f"Packed {zpath.name}: {zpath.stat().st_size / 1e6:.2f} MB", flush=True)

    # Starter MIT ZIP (6 free 1K HDRs)
    starter_zip = out_root / "zips" / "studiolume-starter-mit-6hdr.zip"
    with zipfile.ZipFile(starter_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for r in RIGS:
            if r["starter"]:
                rid = r["id"]
                zf.write(out_root / "hdr-1k" / f"{rid}-1k.hdr", f"starter-hdr/{rid}-1k.hdr")
                zf.write(out_root / "cards" / f"{rid}-card.webp", f"previews/{rid}-card.webp")

    # Web bundle ZIP (all 24 previews, cards, manifest, and 6 starter 1K HDRs)
    web_zip = out_root / "zips" / "studiolume-web-bundle.zip"
    with zipfile.ZipFile(web_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(out_root / "manifest.json", "manifest.json")
        for r in RIGS:
            rid = r["id"]
            zf.write(out_root / "previews" / f"{rid}-env.webp", f"assets/{rid}-env.webp")
            zf.write(out_root / "cards" / f"{rid}-card.webp", f"assets/{rid}-card.webp")
            if r["starter"]:
                zf.write(out_root / "hdr-1k" / f"{rid}-1k.hdr", f"starter-hdr/{rid}-1k.hdr")

    print("ALL DONE! Zips ready in", out_root / "zips", flush=True)


if __name__ == "__main__":
    main()
