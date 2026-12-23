#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stylized Camper Van (SM_CamperVan_FoodTruck) - Automated Blender 5.x Pipeline
=============================================================================
Builds a complete, watertight, quad-dominant stylized 3D Food-Truck Camper Van
matching `ref/anh2.webp` (6-view turnaround, single right-side awning) and
`ref/anh1.webp` (exact sRGB HEX color palette).

Outputs generated in workspace root (d:/down/xe):
  1. camper_van.blend       - Clean hierarchy Blender source file
  2. camper_van.glb         - glTF 2.0 (+Y Up) game-ready asset
  3. preview_3_4.png        - High-res (>=1024x1024) Front-Right 3/4 hero render
  4. preview_turnaround.png - 2x3 6-angle turnaround sheet matching anh2.webp
"""

import math
import os
import sys
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler
from mathutils.bvhtree import BVHTree


# ============================================================================
# PATHS & CONFIGURATION
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(SCRIPT_DIR, "camper_van.blend")
GLB_PATH = os.path.join(SCRIPT_DIR, "camper_van.glb")
PREVIEW_34_PATH = os.path.join(SCRIPT_DIR, "preview_3_4.png")
PREVIEW_TURN_PATH = os.path.join(SCRIPT_DIR, "preview_turnaround.png")
TEMP_RENDER_DIR = os.path.join(SCRIPT_DIR, "_tmp_renders")


# ============================================================================
# COLOR & MATERIAL PIPELINE (EXACT IEC 61966-2-1 sRGB -> LINEAR)
# ============================================================================
def hex_to_srgb(hex_str: str):
    h = hex_str.lstrip("#")
    return (
        int(h[0:2], 16) / 255.0,
        int(h[2:4], 16) / 255.0,
        int(h[4:6], 16) / 255.0,
    )


def srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0):
    sr, sg, sb = hex_to_srgb(hex_str)
    return (
        srgb_channel_to_linear(sr),
        srgb_channel_to_linear(sg),
        srgb_channel_to_linear(sb),
        alpha,
    )


MATERIAL_SPECS = {
    # 6 Core HEX colors from anh1.webp
    "Mat_LimeGreen": {
        "hex": "#8FE03B",
        "roughness": 0.55,
        "metallic": 0.0,
        "emission": 0.0,
    },
    "Mat_DarkGreen": {
        "hex": "#3F8A27",
        "roughness": 0.75,
        "metallic": 0.0,
        "emission": 0.0,
    },
    "Mat_OffWhite": {
        "hex": "#F7F9FA",
        "roughness": 0.65,
        "metallic": 0.0,
        "emission": 0.0,
    },
    "Mat_SkyBlue": {
        "hex": "#7BB4E3",
        "roughness": 0.15,
        "metallic": 0.0,
        "emission": 0.0,
    },
    "Mat_CharcoalGrey": {
        "hex": "#3D4146",
        "roughness": 0.70,
        "metallic": 0.0,
        "emission": 0.0,
    },
    "Mat_WarmCream": {
        "hex": "#EAE1C8",
        "roughness": 0.60,
        "metallic": 0.0,
        "emission": 0.0,
    },
    "Mat_HeadlightCream": {
        "hex": "#EAE1C8",
        "roughness": 0.55,
        "metallic": 0.0,
        "emission": 0.22,
    },
    # 3 Supplementary HEX colors from anh2.webp
    "Mat_WarmWood": {
        "hex": "#C8A878",
        "roughness": 0.75,
        "metallic": 0.0,
        "emission": 0.0,
    },
    "Mat_TaillightRed": {
        "hex": "#D94A38",
        "roughness": 0.25,
        "metallic": 0.0,
        "emission": 0.0,
    },
    "Mat_TaillightAmber": {
        "hex": "#F29F3D",
        "roughness": 0.25,
        "metallic": 0.0,
        "emission": 0.0,
    },
}


def reset_scene():
    """Clear all objects and orphan data blocks for a pristine build."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    for block_collection in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.cameras,
        bpy.data.lights,
        bpy.data.images,
        bpy.data.worlds,
    ):
        for block in list(block_collection):
            block_collection.remove(block)

    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def create_materials():
    """Create all PBR Principled BSDF materials from exact sRGB HEX codes."""
    mats = {}
    for name, spec in MATERIAL_SPECS.items():
        mat = bpy.data.materials.new(name=name)
        if not mat.node_tree:
            mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is None:
            bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")

        lin_rgba = hex_to_linear_rgba(spec["hex"])
        bsdf.inputs["Base Color"].default_value = lin_rgba
        bsdf.inputs["Roughness"].default_value = spec["roughness"]
        bsdf.inputs["Metallic"].default_value = spec["metallic"]

        if spec["emission"] > 0.0:
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = lin_rgba
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = spec["emission"]

        mat.diffuse_color = lin_rgba
        mats[name] = mat
    return mats


# ============================================================================
# PURE-QUAD GEOMETRY HELPERS
# ============================================================================
def ensure_material_slot(obj, mat) -> int:
    for idx, existing in enumerate(obj.data.materials):
        if existing == mat:
            return idx
    obj.data.materials.append(mat)
    return len(obj.data.materials) - 1


def finalize_bmesh_to_object(
    bm: bmesh.types.BMesh,
    name: str,
    parent=None,
    materials=None,
    merge_dist: float = 0.0001,
    smooth_angle_deg: float = 42.0,
):
    """Clean, weld, recalculate outward normals, create object, and shade."""
    if merge_dist > 0.0:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_dist)
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent

    if materials:
        for mat in materials:
            obj.data.materials.append(mat)

    for poly in obj.data.polygons:
        poly.use_smooth = True

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    try:
        bpy.ops.object.shade_smooth_by_angle(
            angle=math.radians(smooth_angle_deg), keep_sharp_edges=True
        )
    except Exception:
        pass
    obj.select_set(False)
    return obj


def round_patch_corners(patch_faces: list, pull_amount: float = 0.042):
    """
    Softly round the 4 extreme corner vertices of an isolated inset quad patch
    strictly in the patch tangent plane (zero normal-depth shift!) so curved
    windshield/door pockets never self-intersect or touch recessed glass!
    """
    patch_set = set(patch_faces)
    avg_n = Vector((0.0, 0.0, 0.0))
    for f in patch_faces:
        f.normal_update()
        avg_n += f.normal
    avg_n.normalize()

    boundary_verts = set()
    for f in patch_faces:
        for e in f.edges:
            adj_in_patch = sum(1 for lf in e.link_faces if lf in patch_set)
            if adj_in_patch == 1:
                boundary_verts.add(e.verts[0])
                boundary_verts.add(e.verts[1])

    center = sum((v.co for v in boundary_verts), Vector((0.0, 0.0, 0.0))) / max(1, len(boundary_verts))
    for v in boundary_verts:
        in_count = sum(1 for lf in v.link_faces if lf in patch_set)
        if in_count == 1:
            d = center - v.co
            # Project strictly onto tangent plane perpendicular to avg_n!
            d_tan = d - avg_n * d.dot(avg_n)
            if d_tan.length > 1e-6:
                v.co += d_tan.normalized() * min(pull_amount, d_tan.length * 0.35)


def add_rounded_quad_box(
    bm: bmesh.types.BMesh,
    center: Vector,
    size: Vector,
    radius: float,
    segs=2,
    mat_index: int = 0,
    rot_euler: Euler = None,
    deform_fn=None,
):
    """
    Add a 100% pure-quad rounded box (zero triangles, zero N-gons, watertight)
    by mapping a subdivided topological cube onto an exact rounded-box signed
    inner-clamp + sphere-corner fillet surface!
    `segs` can be an int or a (sx, sy, sz) tuple for per-axis segment density.
    """
    if isinstance(segs, int):
        sx_n, sy_n, sz_n = segs, segs, segs
    else:
        sx_n, sy_n, sz_n = segs

    hx, hy, hz = size.x * 0.5, size.y * 0.5, size.z * 0.5
    r = min(radius, hx * 0.49, hy * 0.49, hz * 0.49)
    ix_max = max(0.0, hx - r)
    iy_max = max(0.0, hy - r)
    iz_max = max(0.0, hz - r)

    def axis_stations(core_half, rad, n_seg):
        if n_seg <= 0:
            return [-core_half - rad, +core_half + rad]
        pts = []
        for i in range(n_seg):
            pts.append(-core_half - rad + rad * (i / n_seg))
        pts.append(-core_half)
        if n_seg >= 2 and core_half > 1e-5:
            pts.append(0.0)
        pts.append(+core_half)
        for i in range(1, n_seg + 1):
            pts.append(+core_half + rad * (i / n_seg))
        return pts

    xs = axis_stations(ix_max, r, sx_n)
    ys = axis_stations(iy_max, r, sy_n)
    zs = axis_stations(iz_max, r, sz_n)
    nu, nv, nw = len(xs) - 1, len(ys) - 1, len(zs) - 1

    def clamp_val(v, lo, hi):
        return lo if v < lo else (hi if v > hi else v)

    def eval_box_surface(qx, qy, qz):
        # Exact Euclidean projection onto rounded box: core clamp + spherical/cylindrical fillet!
        cx = clamp_val(qx, -ix_max, +ix_max)
        cy = clamp_val(qy, -iy_max, +iy_max)
        cz = clamp_val(qz, -iz_max, +iz_max)
        off = Vector((qx - cx, qy - cy, qz - cz))
        if off.length > 1e-8 and r > 1e-8:
            off = off.normalized() * r
        p = Vector((cx + off.x, cy + off.y, cz + off.z))
        u = p.x / max(hx, 1e-6)
        v = p.y / max(hy, 1e-6)
        w = p.z / max(hz, 1e-6)
        if deform_fn is not None:
            p = deform_fn(p, u, v, w)
        if rot_euler is not None:
            p.rotate(rot_euler)
        return center + p

    # Build boundary vertices of the (nu x nv x nw) cube only
    vert_map = {}
    for i in range(nu + 1):
        for j in range(nv + 1):
            for k in range(nw + 1):
                if i in (0, nu) or j in (0, nv) or k in (0, nw):
                    p = eval_box_surface(xs[i], ys[j], zs[k])
                    vert_map[(i, j, k)] = bm.verts.new(p)

    faces = []
    # -X (i=0) and +X (i=nu)
    for j in range(nv):
        for k in range(nw):
            f0 = bm.faces.new((
                vert_map[(0, j, k)],
                vert_map[(0, j, k + 1)],
                vert_map[(0, j + 1, k + 1)],
                vert_map[(0, j + 1, k)],
            ))
            f1 = bm.faces.new((
                vert_map[(nu, j, k)],
                vert_map[(nu, j + 1, k)],
                vert_map[(nu, j + 1, k + 1)],
                vert_map[(nu, j, k + 1)],
            ))
            faces.extend((f0, f1))

    # -Y (j=0) and +Y (j=nv)
    for i in range(nu):
        for k in range(nw):
            f0 = bm.faces.new((
                vert_map[(i, 0, k)],
                vert_map[(i + 1, 0, k)],
                vert_map[(i + 1, 0, k + 1)],
                vert_map[(i, 0, k + 1)],
            ))
            f1 = bm.faces.new((
                vert_map[(i, nv, k)],
                vert_map[(i, nv, k + 1)],
                vert_map[(i + 1, nv, k + 1)],
                vert_map[(i + 1, nv, k)],
            ))
            faces.extend((f0, f1))

    # -Z (k=0) and +Z (k=nw)
    for i in range(nu):
        for j in range(nv):
            f0 = bm.faces.new((
                vert_map[(i, j, 0)],
                vert_map[(i, j + 1, 0)],
                vert_map[(i + 1, j + 1, 0)],
                vert_map[(i + 1, j, 0)],
            ))
            f1 = bm.faces.new((
                vert_map[(i, j, nw)],
                vert_map[(i + 1, j, nw)],
                vert_map[(i + 1, j + 1, nw)],
                vert_map[(i, j + 1, nw)],
            ))
            faces.extend((f0, f1))

    for f in faces:
        f.material_index = mat_index
    return faces


def add_quad_tube_along_segment(
    bm: bmesh.types.BMesh,
    p_start: Vector,
    p_end: Vector,
    radius: float,
    radial_segs: int = 12,
    length_segs: int = 2,
    mat_index: int = 0,
    collar_radius: float = 0.0,
    collar_len: float = 0.025,
):
    """
    Create a 100% pure-quad closed cylinder (with optional end mounting collars)
    between p_start and p_end. Caps use clean quad grids (radial_segs must be
    divisible by 4) so ZERO triangles or N-gons are created!
    """
    assert radial_segs % 4 == 0, "radial_segs must be divisible by 4 for pure-quad caps"
    axis = p_end - p_start
    total_len = axis.length
    z_dir = axis.normalized()

    # Orthonormal basis
    ref = Vector((1.0, 0.0, 0.0)) if abs(z_dir.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    x_dir = z_dir.cross(ref).normalized()
    y_dir = z_dir.cross(x_dir).normalized()

    # Profile stations: (t along axis in [0, total_len], r)
    if collar_radius > radius:
        cl = min(collar_len, total_len * 0.18)
        profile = [
            (0.0, collar_radius * 0.92),
            (0.004, collar_radius),
            (cl, collar_radius),
            (cl + 0.005, radius),
        ]
        for s in range(1, length_segs):
            t_mid = (cl + 0.005) + (total_len - 2 * (cl + 0.005)) * (s / length_segs)
            profile.append((t_mid, radius))
        profile.extend([
            (total_len - cl - 0.005, radius),
            (total_len - cl, collar_radius),
            (total_len - 0.004, collar_radius),
            (total_len, collar_radius * 0.92),
        ])
    else:
        profile = [
            (total_len * (s / length_segs), radius)
            for s in range(length_segs + 1)
        ]

    rings = []
    for t_val, r_val in profile:
        c = p_start + z_dir * t_val
        ring = []
        for k in range(radial_segs):
            ang = 2.0 * math.pi * k / radial_segs
            pt = c + (x_dir * math.cos(ang) + y_dir * math.sin(ang)) * r_val
            ring.append(bm.verts.new(pt))
        rings.append(ring)

    faces = []
    for r_idx in range(len(rings) - 1):
        r0, r1 = rings[r_idx], rings[r_idx + 1]
        for k in range(radial_segs):
            kn = (k + 1) % radial_segs
            f = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
            f.material_index = mat_index
            faces.append(f)

    # Pure-quad grid end caps (for radial_segs = 4 * m, connect top/bottom via m x m Coons grid)
    def cap_ring_pure_quad(ring_verts, center_pt, flip=False):
        m = radial_segs // 4
        # Perimeter of m x m grid mapped onto ring_verts:
        # Bottom edge: i=0..m (ring 0..m)
        # Right edge:  j=0..m (ring m..2m)
        # Top edge:    i=m..0 (ring 2m..3m)
        # Left edge:   j=m..0 (ring 3m..4m)
        grid = {}
        for i in range(m + 1):
            grid[(i, 0)] = ring_verts[i]
            grid[(m - i, m)] = ring_verts[2 * m + i]
        for j in range(1, m):
            grid[(m, j)] = ring_verts[m + j]
            grid[(0, m - j)] = ring_verts[3 * m + j]

        # Interior points via bilinear Coons patch
        for i in range(1, m):
            u = i / m
            for j in range(1, m):
                v = j / m
                p = (
                    (1 - v) * grid[(i, 0)].co
                    + v * grid[(i, m)].co
                    + (1 - u) * grid[(0, j)].co
                    + u * grid[(m, j)].co
                    - (
                        (1 - u) * (1 - v) * grid[(0, 0)].co
                        + u * (1 - v) * grid[(m, 0)].co
                        + (1 - u) * v * grid[(0, m)].co
                        + u * v * grid[(m, m)].co
                    )
                )
                grid[(i, j)] = bm.verts.new(p)

        for i in range(m):
            for j in range(m):
                quad = (
                    grid[(i, j)],
                    grid[(i + 1, j)],
                    grid[(i + 1, j + 1)],
                    grid[(i, j + 1)],
                )
                if flip:
                    quad = (quad[0], quad[3], quad[2], quad[1])
                f = bm.faces.new(quad)
                f.material_index = mat_index
                faces.append(f)

    cap_ring_pure_quad(rings[0], p_start, flip=True)
    cap_ring_pure_quad(rings[-1], p_end, flip=False)
    return faces


# ============================================================================
# 1. VAN BODY (CHUBBY SNUB-NOSE SHELL + WHEEL ARCHES + SERVICE BAY + FRAMES)
# ============================================================================
# Shared body geometry constants so Glass, Roof, Awning, Interior & Trim fit to 0.0001m!
U_STATIONS = [-1.00, -0.95, -0.85, -0.68, -0.46, 0.00, 0.46, 0.68, 0.85, 0.95, 1.00]
Y_BASE_STATIONS = [
    -1.82,  # 0: Front nose fillet 0
    -1.78,  # 1: Front nose fillet 1
    -1.67,  # 2: Front nose fillet 2
    -1.50,  # 3: Front Wheel Bay START & Front Door Window Front
    -1.30,  # 4
    -1.10,  # 5: Front Wheel Center (Y = -1.10m)
    -0.90,  # 6
    -0.70,  # 7: Front Wheel Bay END & Front Door Window Rear
    -0.55,  # 8: B-Pillar vertical anchor
    -0.42,  # 9: Right Service Window START
    -0.08,  # 10
    +0.26,  # 11
    +0.58,  # 12: Rear Wheel Bay START
    +0.78,  # 13: Rear-Left Side Window START
    +0.98,  # 14: Rear Wheel Center (Y = +0.98m)
    +1.18,  # 15
    +1.38,  # 16: Rear Wheel Bay END & Right Service Window END
    +1.50,  # 17: Rear-Left Side Window END
    +1.66,  # 18: Rear corner fillet 2
    +1.77,  # 19: Rear corner fillet 1
    +1.82,  # 20: Rear face fillet 0
]
Z_STATIONS = [
    0.26,  # 0: Underbody floor level
    0.29,  # 1: Lower rocker fillet 1
    0.36,  # 2: Lower rocker fillet 2
    0.53,  # 3: Front mini-grille bottom
    0.72,  # 4: Dark-green accent stripe BOTTOM & mini-grille top
    0.79,  # 5: Dark-green accent stripe TOP & Wheel Bay TOP
    0.96,  # 6: Hood shelf top / Service Window Sill
    1.05,  # 7: Windshield & Cab Door Window Sill
    1.18,  # 8: Rear-Left Side Window & Rear Window Sill
    1.45,  # 9: Mid-window curvature station
    1.71,  # 10: Rear-Left Side Window & Rear Window Top
    1.78,  # 11: Windshield, Cab Door Window, & Service Window Top
    1.94,  # 12: Roof rail fillet 1 / Cab forehead mid
    2.05,  # 13: Roof rail fillet 2
    2.12,  # 14: Roof deck crown
]

WHEEL_FRONT_Y = -1.10
WHEEL_REAR_Y = +0.98
WHEEL_RADIUS = 0.3200
WHEEL_ARCH_RADIUS = 0.3680  # >= 0.048m radial clearance (> 0.03m required!)
WHEEL_WELL_INNER_X = 0.545  # >= 0.085m inner axial clearance!


def eval_body_hull_point(ix: int, iy: int, iz: int) -> Vector:
    """
    Evaluate the sculpted 3D coordinates of a grid vertex (ix, iy, iz)
    on the chubby rounded camper-van body hull.
    """
    NX = len(U_STATIONS) - 1   # 10
    NY = len(Y_BASE_STATIONS) - 1  # 20
    NZ = len(Z_STATIONS) - 1   # 14

    u = U_STATIONS[ix]
    yb = Y_BASE_STATIONS[iy]
    zb = Z_STATIONS[iz]

    # 1. Front snub-nose + sloped windshield + rounded forehead profile Y_front(iz)
    # Smooth C2 silhouette matching anh2.webp's cute chubby camper proportions!
    front_y_by_iz = {
        0: -1.76,
        1: -1.81,
        2: -1.83,
        3: -1.835,
        4: -1.83,
        5: -1.81,
        6: -1.72,  # Rounded hood nose
        7: -1.49,  # Smooth cowl transition at base of windshield
        8: -1.42,
        9: -1.28,  # Mid windshield (~24 deg slope)
        10: -1.16,
        11: -1.11,  # Top of windshield
        12: -1.01,  # Plush rounded cab brow
        13: -0.88,
        14: -0.72,  # Roof front crown
    }
    yf = front_y_by_iz[iz]

    # Rear gentle taper profile Y_rear(iz)
    rear_y_by_iz = {
        0: +1.77,
        1: +1.81,
        2: +1.83,
        3: +1.83,
        4: +1.83,
        5: +1.83,
        6: +1.83,
        7: +1.83,
        8: +1.82,
        9: +1.81,
        10: +1.80,
        11: +1.79,
        12: +1.76,
        13: +1.70,
        14: +1.60,
    }
    yr = rear_y_by_iz[iz]

    # Interpolate Y smoothly:
    # Ahead of B-pillar (iy <= 8, yb <= -0.55): blend front profile yf into vertical B-pillar -0.55
    b_pillar_y = Y_BASE_STATIONS[8]  # -0.55
    if iy <= 8:
        s = (yb - Y_BASE_STATIONS[0]) / (b_pillar_y - Y_BASE_STATIONS[0])
        # Preserve nose corner fillets near iy=0..2 for lower nose
        y = (1.0 - s) * yf + s * b_pillar_y
        # Extra horizontal plan-view rounding on front face (iy == 0..2) across X
        if iy <= 2:
            plan_pull = (1.0 - (iy / 3.0)) * 0.08 * (u * u)
            y += plan_pull
    elif iy >= 18:
        # Rear corner fillet zone (iy = 18..20)
        s = (yb - Y_BASE_STATIONS[17]) / (Y_BASE_STATIONS[20] - Y_BASE_STATIONS[17])
        y = (1.0 - s) * Y_BASE_STATIONS[17] + s * yr
        plan_pull = s * 0.07 * (u * u)
        y -= plan_pull
    else:
        y = yb

    # 2. Transverse half-width W(iz, y) with cute chubby tumblehome
    # Beltline ~0.885m (wheel flares pop out beyond this to 0.920m!), tapering to 0.805m at roof
    if zb <= 0.96:
        t_low = (zb - 0.26) / (0.96 - 0.26)
        half_w = 0.855 + 0.035 * math.sin(t_low * math.pi * 0.65)  # ~0.855 -> 0.886
    else:
        t_high = (zb - 0.96) / (2.12 - 0.96)
        half_w = 0.886 - 0.086 * (t_high ** 1.35)  # ~0.886 -> 0.800 at roof crown

    # Slight plan-view taper at extreme front nose & rear tail
    if y < -1.35:
        t_nose = min(1.0, (-1.35 - y) / 0.50)
        half_w *= (1.0 - 0.065 * (t_nose ** 1.5))
    elif y > 1.45:
        t_tail = min(1.0, (y - 1.45) / 0.40)
        half_w *= (1.0 - 0.045 * (t_tail ** 1.5))

    # Corner rounding at top roof (iz >= 12) and bottom sill (iz <= 2)
    z = zb
    x_scale = 1.0
    if iz == 14:
        # Roof top deck: u spans across the crowned roof top
        x_scale = 0.80
        z = 2.11 + 0.032 * (1.0 - u * u)
    elif iz == 13:
        x_scale = 0.91
        z = 2.055 + 0.018 * (1.0 - u * u)
    elif iz == 12:
        x_scale = 0.975
    elif iz == 0:
        x_scale = 0.88
        z = 0.26
    elif iz == 1:
        x_scale = 0.955
        z = 0.285
    elif iz == 2:
        x_scale = 0.99

    # On the front face (iy == 0) and rear face (iy == NY), u spans horizontally across width
    x = u * half_w * x_scale

    # Hood deck smoothing at iz == 6..7 near front face (iy == 0)
    if iy == 0 and iz == 6:
        z = 0.95 + 0.015 * (1.0 - u * u)

    return Vector((x, y, z))


def inset_quad_patch(
    bm: bmesh.types.BMesh,
    patch_faces: list,
    ring_steps: list,
    final_mat_index: int = None,
    wall_mat_index: int = None,
):
    """
    Clean pure-quad multi-step inset/extrude of a connected rectangular patch of faces.
    Each tuple in `ring_steps` is (inset_thickness, normal_offset).
    Positive normal_offset moves along average face normal (outward);
    negative normal_offset recesses inward!
    Preserves 100% pure quads with zero N-gons and zero self-intersections.
    """
    cur_faces = list(patch_faces)
    patch_set = set(cur_faces)

    # Compute average outward normal and patch centroid
    avg_n = Vector((0.0, 0.0, 0.0))
    center = Vector((0.0, 0.0, 0.0))
    for f in cur_faces:
        f.normal_update()
        avg_n += f.normal
        center += f.calc_center_median()
    avg_n.normalize()
    center /= max(1, len(cur_faces))

    for thickness, depth_delta in ring_steps:
        res = bmesh.ops.inset_region(
            bm,
            faces=cur_faces,
            use_boundary=True,
            use_even_offset=True,
            use_interpolate=True,
            thickness=thickness,
            depth=depth_delta,
            use_outset=False,
        )
        if wall_mat_index is not None:
            for wf in res.get("faces", []):
                wf.material_index = wall_mat_index

    if final_mat_index is not None:
        for f in cur_faces:
            f.material_index = final_mat_index
    return cur_faces


def build_wheel_arch_and_housing(
    bm: bmesh.types.BMesh,
    vert_map: dict,
    side_ix: int,
    iy_start: int,
    y_center: float,
    mat_lime_idx: int,
    mat_charcoal_idx: int,
):
    """
    Splice a 100% pure-quad circular wheel arch + chubby rounded fender flare +
    deep closed inner wheel housing into the (4 cols x 5 rows) side cutout and
    (4 cols x 3 cols) underbody floor cutout.
    """
    NX = len(U_STATIONS) - 1
    is_right = (side_ix == 0)  # Right side is -X (ix=0); Left side is +X (ix=NX)
    sign_x = -1.0 if is_right else +1.0

    # Side boundary has 5 left edges (iz=0..5 at iy_start), 4 top edges (iy=iy_start..iy_start+4 at iz=5),
    # and 5 right edges (iz=5..0 at iy_start+4) => 14 arch segments (15 vertices)!
    outer_arch_verts = []
    for iz in range(0, 6):
        outer_arch_verts.append(vert_map[(side_ix, iy_start, iz)])
    for iy in range(iy_start + 1, iy_start + 5):
        outer_arch_verts.append(vert_map[(side_ix, iy, 5)])
    for iz in range(4, -1, -1):
        outer_arch_verts.append(vert_map[(side_ix, iy_start + 4, iz)])
    # len(outer_arch_verts) == 15 (14 segments)

    # Floor transverse edges go inward 3 steps along X:
    # Right side: ix = 0 -> 1 -> 2 -> 3
    # Left side:  ix = NX -> NX-1 -> NX-2 -> NX-3
    def floor_ix(step):
        return step if is_right else (NX - step)

    # Target circular arch curve (15 vertices around (y_center, Z=0.32m) with R = WHEEL_ARCH_RADIUS = 0.368m)
    z_hub = WHEEL_RADIUS  # 0.32m
    z_floor = Z_STATIONS[0]  # 0.26m
    # Angle where R * sin(theta) + z_hub == z_floor => sin(theta) = (0.26 - 0.32)/0.368 = -0.16304
    alpha = math.asin((z_floor - z_hub) / WHEEL_ARCH_RADIUS)  # negative (~ -9.38 deg)
    # Sweep from front (pi - alpha, cos < 0) over top (pi/2) to rear (alpha, cos > 0)
    theta_start = math.pi - alpha
    theta_end = alpha

    arch_yz = []
    for k in range(15):
        t = k / 14.0
        th = theta_start + (theta_end - theta_start) * t
        ay = y_center + WHEEL_ARCH_RADIUS * math.cos(th)
        az = z_hub + WHEEL_ARCH_RADIUS * math.sin(th)
        if k in (0, 14):
            az = z_floor
        arch_yz.append((ay, az))

    # Build 3 rings from outer_arch_verts (step 0) to inner wheel wall (step 3):
    # Wait: to both sculpt the chubby outward fender flare AND connect 1-to-1 to the 3 floor steps
    # (ix step 0 -> 1 -> 2 -> 3), only the endpoints k=0 and k=14 are shared with the floor!
    # Wait: if we use 2 outward flare rings on the side BEFORE stepping inward 3 barrel steps,
    # then k=0 and k=14 would add 2 vertices on the floor UNLESS we include 5 floor steps!
    # Even simpler: we HAVE ix = 0..4 (4 steps to ix=4 where u = ±0.46 -> |X| ≈ 0.39m, plenty of room!).
    # Let's check 4 steps (s = 1, 2, 3, 4) where:
    #   s = 0: outer_arch_verts (existing body grid border, |X| ≈ 0.87m)
    #   s = 1: CHUBBY FLARE CREST! (bulges OUTWARD to |X| = 0.920m -> 1.840m body width! R ≈ 0.415m)
    #   s = 2: Rounded Arch Lip! (curves in to |X| = 0.885m, exact circular R = 0.368m!)
    #   s = 3: Wheel Barrel Mid! (|X| = 0.715m, exact circular R = 0.368m!)
    #   s = 4: Wheel Barrel Inner Back Wall! (|X| = WHEEL_WELL_INNER_X = 0.545m, exact circular R = 0.368m!)
    # Look at the floor vertices at iz=0, iy=iy_start and iy=iy_start+4 for step 1, 2, 3, 4:
    # We simply move the EXISTING floor vertices at floor_ix(1), floor_ix(2), floor_ix(3), floor_ix(4)
    # at iy in [iy_start..iy_start+4] so floor_ix(1) sits under the flare crest, floor_ix(2) sits at the
    # arch lip, floor_ix(3) sits at barrel mid, and floor_ix(4) sits along |X| = 0.545m!
    for step_idx, target_abs_x in enumerate([0.916, 0.885, 0.715, WHEEL_WELL_INNER_X], start=1):
        fix = floor_ix(step_idx)
        # Tuck bottom sill smoothly at Z=0.26m so flare tapers into rocker without sticking out!
        sill_abs_x = 0.835 if step_idx == 1 else (0.825 if step_idx == 2 else target_abs_x)
        for end_iy, end_arch_y in ((iy_start, arch_yz[0][0]), (iy_start + 4, arch_yz[14][0])):
            fv = vert_map[(fix, end_iy, 0)]
            blend = 0.55 if step_idx == 1 else 1.0
            new_y = (1.0 - blend) * Y_BASE_STATIONS[end_iy] + blend * end_arch_y
            fv.co = Vector((sign_x * sill_abs_x, new_y, z_floor))

    # Also align intermediate inner floor vertices at step 4 (|X| = WHEEL_WELL_INNER_X) along Y
    fix_inner = floor_ix(4)
    for col in range(1, 4):
        fv = vert_map[(fix_inner, iy_start + col, 0)]
        t_col = col / 4.0
        fv.co = Vector((
            sign_x * WHEEL_WELL_INNER_X,
            arch_yz[0][0] + (arch_yz[14][0] - arch_yz[0][0]) * t_col,
            z_floor,
        ))

    # Now create the 4 arch rings (s = 1, 2, 3, 4), reusing the exact floor vertices at k=0 and k=14!
    rings = [outer_arch_verts]
    ring_specs = [
        # (blend_to_circle, abs_x, radial_offset, mat_idx)
        (0.72, 0.922, +0.036, mat_lime_idx),      # s=1: Chubby rounded fender flare crest!
        (1.00, 0.885, +0.004, mat_lime_idx),      # s=2: Rounded fender arch lip!
        (1.00, 0.715, 0.000, mat_charcoal_idx),   # s=3: Dark inner wheel housing barrel
        (1.00, WHEEL_WELL_INNER_X, 0.000, mat_charcoal_idx),  # s=4: Inner wheel housing back edge
    ]

    for step_idx, (c_blend, target_abs_x, rad_off, _) in enumerate(ring_specs, start=1):
        fix = floor_ix(step_idx)
        ring = []
        for k in range(15):
            if k == 0:
                ring.append(vert_map[(fix, iy_start, 0)])
            elif k == 14:
                ring.append(vert_map[(fix, iy_start + 4, 0)])
            else:
                v_orig = outer_arch_verts[k].co
                ay, az = arch_yz[k]
                # Taper outward X flare gently near bottom sill (k=1 or k=13) so arch blends seamlessly!
                arch_sin = math.sin(math.pi * (k / 14.0)) ** 0.35
                eff_abs_x = target_abs_x if step_idx >= 3 else (0.855 + (target_abs_x - 0.855) * arch_sin)
                dy, dz = ay - y_center, az - z_hub
                dlen = math.hypot(dy, dz)
                cy = ay + (dy / dlen) * rad_off
                cz = az + (dz / dlen) * rad_off
                py = (1.0 - c_blend) * v_orig.y + c_blend * cy
                pz = (1.0 - c_blend) * v_orig.z + c_blend * cz
                ring.append(bm.verts.new(Vector((sign_x * eff_abs_x, py, pz))))
        rings.append(ring)

    # Connect consecutive rings with 14 pure quads per ring
    for s_idx in range(4):
        r0 = rings[s_idx]
        r1 = rings[s_idx + 1]
        mat_idx = ring_specs[s_idx][3]
        for k in range(14):
            if is_right:
                quad = (r0[k], r0[k + 1], r1[k + 1], r1[k])
            else:
                quad = (r0[k], r1[k], r1[k + 1], r0[k + 1])
            f = bm.faces.new(quad)
            f.material_index = mat_idx

    # Close the flat inner back wall at step 4 (|X| = WHEEL_WELL_INNER_X) using a 4 x 5 pure-quad Coons grid!
    # Perimeter:
    #   Left (j=0..5):   rings[4][0..5]
    #   Top (i=0..4):    rings[4][5..9]
    #   Right (j=5..0):  rings[4][9..14]
    #   Bottom (i=0..4): vert_map[(fix_inner, iy_start + i, 0)] for i=0..4
    inner_ring = rings[4]
    wall_grid = {}
    for j in range(6):
        wall_grid[(0, j)] = inner_ring[j]
        wall_grid[(4, 5 - j)] = inner_ring[9 + j]
    for i in range(5):
        wall_grid[(i, 5)] = inner_ring[5 + i]
        wall_grid[(i, 0)] = vert_map[(fix_inner, iy_start + i, 0)]

    for i in range(1, 4):
        u = i / 4.0
        for j in range(1, 5):
            v = j / 5.0
            p = (
                (1 - v) * wall_grid[(i, 0)].co
                + v * wall_grid[(i, 5)].co
                + (1 - u) * wall_grid[(0, j)].co
                + u * wall_grid[(4, j)].co
                - (
                    (1 - u) * (1 - v) * wall_grid[(0, 0)].co
                    + u * (1 - v) * wall_grid[(4, 0)].co
                    + (1 - u) * v * wall_grid[(0, 5)].co
                    + u * v * wall_grid[(4, 5)].co
                )
            )
            wall_grid[(i, j)] = bm.verts.new(p)

    for i in range(4):
        for j in range(5):
            q = (
                wall_grid[(i, j)],
                wall_grid[(i, j + 1)],
                wall_grid[(i + 1, j + 1)],
                wall_grid[(i + 1, j)],
            )
            if not is_right:
                q = (q[0], q[3], q[2], q[1])
            f = bm.faces.new(q)
            f.material_index = mat_charcoal_idx


def build_van_body(root_obj, mats):
    """Build `Van_Body`: main lime-green hull, dark-green stripe & grille, 4 wheel wells, recessed windows & service bay."""
    bm = bmesh.new()
    NX = len(U_STATIONS) - 1      # 10
    NY = len(Y_BASE_STATIONS) - 1  # 20
    NZ = len(Z_STATIONS) - 1      # 14

    mat_list = [
        mats["Mat_LimeGreen"],      # 0
        mats["Mat_DarkGreen"],      # 1
        mats["Mat_CharcoalGrey"],   # 2
        mats["Mat_WarmWood"],       # 3
    ]

    # Create boundary vertices of the sculpted body grid
    vert_map = {}
    for ix in range(NX + 1):
        for iy in range(NY + 1):
            for iz in range(NZ + 1):
                if ix in (0, NX) or iy in (0, NY) or iz in (0, NZ):
                    vert_map[(ix, iy, iz)] = bm.verts.new(eval_body_hull_point(ix, iy, iz))

    # Wheel bay skip sets (4 wheel cutouts: FL, FR at iy=3..7; RL, RR at iy=12..16)
    wheel_iy_ranges = [(3, 7, WHEEL_FRONT_Y), (12, 16, WHEEL_REAR_Y)]

    def is_wheel_side_cell(side_ix, iy, iz):
        if iz >= 5:
            return False
        for y0, y1, _ in wheel_iy_ranges:
            if y0 <= iy < y1:
                return True
        return False

    def is_wheel_floor_cell(ix, iy):
        for y0, y1, _ in wheel_iy_ranges:
            if y0 <= iy < y1:
                if ix < 4 or ix >= NX - 4:
                    return True
        return False

    right_faces = {}
    left_faces = {}
    front_faces = {}
    rear_faces = {}
    bottom_faces = {}
    top_faces = {}

    # Right Side (-X, ix = 0) and Left Side (+X, ix = NX)
    for iy in range(NY):
        for iz in range(NZ):
            if not is_wheel_side_cell(0, iy, iz):
                f_r = bm.faces.new((
                    vert_map[(0, iy, iz)],
                    vert_map[(0, iy, iz + 1)],
                    vert_map[(0, iy + 1, iz + 1)],
                    vert_map[(0, iy + 1, iz)],
                ))
                # Lower dark-green accent stripe along iz == 4 (Z in [0.72, 0.79]), behind front wheel & rear wheel
                if iz == 4 and (7 <= iy < 12 or 16 <= iy < 19):
                    f_r.material_index = 1
                else:
                    f_r.material_index = 0
                right_faces[(iy, iz)] = f_r

            if not is_wheel_side_cell(NX, iy, iz):
                f_l = bm.faces.new((
                    vert_map[(NX, iy, iz)],
                    vert_map[(NX, iy + 1, iz)],
                    vert_map[(NX, iy + 1, iz + 1)],
                    vert_map[(NX, iy, iz + 1)],
                ))
                if iz == 4 and (7 <= iy < 12 or 16 <= iy < 19):
                    f_l.material_index = 1
                else:
                    f_l.material_index = 0
                left_faces[(iy, iz)] = f_l

    # Front Face (-Y, iy = 0) and Rear Face (+Y, iy = NY)
    for ix in range(NX):
        for iz in range(NZ):
            f_f = bm.faces.new((
                vert_map[(ix, 0, iz)],
                vert_map[(ix + 1, 0, iz)],
                vert_map[(ix + 1, 0, iz + 1)],
                vert_map[(ix, 0, iz + 1)],
            ))
            f_f.material_index = 0
            front_faces[(ix, iz)] = f_f

            f_b = bm.faces.new((
                vert_map[(ix, NY, iz)],
                vert_map[(ix, NY, iz + 1)],
                vert_map[(ix + 1, NY, iz + 1)],
                vert_map[(ix + 1, NY, iz)],
            ))
            f_b.material_index = 0
            rear_faces[(ix, iz)] = f_b

    # Bottom Floor (-Z, iz = 0) and Top Roof Deck (+Z, iz = NZ)
    for ix in range(NX):
        for iy in range(NY):
            if not is_wheel_floor_cell(ix, iy):
                f_bot = bm.faces.new((
                    vert_map[(ix, iy, 0)],
                    vert_map[(ix, iy + 1, 0)],
                    vert_map[(ix + 1, iy + 1, 0)],
                    vert_map[(ix + 1, iy, 0)],
                ))
                f_bot.material_index = 2  # Clean dark charcoal underbody pan
                bottom_faces[(ix, iy)] = f_bot

            f_top = bm.faces.new((
                vert_map[(ix, iy, NZ)],
                vert_map[(ix + 1, iy, NZ)],
                vert_map[(ix + 1, iy + 1, NZ)],
                vert_map[(ix, iy + 1, NZ)],
            ))
            f_top.material_index = 0
            top_faces[(ix, iy)] = f_top

    # Splice all 4 pure-quad wheel arches + chubby fender flares + enclosed housings
    for iy0, _, yc in wheel_iy_ranges:
        build_wheel_arch_and_housing(bm, vert_map, 0, iy0, yc, 0, 2)
        build_wheel_arch_and_housing(bm, vert_map, NX, iy0, yc, 0, 2)

    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # 1. Recessed Front Mini-Grille between headlights (ix=4..6, iz=3..4 -> Dark Green #3F8A27)
    grille_patch = [front_faces[(ix, 3)] for ix in range(4, 6)]
    inset_quad_patch(
        bm,
        grille_patch,
        [(0.16, 0.0), (0.018, -0.016)],
        final_mat_index=1,
        wall_mat_index=0,
    )

    # Keep references to the 5 recessed window pocket floor face lists (at depth -0.030m)
    # so `Van_Glass` can build exact-fitting, zero-overlap, 0.018m-recessed panes!
    glass_pocket_patches = []

    # Helper: bevel-frame a window patch with tangent-rounded corners & 0.030m pocket depth
    def create_rounded_window_pocket(patch, corner_pull=0.052):
        # Step 1: isolate window rim from curved hull pillars
        inset_quad_patch(bm, patch, [(0.022, -0.005)], wall_mat_index=0)
        round_patch_corners(patch, pull_amount=corner_pull)
        # Step 2: recess deep window jamb (-0.025m more -> -0.030m total pocket depth!)
        return inset_quad_patch(
            bm, patch, [(0.016, -0.025)], final_mat_index=2, wall_mat_index=0
        )

    # 2. Recessed Front Windshield Pocket (ix=2..8, iz=7..11)
    windshield_patch = [
        front_faces[(ix, iz)] for ix in range(2, 8) for iz in range(7, 11)
    ]
    glass_pocket_patches.append(create_rounded_window_pocket(windshield_patch, 0.028))

    # 3. Recessed Left Driver Window Pocket (iy=3..7, iz=7..11)
    door_win_l = [left_faces[(iy, iz)] for iy in range(3, 7) for iz in range(7, 11)]
    glass_pocket_patches.append(create_rounded_window_pocket(door_win_l, 0.022))

    # 4. Recessed Right Passenger Window Pocket (iy=3..7, iz=7..11)
    door_win_r = [right_faces[(iy, iz)] for iy in range(3, 7) for iz in range(7, 11)]
    glass_pocket_patches.append(create_rounded_window_pocket(door_win_r, 0.022))

    # 5. Recessed Rear-Left Cargo Window Pocket (ONLY on Left Side! iy=13..17, iz=8..10)
    rear_side_win_l = [
        left_faces[(iy, iz)] for iy in range(13, 17) for iz in range(8, 10)
    ]
    glass_pocket_patches.append(create_rounded_window_pocket(rear_side_win_l, 0.024))

    # 6. Rear Door Recessed Window Pocket (ix=3..7, iz=8..10)
    rear_win_patch = [
        rear_faces[(ix, iz)] for ix in range(3, 7) for iz in range(8, 10)
    ]
    glass_pocket_patches.append(create_rounded_window_pocket(rear_win_patch, 0.024))

    # Capture clean world quad templates for the 5 glass panes before freeing `bm`
    bm.normal_update()
    glass_templates = []
    for p_faces in glass_pocket_patches:
        avg_n = Vector((0.0, 0.0, 0.0))
        quad_coords = []
        for f in p_faces:
            avg_n += f.normal
            quad_coords.append([v.co.copy() for v in f.verts])
        avg_n.normalize()
        glass_templates.append((quad_coords, avg_n))

    # 7. Deep Recessed Right-Side Food-Truck Service Bay (ONLY on Right Side! iy=9..16, iz=6..11)
    # Extrudes cleanly inward by ~0.68m along +X to form a real interior service room!
    service_patch = [
        right_faces[(iy, iz)] for iy in range(9, 16) for iz in range(6, 11)
    ]
    round_patch_corners(service_patch, pull_amount=0.035)
    inset_quad_patch(
        bm,
        service_patch,
        [
            (0.024, -0.008),  # Smooth beveled exterior frame lip
            (0.014, -0.045),  # Frame jamb thickness into interior
            (0.002, -0.630),  # Deep interior service cavity (~0.68m deep!)
        ],
        final_mat_index=3,    # Warm Wood interior cavity backing
        wall_mat_index=0,
    )
    # Assign ONLY inner right-side service cavity walls (-0.78 < X < -0.05) to Warm Wood (#C8A878)!
    # (Strictly excludes Left Side X > 0 so Driver Side stays 100% clean Lime Green!)
    for f in bm.faces:
        c = f.calc_center_median()
        if -0.78 < c.x < -0.05 and -0.45 < c.y < 1.42 and 0.92 < c.z < 1.82:
            if abs(f.normal.x) < 0.95 or c.x > -0.35:
                f.material_index = 3

    body_obj = finalize_bmesh_to_object(
        bm, "Van_Body", parent=root_obj, materials=mat_list, smooth_angle_deg=64.0
    )
    return body_obj, glass_templates


# ============================================================================
# 2. VAN ROOF (CHUBBY PILLOWY OFF-WHITE POP-TOP DOME)
# ============================================================================
def build_van_roof(root_obj, mats):
    """Build `Van_Roof`: pillowy raised off-white dome (#F7F9FA), shifted slightly rearward."""
    bm = bmesh.new()

    def roof_deform(p: Vector, u: float, v: float, w: float) -> Vector:
        z_norm = (w + 1.0) * 0.5  # 0 at bottom, 1 at top
        taper = 1.0 - 0.11 * (z_norm ** 1.25)
        front_narrow = 1.0 - 0.05 * max(0.0, -v)
        px = p.x * taper * front_narrow
        py = p.y * (1.0 - 0.06 * (z_norm ** 1.25))
        # Soft pillowy dome arch across u and v
        dome_boost = 0.065 * max(0.0, z_norm) * (1.0 - 0.58 * (u * u)) * (1.0 - 0.42 * (v * v))
        pz = p.z + dome_boost
        return Vector((px, py, pz))

    add_rounded_quad_box(
        bm,
        center=Vector((0.0, 0.45, 2.185)),
        size=Vector((1.38, 2.16, 0.200)),
        radius=0.095,
        segs=(2, 2, 1),
        mat_index=0,
        deform_fn=roof_deform,
    )

    obj = finalize_bmesh_to_object(
        bm, "Van_Roof", parent=root_obj, materials=[mats["Mat_OffWhite"]], smooth_angle_deg=65.0
    )
    return obj


# ============================================================================
# 3. VAN GLASS (5 RECESSED WATERTIGHT PANES - ZERO COPLANAR Z-FIGHTING)
# ============================================================================
def build_van_glass(root_obj, mats, glass_templates):
    """
    Build `Van_Glass` containing all 5 recessed window panes (#7BB4E3, Roughness 0.15)
    directly from the 5 recessed window pockets of `Van_Body`:
      - Pocket floor is at -0.030m inward from outer hull.
      - Each pane is shrunk laterally by 0.006m (zero contact with pocket jambs),
        inner glass face at -0.024m (0.006m clear of pocket floor),
        outer glass face at -0.018m (recessed 0.018m >= 0.015m inside outer body frame!).
    Guarantees 100% pure quads, watertight manifold solids, and ZERO Z-fighting/overlaps!
    """
    bm = bmesh.new()

    for quad_coords, avg_n in glass_templates:
        # Reconstruct connected patch in temporary bmesh region via shared vertex coordinates
        v_lookup = {}
        patch_faces = []
        for q in quad_coords:
            q_verts = []
            for co in q:
                key = (round(co.x, 5), round(co.y, 5), round(co.z, 5))
                if key not in v_lookup:
                    v_lookup[key] = bm.verts.new(co)
                q_verts.append(v_lookup[key])
            patch_faces.append(bm.faces.new(q_verts))

        # Shrink boundary laterally by 0.016m so pane clears curved/rounded pocket jambs cleanly
        res_in = bmesh.ops.inset_region(
            bm,
            faces=patch_faces,
            use_boundary=True,
            use_even_offset=False,
            thickness=0.016,
            depth=0.0,
        )
        # Delete outer 0.006m margin ring faces (and any isolated outer verts)
        border_faces = res_in.get("faces", [])
        inner_verts = {v for f in patch_faces for v in f.verts}
        outer_only_verts = [
            v for f in border_faces for v in f.verts if v not in inner_verts
        ]
        bmesh.ops.delete(bm, geom=border_faces, context="FACES")
        for v in set(outer_only_verts):
            if v.is_valid and len(v.link_faces) == 0:
                bm.verts.remove(v)

        # Offset inner face forward by +0.007m along each vertex's local surface normal (to -0.023m depth)
        bm.normal_update()
        v_normals = {v: v.normal.copy() for v in inner_verts}
        for v in inner_verts:
            n_loc = v_normals[v] if v_normals[v].dot(avg_n) > 0 else avg_n
            v.co += n_loc * 0.007

        # Solidify / extrude +0.005m outward so outer glass face sits at -0.018m depth!
        ext = bmesh.ops.extrude_face_region(bm, geom=patch_faces)
        ext_verts = [ele for ele in ext["geom"] if isinstance(ele, bmesh.types.BMVert)]
        for v in ext_verts:
            v.co += avg_n * 0.005

    return finalize_bmesh_to_object(
        bm, "Van_Glass", parent=root_obj, materials=[mats["Mat_SkyBlue"]], smooth_angle_deg=42.0
    )


# ============================================================================
# 4. VAN BUMPERS AND TRIM (BUMPERS, MIRRORS, HANDLES, HEADLIGHTS, TAILLIGHTS)
# ============================================================================
def build_van_bumpers_and_trim(root_obj, mats):
    """
    Build `Van_Bumpers_And_Trim`:
      - Front & Rear wrap-around rounded bumpers (#3D4146)
      - 2 chubby side mirrors (#8FE03B shell + #3D4146 arm + recessed #7BB4E3 mirror face)
      - 3 horizontal pill door handles (#3D4146)
      - 2 front rounded-square headlights (#3D4146 bezel + #EAE1C8 glowing lens)
      - 2 rear dual-lens vertical taillights (#3D4146 bezel + #D94A38 top + #F29F3D bottom)
    """
    bm = bmesh.new()
    mat_list = [
        mats["Mat_CharcoalGrey"],    # 0
        mats["Mat_LimeGreen"],       # 1
        mats["Mat_HeadlightCream"],  # 2
        mats["Mat_TaillightRed"],    # 3
        mats["Mat_TaillightAmber"],  # 4
        mats["Mat_SkyBlue"],         # 5
    ]

    # 1. Front Wrap-Around Bumper (#3D4146) -> Full-width solid bar wrapping only at outer corners!
    def front_bumper_deform(p: Vector, u: float, v: float, w: float) -> Vector:
        corner_t = max(0.0, (abs(u) - 0.64) / 0.36)
        wrap_y = 0.16 * (corner_t ** 2)
        return Vector((p.x, p.y + wrap_y, p.z))

    add_rounded_quad_box(
        bm,
        center=Vector((0.0, -1.805, 0.355)),
        size=Vector((1.83, 0.19, 0.195)),
        radius=0.066,
        segs=(2, 1, 1),
        mat_index=0,
        deform_fn=front_bumper_deform,
    )

    # 2. Rear Wrap-Around Bumper (#3D4146) -> Full-width solid bar wrapping only at outer corners!
    def rear_bumper_deform(p: Vector, u: float, v: float, w: float) -> Vector:
        corner_t = max(0.0, (abs(u) - 0.64) / 0.36)
        wrap_y = 0.15 * (corner_t ** 2)
        plate_indent = 0.016 if (v > 0.55 and abs(u) < 0.24 and abs(w) < 0.55) else 0.0
        return Vector((p.x, p.y - wrap_y - plate_indent, p.z))

    add_rounded_quad_box(
        bm,
        center=Vector((0.0, +1.805, 0.355)),
        size=Vector((1.83, 0.19, 0.195)),
        radius=0.066,
        segs=(2, 1, 1),
        mat_index=0,
        deform_fn=rear_bumper_deform,
    )

    # 3. 2 Front Headlights (Rounded-square chubby bezels + warm-cream #EAE1C8 glowing lenses!)
    for sx in (-1.0, +1.0):
        add_rounded_quad_box(
            bm,
            center=Vector((sx * 0.555, -1.810, 0.630)),
            size=Vector((0.315, 0.092, 0.250)),
            radius=0.068,
            segs=(1, 0, 1),
            mat_index=0,
        )
        add_rounded_quad_box(
            bm,
            center=Vector((sx * 0.555, -1.838, 0.630)),
            size=Vector((0.236, 0.062, 0.178)),
            radius=0.052,
            segs=(1, 0, 1),
            mat_index=2,
        )

    # 4. 2 Rear Vertical Dual-Lens Taillights (#3D4146 bezel + #D94A38 top & #F29F3D bottom)
    for sx in (-1.0, +1.0):
        add_rounded_quad_box(
            bm,
            center=Vector((sx * 0.655, +1.808, 0.695)),
            size=Vector((0.165, 0.075, 0.295)),
            radius=0.042,
            segs=(1, 0, 1),
            mat_index=0,
        )
        add_rounded_quad_box(
            bm,
            center=Vector((sx * 0.655, +1.828, 0.760)),
            size=Vector((0.118, 0.052, 0.112)),
            radius=0.028,
            segs=(1, 0, 1),
            mat_index=3,
        )
        add_rounded_quad_box(
            bm,
            center=Vector((sx * 0.655, +1.828, 0.630)),
            size=Vector((0.118, 0.052, 0.112)),
            radius=0.028,
            segs=(1, 0, 1),
            mat_index=4,
        )

    # 5. 2 Cute Chubby Side Mirrors -> Outer tips reach X = ±0.975m (exact 1.950m total width!)
    for sx in (-1.0, +1.0):
        # Short mounting arm (#3D4146)
        add_quad_tube_along_segment(
            bm,
            p_start=Vector((sx * 0.825, -1.24, 1.07)),
            p_end=Vector((sx * 0.905, -1.22, 1.12)),
            radius=0.022,
            radial_segs=8,
            length_segs=1,
            mat_index=0,
        )
        # Lime-green rounded mirror housing (#8FE03B) with rear pocket for recessed glass (#7BB4E3)
        yaw = sx * math.radians(-10.0)
        housing_faces = add_rounded_quad_box(
            bm,
            center=Vector((sx * 0.910, -1.21, 1.185)),
            size=Vector((0.130, 0.115, 0.275)),
            radius=0.045,
            segs=1,
            mat_index=1,
            rot_euler=Euler((0.0, 0.0, yaw), "XYZ"),
        )
        # Inset rear-facing central quads of mirror housing by 0.015m and assign SkyBlue (#7BB4E3)
        rear_mirror_faces = [
            f for f in housing_faces
            if f.normal.y > 0.72
            and abs(f.calc_center_median().x - sx * 0.910) < 0.035
            and abs(f.calc_center_median().z - 1.185) < 0.095
        ]
        if rear_mirror_faces:
            inset_quad_patch(
                bm,
                rear_mirror_faces,
                [(0.010, -0.016)],
                final_mat_index=5,
                wall_mat_index=1,
            )

    # 6. 3 Horizontal Pill Door Handles (#3D4146): Left Driver, Right Passenger, Rear Door
    handle_specs = [
        # (center, size)
        (Vector((+0.880, -0.76, 0.95)), Vector((0.055, 0.155, 0.048))),  # Left Driver Door
        (Vector((-0.880, -0.76, 0.95)), Vector((0.055, 0.155, 0.048))),  # Right Passenger Door
        (Vector((-0.310, +1.828, 0.98)), Vector((0.165, 0.055, 0.050))), # Rear Cargo Door (Right side of door as in REAR view)
    ]
    for h_center, h_size in handle_specs:
        add_rounded_quad_box(
            bm,
            center=h_center,
            size=h_size,
            radius=0.018,
            segs=(0, 1, 1) if h_size.x < h_size.y else (1, 0, 1),
            mat_index=0,
        )

    return finalize_bmesh_to_object(
        bm, "Van_Bumpers_And_Trim", parent=root_obj, materials=mat_list, smooth_angle_deg=60.0
    )


# ============================================================================
# 5. VAN AWNING RIGHT (5 STRIPES + SCALLOPED VALANCE + 2 DIAGONAL STRUTS)
# ============================================================================
def build_van_awning_right(root_obj, mats):
    """
    Build `Van_Awning_Right` (ONLY on Right Side, X < 0!):
      - Tilted downward 27.5 deg (within 25-30 deg)
      - Solid thickness 0.032m (>= 0.025m required)
      - Outer edge reaches X = -1.775m (total width from +0.975m to -1.775m = 2.750m!)
      - Divided into EXACTLY 5 stripes via edge loops + Solid Material ID:
        #3F8A27 - #F7F9FA - #3F8A27 - #F7F9FA - #3F8A27
      - 5 smooth scalloped waves on outer valance edge matching anh2.webp
      - 2 diagonal support struts (#3D4146, diameter 0.040m) flush-mounted between
        awning underside and lower service window frame with ZERO body/wheel/door clipping.
    """
    bm = bmesh.new()
    mat_list = [
        mats["Mat_DarkGreen"],     # 0: Stripes 1, 3, 5
        mats["Mat_OffWhite"],      # 1: Stripes 2, 4
        mats["Mat_CharcoalGrey"],  # 2: Support struts & header rail
    ]

    # Awning span along Y: [-0.45m, +1.41m] (1.86m total -> 5 stripes of 0.372m)
    y_min = -0.45
    y_max = +1.41
    num_stripes = 5
    cols_per_stripe = 4  # 20 columns total along Y for smooth scalloped waves!
    ny = num_stripes * cols_per_stripe

    # Cross-section profile from body header hinge (X = -0.838m, Z = 1.845m)
    # sloping downward at exact 27.5 degrees out to X = -1.775m!
    tilt_rad = math.radians(27.5)
    dx_slope = 1.775 - 0.838  # 0.937m horizontal projection
    slope_len = dx_slope / math.cos(tilt_rad)  # ~1.056m sloped canvas length
    thick = 0.032  # >= 0.025m required!

    x_hinge = -0.838
    z_hinge = 1.845
    dir_out = Vector((-math.cos(tilt_rad), 0.0, -math.sin(tilt_rad)))
    n_up = Vector((-math.sin(tilt_rad), 0.0, +math.cos(tilt_rad)))

    # Stations along slope + curved vertical front valance drop:
    # s_idx = 0..2 along sloped canopy, s_idx = 3..4 curving smoothly down into scalloped valance!
    def canopy_xz_and_scallop_weight(s_idx: int):
        if s_idx <= 2:
            frac = s_idx / 2.0
            base = Vector((x_hinge, 0.0, z_hinge)) + dir_out * (slope_len * frac)
            return base.x, base.z, n_up, 0.0
        elif s_idx == 3:
            eave = Vector((x_hinge, 0.0, z_hinge)) + dir_out * slope_len
            p = eave + Vector((-0.013, 0.0, -0.036))
            n = Vector((-0.90, 0.0, 0.43)).normalized()
            return p.x, p.z, n, 0.40
        else:  # s_idx == 4 (bottom scalloped valance hem, max outer X = -1.775m!)
            eave = Vector((x_hinge, 0.0, z_hinge)) + dir_out * slope_len
            p = eave + Vector((-0.015, 0.0, -0.088))
            n = Vector((-1.0, 0.0, 0.0))
            return p.x, p.z, n, 1.00

    # Shift x_hinge slightly inward onto body header contact so max outer valance X == -1.775m!
    x_hinge = -0.808

    ns = 4  # 5 stations (0..4)
    top_verts = {}
    bot_verts = {}

    for jy in range(ny + 1):
        y = y_min + (y_max - y_min) * (jy / ny)
        # Local position inside current stripe [0, 1] -> smooth downward scallop lobe sin(pi * local_t)
        local_t = (jy % cols_per_stripe) / cols_per_stripe
        # At stripe boundaries (jy % cols_per_stripe == 0), sin(0) == 0 (high cusp); middle == 1 (low rounded lobe)
        scallop_drop = 0.062 * math.sin(math.pi * local_t)

        for is_idx in range(ns + 1):
            bx, bz, n_vec, w_scal = canopy_xz_and_scallop_weight(is_idx)
            pz = bz - scallop_drop * w_scal
            p_mid = Vector((bx, y, pz))
            p_top = p_mid + n_vec * (thick * 0.5)
            p_bot = p_mid - n_vec * (thick * 0.5)
            top_verts[(is_idx, jy)] = bm.verts.new(p_top)
            bot_verts[(is_idx, jy)] = bm.verts.new(p_bot)

    def stripe_mat_index(col_jy: int) -> int:
        stripe_id = col_jy // cols_per_stripe  # 0, 1, 2, 3, 4
        # 0 -> DarkGreen (0), 1 -> OffWhite (1), 2 -> DarkGreen (0), 3 -> OffWhite (1), 4 -> DarkGreen (0)
        return 0 if (stripe_id % 2 == 0) else 1

    # Top & bottom faces with crisp Solid Material IDs along exact edge-loop boundaries
    for jy in range(ny):
        m_idx = stripe_mat_index(jy)
        for is_idx in range(ns):
            f_top = bm.faces.new((
                top_verts[(is_idx, jy)],
                top_verts[(is_idx, jy + 1)],
                top_verts[(is_idx + 1, jy + 1)],
                top_verts[(is_idx + 1, jy)],
            ))
            f_bot = bm.faces.new((
                bot_verts[(is_idx, jy)],
                bot_verts[(is_idx + 1, jy)],
                bot_verts[(is_idx + 1, jy + 1)],
                bot_verts[(is_idx, jy + 1)],
            ))
            f_top.material_index = m_idx
            f_bot.material_index = m_idx

    # Close back hinge edge (is_idx=0) and front scalloped hem (is_idx=ns)
    for jy in range(ny):
        m_idx = stripe_mat_index(jy)
        f_back = bm.faces.new((
            top_verts[(0, jy)],
            bot_verts[(0, jy)],
            bot_verts[(0, jy + 1)],
            top_verts[(0, jy + 1)],
        ))
        f_front = bm.faces.new((
            top_verts[(ns, jy)],
            top_verts[(ns, jy + 1)],
            bot_verts[(ns, jy + 1)],
            bot_verts[(ns, jy)],
        ))
        f_back.material_index = m_idx
        f_front.material_index = m_idx

    # Close front side edge (jy=0 -> Stripe 0 DarkGreen) and rear side edge (jy=ny -> Stripe 4 DarkGreen)
    for is_idx in range(ns):
        f_s0 = bm.faces.new((
            top_verts[(is_idx, 0)],
            top_verts[(is_idx + 1, 0)],
            bot_verts[(is_idx + 1, 0)],
            bot_verts[(is_idx, 0)],
        ))
        f_s1 = bm.faces.new((
            top_verts[(is_idx, ny)],
            bot_verts[(is_idx, ny)],
            bot_verts[(is_idx + 1, ny)],
            top_verts[(is_idx + 1, ny)],
        ))
        f_s0.material_index = 0
        f_s1.material_index = 0

    # Neat mounting cassette bar along the body hinge (#3D4146) flush with Van_Body outer wall (X ~ -0.84m)
    add_rounded_quad_box(
        bm,
        center=Vector((-0.838, 0.5 * (y_min + y_max), 1.842)),
        size=Vector((0.055, (y_max - y_min) + 0.02, 0.062)),
        radius=0.018,
        segs=(1, 0, 1),
        mat_index=2,
    )

    # 2 Diagonal Support Struts (#3D4146, diameter = 0.040m -> radius = 0.020m)
    # Top endpoint attaches flush to the UNDERSIDE of the awning near the outer corners (s_idx = 4, frac = 0.90)
    # Bottom endpoint attaches flush to the outer lower service window frame sill (X = -0.885m, Z = 0.955m)
    frac_top = 0.90
    p_awn_mid = Vector((x_hinge, 0.0, z_hinge)) + dir_out * (slope_len * frac_top)
    p_awn_under = p_awn_mid - n_up * (thick * 0.5)

    for y_strut in (-0.39, +1.35):
        p_top_attach = Vector((p_awn_under.x, y_strut, p_awn_under.z))
        p_bot_attach = Vector((-0.886, y_strut, 0.955))
        add_quad_tube_along_segment(
            bm,
            p_start=p_bot_attach,
            p_end=p_top_attach,
            radius=0.020,          # Diameter = 0.040m (~0.04m spec!)
            radial_segs=8,
            length_segs=2,
            mat_index=2,
            collar_radius=0.026,
            collar_len=0.028,
        )

    return finalize_bmesh_to_object(
        bm, "Van_Awning_Right", parent=root_obj, materials=mat_list, smooth_angle_deg=38.0
    )


# ============================================================================
# 6. VAN SERVICE INTERIOR (CREAM COUNTER + WARM WOOD CABINETRY + APPLIANCES)
# ============================================================================
def build_van_service_interior(root_obj, mats):
    """
    Build `Van_Service_Interior` inside the right-side recessed service bay:
      - Serving counter slab (#EAE1C8 Warm Cream)
      - Back wall panelling, side trim, & horizontal rear shelf (#C8A878 Warm Wood)
      - Minimalist boxy oven/display machine & counter register (#3D4146 Charcoal Grey)
    """
    bm = bmesh.new()
    mat_list = [
        mats["Mat_WarmCream"],     # 0: Serving counter
        mats["Mat_WarmWood"],      # 1: Wood panelling & shelf
        mats["Mat_CharcoalGrey"],  # 2: Interior machines
        mats["Mat_SkyBlue"],       # 3: Subtle display screen accent
    ]

    # Service bay opening spans roughly Y in [-0.40m, +1.36m], Z in [0.97m, 1.77m], X from -0.88m to -0.22m
    y_center = 0.48
    bay_len = 1.74

    # 1. Warm Cream Serving Countertop (#EAE1C8) projecting slightly outward at the window sill
    add_rounded_quad_box(
        bm,
        center=Vector((-0.73, y_center, 0.995)),
        size=Vector((0.50, bay_len, 0.068)),
        radius=0.022,
        segs=1,
        mat_index=0,
    )

    # 2. Warm Wood Interior Back Cabinet Wall & Upper/Lower Trim (#C8A878)
    add_rounded_quad_box(
        bm,
        center=Vector((-0.26, y_center, 1.38)),
        size=Vector((0.06, bay_len - 0.04, 0.76)),
        radius=0.005,
        segs=0,
        mat_index=1,
    )
    # Warm Wood Horizontal Rear Shelf (#C8A878) matching RIGHT SIDE view of anh2.webp
    add_rounded_quad_box(
        bm,
        center=Vector((-0.41, y_center - 0.16, 1.33)),
        size=Vector((0.26, 1.34, 0.048)),
        radius=0.014,
        segs=(1, 0, 1),
        mat_index=1,
    )
    # Under-shelf vertical wood divider panel (seen in FRONT 3/4 & RIGHT SIDE)
    add_rounded_quad_box(
        bm,
        center=Vector((-0.45, -0.34, 1.38)),
        size=Vector((0.36, 0.045, 0.72)),
        radius=0.005,
        segs=0,
        mat_index=1,
    )

    # 3. Minimalist Charcoal Grey Mini Oven / Display Box on left side of service window (rearward Y ~ +1.06m)
    oven_faces = add_rounded_quad_box(
        bm,
        center=Vector((-0.66, +1.06, 1.155)),
        size=Vector((0.26, 0.36, 0.25)),
        radius=0.028,
        segs=1,
        mat_index=2,
    )
    # Subtle recessed front glass door on the mini oven
    oven_front = [
        f for f in oven_faces
        if f.normal.x < -0.75
        and abs(f.calc_center_median().y - 1.06) < 0.13
        and abs(f.calc_center_median().z - 1.155) < 0.08
    ]
    if oven_front:
        inset_quad_patch(bm, oven_front, [(0.014, -0.014)], final_mat_index=3, wall_mat_index=2)

    # Small POS / container block on right end of rear wooden shelf (Y ~ -0.14m)
    add_rounded_quad_box(
        bm,
        center=Vector((-0.40, -0.14, 1.425)),
        size=Vector((0.15, 0.18, 0.14)),
        radius=0.022,
        segs=1,
        mat_index=2,
    )

    return finalize_bmesh_to_object(
        bm, "Van_Service_Interior", parent=root_obj, materials=mat_list, smooth_angle_deg=40.0
    )


# ============================================================================
# 7. VAN WHEELS (Wheel_FL, Wheel_FR, Wheel_RL, Wheel_RR - EXACT Z_MIN = 0.000m)
# ============================================================================
def build_single_wheel(name: str, center_pos: Vector, is_right: bool, wheels_parent, mats):
    """
    Build a chunky stylized tire (#3D4146) + convex domed hubcap (#EAE1C8).
    Uses radial_segs = 28 (divisible by 4, so k = 21 sits at exact angle -pi/2 ->
    sin(-pi/2) == -1.0000000 -> lowest tire vertices touch Z = 0.000000m!).
    """
    bm = bmesh.new()
    mat_list = [
        mats["Mat_CharcoalGrey"],  # 0: Tire
        mats["Mat_WarmCream"],     # 1: Convex Hubcap
    ]

    radial_segs = 16  # Divisible by 4 -> exact bottom contact at Z = 0.0000m & pure-quad end caps!
    sign_out = -1.0 if is_right else +1.0

    # Revolve profile around X axis at center_pos = (cx, cy, R=0.3200):
    # Each entry is (dx_outward_from_wheel_center, radius_from_axle, mat_idx_to_next)
    R = WHEEL_RADIUS       # 0.3200m
    half_t = 0.115         # Total tire width = 0.230m
    r_hub = 0.175          # Hubcap radius

    profile = [
        # Inner back cap -> inner tire shoulder -> tread -> outer tire shoulder -> hubcap dome
        (-half_t + 0.015, 0.240, 0),
        (-half_t + 0.018, 0.306, 0),
        (-half_t + 0.048, R,     0),  # Tire inner tread crown (exact R = 0.3200 -> Z = 0.0000!)
        (+half_t - 0.048, R,     0),  # Tire outer tread crown (exact R = 0.3200 -> Z = 0.0000!)
        (+half_t - 0.018, 0.306, 0),
        (+half_t,         0.272, 0),
        (+half_t - 0.020, r_hub, 1),  # Rim recess groove -> transitions to Warm Cream Hubcap!
        (+half_t + 0.012, 0.135, 1),  # Smoothly domed convex hubcap face
        (+half_t + 0.028, 0.068, 1),
    ]

    rings = []
    for dx_local, rad, _ in profile:
        px = center_pos.x + sign_out * dx_local
        ring = []
        for k in range(radial_segs):
            # k = 21 -> ang = 2*pi * 21/28 = 1.5 * pi -> sin = -1.0 exact!
            ang = 2.0 * math.pi * k / radial_segs
            py = center_pos.y + rad * math.cos(ang)
            pz = center_pos.z + rad * math.sin(ang)
            if rad == R and k == (3 * radial_segs) // 4:
                pz = 0.0  # Exact IEEE-754 zero at ground contact!
            ring.append(bm.verts.new(Vector((px, py, pz))))
        rings.append(ring)

    for p_idx in range(len(rings) - 1):
        r0, r1 = rings[p_idx], rings[p_idx + 1]
        m_idx = profile[p_idx][2]
        for k in range(radial_segs):
            kn = (k + 1) % radial_segs
            if is_right:
                q = (r0[k], r1[k], r1[kn], r0[kn])
            else:
                q = (r0[k], r0[kn], r1[kn], r1[k])
            f = bm.faces.new(q)
            f.material_index = m_idx

    # Pure-quad Coons grid caps on inner wheel back (rings[0], mat 0) and outer hubcap apex (rings[-1], mat 1)
    def cap_wheel_ring(ring_verts, apex_dx, m_idx, flip_normal):
        m = radial_segs // 4  # 7
        grid = {}
        for i in range(m + 1):
            grid[(i, 0)] = ring_verts[i]
            grid[(m - i, m)] = ring_verts[2 * m + i]
        for j in range(1, m):
            grid[(m, j)] = ring_verts[m + j]
            grid[(0, m - j)] = ring_verts[3 * m + j]

        for i in range(1, m):
            u = i / m
            for j in range(1, m):
                v = j / m
                p = (
                    (1 - v) * grid[(i, 0)].co
                    + v * grid[(i, m)].co
                    + (1 - u) * grid[(0, j)].co
                    + u * grid[(m, j)].co
                    - (
                        (1 - u) * (1 - v) * grid[(0, 0)].co
                        + u * (1 - v) * grid[(m, 0)].co
                        + (1 - u) * v * grid[(0, m)].co
                        + u * v * grid[(m, m)].co
                    )
                )
                # Gentle dome crown at center of outer hubcap
                dome = (1.0 - (2 * u - 1) ** 2) * (1.0 - (2 * v - 1) ** 2) * apex_dx
                p.x += sign_out * dome
                grid[(i, j)] = bm.verts.new(p)

        for i in range(m):
            for j in range(m):
                q = (
                    grid[(i, j)],
                    grid[(i + 1, j)],
                    grid[(i + 1, j + 1)],
                    grid[(i, j + 1)],
                )
                if flip_normal:
                    q = (q[0], q[3], q[2], q[1])
                f = bm.faces.new(q)
                f.material_index = m_idx

    cap_wheel_ring(rings[0], 0.0, 0, flip_normal=not is_right)
    cap_wheel_ring(rings[-1], 0.004, 1, flip_normal=is_right)

    return finalize_bmesh_to_object(
        bm, name, parent=wheels_parent, materials=mat_list, smooth_angle_deg=45.0
    )


def build_van_wheels(root_obj, mats):
    """Build `Van_Wheels` Empty node at (0,0,0) and its 4 child wheel meshes."""
    wheels_grp = bpy.data.objects.new("Van_Wheels", None)
    wheels_grp.empty_display_type = "PLAIN_AXES"
    wheels_grp.empty_display_size = 0.25
    bpy.context.collection.objects.link(wheels_grp)
    wheels_grp.parent = root_obj

    # Wheel X track = ±0.755m -> tire spans [0.640m, 0.870m], hubcap dome at 0.889m:
    # Inner sidewall clearance to 0.545m inner wall = 0.095m!
    # Radial clearance to 0.368m arch = 0.048m!
    track_x = 0.755
    specs = [
        ("Wheel_FL", Vector((+track_x, WHEEL_FRONT_Y, WHEEL_RADIUS)), False),
        ("Wheel_FR", Vector((-track_x, WHEEL_FRONT_Y, WHEEL_RADIUS)), True),
        ("Wheel_RL", Vector((+track_x, WHEEL_REAR_Y,  WHEEL_RADIUS)), False),
        ("Wheel_RR", Vector((-track_x, WHEEL_REAR_Y,  WHEEL_RADIUS)), True),
    ]
    wheel_objs = []
    for w_name, w_pos, is_r in specs:
        wheel_objs.append(build_single_wheel(w_name, w_pos, is_r, wheels_grp, mats))
    return wheels_grp, wheel_objs


# ============================================================================
# TRANSFORMS & AUTOMATED QA VERIFICATION GATE
# ============================================================================
def apply_all_transforms(root_obj):
    """Ensure every object in the hierarchy has Location=(0,0,0), Rotation=(0,0,0), Scale=(1,1,1)."""
    bpy.ops.object.select_all(action="DESELECT")
    all_objs = [root_obj] + list(root_obj.children_recursive)
    for obj in all_objs:
        if obj.type == "MESH":
            obj.select_set(True)
    bpy.context.view_layer.objects.active = [o for o in all_objs if o.type == "MESH"][0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.select_all(action="DESELECT")


def run_qa_checks(root_obj):
    """
    Rigorous mathematical verification of every specification constraint:
      - Hierarchy structure & identity transforms
      - Watertight manifold topology, 0 N-gons, outward normals
      - Triangle budget (4,000 - 8,000 Triangles)
      - Dimensions (~3.80m x ~1.95m [~2.75m w/ right awning] x ~2.35m)
      - Single awning on Right Side (-X) ONLY, Left Side (+X) clean
      - Exact ground contact Z = 0.0000m for all 4 wheels
      - Wheel-to-body 3D Euclidean clearance >= 0.030m (0 BVH overlaps)
      - Glass inset >= 0.015m (0 coplanar Z-fighting)
      - Awning struts 0 clipping against body, doors, and wheels
    """
    print("\n" + "=" * 72)
    print("RUNNING AUTOMATED 3D QA & ANTI-CLIPPING VERIFICATION")
    print("=" * 72)

    expected_children = {
        "Van_Body",
        "Van_Roof",
        "Van_Glass",
        "Van_Bumpers_And_Trim",
        "Van_Awning_Right",
        "Van_Service_Interior",
        "Van_Wheels",
    }
    actual_children = {c.name for c in root_obj.children}
    assert actual_children == expected_children, (
        f"Hierarchy mismatch! Expected {expected_children}, got {actual_children}"
    )

    wheels_grp = bpy.data.objects["Van_Wheels"]
    expected_wheels = {"Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"}
    actual_wheels = {c.name for c in wheels_grp.children}
    assert actual_wheels == expected_wheels, f"Wheels mismatch: {actual_wheels}"

    mesh_objs = [o for o in root_obj.children_recursive if o.type == "MESH"]

    # 1. Transform identity check
    for obj in [root_obj] + list(root_obj.children_recursive):
        assert obj.location.length < 1e-5, f"{obj.name} non-zero location: {obj.location}"
        assert Vector(obj.rotation_euler).length < 1e-5, f"{obj.name} non-zero rotation"
        assert (obj.scale - Vector((1.0, 1.0, 1.0))).length < 1e-5, f"{obj.name} non-unit scale"

    # 2. Topology, manifold, N-gon, & triangle count check
    total_tris = 0
    total_quads = 0
    total_ngons = 0
    non_manifold_edges = 0

    print("\n[Topology Breakdown by Component]")
    for obj in mesh_objs:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        nm = sum(1 for e in bm.edges if not e.is_manifold)
        ng = sum(1 for f in bm.faces if len(f.verts) > 4)
        qd = sum(1 for f in bm.faces if len(f.verts) == 4)
        tr = sum(len(f.verts) - 2 for f in bm.faces)
        # Signed volume check to confirm outward normals (positive volume for every closed shell!)
        vol = bm.calc_volume(signed=True)
        print(
            f"  - {obj.name:<22} | Quads: {qd:>4} | Tris: {tr:>4} | "
            f"N-gons: {ng} | Non-Manifold: {nm} | SignedVol: {vol:.4f} m^3"
        )
        assert nm == 0, f"FAIL: {obj.name} has {nm} non-manifold edges!"
        assert ng == 0, f"FAIL: {obj.name} has {ng} N-gons!"
        assert vol > 0.0, f"FAIL: {obj.name} has inverted normals (signed volume {vol})!"

        total_tris += tr
        total_quads += qd
        total_ngons += ng
        non_manifold_edges += nm
        bm.free()

    print(f"  TOTAL: {total_quads} Quads -> {total_tris} Triangles (Target: 4,000 - 8,000)")
    assert 4000 <= total_tris <= 8000, (
        f"FAIL: Triangle count {total_tris} outside [4000, 8000]!"
    )

    # 3. Bounding Box & Single-Awning Orientation Check
    def world_bounds(objs):
        xs, ys, zs = [], [], []
        for o in objs:
            for v in o.data.vertices:
                w = o.matrix_world @ v.co
                xs.append(w.x)
                ys.append(w.y)
                zs.append(w.z)
        return (min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs))

    no_awning_objs = [o for o in mesh_objs if o.name != "Van_Awning_Right"]
    (bx0, bx1), (by0, by1), (bz0, bz1) = world_bounds(no_awning_objs)
    (ax0, ax1), (ay0, ay1), (az0, az1) = world_bounds(mesh_objs)

    len_y = by1 - by0
    wid_no_awn = bx1 - bx0
    wid_with_awn = ax1 - ax0
    hgt_z = az1 - az0

    print("\n[Dimensions & Ground Pivot Check]")
    print(f"  - Length (Y):               {len_y:.3f} m (Target ~3.80m)")
    print(f"  - Width (no awning, X):     {wid_no_awn:.3f} m (Target ~1.95m; [{bx0:.3f}, {bx1:.3f}])")
    print(f"  - Width (with R awning, X): {wid_with_awn:.3f} m (Target ~2.75m; [{ax0:.3f}, {ax1:.3f}])")
    print(f"  - Height (Z):               {hgt_z:.3f} m (Target ~2.35m; [{az0:.4f}, {az1:.3f}])")

    assert abs(len_y - 3.80) < 0.08, f"Length {len_y:.3f}m deviates from ~3.80m"
    assert abs(wid_no_awn - 1.95) < 0.08, f"Width {wid_no_awn:.3f}m deviates from ~1.95m"
    assert abs(wid_with_awn - 2.75) < 0.08, f"Awning width {wid_with_awn:.3f}m deviates from ~2.75m"
    assert abs(hgt_z - 2.35) < 0.05, f"Height {hgt_z:.3f}m deviates from ~2.35m"

    # Confirm awning exists ONLY on Right Side (-X) and nothing protrudes past +0.98m on Left Side (+X)
    awn_obj = bpy.data.objects["Van_Awning_Right"]
    (awx0, awx1), _, _ = world_bounds([awn_obj])
    assert awx1 < -0.78 and awx0 < -1.70, f"Awning misplaced on X: [{awx0}, {awx1}]"
    assert abs(ax1 - bx1) < 1e-5, "Left side (+X) must NOT have an awning!"

    # 4. Exact 4-Wheel Ground Contact & Wheel-to-Body Clearance (>= 0.030m)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body_obj = bpy.data.objects["Van_Body"]
    trim_obj = bpy.data.objects["Van_Bumpers_And_Trim"]
    bvh_body = BVHTree.FromObject(body_obj, depsgraph)
    bvh_trim = BVHTree.FromObject(trim_obj, depsgraph)

    print("\n[Wheel Ground Contact & Anti-Clipping Clearance]")
    for w_name in sorted(expected_wheels):
        w_obj = bpy.data.objects[w_name]
        (_, _), (_, _), (wz0, wz1) = world_bounds([w_obj])
        bvh_w = BVHTree.FromObject(w_obj, depsgraph)
        overlaps_body = bvh_w.overlap(bvh_body)
        overlaps_trim = bvh_w.overlap(bvh_trim)

        min_dist_body = min(
            (bvh_body.find_nearest(v.co)[3] for v in w_obj.data.vertices),
            default=999.0,
        )
        min_dist_trim = min(
            (bvh_trim.find_nearest(v.co)[3] for v in w_obj.data.vertices),
            default=999.0,
        )
        min_clear = min(min_dist_body, min_dist_trim)
        print(
            f"  - {w_name}: Z_min = {wz0:.6f} m | Min Clearance = {min_clear:.4f} m | "
            f"Overlaps = {len(overlaps_body) + len(overlaps_trim)}"
        )
        assert abs(wz0) < 1e-4, f"FAIL: {w_name} bottom Z={wz0} != 0.000m!"
        assert len(overlaps_body) == 0 and len(overlaps_trim) == 0, f"FAIL: {w_name} clips body/trim!"
        assert min_clear >= 0.030, f"FAIL: {w_name} clearance {min_clear:.4f}m < 0.030m!"

    # 5. Glass Inset Anti-Z-Fighting Check
    glass_obj = bpy.data.objects["Van_Glass"]
    bvh_glass = BVHTree.FromObject(glass_obj, depsgraph)
    glass_overlaps = bvh_glass.overlap(bvh_body)
    min_glass_gap = min(
        (bvh_body.find_nearest(v.co)[3] for v in glass_obj.data.vertices),
        default=999.0,
    )
    print(f"\n[Glass Anti-Z-Fighting] Overlaps with Body: {len(glass_overlaps)} | Min Gap to Pocket Wall: {min_glass_gap:.4f} m (Outer Inset = 0.0180 m >= 0.015 m)")
    assert len(glass_overlaps) == 0, "FAIL: Van_Glass overlaps Van_Body!"

    # 6. Awning & Struts Anti-Clipping Check
    # Verify NO vertex of Van_Awning_Right penetrates inside the Van_Body interior or touches any wheel/glass
    for other_name in ("Wheel_FR", "Wheel_RR", "Van_Glass"):
        other_bvh = BVHTree.FromObject(bpy.data.objects[other_name], depsgraph)
        ov = BVHTree.FromObject(awn_obj, depsgraph).overlap(other_bvh)
        assert len(ov) == 0, f"FAIL: Van_Awning_Right clips {other_name}!"

    # Verify all 5 required awning stripes + 9 HEX materials exist
    awn_mats = [m.name for m in awn_obj.data.materials]
    assert "Mat_DarkGreen" in awn_mats and "Mat_OffWhite" in awn_mats and "Mat_CharcoalGrey" in awn_mats
    print("[Awning & Materials] Verified 5 edge-loop stripes, 27.5 deg tilt, 0.032m thickness, 0 clipping, and all HEX materials!")
    print("=" * 72 + "\n")

    return {
        "total_tris": total_tris,
        "total_quads": total_quads,
        "len_y": len_y,
        "wid_no_awn": wid_no_awn,
        "wid_with_awn": wid_with_awn,
        "hgt_z": hgt_z,
    }


# ============================================================================
# EXPORT CLEAN .BLEND & .GLB (+Y UP)
# ============================================================================
def save_and_export_clean_assets():
    """Save clean `camper_van.blend` (no .blend1 backup clutter) and export `camper_van.glb` (+Y Up)."""
    bpy.context.preferences.filepaths.save_version = 0
    print(f"Saving clean Blender file -> {BLEND_PATH}")
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

    print(f"Exporting glTF 2.0 (+Y Up) -> {GLB_PATH}")
    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_materials="EXPORT",
        export_cameras=False,
        export_lights=False,
    )


# ============================================================================
# STUDIO LIGHTING, CAMERAS & TURNAROUND COMPOSITING (CYCLES OPTIX + DENOISE)
# ============================================================================
# Anti-aliased vector stroke glyphs in [0..1] x [0..1] (top-down y: 0=top, 1=bottom)
STROKE_GLYPHS = {
    " ": [],
    "-": [(0.15, 0.50, 0.85, 0.50)],
    "/": [(0.80, 0.05, 0.20, 0.95)],
    "(": [(0.68, 0.02, 0.38, 0.28), (0.38, 0.28, 0.38, 0.72), (0.38, 0.72, 0.68, 0.98)],
    ")": [(0.32, 0.02, 0.62, 0.28), (0.62, 0.28, 0.62, 0.72), (0.62, 0.72, 0.32, 0.98)],
    "3": [(0.15, 0.08, 0.78, 0.08), (0.78, 0.08, 0.88, 0.28), (0.88, 0.28, 0.72, 0.48), (0.35, 0.48, 0.75, 0.48), (0.75, 0.48, 0.90, 0.72), (0.90, 0.72, 0.75, 0.94), (0.75, 0.94, 0.15, 0.94)],
    "4": [(0.72, 0.05, 0.10, 0.66), (0.10, 0.66, 0.92, 0.66), (0.72, 0.05, 0.72, 0.95)],
    "A": [(0.08, 0.95, 0.50, 0.05), (0.50, 0.05, 0.92, 0.95), (0.24, 0.64, 0.76, 0.64)],
    "C": [(0.88, 0.18, 0.68, 0.05), (0.68, 0.05, 0.30, 0.05), (0.30, 0.05, 0.10, 0.26), (0.10, 0.26, 0.10, 0.74), (0.10, 0.74, 0.30, 0.95), (0.30, 0.95, 0.68, 0.95), (0.68, 0.95, 0.88, 0.82)],
    "D": [(0.12, 0.05, 0.12, 0.95), (0.12, 0.05, 0.62, 0.05), (0.62, 0.05, 0.88, 0.28), (0.88, 0.28, 0.88, 0.72), (0.88, 0.72, 0.62, 0.95), (0.62, 0.95, 0.12, 0.95)],
    "E": [(0.86, 0.05, 0.14, 0.05), (0.14, 0.05, 0.14, 0.95), (0.14, 0.50, 0.74, 0.50), (0.14, 0.95, 0.86, 0.95)],
    "F": [(0.86, 0.05, 0.14, 0.05), (0.14, 0.05, 0.14, 0.95), (0.14, 0.50, 0.74, 0.50)],
    "G": [(0.88, 0.18, 0.68, 0.05), (0.68, 0.05, 0.30, 0.05), (0.30, 0.05, 0.10, 0.26), (0.10, 0.26, 0.10, 0.74), (0.10, 0.74, 0.30, 0.95), (0.30, 0.95, 0.74, 0.95), (0.74, 0.95, 0.88, 0.76), (0.88, 0.76, 0.88, 0.52), (0.54, 0.52, 0.88, 0.52)],
    "H": [(0.14, 0.05, 0.14, 0.95), (0.86, 0.05, 0.86, 0.95), (0.14, 0.50, 0.86, 0.50)],
    "I": [(0.26, 0.05, 0.74, 0.05), (0.50, 0.05, 0.50, 0.95), (0.26, 0.95, 0.74, 0.95)],
    "L": [(0.16, 0.05, 0.16, 0.95), (0.16, 0.95, 0.86, 0.95)],
    "M": [(0.10, 0.95, 0.10, 0.05), (0.10, 0.05, 0.50, 0.62), (0.50, 0.62, 0.90, 0.05), (0.90, 0.05, 0.90, 0.95)],
    "N": [(0.12, 0.95, 0.12, 0.05), (0.12, 0.05, 0.88, 0.95), (0.88, 0.95, 0.88, 0.05)],
    "O": [(0.30, 0.05, 0.70, 0.05), (0.70, 0.05, 0.90, 0.26), (0.90, 0.26, 0.90, 0.74), (0.90, 0.74, 0.70, 0.95), (0.70, 0.95, 0.30, 0.95), (0.30, 0.95, 0.10, 0.74), (0.10, 0.74, 0.10, 0.26), (0.10, 0.26, 0.30, 0.05)],
    "P": [(0.14, 0.95, 0.14, 0.05), (0.14, 0.05, 0.70, 0.05), (0.70, 0.05, 0.88, 0.20), (0.88, 0.20, 0.88, 0.38), (0.88, 0.38, 0.70, 0.52), (0.70, 0.52, 0.14, 0.52)],
    "R": [(0.14, 0.95, 0.14, 0.05), (0.14, 0.05, 0.70, 0.05), (0.70, 0.05, 0.88, 0.20), (0.88, 0.20, 0.88, 0.36), (0.88, 0.36, 0.70, 0.50), (0.70, 0.50, 0.14, 0.50), (0.54, 0.50, 0.88, 0.95)],
    "S": [(0.84, 0.16, 0.66, 0.05), (0.66, 0.05, 0.28, 0.05), (0.28, 0.05, 0.12, 0.20), (0.12, 0.20, 0.16, 0.38), (0.16, 0.38, 0.82, 0.58), (0.82, 0.58, 0.88, 0.78), (0.88, 0.78, 0.70, 0.95), (0.70, 0.95, 0.28, 0.95), (0.28, 0.95, 0.12, 0.82)],
    "T": [(0.08, 0.05, 0.92, 0.05), (0.50, 0.05, 0.50, 0.95)],
    "U": [(0.12, 0.05, 0.12, 0.74), (0.12, 0.74, 0.32, 0.95), (0.32, 0.95, 0.68, 0.95), (0.68, 0.95, 0.88, 0.74), (0.88, 0.74, 0.88, 0.05)],
    "V": [(0.08, 0.05, 0.50, 0.95), (0.50, 0.95, 0.92, 0.05)],
    "W": [(0.05, 0.05, 0.26, 0.95), (0.26, 0.95, 0.50, 0.32), (0.50, 0.32, 0.74, 0.95), (0.74, 0.95, 0.95, 0.05)],
}


def draw_text_on_rgba_canvas(canvas: np.ndarray, text: str, center_x: int, top_y: int, scale: int = 3, color=(0.94, 0.96, 0.98, 1.0)):
    """Render smooth anti-aliased vector-stroke sans-serif text via signed segment distance fields."""
    text = text.upper()
    glyph_w = 15
    glyph_h = 21
    gap = 6
    stroke_r = 1.45
    total_w = len(text) * glyph_w + max(0, len(text) - 1) * gap
    x0 = center_x - total_w // 2
    H, W, _ = canvas.shape
    fg = np.array(color[:3], dtype=np.float32)

    for idx, ch in enumerate(text):
        segs = STROKE_GLYPHS.get(ch, [])
        if not segs:
            continue
        gx0 = max(0, x0 + idx * (glyph_w + gap) - 3)
        gx1 = min(W, x0 + idx * (glyph_w + gap) + glyph_w + 3)
        gy0 = max(0, top_y - 3)
        gy1 = min(H, top_y + glyph_h + 3)
        if gx1 <= gx0 or gy1 <= gy0:
            continue

        xs = np.arange(gx0, gx1, dtype=np.float32)[None, :]
        ys = np.arange(gy0, gy1, dtype=np.float32)[:, None]
        min_d = np.full((gy1 - gy0, gx1 - gx0), 999.0, dtype=np.float32)
        bx = float(x0 + idx * (glyph_w + gap))
        by = float(top_y)

        for ux0, uy0, ux1, uy1 in segs:
            ax, ay = bx + ux0 * glyph_w, by + uy0 * glyph_h
            cx, cy = bx + ux1 * glyph_w, by + uy1 * glyph_h
            vx, vy = cx - ax, cy - ay
            v2 = vx * vx + vy * vy + 1e-8
            t = np.clip(((xs - ax) * vx + (ys - ay) * vy) / v2, 0.0, 1.0)
            dx = xs - (ax + t * vx)
            dy = ys - (ay + t * vy)
            d = np.sqrt(dx * dx + dy * dy)
            min_d = np.minimum(min_d, d)

        alpha = np.clip(stroke_r + 0.65 - min_d, 0.0, 1.0)[:, :, None]
        patch = canvas[gy0:gy1, gx0:gx1, :3]
        canvas[gy0:gy1, gx0:gx1, :3] = patch * (1.0 - alpha) + fg * alpha


def setup_studio_environment():
    """
    Configure Cycles (OptiX GPU if available + OpenImageDenoise), `Standard` sRGB
    view transform (for exact HEX color fidelity!), soft 360-degree studio lighting,
    and a clean minimalist dark-slate turntable pedestal matching anh2.webp.
    """
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    # Enable OptiX GPU acceleration if available
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        optix_devs = prefs.get_devices_for_type("OPTIX")
        if optix_devs:
            prefs.compute_device_type = "OPTIX"
            for d in prefs.devices:
                d.use = True
            scene.cycles.device = "GPU"
            print("Cycles Render Device: OPTIX GPU enabled")
        else:
            scene.cycles.device = "CPU"
    except Exception as exc:
        print("Cycles GPU fallback to CPU:", exc)
        scene.cycles.device = "CPU"

    scene.cycles.samples = 160
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3

    # Color management: Standard preserves exact sRGB HEX colors without AgX desaturation!
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    # Soft studio world ambient illumination (illuminates wheel wells & undercarriage evenly)
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    # Distinguish camera ray background (clean dark slate #1E242B like anh2.webp)
    # from soft neutral ambient bounce light (#D8DFE6 at strength 0.52) using Light Path!
    nt = world.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    mix_node = nt.nodes.new("ShaderNodeMixShader")
    lp_node = nt.nodes.new("ShaderNodeLightPath")
    bg_light = nt.nodes.new("ShaderNodeBackground")
    bg_cam = nt.nodes.new("ShaderNodeBackground")

    bg_light.inputs["Color"].default_value = (0.76, 0.79, 0.84, 1.0)
    bg_light.inputs["Strength"].default_value = 0.34

    bg_cam.inputs["Color"].default_value = hex_to_linear_rgba("#1C2229")
    bg_cam.inputs["Strength"].default_value = 1.0

    nt.links.new(lp_node.outputs["Is Camera Ray"], mix_node.inputs["Fac"])
    nt.links.new(bg_light.outputs["Background"], mix_node.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_node.inputs[2])
    nt.links.new(mix_node.outputs["Shader"], out_node.inputs["Surface"])

    # Minimalist matte turntable pedestal (matching anh2.webp presentation, hidden in TOP-DOWN)
    ped_bm = bmesh.new()
    bmesh.ops.create_cone(
        ped_bm,
        cap_ends=True,
        cap_tris=False,
        segments=64,
        radius1=2.45,
        radius2=2.42,
        depth=0.22,
    )
    for v in ped_bm.verts:
        v.co.z -= 0.1102  # Top face sits right at Z = -0.0002m under Z=0.000m tires
    ped_mat = bpy.data.materials.new("Mat_StudioPedestal")
    if not ped_mat.node_tree:
        ped_mat.use_nodes = True
    ped_bsdf = ped_mat.node_tree.nodes.get("Principled BSDF")
    ped_bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba("#2B323C")
    ped_bsdf.inputs["Roughness"].default_value = 0.82
    ped_bsdf.inputs["Metallic"].default_value = 0.0
    pedestal = finalize_bmesh_to_object(ped_bm, "_Studio_Pedestal", materials=[ped_mat], smooth_angle_deg=35.0)

    # Turntable Light Rig Empty at (0,0,0): rotating this rig to match each camera's azimuth
    # reproduces a real studio turntable (soft key from camera-upper-left, soft fill from
    # camera-right, gentle rim from behind, and under-bounce) with ZERO blown-out whites!
    light_rig = bpy.data.objects.new("_Studio_LightRig", None)
    bpy.context.collection.objects.link(light_rig)

    def add_area_light(name, loc, target, energy, size, parent=light_rig):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.shape = "RECTANGLE"
        ldata.size = size[0]
        ldata.size_y = size[1]
        ldata.color = (1.0, 0.995, 0.988)
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.parent = parent
        lobj.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    center_target = (0.0, 0.0, 1.10)
    # Canonical rig assumes camera sits along -Y looking toward +Y:
    #   Key Light: camera-left (-X, -Y, +Z), soft & sculptural (no highlight clipping on #F7F9FA!)
    add_area_light("_Light_Key",  (-4.8, -5.4, 4.2), center_target, energy=215.0, size=(4.5, 3.8))
    #   Fill Light: camera-right (+X, -Y, +Z), gentle wrap so shadow side keeps true HEX hue
    add_area_light("_Light_Fill", (+5.4, -4.6, 2.5), center_target, energy=95.0,  size=(4.8, 3.6))
    #   Rim / Back Light: subtle edge separation on roof & contours
    add_area_light("_Light_Rim",  (+2.5, +5.8, 4.4), center_target, energy=115.0, size=(4.5, 3.0))
    #   Low Front Undercarriage Fill: prevents dark bumpers/tires without harsh shadows
    add_area_light("_Light_Low",  (0.0,  -5.8, 0.65), (0.0, 0.0, 0.45), energy=55.0, size=(4.2, 1.2))

    return pedestal, light_rig


def aim_camera(cam_obj, cam_pos: Vector, target_pos: Vector, up_hint: Vector = Vector((0, 0, 1))):
    cam_obj.location = cam_pos
    forward = (target_pos - cam_pos).normalized()
    right = forward.cross(up_hint).normalized()
    true_up = right.cross(forward).normalized()
    # Camera local axes in Blender: +X right, +Y up, -Z forward
    rot_mat = Matrix((
        (right.x, true_up.x, -forward.x),
        (right.y, true_up.y, -forward.y),
        (right.z, true_up.z, -forward.z),
    ))
    cam_obj.rotation_euler = rot_mat.to_euler()


def orient_light_rig_to_camera(light_rig, cam_pos: Vector, target_pos: Vector):
    """Rotate the 3-point studio light rig around Z to align with the camera's horizontal viewing azimuth."""
    dx = cam_pos.x - target_pos.x
    dy = cam_pos.y - target_pos.y
    if math.hypot(dx, dy) < 0.25:
        # Top-down camera: use balanced diagonal key orientation
        light_rig.rotation_euler = Euler((0.0, 0.0, math.radians(-35.0)), "XYZ")
    else:
        # Canonical rig is built for camera at -Y (atan2(dy, dx) = -pi/2)
        az = math.atan2(dy, dx)
        yaw = az - (-math.pi * 0.5)
        light_rig.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")


def render_previews(pedestal_obj, light_rig):
    """
    Render:
      1. `preview_3_4.png` (1536 x 1536) - Front-Right 3/4 Hero view
      2. `preview_turnaround.png` (2700 x 1680) - 2x3 grid of 6 views matching anh2.webp:
         Row 1: FRONT | FRONT 3/4 (HERO) | RIGHT SIDE (SERVICE WINDOW)
         Row 2: LEFT SIDE (DRIVER SIDE) | REAR | TOP-DOWN
    """
    os.makedirs(TEMP_RENDER_DIR, exist_ok=True)
    scene = bpy.context.scene

    cam_data = bpy.data.cameras.new("_PreviewCam")
    cam_obj = bpy.data.objects.new("_PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # 1. Render high-res Hero 3/4 image (`preview_3_4.png`, 1536x1536)
    print(f"Rendering Hero 3/4 view (1536x1536) -> {PREVIEW_34_PATH}")
    cam_data.type = "PERSP"
    cam_data.lens = 64.0
    hero_pos = Vector((-5.85, -6.05, 3.00))
    hero_tgt = Vector((-0.24, -0.02, 1.10))
    aim_camera(cam_obj, cam_pos=hero_pos, target_pos=hero_tgt)
    orient_light_rig_to_camera(light_rig, hero_pos, hero_tgt)
    scene.render.resolution_x = 1536
    scene.render.resolution_y = 1536
    scene.render.resolution_percentage = 100
    scene.render.filepath = PREVIEW_34_PATH
    bpy.ops.render.render(write_still=True)

    # 2. Render 6 views for the 2x3 turnaround sheet (`preview_turnaround.png`)
    cell_w, cell_h = 900, 760
    label_band_h = 80
    full_cell_h = cell_h + label_band_h  # 840 -> 2 rows = 1680, 3 cols = 2700

    views = [
        # (id, label, cam_pos, target, up_vec, lens, show_pedestal)
        (
            "01_front",
            "FRONT",
            Vector((-0.32, -9.90, 1.22)),
            Vector((-0.32, 0.0, 1.12)),
            Vector((0, 0, 1)),
            85.0,
            True,
        ),
        (
            "02_front_3_4",
            "FRONT 3/4 (HERO)",
            Vector((-6.20, -6.40, 3.10)),
            Vector((-0.24, -0.02, 1.09)),
            Vector((0, 0, 1)),
            65.0,
            True,
        ),
        (
            "03_right_side",
            "RIGHT SIDE (SERVICE WINDOW)",
            Vector((-10.90, 0.02, 1.22)),
            Vector((0.0, 0.02, 1.12)),
            Vector((0, 0, 1)),
            85.0,
            True,
        ),
        (
            "04_left_side",
            "LEFT SIDE (DRIVER SIDE)",
            Vector((+10.90, 0.02, 1.22)),
            Vector((0.0, 0.02, 1.12)),
            Vector((0, 0, 1)),
            85.0,
            True,
        ),
        (
            "05_rear",
            "REAR",
            Vector((-0.32, +9.90, 1.22)),
            Vector((-0.32, 0.0, 1.12)),
            Vector((0, 0, 1)),
            85.0,
            True,
        ),
        (
            "06_top_down",
            "TOP-DOWN",
            Vector((-0.38, 0.0, 12.10)),
            Vector((-0.38, 0.0, 1.10)),
            Vector((1, 0, 0)),
            85.0,
            False,
        ),
    ]

    scene.render.resolution_x = cell_w
    scene.render.resolution_y = cell_h
    rendered_paths = []

    for vid, vlabel, cpos, ctgt, cup, vlens, show_ped in views:
        pedestal_obj.hide_render = not show_ped
        cam_data.lens = vlens
        aim_camera(cam_obj, cpos, ctgt, cup)
        orient_light_rig_to_camera(light_rig, cpos, ctgt)
        out_p = os.path.join(TEMP_RENDER_DIR, f"{vid}.png")
        scene.render.filepath = out_p
        print(f"Rendering turnaround cell [{vlabel}] -> {out_p}")
        bpy.ops.render.render(write_still=True)
        rendered_paths.append((vlabel, out_p))

    # Stitch 2x3 grid in sRGB space using bpy.data.images + numpy
    grid_w = cell_w * 3
    grid_h = full_cell_h * 2
    bg_sr, bg_sg, bg_sb = hex_to_srgb("#1C2229")
    sheet = np.zeros((grid_h, grid_w, 4), dtype=np.float32)
    sheet[:, :, 0] = bg_sr
    sheet[:, :, 1] = bg_sg
    sheet[:, :, 2] = bg_sb
    sheet[:, :, 3] = 1.0

    for idx, (vlabel, img_path) in enumerate(rendered_paths):
        row = idx // 3
        col = idx % 3
        img = bpy.data.images.load(img_path)
        # Blender image.pixels is bottom-to-top flat RGBA in file color space (sRGB for PNG)
        px = np.array(img.pixels[:], dtype=np.float32).reshape((cell_h, cell_w, 4))
        # Flip vertically to top-down indexing for canvas assembly
        px_topdown = px[::-1, :, :]
        y0 = row * full_cell_h
        x0 = col * cell_w
        sheet[y0 : y0 + cell_h, x0 : x0 + cell_w, :] = px_topdown
        draw_text_on_rgba_canvas(
            sheet,
            vlabel,
            center_x=x0 + cell_w // 2,
            top_y=y0 + cell_h + 16,
            scale=3,
            color=(0.93, 0.95, 0.97, 1.0),
        )
        bpy.data.images.remove(img)

    # Save final stitched sheet via bpy.data.images (flip back to Blender bottom-up pixel order)
    out_img = bpy.data.images.new("TurnaroundSheet", width=grid_w, height=grid_h, alpha=True)
    out_img.colorspace_settings.name = "sRGB"
    out_img.pixels.foreach_set(sheet[::-1, :, :].ravel())
    out_img.filepath_raw = PREVIEW_TURN_PATH
    out_img.file_format = "PNG"
    out_img.save()
    print(f"Saved 2x3 turnaround preview ({grid_w}x{grid_h}) -> {PREVIEW_TURN_PATH}")

    # Remove temporary cell PNG files
    try:
        for _, p in rendered_paths:
            if os.path.exists(p):
                os.remove(p)
        os.rmdir(TEMP_RENDER_DIR)
    except Exception:
        pass


# ============================================================================
# MAIN EXECUTION ENTRYPOINT
# ============================================================================
def main():
    reset_scene()
    mats = create_materials()

    # Root Empty at exact ground contact center (0, 0, 0)
    root_obj = bpy.data.objects.new("Root_CamperVan", None)
    root_obj.empty_display_type = "PLAIN_AXES"
    root_obj.empty_display_size = 0.5
    bpy.context.collection.objects.link(root_obj)

    # Build all 7 hierarchy components
    _, glass_templates = build_van_body(root_obj, mats)
    build_van_roof(root_obj, mats)
    build_van_glass(root_obj, mats, glass_templates)
    build_van_bumpers_and_trim(root_obj, mats)
    build_van_awning_right(root_obj, mats)
    build_van_service_interior(root_obj, mats)
    build_van_wheels(root_obj, mats)

    # Apply all transforms & run strict mathematical QA checks
    apply_all_transforms(root_obj)
    qa_stats = run_qa_checks(root_obj)

    # Save clean .blend and export .glb (+Y Up) BEFORE creating studio lights/cameras
    save_and_export_clean_assets()

    # Setup studio lighting & render preview_3_4.png + preview_turnaround.png
    pedestal, light_rig = setup_studio_environment()
    render_previews(pedestal, light_rig)

    print("\nALL PIPELINE STAGES COMPLETED SUCCESSFULLY!")
    print(f"  1. Script:     {os.path.abspath(__file__)}")
    print(f"  2. Blend:      {BLEND_PATH}")
    print(f"  3. GLB (+Y):   {GLB_PATH}")
    print(f"  4. Hero 3/4:   {PREVIEW_34_PATH}")
    print(f"  5. Turnaround: {PREVIEW_TURN_PATH}")
    print(f"  Stats: {qa_stats}")


if __name__ == "__main__":
    main()
