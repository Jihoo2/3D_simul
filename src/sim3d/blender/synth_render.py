import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

DEFAULT_CLIP = "gmd_s3_fall_05"
RIG_NAME = "Human.rig"
SIZE = (960, 540)
CHECK_VIEW = {"dist": 5.5, "height": 2.8, "azimuth": 30.0, "lens": 24.0, "jitter": [0.0, 0.0]}
DIST_RANGE = (3.0, 8.0)
HEIGHT_RANGE = (2.2, 4.0)
LENS_RANGE = (18.0, 35.0)
JITTER = 0.4
SUN_ELEV_RANGE = (25.0, 80.0)
LIGHT_SCALE_RANGE = (0.5, 1.6)
ASSET_SUBDIR = ("data", "assets")
HDRI_STRENGTH_RANGE = (0.5, 1.5)
TILE_RANGE = (1.5, 3.0)
CLUTTER_RANGE = (6, 15)
CLUTTER_RING = (1.5, 9.0)
CLUTTER_SIZE = (0.3, 2.5)
CLUTTER_HEIGHT = (0.3, 3.0)
SAFE_MARGIN = 0.8
CAM_CLEAR = 3.0
OCCLUDER_CAM_CLEAR = 1.0
CORRIDOR = 1.0
WALL_PROB = 0.5
WALL_HEIGHT = (3.0, 6.0)
ROOM_HALF = (6.0, 12.0)
OCCLUDER_PROB = 0.3
OCCLUDER_HEIGHT = (0.5, 1.2)
TEXTURED_PROB = 0.4
SKIN_TONES = [(0.95, 0.76, 0.62), (0.85, 0.64, 0.48), (0.65, 0.45, 0.32), (0.45, 0.30, 0.20), (0.30, 0.20, 0.13)]
WORK_COLORS = [(0.05, 0.08, 0.20), (0.30, 0.30, 0.30), (0.03, 0.03, 0.03), (0.45, 0.40, 0.25),
               (0.10, 0.20, 0.45), (0.80, 0.30, 0.05), (0.10, 0.25, 0.12), (0.80, 0.80, 0.80)]
HIVIS_COLORS = [(0.80, 1.00, 0.00), (1.00, 0.40, 0.00)]
HELMET_COLORS = [(0.90, 0.90, 0.90), (0.90, 0.70, 0.05), (0.80, 0.10, 0.10), (0.10, 0.25, 0.70)]
SHOE_COLORS = [(0.03, 0.03, 0.03), (0.20, 0.12, 0.06)]
LONG_SLEEVE_PROB = 0.7
GLOVE_PROB = 0.4
HELMET_PROB = 0.5
VEST_PROB = 0.4
HELMET_ABOVE_EYE = 0.04
REGION_PREFIXES = [("shoes", ("foot", "toe")), ("pants", ("upperleg", "lowerleg", "pelvis", "root")),
                   ("hands", ("wrist", "finger", "metacarpal", "thumb")), ("forearm", ("lowerarm",)),
                   ("torso", ("spine", "clavicle", "breast", "shoulder")), ("upperarm", ("upperarm",))]
INDUSTRIAL_COLORS = [(0.8, 0.6, 0.05), (0.1, 0.25, 0.6), (0.15, 0.4, 0.15), (0.8, 0.3, 0.05),
                     (0.5, 0.5, 0.5), (0.2, 0.2, 0.2), (0.6, 0.6, 0.55)]
TARGET_Z = 0.9
FLOOR_SCALE = 20
PER_STATE = 4
FRAME_STEP = 5
MIN_VISIBLE = 0.6
FALL_LOOKBACK = 30
UPRIGHT_ON = 0.82
LYING_UPRIGHT = 0.70
LYING_HIP = 0.45
RECOVER_HIP = 0.70
HIDDEN_COLLECTIONS = ("smpl_skeleton",)
HELPER_PREFIXES = ("helper", "joint")
NOSE_MAX_FWD = 0.06
# COCO 17점별 몸 속 깊이(m): 광선이 이만큼 앞에서 막히는 건 자기 피부라서 가려짐이 아님
OCCLUDE_TOL = [0.04, 0.05, 0.05, 0.04, 0.04, 0.15, 0.15, 0.10, 0.10, 0.08, 0.08,
               0.18, 0.18, 0.12, 0.12, 0.10, 0.10]
# COCO 5~16번 순서 (어깨, 팔꿈치, 손목, 엉덩이, 무릎, 발목 / 왼쪽, 오른쪽)
BODY_BONES = [
    "upperarm01.L", "upperarm01.R", "lowerarm01.L", "lowerarm01.R", "wrist.L", "wrist.R",
    "upperleg01.L", "upperleg01.R", "lowerleg01.L", "lowerleg01.R", "foot.L", "foot.R",
]


# ---------- 인자·경로 ----------
def project_root():
    return Path(bpy.data.filepath).parents[1]


def cli_args():
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def parse_args():
    args = cli_args()
    clip_id = args[0] if args else DEFAULT_CLIP
    seed = int(args[1]) if len(args) > 1 else None
    return clip_id, seed


def out_folder(clip_id, seed):
    base = project_root() / "outputs" / clip_id / "synth"
    return base if seed is None else base / f"view_{seed:03d}"


# ---------- 상태 판정 ----------
def bone_world(rig, name):
    return rig.matrix_world @ rig.pose.bones[name].head


def hip_center(rig):
    return (bone_world(rig, "upperleg01.L") + bone_world(rig, "upperleg01.R")) / 2


def torso_upright(rig):
    return (bone_world(rig, "neck01") - hip_center(rig)).normalized().z


def track_torso(rig, scene):
    upright, hips = [], []
    for f in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(f)
        upright.append(torso_upright(rig))
        hips.append(list(hip_center(rig)))
    return np.array(upright), np.array(hips)


def fallen_mask(upright, hips):
    return (upright < LYING_UPRIGHT) & (hips[:, 2] < LYING_HIP)


def recovered(upright, hips):
    return (upright > UPRIGHT_ON) & (hips[:, 2] > RECOVER_HIP)


def hold_fallen(raw, rec):
    out = raw.copy()
    for i in range(1, len(out)):
        out[i] = raw[i] or (out[i - 1] and not rec[i])
    return out


def run_starts(mask):
    return [i for i in range(len(mask)) if mask[i] and (i == 0 or not mask[i - 1])]


def falling_start(upright, s):
    f = s - 1
    while f >= 0 and upright[f] <= UPRIGHT_ON and s - f <= FALL_LOOKBACK:
        f -= 1
    return f + 1


def state_labels(upright, hips):
    fallen = hold_fallen(fallen_mask(upright, hips), recovered(upright, hips))
    states = np.where(fallen, 2, 0)
    for s in run_starts(fallen):
        a = falling_start(upright, s)
        states[a:s] = np.where(fallen[a:s], 2, 1)
    return states


# ---------- 프레임 고르기 ----------
def pick_frames(states):
    picked = []
    for k in (0, 1, 2):
        idx = np.flatnonzero(states == k)
        if len(idx):
            picked += list(idx[np.unique(np.linspace(0, len(idx) - 1, PER_STATE).astype(int))])
    return sorted(int(i) for i in picked)


def sample_frames(states):
    every = np.arange(len(states)) % FRAME_STEP == 0
    return [int(i) for i in np.flatnonzero(every | (states == 1))]


# ---------- 장면 ----------
def hide_helpers():
    for name in HIDDEN_COLLECTIONS:
        if name in bpy.data.collections:
            bpy.data.collections[name].hide_render = True
            bpy.data.collections[name].hide_viewport = True


def enlarge_floor():
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name.lower().startswith(("plane", "floor")):
            obj.scale = obj.scale * FLOOR_SCALE


def random_view(rng):
    return {"dist": rng.uniform(*DIST_RANGE), "height": rng.uniform(*HEIGHT_RANGE),
            "azimuth": rng.uniform(0, 360), "lens": rng.uniform(*LENS_RANGE),
            "jitter": rng.uniform(-JITTER, JITTER, 2).tolist()}


def random_light(rng):
    return {"elevation": rng.uniform(*SUN_ELEV_RANGE), "azimuth": rng.uniform(0, 360),
            "scale": rng.uniform(*LIGHT_SCALE_RANGE)}


def cctv_position(target, view):
    az = math.radians(view["azimuth"])
    return Vector((target.x + math.sin(az) * view["dist"], target.y - math.cos(az) * view["dist"], view["height"]))


def setup_camera(scene, target, view):
    cam = scene.camera
    cam.animation_data_clear()
    cam.constraints.clear()
    cam.parent = None
    cam.location = cctv_position(target, view)
    look = Vector((target.x, target.y, TARGET_Z)) - cam.location
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = look.to_track_quat("-Z", "Y")
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.lens = view["lens"]
    cam.data.shift_x = cam.data.shift_y = 0.0
    return cam


def apply_sun(light, obj):
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = (math.radians(90 - light["elevation"]), 0.0, math.radians(light["azimuth"]))
    obj.data.energy *= light["scale"]


def apply_world(scene, strength):
    world = scene.world
    if world and world.use_nodes and "Background" in world.node_tree.nodes:
        world.node_tree.nodes["Background"].inputs[1].default_value = strength


def apply_light(scene, light):
    lights = [o for o in bpy.data.objects if o.type == "LIGHT"]
    for obj in lights:
        apply_sun(light, obj)
    print(f"[synth] 조명 {len(lights)}개 조정")


# ---------- 배경 (HDRI + 바닥 텍스처) ----------
def asset_dir():
    return project_root().joinpath(*ASSET_SUBDIR)


def random_background(rng):
    hdris = sorted((asset_dir() / "hdri").glob("*.hdr"))
    floors = sorted(p for p in (asset_dir() / "floor").iterdir() if p.is_dir())
    return {"hdri": hdris[rng.integers(len(hdris))].name, "hdri_rotation": rng.uniform(0, 360),
            "hdri_strength": rng.uniform(*HDRI_STRENGTH_RANGE),
            "floor": floors[rng.integers(len(floors))].name, "tile": rng.uniform(*TILE_RANGE)}


def load_image(path, non_color=False):
    img = bpy.data.images.load(str(path), check_existing=True)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    return img


def apply_hdri(scene, bg):
    tree = scene.world.node_tree
    env = tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = load_image(asset_dir() / "hdri" / bg["hdri"])
    coord, mapping = tree.nodes.new("ShaderNodeTexCoord"), tree.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value[2] = math.radians(bg["hdri_rotation"])
    tree.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    tree.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    tree.links.new(env.outputs["Color"], tree.nodes["Background"].inputs["Color"])
    apply_world(scene, bg["hdri_strength"])


def principled(tree):
    bsdf = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None) or tree.nodes.new("ShaderNodeBsdfPrincipled")
    out = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"), None) or tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return bsdf


def texture(tree, mapping, path, non_color):
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = load_image(path, non_color)
    tree.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    return tex


def link_normal(tree, mapping, bsdf, path):
    nmap = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(texture(tree, mapping, path, True).outputs["Color"], nmap.inputs["Color"])
    tree.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])


def floor_material(folder, scale):
    mat = bpy.data.materials.new("synth_floor")
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = principled(tree)
    coord, mapping = tree.nodes.new("ShaderNodeTexCoord"), tree.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (*scale, 1.0)
    tree.links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    for name, socket in (("diffuse", "Base Color"), ("rough", "Roughness")):
        if (folder / f"{name}.jpg").exists():
            tree.links.new(texture(tree, mapping, folder / f"{name}.jpg", name != "diffuse").outputs["Color"], bsdf.inputs[socket])
    if (folder / "normal.jpg").exists():
        link_normal(tree, mapping, bsdf, folder / "normal.jpg")
    return mat


def floor_object():
    return next(o for o in bpy.data.objects if o.type == "MESH" and o.name.lower().startswith(("plane", "floor")))


def apply_floor(obj, bg):
    scale = (obj.scale.x / bg["tile"], obj.scale.y / bg["tile"])
    obj.data.materials.clear()
    obj.data.materials.append(floor_material(asset_dir() / "floor" / bg["floor"], scale))


def apply_background(scene, rng):
    bg = random_background(rng)
    apply_hdri(scene, bg)
    apply_floor(floor_object(), bg)
    print(f"[synth] 배경 {bg['hdri']}, 바닥 {bg['floor']}")
    return bg


# ---------- 작업장 구조물 ----------
def solid_material(rng):
    mat = bpy.data.materials.new("synth_solid")
    mat.use_nodes = True
    bsdf = principled(mat.node_tree)
    base = np.array(INDUSTRIAL_COLORS[rng.integers(len(INDUSTRIAL_COLORS))])
    bsdf.inputs["Base Color"].default_value = (*np.clip(base * rng.uniform(0.6, 1.3), 0, 1), 1.0)
    bsdf.inputs["Roughness"].default_value = rng.uniform(0.3, 0.9)
    bsdf.inputs["Metallic"].default_value = rng.uniform(0.0, 0.6)
    return mat


def random_material(rng):
    if rng.random() < TEXTURED_PROB:
        floors = sorted(p for p in (asset_dir() / "floor").iterdir() if p.is_dir())
        return floor_material(floors[rng.integers(len(floors))], (1.0, 1.0))
    return solid_material(rng)


def add_shape(xy, size, height, rotation, cylinder):
    loc = (float(xy[0]), float(xy[1]), height / 2)
    if cylinder:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.5, depth=1, location=loc)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    obj = bpy.context.active_object
    obj.scale = (float(size[0]), float(size[1]), height)
    obj.rotation_euler[2] = rotation
    return obj


def add_object(rng, xy, size, height, mat=None, rotation=None):
    rot = rng.uniform(0, math.pi) if rotation is None else rotation
    obj = add_shape(xy, size, height, rot, cylinder=rotation is None and rng.random() < 0.3)
    obj.data.materials.append(mat or random_material(rng))
    return obj


def clear_of(xy, radius, points):
    return np.min(np.linalg.norm(points - xy, axis=1)) >= radius + SAFE_MARGIN


def far_from_camera(xy, radius, cam_xy, clear):
    return np.linalg.norm(xy - cam_xy) >= radius + clear


def segment_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def outside_corridor(xy, radius, cam_xy, center):
    return segment_dist(xy, cam_xy, center) >= radius + CORRIDOR


def no_overlap(xy, radius, placed):
    return all(np.linalg.norm(xy - q) >= radius + r for q, r in placed)


def background_spot(xy, radius, track, cam_xy, center, placed):
    return (clear_of(xy, radius, track) and far_from_camera(xy, radius, cam_xy, CAM_CLEAR)
            and outside_corridor(xy, radius, cam_xy, center) and no_overlap(xy, radius, placed))


def place_clutter(rng, center, track, cam_xy):
    n, placed = rng.integers(*CLUTTER_RANGE), []
    for _ in range(n * 20):
        if len(placed) >= n:
            break
        ang, r = rng.uniform(0, 2 * math.pi), rng.uniform(*CLUTTER_RING)
        xy, size = center + r * np.array([math.cos(ang), math.sin(ang)]), rng.uniform(*CLUTTER_SIZE, 2)
        radius = np.linalg.norm(size) / 2
        if background_spot(xy, radius, track, cam_xy, center, placed):
            add_object(rng, xy, size, rng.uniform(*CLUTTER_HEIGHT))
            placed.append((xy, radius))
    return len(placed)


def add_occluder(rng, center, track, cam_xy):
    xy = cam_xy + (center - cam_xy) * rng.uniform(0.4, 0.7)
    size = rng.uniform(0.6, 1.5, 2)
    radius = np.linalg.norm(size) / 2
    if not (clear_of(xy, radius, track) and far_from_camera(xy, radius, cam_xy, OCCLUDER_CAM_CLEAR)):
        return False
    add_object(rng, xy, size, rng.uniform(*OCCLUDER_HEIGHT))
    return True


def room_half(rng, center, track, cam_xy):
    reach = max(np.linalg.norm(cam_xy - center), np.max(np.linalg.norm(track - center, axis=1)))
    return max(rng.uniform(*ROOM_HALF), reach + 1.5)


def add_walls(rng, center, track, cam_xy):
    half, height, mat = room_half(rng, center, track, cam_xy), rng.uniform(*WALL_HEIGHT), solid_material(rng)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        size = (0.2, 2 * half) if dx else (2 * half, 0.2)
        add_object(rng, center + half * np.array([dx, dy]), size, height, mat=mat, rotation=0.0)


def add_clutter(rng, hips, cam):
    track = hips[:, :2]
    center, cam_xy = track.mean(0), np.array(cam.location[:2])
    walls = bool(rng.random() < WALL_PROB)
    if walls:
        add_walls(rng, center, track, cam_xy)
    n = place_clutter(rng, center, track, cam_xy)
    occluder = bool(rng.random() < OCCLUDER_PROB) and add_occluder(rng, center, track, cam_xy)
    print(f"[synth] 구조물 {n}개, 벽 {walls}, 가림막 {occluder}")
    return {"walls": walls, "clutter": int(n), "occluder": bool(occluder)}


# ---------- 작업자 외형 ----------
def pick(rng, colors):
    return np.array(colors[rng.integers(len(colors))])


def random_outfit(rng):
    return {"skin": pick(rng, SKIN_TONES), "shirt": pick(rng, WORK_COLORS), "pants": pick(rng, WORK_COLORS),
            "shoes": pick(rng, SHOE_COLORS), "glove_color": pick(rng, WORK_COLORS[:4]),
            "helmet_color": pick(rng, HELMET_COLORS), "vest_color": pick(rng, HIVIS_COLORS),
            "long_sleeve": bool(rng.random() < LONG_SLEEVE_PROB), "gloves": bool(rng.random() < GLOVE_PROB),
            "helmet": bool(rng.random() < HELMET_PROB), "vest": bool(rng.random() < VEST_PROB)}


def region_of(group_name):
    name = group_name.lower()
    return next((r for r, prefixes in REGION_PREFIXES if name.startswith(prefixes)), "head")


def dominant_region(v, names, bones):
    groups = [e for e in v.groups if names[e.group] in bones and e.weight > 0]
    return region_of(names[max(groups, key=lambda e: e.weight).group]) if groups else "head"


def vertex_regions(obj, rig):
    bones = {b.name for b in rig.data.bones if b.use_deform}
    names = {g.index: g.name for g in obj.vertex_groups}
    regions = [dominant_region(v, names, bones) for v in obj.data.vertices]
    print(f"[synth] 부위별 정점 { {r: regions.count(r) for r in sorted(set(regions))} }")
    return regions


def region_color(region, high_head, outfit):
    o = outfit
    table = {"shoes": o["shoes"], "pants": o["pants"], "upperarm": o["shirt"],
             "torso": o["vest_color"] if o["vest"] else o["shirt"],
             "forearm": o["shirt"] if o["long_sleeve"] else o["skin"],
             "hands": o["glove_color"] if o["gloves"] else o["skin"],
             "head": o["helmet_color"] if o["helmet"] and high_head else o["skin"]}
    return table[region]


def vertex_colors(obj, rig, outfit):
    z = mesh_coords(obj, rig.matrix_world.inverted() @ obj.matrix_world)[:, 2]
    helmet_z = rig.data.bones["eye.L"].head_local.z + HELMET_ABOVE_EYE
    return np.array([[*region_color(r, zi > helmet_z, outfit), 1.0] for r, zi in zip(vertex_regions(obj, rig), z)])


def outfit_material(rng):
    mat = bpy.data.materials.new("synth_outfit")
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = principled(tree)
    attr = tree.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "synth_outfit"
    tree.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rng.uniform(0.5, 0.9)
    return mat


def dress_character(rng, rig, body):
    outfit = random_outfit(rng)
    mesh = body.data
    if "synth_outfit" in mesh.color_attributes:
        mesh.color_attributes.remove(mesh.color_attributes["synth_outfit"])
    attr = mesh.color_attributes.new("synth_outfit", "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", vertex_colors(body, rig, outfit).ravel())
    mat = outfit_material(rng)
    body.data.materials.clear()
    body.data.materials.append(mat)
    flags = {k: outfit[k] for k in ("long_sleeve", "gloves", "helmet", "vest")}
    print(f"[synth] 외형 {flags}")
    return flags


def setup_render(scene):
    scene.render.resolution_x, scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"


# ---------- 얼굴 점 ----------
def character_meshes(rig):
    return [o for o in rig.children_recursive if o.type == "MESH" and not o.hide_render]


def to_space(points, matrix):
    m = np.array(matrix)
    return points @ m[:3, :3].T + m[:3, 3]


def mesh_coords(obj, matrix):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    return to_space(co.reshape(-1, 3), matrix)


def real_vertices(obj):
    bad = {g.index for g in obj.vertex_groups if g.name.lower().startswith(HELPER_PREFIXES)}
    return np.array([not any(e.group in bad and e.weight > 0 for e in v.groups) for v in obj.data.vertices])


def face_axes(rig):
    bones = rig.data.bones
    eye_l, eye_r = np.array(bones["eye.L"].head_local), np.array(bones["eye.R"].head_local)
    mid = (eye_l + eye_r) / 2
    fwd = mid - np.array(bones["head"].head_local)
    left = eye_l - mid
    fwd[2] = left[2] = 0
    return mid, fwd / np.linalg.norm(fwd), left / np.linalg.norm(left)


def masked_argmax(values, mask):
    idx = np.flatnonzero(mask)
    return idx[np.argmax(values[idx])]


def face_vertices(co, rig, real):
    mid, fwd, left = face_axes(rig)
    rel = co - mid
    f, s, z, d = rel @ fwd, rel @ left, rel[:, 2], np.linalg.norm(rel, axis=1)
    nose = real & (np.abs(s) < 0.015) & (z > -0.08) & (z < -0.01) & (f < NOSE_MAX_FWD) & (d < 0.15)
    ear = real & (z > -0.06) & (z < 0.01) & (f < -0.03) & (f > -0.16) & (d < 0.2)
    return {"nose": masked_argmax(f, nose), "ear.L": masked_argmax(s, ear), "ear.R": masked_argmax(-s, ear)}


def face_rest_points(rig, body):
    co = mesh_coords(body, rig.matrix_world.inverted() @ body.matrix_world)
    picks = face_vertices(co, rig, real_vertices(body))
    return {name: Vector(co[i]) for name, i in picks.items()}


def face_point(rig, rest_point):
    head = rig.pose.bones["head"]
    return rig.matrix_world @ head.matrix @ head.bone.matrix_local.inverted() @ rest_point


def keypoints_world(rig, face):
    pts = [face_point(rig, face["nose"]), bone_world(rig, "eye.L"), bone_world(rig, "eye.R"),
           face_point(rig, face["ear.L"]), face_point(rig, face["ear.R"])]
    pts += [bone_world(rig, name) for name in BODY_BONES]
    return np.array([list(p) for p in pts])


# ---------- 투영·라벨 ----------
def projection(cam, depsgraph):
    view = np.array(cam.matrix_world.inverted())
    return np.array(cam.calc_matrix_camera(depsgraph, x=SIZE[0], y=SIZE[1])) @ view


def project(P, pts):
    h = np.c_[pts, np.ones(len(pts))] @ P.T
    ndc = h[:, :3] / h[:, 3:4]
    xy = np.c_[(ndc[:, 0] + 1) / 2 * SIZE[0], (1 - ndc[:, 1]) / 2 * SIZE[1]]
    return xy, h[:, 3] > 0


def occluded(scene, depsgraph, origin, point, tol):
    ray = point - origin
    hit, loc, *_ = scene.ray_cast(depsgraph, origin, ray.normalized(), distance=ray.length)
    return hit and (loc - origin).length < ray.length - tol


def occlusion(scene, depsgraph, origin, pts):
    return np.array([occluded(scene, depsgraph, origin, Vector(p), t) for p, t in zip(pts, OCCLUDE_TOL)])


def visibility(xy, front, occ):
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < SIZE[0]) & (xy[:, 1] >= 0) & (xy[:, 1] < SIZE[1])
    return np.where(inside & front, np.where(occ, 1, 2), 0)


def deformed_coords(obj, depsgraph):
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    return to_space(co.reshape(-1, 3), ev.matrix_world)


def bounding_box(P, meshes, depsgraph):
    xy, _ = project(P, np.vstack([deformed_coords(o, depsgraph) for o in meshes]))
    x1, y1 = np.clip(xy.min(0), 0, SIZE)
    x2, y2 = np.clip(xy.max(0), 0, SIZE)
    return [round(float(v), 1) for v in (x1, y1, x2, y2)]


def label_frame(rig, face, meshes, P, depsgraph, scene, origin):
    pts = keypoints_world(rig, face)
    xy, front = project(P, pts)
    v = visibility(xy, front, occlusion(scene, depsgraph, origin, pts))
    kpts = [[round(float(x), 1), round(float(y), 1), int(vi)] for (x, y), vi in zip(xy, v)]
    return {"bbox": bounding_box(P, meshes, depsgraph), "keypoints": kpts}


def visible_ratio(label):
    return np.mean([k[2] > 0 for k in label["keypoints"]])


# ---------- 렌더·저장 ----------
def clear_images(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for png in folder.glob("*.png"):
        png.unlink()


def render_still(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def render_frames(scene, rig, cam, face, meshes, states, frames, images):
    labels = []
    for i in frames:
        scene.frame_set(scene.frame_start + i)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        label = label_frame(rig, face, meshes, projection(cam, depsgraph), depsgraph,
                            scene, cam.matrix_world.translation.copy())
        if visible_ratio(label) < MIN_VISIBLE:
            continue
        name = f"{i:05d}.png"
        render_still(scene, images / name)
        labels.append({"frame": i, "image": name, "state": int(states[i]), **label})
    return labels


def save_labels(folder, clip_id, seed, view, light, states, labels):
    meta = {"clip": clip_id, "seed": seed, "size": SIZE, "view": view, "light": light,
            "state_counts": np.bincount(states, minlength=3).tolist()}
    (folder / "labels.json").write_text(json.dumps({"meta": meta, "labels": labels}, indent=1))


def report(clip_id, seed, frames, labels, start):
    vis = np.array([[k[2] for k in l["keypoints"]] for l in labels])
    used = np.bincount([l["state"] for l in labels], minlength=3).tolist()
    print(f"[synth] 가시성 보임 {int((vis == 2).sum())} / 가려짐 {int((vis == 1).sum())} / 화면 밖 {int((vis == 0).sum())}")
    print(f"[synth] {clip_id} view {seed}: 렌더 {len(labels)}장 (상태별 {used}), "
          f"화면 밖이라 제외 {len(frames) - len(labels)}장, {time.time() - start:.0f}초")


# ---------- 관절 내보내기 모드 (렌더 없음) ----------
def export_mode():
    args = cli_args()
    return len(args) > 1 and args[1] == "kpts3d"


def collect_keypoints(scene, rig, face):
    frames = []
    for f in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(f)
        frames.append(keypoints_world(rig, face))
    return np.array(frames, dtype=np.float32)


def export_keypoints(clip_id):
    scene, rig = bpy.context.scene, bpy.data.objects[RIG_NAME]
    upright, hips = track_torso(rig, scene)
    states = state_labels(upright, hips)
    body = max(character_meshes(rig), key=lambda o: len(o.data.vertices))
    kpts = collect_keypoints(scene, rig, face_rest_points(rig, body))
    path = project_root() / "outputs" / clip_id / "kpts3d.npz"
    np.savez(path, kpts=kpts, states=states.astype(np.int8), fps=scene.render.fps / scene.render.fps_base)
    print(f"[kpts3d] {clip_id}: {kpts.shape}, 상태별 {np.bincount(states, minlength=3).tolist()}")


def main():
    if export_mode():
        return export_keypoints(cli_args()[0])
    start = time.time()
    clip_id, seed = parse_args()
    rng = np.random.default_rng(seed)
    scene, rig = bpy.context.scene, bpy.data.objects[RIG_NAME]
    hide_helpers()
    enlarge_floor()
    upright, hips = track_torso(rig, scene)
    states = state_labels(upright, hips)
    view = CHECK_VIEW if seed is None else random_view(rng)
    light = None if seed is None else random_light(rng)
    frames = pick_frames(states) if seed is None else sample_frames(states)
    target = Vector((*(hips[:, :2].mean(0) + view["jitter"]), 0))
    cam = setup_camera(scene, target, view)
    if light:
        apply_light(scene, light)
        light.update(apply_background(scene, rng))
        light.update(add_clutter(rng, hips, cam))
    setup_render(scene)
    meshes = character_meshes(rig)
    body = max(meshes, key=lambda o: len(o.data.vertices))
    face = face_rest_points(rig, body)
    if seed is not None:
        light.update(dress_character(rng, rig, body))
    folder = out_folder(clip_id, seed)
    clear_images(folder / "images")
    labels = render_frames(scene, rig, cam, face, meshes, states, frames, folder / "images")
    save_labels(folder, clip_id, seed, view, light, states, labels)
    report(clip_id, seed, frames, labels, start)


main()
