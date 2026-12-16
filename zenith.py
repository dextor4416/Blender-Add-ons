bl_info = {
    "name": "Zenith Camera Tracking",
    "author": "Zenith",
    "version": (2, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Camera Tracking",
    "description": "Import .ctrk / .json camera tracks from the Zenith app or stream the pose live over UDP",
    "category": "Import-Export",
}

import bpy
import socket
import struct
import threading
import queue
import mathutils
import math
import os
import zipfile
import json
import sys
import atexit
import tempfile
import traceback
import subprocess
import shutil
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from bpy_extras.io_utils import ImportHelper


UDP_IP = "0.0.0.0"
UDP_PORT = 5000
SENSOR_WIDTH = 36.0          # any value works; lens is derived from the pixel focal length
ROOT_NAME = "Zenith_Root"
REF_PREFIX = "Zenith_Ref"
POINT_DISPLAY_GROUP = "Zenith_PointDisplay"
MIN_POINT_CONFIDENCE = 0.1

data_queue = queue.Queue(maxsize=5)
stop_event = threading.Event()

# Unity camera looks down +Z with +Y up; a Blender camera looks down -Z with +Y up.
CAM_OFFSET = mathutils.Euler((math.radians(90), 0, 0), 'XYZ').to_quaternion()


# ---------------------------------------------------------------------------
# Unity (left-handed, Y-up) -> Blender (right-handed, Z-up)
# ---------------------------------------------------------------------------
def u2b_pos(x, y, z):
    return mathutils.Vector((x, z, y))


def u2b_quat(x, y, z, w):
    # Swapping Y/Z is a mirror: the rotation axis flips sign -> (w, -x, -z, -y) == (-w, x, z, y)
    return mathutils.Quaternion((-w, x, z, y))


def u2b_camera_quat(x, y, z, w):
    return u2b_quat(x, y, z, w) @ CAM_OFFSET


# ---------------------------------------------------------------------------
# Scene helpers
# ---------------------------------------------------------------------------
def ensure_camera(context):
    cam = context.scene.camera
    if cam is None:
        cam_data = bpy.data.cameras.new("Zenith_Camera")
        cam = bpy.data.objects.new("Zenith_Camera", cam_data)
        context.scene.collection.objects.link(cam)
        context.scene.camera = cam
    cam.rotation_mode = 'QUATERNION'
    return cam


def ensure_root(context, cam):
    """The tracking root. Everything the AR session measured (camera path, anchor, planes) lives under it,
    so moving / rotating / scaling the root places the whole shot in a bigger scene without breaking the match.
    An Empty the camera is already parented to is reused, so an existing placement is kept."""
    if cam.parent is not None and cam.parent.type == 'EMPTY':
        return cam.parent
    root = bpy.data.objects.new(ROOT_NAME, None)
    root.empty_display_type = 'ARROWS'
    root.empty_display_size = 0.3
    context.scene.collection.objects.link(root)
    world = cam.matrix_world.copy()
    cam.parent = root
    cam.matrix_parent_inverse = mathutils.Matrix.Identity(4)
    cam.matrix_world = world
    return root


def clear_reference_objects(root):
    for child in list(root.children):
        if child.name.startswith(REF_PREFIX):
            data = child.data
            bpy.data.objects.remove(child, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.meshes.remove(data)


def link_like(obj, root):
    for coll in root.users_collection:
        coll.objects.link(obj)
        return
    bpy.context.scene.collection.objects.link(obj)


def pose_matrix(p):
    loc = u2b_pos(p["posX"], p["posY"], p["posZ"])
    rot = u2b_quat(p["rotX"], p["rotY"], p["rotZ"], p["rotW"])
    return mathutils.Matrix.LocRotScale(loc, rot, None)


def anchor_corrections(frames, reference):
    """One matrix per frame that moves its camera pose into the space the anchor, planes and point cloud were saved in.
    ARCore corrects its map during a shot, which shifts the camera and the anchor together; undoing the anchor's
    shift keeps objects placed at the anchor from sliding. Frames without an anchor use the last known correction.
    Returns None for recordings that have no per-frame anchor."""
    if not reference or not any(fr.get("anchor") for fr in frames):
        return None
    ref = pose_matrix(reference)
    found = [ref @ pose_matrix(fr["anchor"]).inverted_safe() if fr.get("anchor") else None for fr in frames]
    last = next(m for m in found if m is not None)
    result = []
    for m in found:
        last = m if m is not None else last
        result.append(last)
    return result


def build_reference(root, raw):
    """Anchor (where the object was placed in the app) and the AR planes, in the tracked space."""
    clear_reference_objects(root)
    made = 0
    anchor = raw.get("anchor")
    if anchor:
        e = bpy.data.objects.new(REF_PREFIX + "_Anchor", None)
        e.empty_display_type = 'ARROWS'
        e.empty_display_size = 0.1
        link_like(e, root)
        e.parent = root
        e.matrix_parent_inverse = mathutils.Matrix.Identity(4)
        e.matrix_basis = pose_matrix(anchor)
        made += 1
    for i, pl in enumerate(raw.get("planes") or []):
        hx, hy = pl["sizeX"] / 2.0, pl["sizeZ"] / 2.0   # Unity local X/Z -> Blender local X/Y
        me = bpy.data.meshes.new(f"{REF_PREFIX}_Plane_{i}")
        me.from_pydata([(-hx, -hy, 0), (hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0)], [], [(0, 1, 2, 3)])
        ob = bpy.data.objects.new(f"{REF_PREFIX}_Plane_{i}_{pl.get('alignment', '')}", me)
        ob.display_type = 'WIRE'
        ob.hide_render = True
        link_like(ob, root)
        ob.parent = root
        ob.matrix_parent_inverse = mathutils.Matrix.Identity(4)
        ob.matrix_basis = pose_matrix(pl["pose"])
        made += 1
    cloud = raw.get("pointCloud") or []
    # The app can write points ARCore had no values for as "NaN" text: float() reads both, and they are skipped.
    cloud = [[float(v) for v in p] for p in cloud]
    verts = [tuple(u2b_pos(p[0], p[1], p[2])) for p in cloud
             if all(math.isfinite(v) for v in p) and (len(p) < 4 or p[3] >= MIN_POINT_CONFIDENCE)]
    if verts:
        me = bpy.data.meshes.new(REF_PREFIX + "_PointCloud")
        me.from_pydata(verts, [], [])
        ob = bpy.data.objects.new(REF_PREFIX + "_PointCloud", me)
        ob.hide_render = True
        link_like(ob, root)
        ob.parent = root
        ob.matrix_parent_inverse = mathutils.Matrix.Identity(4)
        mod = ob.modifiers.new("Show points", 'NODES')
        mod.node_group = point_display_group()
        made += 1
    return made


def point_display_group():
    """Geometry Nodes group that draws the (vertex-only) point cloud mesh as small dots in the viewport."""
    ng = bpy.data.node_groups.get(POINT_DISPLAY_GROUP)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(POINT_DISPLAY_GROUP, 'GeometryNodeTree')
    ng.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    group_in = ng.nodes.new('NodeGroupInput')
    group_out = ng.nodes.new('NodeGroupOutput')
    to_points = ng.nodes.new('GeometryNodeMeshToPoints')
    to_points.inputs['Radius'].default_value = 0.003
    ng.links.new(group_in.outputs[0], to_points.inputs['Mesh'])
    ng.links.new(to_points.outputs['Points'], group_out.inputs[0])
    return ng


def world_vertices(context, obj):
    """World-space Nx3 array of the object's evaluated geometry (modifiers applied), or None if it has none."""
    import numpy as np
    ev = obj.evaluated_get(context.evaluated_depsgraph_get())
    try:
        me = ev.to_mesh()
    except RuntimeError:
        return None
    if me is None or not len(me.vertices):
        ev.to_mesh_clear()
        return None
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    mw = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]


def reference_cloud_points(scene):
    """World-space Nx3 array of every imported Zenith point cloud in the scene (original vertices)."""
    import numpy as np
    chunks = []
    for ob in scene.objects:
        if ob.type == 'MESH' and ob.name.startswith(REF_PREFIX + "_PointCloud") and len(ob.data.vertices):
            co = np.empty(len(ob.data.vertices) * 3)
            ob.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            mw = np.array(ob.matrix_world)
            chunks.append(co @ mw[:3, :3].T + mw[:3, 3])
    return np.vstack(chunks) if chunks else None


def new_fcurves(obj):
    """Fresh action for obj; returns the collection to create F-curves in (Blender 4.4+ slotted actions or older)."""
    ad = obj.animation_data or obj.animation_data_create()
    act = bpy.data.actions.new(obj.name + "_ZenithTrack")
    ad.action = act
    if hasattr(act, "slots"):
        from bpy_extras import anim_utils
        slot = ad.action_slot
        if slot is None:
            slot = act.slots.new(id_type=obj.id_type, name=obj.name)
            ad.action_slot = slot
        return anim_utils.action_ensure_channelbag_for_slot(act, slot).fcurves
    return act.fcurves


def write_keys(obj, frames, locs, quats):
    fcs = new_fcurves(obj)
    channels = [("location", i, [l[i] for l in locs]) for i in range(3)]
    channels += [("rotation_quaternion", i, [q[i] for q in quats]) for i in range(4)]
    for path, idx, values in channels:
        fc = fcs.new(path, index=idx)
        fc.keyframe_points.add(len(frames))
        co = [c for pair in zip(frames, values) for c in pair]
        fc.keyframe_points.foreach_set("co", co)
        fc.keyframe_points.foreach_set("interpolation", [1] * len(frames))   # LINEAR
        fc.update()


def write_lens_keys(cam, frames, lenses, width, height):
    """Animate the lens from per-frame (fx, cx, cy) in video pixels: autofocus changes the focal length slightly.
    Returns the focal length change in percent; nothing is animated if the lens did not change."""
    fxs = [lens[0] for lens in lenses]
    change = (max(fxs) - min(fxs)) / min(fxs) * 100
    if change < 0.01:
        return 0.0
    fcs = new_fcurves(cam.data)
    channels = (("lens", [fx * cam.data.sensor_width / width for fx, cx, cy in lenses]),
                ("shift_x", [(width / 2.0 - cx) / width for fx, cx, cy in lenses]),
                ("shift_y", [(cy - height / 2.0) / width for fx, cx, cy in lenses]))
    for path, values in channels:
        fc = fcs.new(path)
        fc.keyframe_points.add(len(frames))
        fc.keyframe_points.foreach_set("co", [c for pair in zip(frames, values) for c in pair])
        fc.keyframe_points.foreach_set("interpolation", [1] * len(frames))   # LINEAR
        fc.update()
    return change


def apply_pixel_intrinsics(cam, fx, fy, cx, cy, width, height):
    cam.data.lens_unit = 'MILLIMETERS'
    cam.data.sensor_fit = 'HORIZONTAL'          # sensor_width always spans the image width
    cam.data.sensor_width = SENSOR_WIDTH
    cam.data.lens = fx * SENSOR_WIDTH / width
    # With HORIZONTAL fit, Blender's shift is a fraction of the image width (for both axes).
    cam.data.shift_x = (width / 2.0 - cx) / width
    cam.data.shift_y = (cy - height / 2.0) / width    # cy is measured from the image top


def apply_legacy_intrinsics(cam, raw, width, height):
    """Old files: physical lens + sensor side from Camera2. Only approximately right (the video is a crop of
    the screen, not the sensor); returns a message describing what was done."""
    cam.data.lens_unit = 'MILLIMETERS'
    cam.data.shift_x = cam.data.shift_y = 0.0
    if "FLm" in raw and "sensorSize" in raw:
        cam.data.lens = raw["FLm"]
        if width >= height:
            cam.data.sensor_fit = 'HORIZONTAL'
            cam.data.sensor_width = raw["sensorSize"]
        else:
            cam.data.sensor_fit = 'VERTICAL'
            cam.data.sensor_height = raw["sensorSize"]
        return "legacy lens/sensor values (approximate) - set 'Focal length (px)' to override"
    if "FOV" in raw:
        cam.data.sensor_fit = 'VERTICAL'
        cam.data.sensor_height = 24.0
        cam.data.lens = 12.0 / math.tan(math.radians(raw["FOV"]) / 2.0)
        return "legacy FOV value treated as vertical FOV (approximate)"
    return "no intrinsics in file - camera lens left unchanged"


# ---------------------------------------------------------------------------
# Live streaming
# ---------------------------------------------------------------------------
def udp_listener_thread(sock, q, stop_flag):
    # Runs off the main thread: never touch bpy or operator.report() here.
    while not stop_flag.is_set():
        try:
            data, _ = sock.recvfrom(1024)
        except socket.timeout:
            continue
        except OSError as e:
            print(f"[Zenith UDP] socket error: {e}")
            break
        if len(data) == 48:          # v2: t, pos3, rot4, vfov_deg, aspect, orientation, version
            v = struct.unpack('<12f', data)
            packet = ("v2", v[1:4], v[4:8], v[8], v[9], v[10])
        elif len(data) == 44:        # v1 (older app builds): t, pos3, rot4, FLm, sensorSize, orientation
            v = struct.unpack('<11f', data)
            packet = ("v1", v[1:4], v[4:8], v[8], v[9], v[10])
        else:
            continue
        if q.full():
            try:
                q.get_nowait()
            except queue.Empty:
                pass
        q.put_nowait(packet)
    sock.close()
    print("[Zenith UDP] socket closed")


def redraw_3d_views(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


class OBJECT_OT_udp_camera_stream(bpy.types.Operator):
    """Receive the phone's pose over UDP and drive the scene camera"""
    bl_idname = "object.udp_camera_stream"
    bl_label = "Stream UDP to Camera"

    _timer = None
    _is_running = False
    _resolution_set = False

    def modal(self, context, event):
        cls = OBJECT_OT_udp_camera_stream
        if not cls._is_running:
            if cls._timer is not None:
                context.window_manager.event_timer_remove(cls._timer)
                cls._timer = None
            return {'CANCELLED'}

        if event.type == 'TIMER':
            latest = None
            while True:
                try:
                    latest = data_queue.get_nowait()
                except queue.Empty:
                    break
            if latest:
                cam = ensure_camera(context)
                version, pos, rot, a, b, orient = latest
                cam.data.lens_unit = 'MILLIMETERS'
                cam.data.shift_x = cam.data.shift_y = 0.0
                if version == "v2":
                    vfov, aspect = a, b
                    if not cls._resolution_set and aspect > 0:
                        r = context.scene.render
                        r.resolution_x = 1080 if aspect < 1 else round(1080 * aspect)
                        r.resolution_y = round(1080 / aspect) if aspect < 1 else 1080
                        cls._resolution_set = True
                    cam.data.sensor_fit = 'VERTICAL'
                    cam.data.sensor_height = 24.0
                    cam.data.lens = 12.0 / math.tan(math.radians(vfov) / 2.0)
                else:
                    cam.data.lens = a
                    if orient == 1:
                        cam.data.sensor_fit = 'HORIZONTAL'
                        cam.data.sensor_width = b
                    else:
                        cam.data.sensor_fit = 'VERTICAL'
                        cam.data.sensor_height = b
                cam.location = u2b_pos(*pos)
                cam.rotation_quaternion = u2b_camera_quat(*rot)
                redraw_3d_views(context)
        return {'PASS_THROUGH'}

    def execute(self, context):
        cls = OBJECT_OT_udp_camera_stream
        if cls._is_running:
            return {'CANCELLED'}
        ensure_camera(context)
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind((UDP_IP, UDP_PORT))
            sock.settimeout(0.1)
        except OSError as e:
            self.report({'ERROR'}, f"Could not open UDP port {UDP_PORT}: {e}")
            return {'CANCELLED'}
        cls._is_running = True
        cls._resolution_set = False
        stop_event.clear()
        threading.Thread(target=udp_listener_thread, args=(sock, data_queue, stop_event), daemon=True).start()
        wm = context.window_manager
        cls._timer = wm.event_timer_add(0.01, window=context.window)
        wm.modal_handler_add(self)
        self.report({'INFO'}, f"UDP stream listening on port {UDP_PORT}")
        return {'RUNNING_MODAL'}


class OBJECT_OT_udp_stream_stop(bpy.types.Operator):
    """Stop the UDP camera stream"""
    bl_idname = "object.udp_stream_stop"
    bl_label = "Stop UDP Stream"

    def execute(self, context):
        cls = OBJECT_OT_udp_camera_stream
        cls._is_running = False
        stop_event.set()
        if cls._timer is not None:
            context.window_manager.event_timer_remove(cls._timer)
            cls._timer = None
        redraw_3d_views(context)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------
class OBJECT_OT_import_ctrk(bpy.types.Operator, ImportHelper):
    """Import a .ctrk plate (video + track) or a pose-only .json from the Zenith app"""
    bl_idname = "object.import_ctrk"
    bl_label = "Import Zenith Track"
    bl_options = {'REGISTER', 'UNDO'}

    filter_glob: bpy.props.StringProperty(default="*.ctrk;*.json", options={'HIDDEN'}, maxlen=255)

    pose_offset_mode: bpy.props.EnumProperty(
        name="Frame sync",
        items=[('AUTO', "Auto", "Use the frame index stored by the app (new files) or the measured +1 pose lag (old files)"),
               ('MANUAL', "Manual", "Use the pose offset below")],
        default='AUTO')
    pose_offset: bpy.props.IntProperty(
        name="Pose offset", default=1, min=-10, max=10,
        description="Video frame i uses pose i + offset (old files measured at +1)")
    focal_override_px: bpy.props.FloatProperty(
        name="Focal length (px)", default=0.0, min=0.0,
        description="Override the focal length in video pixels (0 = use the file)")
    lock_to_anchor: bpy.props.BoolProperty(
        name="Lock to anchor", default=True,
        description="Remove ARCore's map corrections from the camera path, so objects at the anchor do not slide "
                    "(only recordings that store the anchor with every frame)")

    def execute(self, context):
        try:
            return self._import(context)
        except Exception as e:
            self.report({'ERROR'}, f"Failed to import: {e}")
            return {'CANCELLED'}

    def _import(self, context):
        scene = context.scene
        mp4_path = None
        if self.filepath.lower().endswith(".json"):
            json_path = self.filepath
        else:
            base_dir = os.path.dirname(self.filepath)
            extract_dir = os.path.join(base_dir, os.path.splitext(os.path.basename(self.filepath))[0])
            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(self.filepath, 'r') as zf:
                zf.extractall(extract_dir)
            json_path = None
            for name in os.listdir(extract_dir):
                if name.endswith(".mp4"):
                    mp4_path = os.path.join(extract_dir, name)
                elif name.endswith(".json"):
                    json_path = os.path.join(extract_dir, name)
            if not mp4_path or not json_path:
                self.report({'ERROR'}, "Missing .mp4 or .json inside the .ctrk archive!")
                return {'CANCELLED'}

        with open(json_path, 'r') as f:
            raw = json.load(f)
        frames = raw["frames"]
        if not frames:
            self.report({'ERROR'}, "The track file contains no frames.")
            return {'CANCELLED'}
        version = raw.get("version", 1)

        cam = ensure_camera(context)
        root = ensure_root(context, cam)

        # --- plate / resolution / fps ---
        video_frames = None
        if mp4_path:
            clip = bpy.data.movieclips.load(mp4_path)
            clip.frame_start = 1
            cam.data.show_background_images = True
            cam.data.background_images.clear()
            bg = cam.data.background_images.new()
            bg.source = 'MOVIE_CLIP'
            bg.clip = clip
            bg.frame_method = 'FIT'
            width, height = clip.size[0], clip.size[1]
            video_frames = clip.frame_duration
            fps = clip.fps if clip.fps > 0 else 30.0
        else:
            cam.data.background_images.clear()     # pose-only: don't leave an old plate behind
            width = raw.get("imageWidth", scene.render.resolution_x)
            height = raw.get("imageHeight", scene.render.resolution_y)
            times = [fr["time"] for fr in frames]
            dts = sorted(b - a for a, b in zip(times, times[1:]) if b > a)
            fps = 1.0 / dts[len(dts) // 2] if dts else 30.0
        scene.render.resolution_x = width
        scene.render.resolution_y = height
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
        scene.render.fps = max(1, round(fps))
        scene.render.fps_base = scene.render.fps / fps

        # --- intrinsics ---
        if cam.data.animation_data:
            cam.data.animation_data.action = None      # an earlier import may have animated the lens
        if self.focal_override_px > 0:
            f = self.focal_override_px
            apply_pixel_intrinsics(cam, f, f, width / 2.0, height / 2.0, width, height)
            intr_msg = f"focal override {f:.0f}px"
        elif version >= 2 and raw.get("fx"):
            sx = width / raw["imageWidth"]
            sy = height / raw["imageHeight"]
            fx, fy = raw["fx"] * sx, raw["fy"] * sy
            apply_pixel_intrinsics(cam, fx, fy, raw["cx"] * sx, raw["cy"] * sy, width, height)
            intr_msg = f"fx={fx:.0f}px"
            if abs(fx - fy) / fx > 0.01:
                self.report({'WARNING'}, f"Non-square pixels in recording (fx={fx:.0f}, fy={fy:.0f})")
        else:
            intr_msg = apply_legacy_intrinsics(cam, raw, width, height)

        # --- frame mapping: video frame v (0-based) is shown at scene frame v + 1 ---
        if mp4_path and self.pose_offset_mode == 'AUTO' and version >= 2 and all(fr.get("frame", -1) >= 0 for fr in frames):
            pairs = [(fr["frame"] + 1, fr) for fr in frames]
        else:
            offset = self.pose_offset if self.pose_offset_mode == 'MANUAL' else (1 if mp4_path else 0)
            pairs = [(i - offset + 1, fr) for i, fr in enumerate(frames)]
        last = video_frames if video_frames else max(p[0] for p in pairs)
        pairs = [(sf, fr) for sf, fr in pairs if 1 <= sf <= last]
        pairs.sort(key=lambda p: p[0])

        corrections = anchor_corrections(frames, raw.get("anchor")) if self.lock_to_anchor else None
        correction_of = {id(fr): m for fr, m in zip(frames, corrections)} if corrections else {}
        max_shift = 0.0
        locs, quats, keys = [], [], []
        prev = None
        for sf, fr in pairs:
            q = u2b_camera_quat(fr["rotX"], fr["rotY"], fr["rotZ"], fr["rotW"])
            loc = u2b_pos(fr["posX"], fr["posY"], fr["posZ"])
            correction = correction_of.get(id(fr))
            if correction is not None:
                fixed = correction @ loc
                max_shift = max(max_shift, (fixed - loc).length)
                loc = fixed
                q = correction.to_quaternion() @ q
            if prev is not None:
                q.make_compatible(prev)        # no sign flips -> clean interpolation / motion blur
            prev = q
            keys.append(float(sf))
            locs.append(loc)
            quats.append(q)

        rf_forget(cam)
        cam.rotation_mode = 'QUATERNION'
        if cam.animation_data:
            cam.animation_data.action = None
        write_keys(cam, keys, locs, quats)
        if self.focal_override_px <= 0 and all(fr.get("fx") for _, fr in pairs):
            sx, sy = width / raw["imageWidth"], height / raw["imageHeight"]
            change = write_lens_keys(cam, keys, [(fr["fx"] * sx, fr["cx"] * sx, fr["cy"] * sy) for _, fr in pairs], width, height)
            if change:
                intr_msg += f", lens animated: {change:.1f}% focus change"

        refs = build_reference(root, raw)
        anchor_msg = f", locked to anchor: up to {max_shift * 1000:.1f} mm corrected" if corrections else ""
        scene.frame_start = 1
        scene.frame_end = int(last)
        scene.frame_set(1)

        lost = [sf for sf, fr in pairs if fr.get("tracked") is False]
        if lost:
            self.report({'WARNING'}, f"The app had lost tracking in {len(lost)} frame(s) between {lost[0]} and {lost[-1]}: "
                                     "the camera is not reliable there")
        self.report({'INFO'}, f"Imported {len(keys)} poses ({intr_msg}{anchor_msg}); {refs} reference object(s) under '{root.name}'")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Refine Track: correct the imported camera path, focus and lens curvature from the video itself
# ---------------------------------------------------------------------------
def rf_rotations(w):
    """Rotation matrices of Nx3 rotation vectors."""
    a = np.linalg.norm(w, axis=1)[:, None, None]
    k = np.zeros((len(w), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
    k -= k.transpose(0, 2, 1)
    s = np.where(a > 1e-8, np.sin(a) / np.maximum(a, 1e-12), 1.0)
    c = np.where(a > 1e-8, (1 - np.cos(a)) / np.maximum(a, 1e-12) ** 2, 0.5)
    return np.eye(3) + s * k + c * (k @ k)


class RefineProblem:
    """Corrects a camera track from details followed through the video (bundle adjustment, numpy only).

    Solved for: a small position / rotation correction and a focal length factor per key frame, the lens curvature
    (Blender's polynomial K1, K2) and the 3D position of every detail. The imported track is the starting point and
    holds the solution: corrections cost more the larger and the more abrupt they are.
    Cameras are Blender's: x right, y up, looking along -z. Pixels are measured from the top left."""
    SIGMA_T, SIGMA_R = 0.010, 0.010          # expected size of the track's errors: metres, radians
    STEP_T, STEP_R, STEP_F = 0.0015, 0.0015, 0.0015   # ... and how much they change from one video frame to the next
    SIGMA_F, SIGMA_K = 0.03, 0.08
    NC = 7

    def __init__(self, frames, R, P, lens, obs):
        """frames: key frame numbers; R, P: their camera-to-world rotations / positions; lens: fx, cx, cy per key frame;
        obs: rows of (key frame index, track index, x, y)"""
        self.frames, self.R, self.P, self.lens = np.asarray(frames, float), R, P, lens
        self.set_obs(obs)
        n = len(frames)
        self.w, self.t, self.f, self.k = np.zeros((n, 3)), np.zeros((n, 3)), np.ones(n), np.zeros(2)

    def set_obs(self, obs):
        self.j = obs[:, 0].astype(int)
        ids, self.p = np.unique(obs[:, 1].astype(int), return_inverse=True)
        self.ids, self.uv = ids, obs[:, 2:4]

    def cameras(self):
        return self.R @ rf_rotations(self.w), self.P + self.t

    def triangulate(self):
        """Points from the current cameras (curvature removed from the pixels first); also the viewing angle spread."""
        Rm, C = self.cameras()
        lens, j, n = self.lens[self.j], self.j, len(self.ids)
        x = (self.uv[:, 0] - lens[:, 1]) / (lens[:, 0] * self.f[j])
        y = -(self.uv[:, 1] - lens[:, 2]) / (lens[:, 0] * self.f[j])
        ux, uy = x.copy(), y.copy()
        for _ in range(5):
            r2 = ux * ux + uy * uy
            d = 1 + self.k[0] * r2 + self.k[1] * r2 * r2
            ux, uy = x / d, y / d
        rays = np.einsum('nij,nj->ni', Rm[j], np.c_[ux, uy, -np.ones(len(ux))])
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        w = np.ones(len(rays))
        for _ in range(3):
            M = (np.eye(3) - rays[:, :, None] * rays[:, None, :]) * w[:, None, None]
            A, b = np.zeros((n, 3, 3)), np.zeros((n, 3))
            np.add.at(A, self.p, M)
            np.add.at(b, self.p, np.einsum('nij,nj->ni', M, C[j]))
            X = np.linalg.solve(A + np.eye(3) * 1e-9, b[:, :, None])[:, :, 0]
            w = 1 / np.maximum(((X[self.p] - C[j]) ** 2).sum(1), 1e-4)
        self.X = X
        mean = np.zeros((n, 3))
        np.add.at(mean, self.p, rays)
        mean /= np.linalg.norm(mean, axis=1)[:, None]
        spread = np.zeros(n)
        np.maximum.at(spread, self.p, np.arccos(np.clip((rays * mean[self.p]).sum(1), -1, 1)))
        return spread

    def project(self, jac=False):
        Rm, C = self.cameras()
        j = self.j
        fx, cx, cy = self.lens[j].T
        c = np.einsum('nji,nj->ni', Rm[j], self.X[self.p] - C[j])
        z = np.where(c[:, 2] < -1e-3, -c[:, 2], 1e-3)
        u, v = c[:, 0] / z, c[:, 1] / z
        r2 = u * u + v * v
        d = 1 + self.k[0] * r2 + self.k[1] * r2 * r2
        F = fx * self.f[j]
        res = np.c_[F * u * d + cx - self.uv[:, 0], cy - F * v * d - self.uv[:, 1]]
        res[c[:, 2] > -1e-3] = 1e3
        if not jac:
            return res
        dd = self.k[0] + 2 * self.k[1] * r2                         # d(d)/d(r2)
        Juv = np.empty((len(u), 2, 2))
        Juv[:, 0, 0], Juv[:, 0, 1] = F * (d + 2 * u * u * dd), F * 2 * u * v * dd
        Juv[:, 1, 0], Juv[:, 1, 1] = -F * 2 * u * v * dd, -F * (d + 2 * v * v * dd)
        Jc = np.zeros((len(u), 2, 3))
        Jc[:, 0, 0], Jc[:, 0, 2] = 1 / z, u / z                       # z = -c.z
        Jc[:, 1, 1], Jc[:, 1, 2] = 1 / z, v / z
        J = Juv @ Jc
        Jp = J @ Rm[j].transpose(0, 2, 1)
        Jcam = np.empty((len(u), 2, self.NC))
        # right perturbation R * exp(w): c' = c + c x w
        S = np.zeros((len(u), 3, 3))
        S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = -c[:, 2], c[:, 1], -c[:, 0]
        S -= S.transpose(0, 2, 1)
        Jcam[:, :, :3] = J @ S
        Jcam[:, :, 3:6] = -Jp
        Jcam[:, 0, 6], Jcam[:, 1, 6] = fx * u * d, -fx * v * d
        Jk = np.empty((len(u), 2, 2))
        Jk[:, 0, 0], Jk[:, 0, 1] = F * u * r2, F * u * r2 * r2
        Jk[:, 1, 0], Jk[:, 1, 1] = -F * v * r2, -F * v * r2 * r2
        return res, Jcam, Jk, Jp

    def priors(self):
        """Rows (coefficients on camera parameters) and residuals of the assumptions about the corrections."""
        n, nc = len(self.frames), self.NC
        x = np.c_[self.w, self.t, self.f - 1]
        weight = 1 / np.array([self.SIGMA_R] * 3 + [self.SIGMA_T] * 3 + [self.SIGMA_F])
        step = 1 / np.array([self.STEP_R] * 3 + [self.STEP_T] * 3 + [self.STEP_F])
        gap = np.sqrt(np.maximum(np.diff(self.frames), 1.0))
        H, g = np.zeros((n * nc, n * nc)), np.zeros(n * nc)
        i = np.arange(n * nc)
        strength = np.tile(weight ** 2, n)
        H[i, i] += strength
        g += strength * x.ravel()
        cost = (strength * x.ravel() ** 2).sum()
        d = np.diff(x, axis=0)
        s2 = (step[None] / gap[:, None]) ** 2
        a, b = i[:-nc], i[nc:]
        s = s2.ravel()
        H[a, a] += s
        H[b, b] += s
        H[a, b] -= s
        H[b, a] -= s
        g[a] -= s * d.ravel()
        g[b] += s * d.ravel()
        return H, g, cost + (s * d.ravel() ** 2).sum()

    @staticmethod
    def robust(res, scale):
        e2 = (res ** 2).sum(1) / scale ** 2
        return 1 / (1 + e2), (np.log1p(e2) * scale ** 2).sum()       # Cauchy

    def groups(self):
        """Points first seen by the same key frame: (points, rows of obs, first camera, camera count)."""
        first, last = np.full(len(self.ids), len(self.frames)), np.zeros(len(self.ids), int)
        np.minimum.at(first, self.p, self.j)
        np.maximum.at(last, self.p, self.j)
        return [(np.flatnonzero(first == c), np.flatnonzero(first[self.p] == c), c, last[first == c].max() - c + 1)
                for c in np.unique(first)]

    def solve(self, curvature=True, iterations=25, scale=1.0, progress=None):
        """Levenberg-Marquardt. The points are eliminated first (Schur complement), group by group: Blender's numpy
        has no fast matrix library, and a detail is seen by a few cameras only, so one big product would be mostly zeros."""
        n, nc = len(self.frames), self.NC
        m, lam = n * nc + 2, 1e-3
        kp = 1 / self.SIGMA_K ** 2
        groups = self.groups()

        def total():
            return self.robust(self.project(), scale)[1] + self.priors()[2] + kp * (self.k ** 2).sum()

        def eliminate(group, L, gx, part, wk):
            """Y = W^T L for the cameras that see the group, and what it takes away from the camera equations."""
            points, rows, first, cams = group
            local = np.searchsorted(points, self.p[rows])
            W = np.zeros((len(points), 3, cams * nc + 2))
            columns = (self.j[rows] - first)[:, None] * nc + np.arange(nc)
            W[local[:, None, None], np.arange(3)[None, :, None], columns[:, None, :]] = part[rows]
            W[:, :, -2:] = wk[points]
            Y = (L[points].transpose(0, 2, 1) @ W).reshape(-1, W.shape[2]).T.copy()
            z = (L[points].transpose(0, 2, 1) @ gx[points][:, :, None]).ravel()
            at = np.r_[np.arange(first * nc, (first + cams) * nc), m - 2, m - 1]
            return points, at, Y, z, np.einsum('ik,jk->ij', Y, Y), np.einsum('ik,k->i', Y, z)

        cost = total()
        with ThreadPoolExecutor() as pool:
            for it in range(iterations):
                res, Jc, Jk, Jp = self.project(True)
                w = self.robust(res, scale)[0][:, None, None]
                r = res[:, :, None]
                U, g = np.zeros((m, m)), np.zeros(m)
                U[:-2, :-2], g[:-2], _ = self.priors()
                blocks, side, gc = np.zeros((n, nc, nc)), np.zeros((n, nc, 2)), np.zeros((n, nc))
                JcT, JkT, JpT = (J.transpose(0, 2, 1) for J in (Jc, Jk, Jp))
                np.add.at(blocks, self.j, JcT @ (w * Jc))
                np.add.at(side, self.j, JcT @ (w * Jk))
                np.add.at(gc, self.j, (JcT @ (w * r))[:, :, 0])
                at = np.arange(n * nc).reshape(n, nc)
                U[at[:, :, None], at[:, None, :]] += blocks
                U[:-2, -2:] = side.reshape(-1, 2)
                U[-2:, :-2] = U[:-2, -2:].T
                U[-2:, -2:] = (JkT @ (w * Jk)).sum(0) + np.eye(2) * kp
                g[:-2] += gc.ravel()
                g[-2:] = (JkT @ (w * r)).sum(0)[:, 0] + kp * self.k
                q = len(self.X)
                V, gx, wk = np.zeros((q, 3, 3)), np.zeros((q, 3)), np.zeros((q, 3, 2))
                np.add.at(V, self.p, JpT @ (w * Jp))
                np.add.at(gx, self.p, (JpT @ (w * r))[:, :, 0])
                np.add.at(wk, self.p, JpT @ (w * Jk))
                part = JpT @ (w * Jc)
                if not curvature:
                    U[-2:, :] = U[:, -2:] = 0
                    U[-2:, -2:] = np.eye(2)
                    g[-2:] = 0
                    wk[:] = 0
                done = False
                for _ in range(8):
                    Vi = np.linalg.inv(V + np.eye(3) * (lam * np.einsum('nii->n', V)[:, None, None] / 3 + 1e-9))
                    L = np.linalg.cholesky((Vi + Vi.transpose(0, 2, 1)) / 2)
                    A, b = U.copy(), -g
                    A[np.arange(m), np.arange(m)] += lam * np.diag(U)
                    parts = list(pool.map(lambda group: eliminate(group, L, gx, part, wk), groups))
                    for _, where, _, _, YY, Yz in parts:
                        A[np.ix_(where, where)] -= YY
                        b[where] += Yz
                    dx = np.linalg.solve(A, b)
                    dX = np.empty((q, 3))
                    for points, where, Y, z, _, _ in parts:
                        back = z + np.einsum('ik,i->k', Y, dx[where])
                        dX[points] = -(L[points] @ back.reshape(-1, 3, 1))[:, :, 0]
                    old = self.w, self.t, self.f, self.k, self.X
                    d = dx[:-2].reshape(n, nc)
                    # the new rotation is R exp(w) exp(dw); for these tiny angles w + dw is the same to second order
                    self.w, self.t, self.f = self.w + d[:, :3], self.t + d[:, 3:6], self.f + d[:, 6]
                    self.k, self.X = self.k + dx[-2:], self.X + dX
                    new = total()
                    if new < cost:
                        done, gain, cost, lam = True, cost - new, new, max(lam / 5, 1e-7)
                        break
                    self.w, self.t, self.f, self.k, self.X = old
                    lam *= 6
                if progress:
                    progress((it + 1) / iterations)
                if not done or gain < 1e-5 * cost:
                    break
        # how certain the curvature is: the spread of K1, K2 with everything else free
        noise = max(1.4826 * np.median(np.abs(self.project())), 0.05)
        self.k_cov = np.linalg.solve(A, np.eye(m)[:, -2:])[-2:] * noise ** 2 if curvature else np.zeros((2, 2))
        return cost

    def errors(self):
        return np.hypot(*self.project().T)

    def keep(self, mask):
        """Drops points (mask per point) together with what was seen of them."""
        rows = mask[self.p]
        X = self.X[mask]
        self.set_obs(np.c_[self.j, self.ids[self.p], self.uv][rows])
        self.X = X


def rf_refine(frames, R, P, lens, obs, curvature='MEASURE', known_k=(0.0, 0.0), progress=lambda p: None):
    """Refine a track. frames: its key frames; R, P, lens: rotation, position and (fx, cx, cy) at each;
    obs: rows of (track id, frame, x, y). Returns the solved problem, which key frames it used, the typical and
    90% error of unseen details before and after, and how the curvature was treated."""
    stride = max(1, int(np.ceil(len(frames) / 180)))
    pick = np.unique(np.r_[np.arange(0, len(frames), stride), len(frames) - 1])
    index = np.full(int(max(frames.max(), obs[:, 1].max() if len(obs) else 0)) + 2, -1)
    index[frames[pick].astype(int)] = np.arange(len(pick))
    j = index[obs[:, 1].astype(int)]
    data = np.c_[j, obs[:, 0], obs[:, 2:4]][j >= 0]
    count = np.bincount(data[:, 1].astype(int))
    data = data[count[data[:, 1].astype(int)] >= 5]
    if len(np.unique(data[:, 1])) < 60:
        raise RuntimeError("too little detail could be followed through the video")
    held = data[:, 1].astype(int) % 7 == 0                # never shown to the solver: they judge the result
    solves, done = 4 if curvature == 'MEASURE' else 2, [0]

    def new(rows):
        return RefineProblem(frames[pick], R[pick], P[pick], lens[pick], rows)

    def point_errors(pr):
        return np.bincount(pr.p, pr.errors(), len(pr.ids)) / np.bincount(pr.p, minlength=len(pr.ids))

    def solve(k_free, k):
        pr = new(data[~held])
        pr.k = np.array(k, float)
        spread = pr.triangulate()
        pr.keep((spread > np.radians(1.0)) & (point_errors(pr) < 60))
        if len(pr.ids) < 40:
            raise RuntimeError("the camera moved too little to measure the depth of the details")
        for scale in (3.0, 1.0):
            pr.solve(curvature=k_free, scale=scale, iterations=15 if scale > 1 else 30,
                     progress=lambda p: progress((done[0] + p) / solves))
            done[0] += 1
            e = point_errors(pr)
            pr.keep(e < max(3.0, 4 * np.median(e)))
        return pr

    def score(pr=None):
        t = new(data[held])
        if pr is not None:
            t.w, t.t, t.f, t.k = pr.w, pr.t, pr.f, pr.k
        t.triangulate()
        e = t.errors()[wide[t.p]]
        return float(np.median(e)), float(np.percentile(e, 90))

    wide = new(data[held]).triangulate() > np.radians(1.0)
    if wide.sum() < 5:
        raise RuntimeError("the camera moved too little to measure the depth of the details")
    before = score()
    if curvature != 'MEASURE':
        result = solve(False, known_k if curvature == 'KNOWN' else (0.0, 0.0))
        return result, pick, before, score(result), curvature
    curved, flat = solve(True, (0.0, 0.0)), solve(False, (0.0, 0.0))
    corner = (lens[0][1] ** 2 + lens[0][2] ** 2) / lens[0][0] ** 2
    g = np.array([corner, corner ** 2]) * np.sqrt(corner) * lens[0][0]     # corner shift in pixels per K1, K2
    shift, sure = abs(float(g @ curved.k)), float(np.sqrt(g @ curved.k_cov @ g))
    after_curved, after_flat = score(curved), score(flat)
    if shift < 3 * sure or after_curved[0] > after_flat[0]:
        return flat, pick, before, after_flat, 'NONE'
    return curved, pick, before, after_curved, curvature


def rf_follow_details(video, count, report):
    """Runs in the background Blender: follow details through the video with Blender's own motion tracker.
    Returns rows of (track id, video frame, x, y), pixels from the top left."""
    clip = bpy.data.movieclips.load(video)
    width, height = clip.size
    n = min(clip.frame_duration, count)
    window = bpy.context.window or bpy.data.window_managers[0].windows[0]
    screen, scene = window.screen, window.scene
    area = max(screen.areas, key=lambda a: a.width * a.height)
    area.type = 'CLIP_EDITOR'
    space = area.spaces.active
    space.clip, space.mode = clip, 'TRACKING'
    region = next(r for r in area.regions if r.type == 'WINDOW')
    scale = min(width, height) / 1080.0
    st = clip.tracking.settings
    st.default_pattern_size = max(15, int(21 * scale))
    st.default_search_size = max(45, int(91 * scale))
    st.default_motion_model, st.default_pattern_match = 'Loc', 'PREV_FRAME'
    st.default_correlation_min, st.default_margin = 0.85, int(12 * scale)
    st.use_default_normalization, st.default_frames_limit = True, 0
    tracks, rows = clip.tracking.tracks, []
    starts = list(range(1, max(2, n - 10), 20))
    with bpy.context.temp_override(window=window, screen=screen, area=area, region=region):
        for i, first in enumerate(starts):
            scene.frame_end = n
            scene.frame_set(first)
            space.clip_user.frame_current = first      # detection and tracking start at the editor's frame, not the scene's
            bpy.ops.clip.select_all(action='DESELECT')
            before = len(tracks)
            bpy.ops.clip.detect_features(placement='FRAME', margin=int(24 * scale), threshold=0.02, min_distance=int(45 * scale))
            for k, track in enumerate(tracks):
                track.select = k >= before
            if len(tracks) > before:
                scene.frame_end = min(n, first + 60)
                bpy.ops.clip.track_markers(backwards=False, sequence=True)
            report((i + 1) / len(starts))
    for k, track in enumerate(tracks):
        for marker in track.markers:
            if not marker.mute and 1 <= marker.frame <= n:
                rows.append((k, marker.frame, marker.co[0] * width, (1 - marker.co[1]) * height))
    return np.array(rows, float).reshape(-1, 4)


def rf_worker(job_path):
    """The background Blender's whole job: read the job file, refine, write the result next to it."""

    def report(fraction, text):
        print(f"@@refine {fraction:.3f} {text}", flush=True)
    folder = os.path.dirname(job_path)
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    try:
        track = np.load(os.path.join(folder, "track.npz"))
        report(0.0, "Following details")
        obs = rf_follow_details(job["video"], job["frames"], lambda p: report(0.8 * p, "Following details"))
        report(0.8, "Correcting the camera")
        r, pick, before, after, curvature = rf_refine(
            track["frames"], track["R"], track["P"], track["lens"], obs, job["curvature"], job["known_k"],
            lambda p: report(0.8 + 0.18 * p, "Correcting the camera"))
        spread = r.triangulate()
        error = np.zeros(len(r.ids))
        np.add.at(error, r.p, r.errors())
        error /= np.maximum(np.bincount(r.p, minlength=len(r.ids)), 1)
        good = (spread > np.radians(1.5)) & (error < 1.5)
        np.savez(os.path.join(folder, "result.npz"), w=r.w, t=r.t, f=r.f, k=r.k, pick=pick, points=r.X[good],
                 before=before, after=after, curvature=curvature)
        report(1.0, "Done")
    except Exception as e:
        traceback.print_exc()
        print(f"@@error {e}", flush=True)


def rf_zenith_camera(context):
    """The scene camera, if it holds an imported Zenith track."""
    cam = context.scene.camera
    if cam is None or cam.parent is None or cam.animation_data is None or cam.animation_data.action is None:
        return None
    return cam if any(c.name.startswith(REF_PREFIX) for c in cam.parent.children) else None


def rf_video_background(cam):
    return next((b for b in cam.data.background_images if b.source == 'MOVIE_CLIP' and b.clip), None)


def rf_fcurves(id_data):
    ad = id_data.animation_data
    act = ad.action if ad else None
    if act is None:
        return {}
    if hasattr(act, "slots"):
        from bpy_extras import anim_utils
        bag = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
        curves = bag.fcurves if bag else []
    else:
        curves = act.fcurves
    return {(fc.data_path, fc.array_index): fc for fc in curves}


def rf_assign_action(id_data, action):
    ad = id_data.animation_data or id_data.animation_data_create()
    ad.action = action
    if action is not None and hasattr(action, "slots") and ad.action_slot is None and len(action.slots):
        ad.action_slot = action.slots[0]


def rf_point_cloud(root):
    return next((c for c in root.children if c.name.startswith(REF_PREFIX + "_PointCloud")), None)


def rf_restore(cam):
    """Back to the track as it was imported. Returns False if it was not refined."""
    if "zenith_unrefined" not in cam:
        return False
    saved = cam["zenith_unrefined"].to_dict()
    for id_data, key in ((cam, "path"), (cam.data, "lens_action")):
        refined = id_data.animation_data.action if id_data.animation_data else None
        rf_assign_action(id_data, bpy.data.actions.get(saved[key]) if saved[key] else None)
        if refined is not None and refined.users == 0:
            bpy.data.actions.remove(refined)
    cam.data.lens, cam.data.shift_x, cam.data.shift_y = saved["lens"]
    cam.data.sensor_width, cam.data.sensor_height = saved["sensor"]
    cam.data.sensor_fit = saved["fit"]
    bg = rf_video_background(cam)
    if bg:
        c = bg.clip.tracking.camera
        c.k1 = c.k2 = c.k3 = 0.0
        bg.clip_user.use_render_undistorted = False
    original = next((c for c in cam.parent.children if c.name.startswith(REF_PREFIX + "_ARCorePoints")), None)
    refined = rf_point_cloud(cam.parent) if saved["points"] else None
    if refined is not None:
        mesh = refined.data
        bpy.data.objects.remove(refined, do_unlink=True)
        bpy.data.meshes.remove(mesh)
    if original is not None:
        original.name = REF_PREFIX + "_PointCloud"
        original.hide_viewport = False
    del cam["zenith_unrefined"]
    return True


def rf_forget(cam):
    """A new recording replaces the camera's track: the one kept for Restore is no longer needed."""
    if "zenith_unrefined" in cam:
        saved = cam["zenith_unrefined"].to_dict()
        for name in (saved["path"], saved["lens_action"]):
            if name and name in bpy.data.actions:
                bpy.data.actions[name].use_fake_user = False
        del cam["zenith_unrefined"]


def rf_read_track(cam, width, height):
    """Key frames, camera-to-root rotations, positions and lens (fx, cx, cy in pixels) of the camera's track."""
    curves, lens_curves = rf_fcurves(cam), rf_fcurves(cam.data)
    frames = sorted({int(round(k.co[0])) for k in curves[("location", 0)].keyframe_points})
    # old recordings may have a lens that is measured along the picture's height
    size, sensor = (height, cam.data.sensor_height) if cam.data.sensor_fit == 'VERTICAL' else (width, cam.data.sensor_width)
    R, P, lens = [], [], []
    for f in frames:
        P.append([curves[("location", i)].evaluate(f) for i in range(3)])
        q = mathutils.Quaternion([curves[("rotation_quaternion", i)].evaluate(f) for i in range(4)]).normalized()
        R.append(np.array(q.to_matrix()))

        def value(prop):
            fc = lens_curves.get((prop, 0))
            return fc.evaluate(f) if fc else getattr(cam.data, prop)
        lens.append((value("lens") * size / sensor, width / 2.0 - value("shift_x") * size, height / 2.0 + value("shift_y") * size))
    return np.array(frames, float), np.array(R), np.array(P), np.array(lens)


def rf_apply(cam, track, result):
    """Put the refined path, focus, curvature and points on the camera. The imported track is kept for Restore."""
    frames, R, P, lens = track
    pick = result["pick"].astype(int)
    between = lambda v: np.stack([np.interp(frames, frames[pick], c) for c in np.atleast_2d(v.T)], axis=1)
    w, t, focus = between(result["w"]), between(result["t"]), np.interp(frames, frames[pick], result["f"])
    R, P = R @ rf_rotations(w), P + t
    locs, quats, prev = [mathutils.Vector(p) for p in P], [], None
    for m in R:
        q = mathutils.Matrix(m.tolist()).to_quaternion()
        if prev is not None:
            q.make_compatible(prev)
        prev = q
        quats.append(q)
    actions = []
    for id_data in (cam, cam.data):
        act = id_data.animation_data.action if id_data.animation_data else None
        if act is not None:
            act.use_fake_user = True
        actions.append(act.name if act else "")
    cam["zenith_unrefined"] = {"path": actions[0], "lens_action": actions[1],
                               "lens": [cam.data.lens, cam.data.shift_x, cam.data.shift_y],
                               "sensor": [cam.data.sensor_width, cam.data.sensor_height], "fit": cam.data.sensor_fit,
                               "points": len(result["points"])}
    write_keys(cam, frames.tolist(), locs, quats)
    bg = rf_video_background(cam)
    width, height = bg.clip.size
    fx = lens[:, 0] * focus
    apply_pixel_intrinsics(cam, fx[0], fx[0], lens[0, 1], lens[0, 2], width, height)
    if not write_lens_keys(cam, frames.tolist(), list(zip(fx, lens[:, 1], lens[:, 2])), width, height) and cam.data.animation_data:
        cam.data.animation_data.action = None
    k1, k2 = (float(v) for v in result["k"])
    c = bg.clip.tracking.camera
    c.distortion_model = 'POLYNOMIAL'
    c.sensor_width, c.pixel_aspect, c.units = cam.data.sensor_width, 1.0, 'PIXELS'
    c.focal_length_pixels = float(np.median(fx))
    c.principal_point_pixels = (float(np.median(lens[:, 1])), height - float(np.median(lens[:, 2])))
    c.k1, c.k2, c.k3 = k1, k2, 0.0
    bg.clip_user.use_render_undistorted = bool(k1 or k2)
    # Points measured with the refined camera, so that Snap to Surface fits it.
    if len(result["points"]):
        old = rf_point_cloud(cam.parent)
        if old is not None:
            old.name = REF_PREFIX + "_ARCorePoints"
            old.hide_viewport = True
        mesh = bpy.data.meshes.new(REF_PREFIX + "_PointCloud")
        mesh.from_pydata(result["points"].tolist(), [], [])
        ob = bpy.data.objects.new(REF_PREFIX + "_PointCloud", mesh)
        ob.hide_render = True
        link_like(ob, cam.parent)
        ob.parent = cam.parent
        ob.matrix_parent_inverse = mathutils.Matrix.Identity(4)
        ob.modifiers.new("Show points", 'NODES').node_group = point_display_group()


class RefineJob:
    """The one running refinement (background Blender process)."""
    process = None
    folder = ""
    progress = 0.0
    text = ""
    error = ""

    @classmethod
    def read(cls, process, log_path):
        with open(log_path, "w", encoding="utf-8") as log:
            for line in process.stdout:
                if line.startswith("@@refine "):
                    _, fraction, cls.text = line.strip().split(" ", 2)
                    cls.progress = float(fraction)
                elif line.startswith("@@error "):
                    cls.error = line[8:].strip()
                elif len(line) < 2000:
                    log.write(line)

    @classmethod
    def stop(cls):
        if cls.process is not None and cls.process.poll() is None:
            cls.process.kill()
            cls.process.wait()
        cls.process = None
        if cls.folder:
            shutil.rmtree(cls.folder, ignore_errors=True)
            cls.folder = ""


class OBJECT_OT_refine_track(bpy.types.Operator):
    """Correct the imported camera path, the focus and the lens curvature by following details in the video.
    Runs in the background; objects snapped before should be snapped again afterwards"""
    bl_idname = "object.zenith_refine_track"
    bl_label = "Refine Track"
    bl_options = {'REGISTER', 'UNDO'}

    curvature: bpy.props.EnumProperty(
        name="Lens curvature",
        items=[('MEASURE', "Measure", "Measure it from this video; left out if it cannot be measured reliably"),
               ('KNOWN', "Known values", "Use K1 and K2 measured earlier with the same phone and camera"),
               ('NONE', "Ignore", "Keep the video as it is")],
        default='MEASURE')
    k1: bpy.props.FloatProperty(name="K1", default=0.0, min=-1.0, max=1.0, precision=4)
    k2: bpy.props.FloatProperty(name="K2", default=0.0, min=-1.0, max=1.0, precision=4)

    @classmethod
    def poll(cls, context):
        if RefineJob.process is not None:
            return False
        cam = rf_zenith_camera(context)
        if cam is None or rf_video_background(cam) is None:
            cls.poll_message_set("Import a .ctrk recording with video first")
            return False
        return True

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        self.layout.prop(self, "curvature")
        if self.curvature == 'KNOWN':
            row = self.layout.row(align=True)
            row.prop(self, "k1")
            row.prop(self, "k2")

    def execute(self, context):
        self.cam = rf_zenith_camera(context)
        clip = rf_video_background(self.cam).clip
        video = bpy.path.abspath(clip.filepath)
        if not os.path.isfile(__file__):
            self.report({'ERROR'}, "Install the addon from its file to use Refine Track (it does not work from the Text Editor)")
            return {'CANCELLED'}
        if not os.path.isfile(video):
            self.report({'ERROR'}, f"The video is missing: {video}")
            return {'CANCELLED'}
        rf_restore(self.cam)                   # always start from the track as it was imported
        self.track = rf_read_track(self.cam, *clip.size)
        self.video_name = clip.name
        RefineJob.folder = tempfile.mkdtemp(prefix="zenith_refine_")
        RefineJob.progress, RefineJob.text, RefineJob.error = 0.0, "Starting", ""
        np.savez(os.path.join(RefineJob.folder, "track.npz"), frames=self.track[0] - clip.frame_start + 1,
                 R=self.track[1], P=self.track[2], lens=self.track[3])
        job = os.path.join(RefineJob.folder, "job.json")
        with open(job, "w", encoding="utf-8") as f:
            json.dump({"video": video, "frames": clip.frame_duration, "curvature": self.curvature, "known_k": [self.k1, self.k2]}, f)
        RefineJob.process = subprocess.Popen(
            [bpy.app.binary_path, "--background", "--factory-startup", "--python", os.path.abspath(__file__), "--", "--zenith-refine", job],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        self.reader = threading.Thread(target=RefineJob.read, args=(RefineJob.process, os.path.join(RefineJob.folder, "log.txt")), daemon=True)
        self.reader.start()
        if bpy.app.background:                 # scripts: wait for the result
            self.reader.join()
            return self.finish(context)
        self.timer = context.window_manager.event_timer_add(0.25, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        redraw_3d_views(context)
        if RefineJob.process is None:          # Cancel was pressed
            context.window_manager.event_timer_remove(self.timer)
            self.report({'INFO'}, "Refine Track cancelled; the track is as it was imported")
            return {'CANCELLED'}
        if self.reader.is_alive():
            return {'PASS_THROUGH'}
        context.window_manager.event_timer_remove(self.timer)
        return self.finish(context)

    def finish(self, context):
        try:
            path = os.path.join(RefineJob.folder, "result.npz")
            if not os.path.isfile(path):
                self.report({'ERROR'}, "Refine Track failed: " + (RefineJob.error or "the background Blender stopped early"))
                return {'CANCELLED'}
            with np.load(path) as data:
                result = {k: data[k] for k in data.files}
            before, after = float(result["before"][0]), float(result["after"][0])
            try:
                bg = rf_video_background(self.cam)
            except ReferenceError:
                bg = None
            if bg is None or bg.clip.name != self.video_name or "zenith_unrefined" in self.cam:
                self.report({'ERROR'}, "The track was changed or removed while it was being refined; nothing was applied")
                return {'CANCELLED'}
            if after > before * 0.95:
                self.report({'WARNING'}, f"The imported track already fits the video ({before:.2f} px); nothing was changed")
                return {'CANCELLED'}
            rf_apply(self.cam, self.track, result)
            context.scene.frame_set(context.scene.frame_current)
            k1, k2 = result["k"]
            curvature = f"curvature K1 {k1:.4f}, K2 {k2:.4f}" if k1 or k2 else "no lens curvature applied"
            focus = result["f"]
            self.report({'INFO'}, f"Track refined: typical error {before:.2f} -> {after:.2f} px, focus change "
                                  f"{(focus.max() / focus.min() - 1) * 100:.1f}%, {curvature}. Snap your objects again")
            return {'FINISHED'}
        finally:
            RefineJob.stop()
            redraw_3d_views(context)


class OBJECT_OT_refine_cancel(bpy.types.Operator):
    """Stop refining; the track stays as it was imported"""
    bl_idname = "object.zenith_refine_track_cancel"
    bl_label = "Cancel Refine Track"

    def execute(self, context):
        RefineJob.stop()
        redraw_3d_views(context)
        return {'FINISHED'}


class OBJECT_OT_refine_restore(bpy.types.Operator):
    """Go back to the track, the focus and the video exactly as they were imported"""
    bl_idname = "object.zenith_refine_track_restore"
    bl_label = "Restore Imported Track"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        cam = rf_zenith_camera(context)
        return RefineJob.process is None and cam is not None and "zenith_unrefined" in cam

    def execute(self, context):
        rf_restore(rf_zenith_camera(context))
        context.scene.frame_set(context.scene.frame_current)
        return {'FINISHED'}


def draw_refine(layout, context):
    if RefineJob.process is not None:
        row = layout.row(align=True)
        row.progress(factor=RefineJob.progress, text=f"{RefineJob.text} {RefineJob.progress * 100:.0f}%")
        row.operator("object.zenith_refine_track_cancel", text="", icon='X')
        return
    layout.operator("object.zenith_refine_track", text="Refine Track", icon='TRACKING_REFINE_FORWARDS')
    cam = rf_zenith_camera(context)
    if cam is not None and "zenith_unrefined" in cam:
        layout.operator("object.zenith_refine_track_restore", text="Restore Imported Track", icon='LOOP_BACK')


def can_snap(obj):
    """Meshes and Empties can be snapped, but not the tracking data: the reference objects and the tracking roots."""
    if obj.type not in {'MESH', 'EMPTY'} or obj.name.startswith(REF_PREFIX):
        return False
    return not any(c.type == 'CAMERA' or c.name.startswith(REF_PREFIX) for c in obj.children)


def snap_vertices(context, obj):
    """World-space points that rest on the surface: the mesh, for an Empty the meshes under it, or else its origin."""
    if obj.type == 'MESH':
        return world_vertices(context, obj)
    parts = [world_vertices(context, c) for c in obj.children_recursive if c.type == 'MESH']
    parts = [p for p in parts if p is not None]
    return np.vstack(parts) if parts else np.array([obj.matrix_world.translation])


class OBJECT_OT_zenith_snap_to_surface(bpy.types.Operator):
    """Rest the selected objects on the real surface under them, measured by the recording's AR point cloud.
    An object only stays locked to the plate if it sits at the real surface's depth"""
    bl_idname = "object.zenith_snap_to_surface"
    bl_label = "Snap to Surface"
    bl_options = {'REGISTER', 'UNDO'}

    margin: bpy.props.FloatProperty(
        name="Search margin", default=0.02, min=0.0, max=0.5, unit='LENGTH',
        description="Also use points this far outside the object's footprint")
    search_below: bpy.props.FloatProperty(
        name="Search below", default=0.15, min=0.01, max=2.0, unit='LENGTH',
        description="Look for the surface from this far below the object's bottom up to its top "
                    "(keeps walls, monitors and other things above the object out of the estimate)")
    height_percentile: bpy.props.FloatProperty(
        name="Surface percentile", default=80.0, min=0.0, max=100.0,
        description="Which height among the points under the object counts as the surface "
                    "(high = the top of whatever the object rests on)")

    @classmethod
    def poll(cls, context):
        if not any(can_snap(obj) for obj in context.selected_objects):
            cls.poll_message_set("Select a mesh or an Empty (not the camera or the tracking data)")
            return False
        return True

    def execute(self, context):
        pts = reference_cloud_points(context.scene)
        if pts is None:
            self.report({'ERROR'}, "No Zenith point cloud in the scene: import a recording made with the updated app")
            return {'CANCELLED'}
        moved, skipped = 0, []
        chosen = [obj for obj in context.selected_objects if can_snap(obj)]
        for obj in chosen:
            parent = obj.parent
            while parent is not None and parent not in chosen:
                parent = parent.parent
            if parent is not None:
                continue   # it moves along with its selected parent
            # Use the real (evaluated) vertices: the corners of a rotated object's bounding box hang below the
            # mesh, which would leave a tilted object floating above the surface after snapping.
            world = snap_vertices(context, obj)
            if world is None:
                skipped.append(obj.name)
                continue
            xs, ys = world[:, 0], world[:, 1]
            lowest = float(world[:, 2].min())
            highest = float(world[:, 2].max())
            if len(world) == 1:
                highest += self.search_below      # an Empty has no height: look the same distance above it
            in_band = (pts[:, 2] >= lowest - self.search_below) & (pts[:, 2] <= highest)
            sel = np.zeros(0)
            for grow in (1.0, 2.0, 4.0):
                m = self.margin * grow
                inside = in_band & (pts[:, 0] >= min(xs) - m) & (pts[:, 0] <= max(xs) + m) & \
                         (pts[:, 1] >= min(ys) - m) & (pts[:, 1] <= max(ys) + m)
                sel = pts[inside, 2]
                if len(sel) >= 5:
                    break
            if len(sel) < 3:
                skipped.append(obj.name)
                continue
            surface = float(np.percentile(sel, self.height_percentile))
            mw = obj.matrix_world.copy()
            mw.translation.z += surface - lowest
            obj.matrix_world = mw
            moved += 1
        if skipped:
            self.report({'WARNING'}, f"Snapped {moved}; no points under: {', '.join(skipped)} (move them over the cloud, or raise 'Search below')")
        else:
            self.report({'INFO'}, f"Snapped {moved} object(s) onto the recorded surface")
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
class VIEW3D_PT_udp_stream_panel(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Camera Tracking'
    bl_label = 'Stream Pose'

    def draw(self, context):
        layout = self.layout
        if OBJECT_OT_udp_camera_stream._is_running:
            layout.operator("object.udp_stream_stop", text="Stop Streaming", icon='OBJECT_DATAMODE')
            layout.label(text="Status: Live", icon='RECORD_ON')
        else:
            layout.operator("object.udp_camera_stream", text="Start Streaming", icon='PLAY')
            layout.label(text="Status: Offline", icon='INTERNET_OFFLINE')


class VIEW3D_PT_CTRK_panel(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Camera Tracking'
    bl_label = "Import Tracked Plate"

    def draw(self, context):
        layout = self.layout
        layout.label(text="Load recorded datasets:")
        layout.operator("object.import_ctrk", text="Import File", icon='FILE_ARCHIVE')
        draw_refine(layout, context)
        layout.operator("object.zenith_snap_to_surface", text="Snap Selected to Surface", icon='SNAP_FACE')
        cam = context.scene.camera
        if cam and cam.parent and cam.parent.type == 'EMPTY':
            layout.separator()
            layout.label(text="Place shot in scene:", icon='EMPTY_ARROWS')
            layout.label(text=f"move/rotate(Z)/scale '{cam.parent.name}'")


classes = (
    OBJECT_OT_udp_camera_stream,
    OBJECT_OT_udp_stream_stop,
    OBJECT_OT_import_ctrk,
    OBJECT_OT_refine_track,
    OBJECT_OT_refine_cancel,
    OBJECT_OT_refine_restore,
    OBJECT_OT_zenith_snap_to_surface,
    VIEW3D_PT_udp_stream_panel,
    VIEW3D_PT_CTRK_panel,
)


def register():
    atexit.register(RefineJob.stop)      # closing Blender also ends a refinement that is still running
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    OBJECT_OT_udp_camera_stream._is_running = False
    stop_event.set()
    RefineJob.stop()
    atexit.unregister(RefineJob.stop)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    if "--zenith-refine" in sys.argv:          # the background Blender started by Refine Track
        rf_worker(sys.argv[sys.argv.index("--zenith-refine") + 1])
    else:
        try:
            unregister()
        except Exception:
            pass
        register()
