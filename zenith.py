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
    verts = [tuple(u2b_pos(p[0], p[1], p[2])) for p in cloud if len(p) < 4 or p[3] >= MIN_POINT_CONFIDENCE]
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
            slot = act.slots.new(id_type='OBJECT', name=obj.name)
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

        locs, quats, keys = [], [], []
        prev = None
        for sf, fr in pairs:
            q = u2b_camera_quat(fr["rotX"], fr["rotY"], fr["rotZ"], fr["rotW"])
            if prev is not None:
                q.make_compatible(prev)        # no sign flips -> clean interpolation / motion blur
            prev = q
            keys.append(float(sf))
            locs.append(u2b_pos(fr["posX"], fr["posY"], fr["posZ"]))
            quats.append(q)

        cam.rotation_mode = 'QUATERNION'
        if cam.animation_data:
            cam.animation_data.action = None
        write_keys(cam, keys, locs, quats)

        refs = build_reference(root, raw)
        scene.frame_start = 1
        scene.frame_end = int(last)
        scene.frame_set(1)

        self.report({'INFO'}, f"Imported {len(keys)} poses ({intr_msg}); {refs} reference object(s) under '{root.name}'")
        return {'FINISHED'}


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
        return context.selected_objects

    def execute(self, context):
        import numpy as np
        pts = reference_cloud_points(context.scene)
        if pts is None:
            self.report({'ERROR'}, "No Zenith point cloud in the scene: import a recording made with the updated app")
            return {'CANCELLED'}
        moved, skipped = 0, []
        for obj in context.selected_objects:
            if obj.name.startswith(REF_PREFIX) or obj.type == 'CAMERA' or (obj.type == 'EMPTY' and obj.children):
                continue   # reference data, cameras and tracking roots are never moved
            # Use the real (evaluated) vertices: the corners of a rotated object's bounding box hang below the
            # mesh, which would leave a tilted object floating above the surface after snapping.
            world = world_vertices(context, obj)
            if world is None:
                skipped.append(obj.name)
                continue
            xs, ys = world[:, 0], world[:, 1]
            lowest = float(world[:, 2].min())
            highest = float(world[:, 2].max())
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
    OBJECT_OT_zenith_snap_to_surface,
    VIEW3D_PT_udp_stream_panel,
    VIEW3D_PT_CTRK_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    OBJECT_OT_udp_camera_stream._is_running = False
    stop_event.set()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    try:
        unregister()
    except Exception:
        pass
    register()
