bl_info = {
    "name": "Smart Camera Tracker",
    "author": "Claude",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "3D Viewport > Sidebar (N) > Cam Track",
    "description": "Pick any target and get tracking cameras (front, back, side, wheel, POV, "
                   "tripod, orbit), bake to keyframes with smoothing, multi-camera auto-cut, shake",
    "category": "Camera",
}

import math
import random

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup, UIList
from mathutils import Euler, Matrix, Quaternion, Vector

UP = Vector((0.0, 0.0, 1.0))
AXES = {
    "POS_Y": Vector((0.0, 1.0, 0.0)),
    "NEG_Y": Vector((0.0, -1.0, 0.0)),
    "POS_X": Vector((1.0, 0.0, 0.0)),
    "NEG_X": Vector((-1.0, 0.0, 0.0)),
}
POV_ANGLES = {"DRIVER_POV", "WHEEL_POV", "REAR_POV"}
WHEEL_ANGLES = {"WHEEL_SIDE", "WHEEL_POV"}
CUT_PREFIX = "CTRK_Cut_"


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def get_fcurves(obj):
    """All F-curves of an object. Works with legacy and layered (4.4+/5.0) actions."""
    ad = obj.animation_data
    if not ad or not ad.action:
        return []
    act = ad.action
    if hasattr(act, "fcurves"):
        return list(act.fcurves)
    curves = []
    slot = getattr(ad, "action_slot", None)
    for layer in act.layers:
        for strip in layer.strips:
            try:
                bag = strip.channelbag(slot)
            except Exception:
                bag = None
            if bag:
                curves.extend(bag.fcurves)
    return curves


def rig_collection(scene):
    name = "Camera Tracker Rigs"
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    if name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def active_rig(s):
    if 0 <= s.rig_index < len(s.rigs):
        return s.rigs[s.rig_index]
    return None


def frame_range(scene, s):
    if s.use_scene_range:
        return scene.frame_start, scene.frame_end
    return s.bake_start, s.bake_end


def world_mat(context, obj, bone=""):
    """World matrix of an object (or of one of its pose bones) at the current frame."""
    dg = context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    mw = ev.matrix_world.copy()
    if bone and obj.type == "ARMATURE" and ev.pose:
        pb = ev.pose.bones.get(bone)
        if pb:
            mw = mw @ pb.matrix
    return mw


def effective_follow_rot(s):
    # A wheel spins, so the camera must never inherit its rotation.
    if s.angle in WHEEL_ANGLES:
        return "NONE"
    return s.follow_rot


def resolve_dist(s):
    d, h = s.distance, s.height
    if s.auto_distance and s.target:
        dims = s.target.dimensions
        m = max(dims.x, dims.y, dims.z)
        if m > 1e-4:
            d = m * 2.2
            h = max(dims.z * 0.9, m * 0.3)
    return d, h


def shot_offset(s, angle, d, h):
    """Return (offset in mount space, forward direction for POV shots or None)."""
    fwd = AXES[s.forward_axis].copy()
    right = fwd.cross(UP)
    up = UP.copy()
    pov = None
    if angle == "FRONT":
        off = fwd * d + up * h
    elif angle == "BACK":
        off = -fwd * d + up * h
    elif angle == "LEFT":
        off = -right * d + up * h
    elif angle == "RIGHT":
        off = right * d + up * h
    elif angle == "FRONT_34":
        off = (fwd + right).normalized() * d + up * h
    elif angle == "REAR_34":
        off = (-fwd + right).normalized() * d + up * h
    elif angle == "LOW_FRONT":
        off = fwd * d + up * 0.25
    elif angle == "TOP":
        off = up * (d * 1.2 + h) - fwd * d * 0.15
    elif angle == "WHEEL_SIDE":
        off = right * d * 0.35 + up * 0.25
    elif angle == "DRIVER_POV":
        off = up * h * 0.7 + fwd * d * 0.02
        pov = fwd
    elif angle == "WHEEL_POV":
        off = up * 0.15 + fwd * d * 0.05
        pov = fwd
    else:  # REAR_POV
        off = up * h * 0.5 - fwd * d * 0.05
        pov = -fwd
    return off, pov


def frame_rot(world, mode):
    if mode == "FULL":
        return world.to_quaternion().to_matrix()
    if mode == "YAW":
        return Euler((0.0, 0.0, world.to_quaternion().to_euler().z)).to_matrix()
    return Matrix.Identity(3)


def smooth_samples(locs, quats, r):
    n = len(locs)
    if r <= 0 or n < 3:
        return locs, quats
    for i in range(1, n):
        if quats[i].dot(quats[i - 1]) < 0.0:
            q = quats[i]
            quats[i] = Quaternion((-q.w, -q.x, -q.y, -q.z))
    out_l, out_q = [], []
    for i in range(n):
        lo, hi = max(0, i - r), min(n - 1, i + r)
        wsum = 0.0
        lacc = Vector((0.0, 0.0, 0.0))
        qa = [0.0, 0.0, 0.0, 0.0]
        for j in range(lo, hi + 1):
            w = float(r + 1 - abs(i - j))
            wsum += w
            lacc += locs[j] * w
            q = quats[j]
            qa[0] += q.w * w
            qa[1] += q.x * w
            qa[2] += q.y * w
            qa[3] += q.z * w
        out_l.append(lacc / wsum)
        q = Quaternion((qa[0] / wsum, qa[1] / wsum, qa[2] / wsum, qa[3] / wsum))
        q.normalize()
        out_q.append(q)
    return out_l, out_q


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

class CTRK_Rig(PropertyGroup):
    name: StringProperty()
    kind: StringProperty(default="Live")
    camera: PointerProperty(type=bpy.types.Object)
    mount: PointerProperty(type=bpy.types.Object)
    look: PointerProperty(type=bpy.types.Object)


class CTRK_Settings(PropertyGroup):
    target: PointerProperty(
        name="Target", type=bpy.types.Object,
        description="The object the camera looks at (car, character, ball...)")
    target_bone: StringProperty(name="Bone", description="Optional bone to look at (armatures)")
    mount_obj: PointerProperty(
        name="Mount On", type=bpy.types.Object,
        description="Optional: ride on this object instead (e.g. a wheel or the car body) "
                    "while still looking at the Target")
    mount_bone: StringProperty(name="Mount Bone", description="Optional bone to ride on")

    mode: EnumProperty(
        name="Mode",
        items=[
            ("ATTACH", "Attached (follows)", "Camera rides along with the object"),
            ("TRIPOD", "Tripod (static, turns)", "Camera stays in place and only rotates to follow"),
            ("ORBIT", "Orbit", "Camera circles around the moving object"),
        ],
        default="ATTACH")
    angle: EnumProperty(
        name="Angle",
        items=[
            ("FRONT", "Front", "In front of the object, looking back at it"),
            ("BACK", "Back / Chase", "Behind the object"),
            ("LEFT", "Left Side", "Left side of the object"),
            ("RIGHT", "Right Side", "Right side of the object"),
            ("FRONT_34", "Front 3/4", "Front corner view"),
            ("REAR_34", "Rear 3/4", "Rear corner view"),
            ("LOW_FRONT", "Low Angle Front", "Near the ground, looking up at it"),
            ("TOP", "Top / Drone", "High above, looking down"),
            ("WHEEL_SIDE", "Wheel Close-up", "Close side view. Set Target (or Mount On) to a wheel"),
            ("DRIVER_POV", "Driver / Hood POV", "Looks forward from the object (no tracking)"),
            ("WHEEL_POV", "Wheel POV (low)", "Low forward view from a wheel (no tracking)"),
            ("REAR_POV", "Rear POV", "Looks backward from the object (no tracking)"),
        ],
        default="BACK")
    forward_axis: EnumProperty(
        name="Forward Axis",
        description="Direction the object faces (its local axis when following rotation, "
                    "world axis for wheel shots / Location only)",
        items=[
            ("NEG_Y", "-Y", ""), ("POS_Y", "+Y", ""),
            ("POS_X", "+X", ""), ("NEG_X", "-X", ""),
        ],
        default="NEG_Y")
    follow_rot: EnumProperty(
        name="Follow Rotation",
        description="How much of the mount object's rotation the camera inherits",
        items=[
            ("YAW", "Heading only", "Turns with the object but ignores pitch/roll (smooth for cars)"),
            ("FULL", "Full", "Inherit all rotation (helicopters, spinning objects)"),
            ("NONE", "Location only", "Never rotate with the object"),
        ],
        default="YAW")

    auto_distance: BoolProperty(
        name="Auto Distance", default=True,
        description="Pick distance and height from the target's size")
    distance: FloatProperty(name="Distance", default=8.0, min=0.01, unit="LENGTH")
    height: FloatProperty(name="Height", default=2.0, unit="LENGTH")
    look_offset: FloatVectorProperty(
        name="Look-at Offset", size=3, default=(0.0, 0.0, 0.8), subtype="TRANSLATION",
        description="World-space offset from the target's origin to the point the camera aims at")
    lens: FloatProperty(name="Focal Length", default=35.0, min=1.0, max=500.0)
    focus_dof: BoolProperty(name="Focus on Target (DoF)", default=False)
    show_thirds: BoolProperty(name="Rule-of-Thirds Guide", default=True)
    orbit_turns: FloatProperty(name="Turns", default=1.0, description="Full circles over the frame range")
    orbit_ccw: BoolProperty(name="Counter-clockwise", default=True)

    use_scene_range: BoolProperty(name="Use Scene Frame Range", default=True)
    bake_start: IntProperty(name="Start", default=1)
    bake_end: IntProperty(name="End", default=250)
    bake_step: IntProperty(name="Key Every", default=1, min=1, max=50,
                           description="Insert a keyframe every N frames")
    smooth: IntProperty(name="Smoothing", default=6, min=0, max=100,
                        description="Smooth camera motion (frames of averaging, 0 = none)")
    activate_baked: BoolProperty(name="Make Baked Camera Active", default=True)

    cut_length: IntProperty(name="Cut Every", default=60, min=1,
                            description="Frames between camera switches")
    shake_amount: FloatProperty(name="Shake", default=0.5, min=0.0, max=5.0)
    shake_speed: FloatProperty(name="Shake Speed (frames)", default=18.0, min=1.0)

    rigs: CollectionProperty(type=CTRK_Rig)
    rig_index: IntProperty(default=0)


# ----------------------------------------------------------------------------
# Rig creation / baking
# ----------------------------------------------------------------------------

def make_rig(context, s):
    scene = context.scene
    target = s.target
    if target is None:
        return None, "Pick a Target object first"
    src = s.mount_obj or target
    mode = s.mode
    angle = s.angle
    notes = []
    if angle in POV_ANGLES and mode != "ATTACH":
        mode = "ATTACH"
        notes.append("POV shots always use Attached mode")
    follow = effective_follow_rot(s)
    if angle in WHEEL_ANGLES and s.follow_rot != "NONE":
        notes.append("Wheel shot: camera does not inherit the wheel's spin")
    if mode == "ORBIT":
        follow = "NONE"

    d, h = resolve_dist(s)
    offset, pov = shot_offset(s, angle, d, h)
    col = rig_collection(scene)
    label = s.bl_rna.properties["angle"].enum_items[angle].name

    # Camera
    cam_data = bpy.data.cameras.new("CT_" + label)
    cam_data.lens = s.lens
    cam_data.clip_end = max(cam_data.clip_end, 2000.0)
    cam_data.show_composition_thirds = s.show_thirds
    if s.focus_dof:
        cam_data.dof.use_dof = True
        cam_data.dof.focus_object = target
        if target.type == "ARMATURE" and s.target_bone:
            cam_data.dof.focus_subtarget = s.target_bone
    cam = bpy.data.objects.new("CT_" + label, cam_data)
    col.objects.link(cam)

    # Look-at empty (follows the target)
    look = bpy.data.objects.new("CT_Look_" + label, None)
    look.empty_display_type = "SPHERE"
    look.empty_display_size = 0.25
    col.objects.link(look)
    look.location = Vector(s.look_offset)
    c = look.constraints.new("COPY_LOCATION")
    c.target = target
    if target.type == "ARMATURE" and s.target_bone:
        c.subtarget = s.target_bone
    c.use_offset = True

    mount = None
    if mode in {"ATTACH", "ORBIT"}:
        mount = bpy.data.objects.new("CT_Mount_" + label, None)
        mount.empty_display_type = "ARROWS"
        mount.empty_display_size = 0.5
        col.objects.link(mount)
        c = mount.constraints.new("COPY_LOCATION")
        c.target = src
        if src.type == "ARMATURE" and s.mount_bone:
            c.subtarget = s.mount_bone
        if follow != "NONE":
            r = mount.constraints.new("COPY_ROTATION")
            r.target = src
            if src.type == "ARMATURE" and s.mount_bone:
                r.subtarget = s.mount_bone
            if follow == "YAW":
                r.use_x = False
                r.use_y = False
        cam.parent = mount
        cam.location = offset
        if mode == "ORBIT":
            f0, f1 = frame_range(scene, s)
            mount.rotation_mode = "XYZ"
            mount.rotation_euler = (0.0, 0.0, 0.0)
            mount.keyframe_insert("rotation_euler", frame=f0)
            sign = 1.0 if s.orbit_ccw else -1.0
            mount.rotation_euler = (0.0, 0.0, math.radians(360.0 * s.orbit_turns) * sign)
            mount.keyframe_insert("rotation_euler", frame=max(f1, f0 + 1))
            for fc in get_fcurves(mount):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
    else:  # TRIPOD
        base = world_mat(context, src, s.mount_bone)
        cam.location = base.translation + frame_rot(base, follow) @ offset

    if pov is not None:
        right = pov.cross(UP)
        cam.rotation_euler = Matrix((right, UP, -pov)).transposed().to_euler()
    else:
        t = cam.constraints.new("TRACK_TO")
        t.target = look
        t.track_axis = "TRACK_NEGATIVE_Z"
        t.up_axis = "UP_Y"
        t.use_target_z = True

    rig = s.rigs.add()
    rig.name = label + " (" + {"ATTACH": "attached", "TRIPOD": "tripod", "ORBIT": "orbit"}[mode] + ")"
    rig.kind = "Live"
    rig.camera, rig.mount, rig.look = cam, mount, look
    s.rig_index = len(s.rigs) - 1
    scene.camera = cam
    return rig, "; ".join(notes)


def bake_rig(context, s, rig):
    scene = context.scene
    cam = rig.camera
    f0, f1 = frame_range(scene, s)
    if f1 <= f0:
        raise ValueError("End frame must be after start frame")
    step = max(1, s.bake_step)
    frames = list(range(f0, f1 + 1, step))
    if frames[-1] != f1:
        frames.append(f1)

    orig_frame = scene.frame_current
    locs, quats = [], []
    wm = context.window_manager
    wm.progress_begin(0, len(frames))
    try:
        for i, f in enumerate(frames):
            scene.frame_set(f)
            dg = context.evaluated_depsgraph_get()
            loc, quat, _scale = cam.evaluated_get(dg).matrix_world.decompose()
            locs.append(loc.copy())
            quats.append(quat.copy())
            wm.progress_update(i)
    finally:
        wm.progress_end()
        scene.frame_set(orig_frame)

    locs, quats = smooth_samples(locs, quats, int(round(s.smooth / step)))

    new_data = cam.data.copy()
    new = bpy.data.objects.new(cam.name + "_Baked", new_data)
    rig_collection(scene).objects.link(new)
    new.rotation_mode = "XYZ"
    prev = None
    for f, loc, q in zip(frames, locs, quats):
        new.location = loc
        e = q.to_euler("XYZ", prev) if prev else q.to_euler("XYZ")
        new.rotation_euler = e
        prev = e
        new.keyframe_insert("location", frame=f)
        new.keyframe_insert("rotation_euler", frame=f)

    baked = s.rigs.add()
    baked.name = rig.name.split(" (")[0] + " (baked)"
    baked.kind = "Baked"
    baked.camera = new
    s.rig_index = len(s.rigs) - 1
    if s.activate_baked:
        scene.camera = new
    return new


# ----------------------------------------------------------------------------
# Operators
# ----------------------------------------------------------------------------

class CTRK_OT_pick_active(Operator):
    bl_idname = "ctrk.pick_active"
    bl_label = "Use Active Object"
    bl_description = "Use the active object"
    bl_options = {"REGISTER", "UNDO"}

    which: EnumProperty(items=[("TARGET", "Target", ""), ("MOUNT", "Mount", "")])

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type == "CAMERA":
            self.report({"WARNING"}, "Select the object you want to track (not a camera)")
            return {"CANCELLED"}
        s = context.scene.ctrk
        if self.which == "TARGET":
            s.target = obj
        else:
            s.mount_obj = obj
        return {"FINISHED"}


class CTRK_OT_detect_forward(Operator):
    bl_idname = "ctrk.detect_forward"
    bl_label = "Detect Forward Axis"
    bl_description = "Play the animation briefly and find which axis the object moves along"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        s = scene.ctrk
        src = s.mount_obj or s.target
        if src is None:
            self.report({"ERROR"}, "Pick a Target first")
            return {"CANCELLED"}
        bone = s.mount_bone if s.mount_obj else s.target_bone
        f0, f1 = frame_range(scene, s)
        span = max(1, f1 - f0)
        orig = scene.frame_current
        use_world = effective_follow_rot(s) == "NONE"
        result = None
        try:
            scene.frame_set(f0)
            m0 = world_mat(context, src, bone)
            p0 = m0.translation.copy()
            inv = m0.to_quaternion().to_matrix().inverted()
            for f in (f0 + max(1, span // 10), f0 + max(1, span // 3), f1):
                scene.frame_set(f)
                delta = world_mat(context, src, bone).translation - p0
                if delta.length > 0.01:
                    result = delta if use_world else inv @ delta
                    break
        finally:
            scene.frame_set(orig)
        if result is None:
            self.report({"WARNING"}, "The object doesn't move in this frame range")
            return {"CANCELLED"}
        if abs(result.x) > abs(result.y):
            s.forward_axis = "POS_X" if result.x > 0 else "NEG_X"
        else:
            s.forward_axis = "POS_Y" if result.y > 0 else "NEG_Y"
        self.report({"INFO"}, "Forward axis: " + s.forward_axis.replace("POS_", "+").replace("NEG_", "-"))
        return {"FINISHED"}


class CTRK_OT_create_rig(Operator):
    bl_idname = "ctrk.create_rig"
    bl_label = "Create Camera Rig"
    bl_description = "Create a live tracking camera for the chosen target and angle"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        rig, msg = make_rig(context, context.scene.ctrk)
        if rig is None:
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        if msg:
            self.report({"INFO"}, msg)
        return {"FINISHED"}


class CTRK_OT_one_click(Operator):
    bl_idname = "ctrk.one_click"
    bl_label = "Rig + Bake Keyframes"
    bl_description = "Create the camera rig and bake it to a keyframed camera in one click"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.ctrk
        rig, msg = make_rig(context, s)
        if rig is None:
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        try:
            bake_rig(context, s, rig)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, "Keyframed camera created. " + msg)
        return {"FINISHED"}


class CTRK_OT_bake(Operator):
    bl_idname = "ctrk.bake"
    bl_label = "Bake to Keyframes"
    bl_description = "Bake the selected live rig into a new camera with keyframes (with smoothing)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.ctrk
        rig = active_rig(s)
        if rig is None or rig.camera is None:
            self.report({"ERROR"}, "Select a rig in the list first")
            return {"CANCELLED"}
        if rig.kind == "Baked":
            self.report({"ERROR"}, "That camera is already baked. Select a live rig")
            return {"CANCELLED"}
        try:
            new = bake_rig(context, s, rig)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, "Baked to " + new.name)
        return {"FINISHED"}


class CTRK_OT_remove_rig(Operator):
    bl_idname = "ctrk.remove_rig"
    bl_label = "Delete Rig"
    bl_description = "Delete the selected rig and its helper objects"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.ctrk
        rig = active_rig(s)
        if rig is None:
            return {"CANCELLED"}
        for o in (rig.camera, rig.mount, rig.look):
            if o is None:
                continue
            data = o.data if o.type == "CAMERA" else None
            bpy.data.objects.remove(o, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.cameras.remove(data)
        s.rigs.remove(s.rig_index)
        s.rig_index = max(0, min(s.rig_index, len(s.rigs) - 1))
        return {"FINISHED"}


class CTRK_OT_look_through(Operator):
    bl_idname = "ctrk.look_through"
    bl_label = "Look Through"
    bl_description = "Make this the active camera and view through it"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.ctrk
        rig = active_rig(s)
        if rig is None or rig.camera is None:
            return {"CANCELLED"}
        context.scene.camera = rig.camera
        for o in context.selected_objects:
            o.select_set(False)
        rig.camera.select_set(True)
        context.view_layer.objects.active = rig.camera
        try:
            bpy.ops.view3d.view_camera()
        except RuntimeError:
            pass
        return {"FINISHED"}


class CTRK_OT_cut_here(Operator):
    bl_idname = "ctrk.cut_here"
    bl_label = "Cut to This Camera Here"
    bl_description = "Switch to the selected camera at the current frame (timeline marker)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        rig = active_rig(scene.ctrk)
        if rig is None or rig.camera is None:
            self.report({"ERROR"}, "Select a rig in the list first")
            return {"CANCELLED"}
        for m in [m for m in scene.timeline_markers
                  if m.frame == scene.frame_current and m.name.startswith(CUT_PREFIX)]:
            scene.timeline_markers.remove(m)
        m = scene.timeline_markers.new(CUT_PREFIX + rig.name, frame=scene.frame_current)
        m.camera = rig.camera
        scene.camera = rig.camera
        return {"FINISHED"}


class CTRK_OT_auto_cut(Operator):
    bl_idname = "ctrk.auto_cut"
    bl_label = "Auto-Cut All Cameras"
    bl_description = "Cycle through every rig/camera in the list over the frame range"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        s = scene.ctrk
        cams = [r for r in s.rigs if r.camera]
        if len(cams) < 2:
            self.report({"ERROR"}, "Create at least two cameras first")
            return {"CANCELLED"}
        for m in [m for m in scene.timeline_markers if m.name.startswith(CUT_PREFIX)]:
            scene.timeline_markers.remove(m)
        f0, f1 = frame_range(scene, s)
        f, i = f0, 0
        while f <= f1:
            r = cams[i % len(cams)]
            m = scene.timeline_markers.new(CUT_PREFIX + r.name, frame=f)
            m.camera = r.camera
            f += s.cut_length
            i += 1
        scene.camera = cams[0].camera
        self.report({"INFO"}, "Created %d cuts" % i)
        return {"FINISHED"}


class CTRK_OT_clear_cuts(Operator):
    bl_idname = "ctrk.clear_cuts"
    bl_label = "Clear Cuts"
    bl_description = "Remove all camera-cut markers made by this add-on"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sc = context.scene
        for m in [m for m in sc.timeline_markers if m.name.startswith(CUT_PREFIX)]:
            sc.timeline_markers.remove(m)
        return {"FINISHED"}


class CTRK_OT_shake(Operator):
    bl_idname = "ctrk.shake"
    bl_label = "Add Handheld Shake"
    bl_description = "Add noise to the selected camera's animation curves"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.ctrk
        rig = active_rig(s)
        if rig is None or rig.camera is None:
            self.report({"ERROR"}, "Select a rig in the list first")
            return {"CANCELLED"}
        cam = rig.camera
        if not get_fcurves(cam):
            cam.keyframe_insert("location", frame=context.scene.frame_current)
            cam.keyframe_insert("rotation_euler", frame=context.scene.frame_current)
        n = 0
        for fc in get_fcurves(cam):
            if fc.data_path not in {"location", "rotation_euler"}:
                continue
            m = fc.modifiers.new("NOISE")
            m.scale = s.shake_speed
            m.phase = random.random() * 100.0
            m.strength = (0.03 if fc.data_path == "location" else 0.01) * s.shake_amount
            n += 1
        if rig.kind == "Live":
            self.report({"INFO"}, "Live rigs only shake in position (Track To controls aim). "
                                  "Bake first for full shake.")
        elif n == 0:
            self.report({"WARNING"}, "No curves found to shake")
        return {"FINISHED"}


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------

class CTRK_UL_rigs(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        active = context.scene.camera is not None and context.scene.camera == item.camera
        row = layout.row(align=True)
        row.label(text=item.name, icon="VIEW_CAMERA" if active else "OUTLINER_OB_CAMERA")
        row.label(text=item.kind)


class CTRK_PT_main(Panel):
    bl_label = "Smart Camera Tracker"
    bl_idname = "CTRK_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cam Track"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.ctrk

        box = layout.box()
        box.label(text="1. What to track", icon="RESTRICT_SELECT_OFF")
        row = box.row(align=True)
        row.prop(s, "target", text="Target")
        op = row.operator("ctrk.pick_active", text="", icon="EYEDROPPER")
        op.which = "TARGET"
        if s.target and s.target.type == "ARMATURE":
            box.prop_search(s, "target_bone", s.target.data, "bones", text="Bone")
        row = box.row(align=True)
        row.prop(s, "mount_obj", text="Mount On")
        op = row.operator("ctrk.pick_active", text="", icon="EYEDROPPER")
        op.which = "MOUNT"
        if s.mount_obj and s.mount_obj.type == "ARMATURE":
            box.prop_search(s, "mount_bone", s.mount_obj.data, "bones", text="Mount Bone")

        box = layout.box()
        box.label(text="2. Shot", icon="VIEW_CAMERA")
        box.prop(s, "mode")
        box.prop(s, "angle")
        if s.angle in POV_ANGLES and s.mode != "ATTACH":
            box.label(text="POV shots use Attached mode", icon="INFO")
        if s.mode == "ORBIT":
            row = box.row(align=True)
            row.prop(s, "orbit_turns")
            row.prop(s, "orbit_ccw", text="CCW", toggle=True)
        row = box.row(align=True)
        row.prop(s, "forward_axis", text="Forward")
        row.operator("ctrk.detect_forward", text="Auto")
        if s.angle in WHEEL_ANGLES:
            box.label(text="Wheel shot: location only (no spin)", icon="INFO")
        else:
            box.prop(s, "follow_rot")
        box.prop(s, "auto_distance")
        if not s.auto_distance:
            box.prop(s, "distance")
            box.prop(s, "height")
        box.prop(s, "look_offset")
        box.prop(s, "lens")
        box.prop(s, "focus_dof")
        box.prop(s, "show_thirds")

        col = layout.column(align=True)
        col.scale_y = 1.3
        col.operator("ctrk.create_rig", icon="ADD")
        col.operator("ctrk.one_click", icon="REC")


class CTRK_PT_rigs(Panel):
    bl_label = "Cameras & Keyframes"
    bl_idname = "CTRK_PT_rigs"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cam Track"
    bl_parent_id = "CTRK_PT_main"

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.ctrk

        row = layout.row()
        row.template_list("CTRK_UL_rigs", "", s, "rigs", s, "rig_index", rows=3)
        col = row.column(align=True)
        col.operator("ctrk.look_through", text="", icon="VIEW_CAMERA")
        col.operator("ctrk.remove_rig", text="", icon="TRASH")

        box = layout.box()
        box.label(text="Bake settings", icon="KEYFRAME_HLT")
        box.prop(s, "use_scene_range")
        if not s.use_scene_range:
            row = box.row(align=True)
            row.prop(s, "bake_start")
            row.prop(s, "bake_end")
        box.prop(s, "bake_step")
        box.prop(s, "smooth")
        box.prop(s, "activate_baked")
        box.operator("ctrk.bake", icon="REC")


class CTRK_PT_cuts(Panel):
    bl_label = "Multi-Angle Cuts"
    bl_idname = "CTRK_PT_cuts"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cam Track"
    bl_parent_id = "CTRK_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.ctrk
        layout.operator("ctrk.cut_here", icon="MARKER_HLT")
        layout.prop(s, "cut_length")
        layout.operator("ctrk.auto_cut", icon="MARKER_HLT")
        layout.operator("ctrk.clear_cuts", icon="X")


class CTRK_PT_extras(Panel):
    bl_label = "Extras"
    bl_idname = "CTRK_PT_extras"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Cam Track"
    bl_parent_id = "CTRK_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        s = context.scene.ctrk
        layout.prop(s, "shake_amount")
        layout.prop(s, "shake_speed")
        layout.operator("ctrk.shake", icon="FORCE_TURBULENCE")


classes = (
    CTRK_Rig,
    CTRK_Settings,
    CTRK_OT_pick_active,
    CTRK_OT_detect_forward,
    CTRK_OT_create_rig,
    CTRK_OT_one_click,
    CTRK_OT_bake,
    CTRK_OT_remove_rig,
    CTRK_OT_look_through,
    CTRK_OT_cut_here,
    CTRK_OT_auto_cut,
    CTRK_OT_clear_cuts,
    CTRK_OT_shake,
    CTRK_UL_rigs,
    CTRK_PT_main,
    CTRK_PT_rigs,
    CTRK_PT_cuts,
    CTRK_PT_extras,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.ctrk = PointerProperty(type=CTRK_Settings)


def unregister():
    del bpy.types.Scene.ctrk
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
