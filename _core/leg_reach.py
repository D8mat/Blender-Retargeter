"""Root travel, floor clearance, and frame-local leg reach."""

import math

import numpy as np

from .pose import UP, Pose, bone_frame, reach_interval, rotation_fraction, smoothstep, swing, unit
from .reach_geometry import projected, rest_bend


from .limb_reach import hinge_rotation, relax_limb
from .floor_reach import place_floor


def knee_cue(upper, axis, hinge, thigh_length, requested_height):
    """Use the posed hinge for new bend when the incoming plane is weak."""
    observed = projected(upper, axis)
    magnitude = float(np.linalg.norm(observed))
    reference = np.cross(hinge, axis)
    # Reliability is an angle, so geometrically identical rigs agree at all scales.
    weight = smoothstep((magnitude/thigh_length-.035)/.17)
    extra = (1.-weight)*max(0., requested_height-magnitude)
    return (observed+extra*reference)/max(magnitude+extra, 1e-9)


def place_leg(pose, skeleton, side, hinge, ankle_goal, ankle_rotation):
    upper, lower, ankle, toe, tip = skeleton.legs[side]
    p, g = pose.positions, pose.rotations
    a, b = skeleton.lengths[side]
    old_upper, old_lower = p[lower] - p[upper], p[ankle] - p[lower]
    desired = ankle_goal - p[upper]
    old_direction = unit(old_upper + old_lower, unit(old_upper, -UP))
    radius = float(np.linalg.norm(desired))
    direction = unit(desired, old_direction)
    # Aim has no unique direction near the hip or across an opposing axis.
    # Keep a stable portion of the incoming aim when the new direction is ill-defined.
    aim_weight = smoothstep(radius / (.02*(a+b))) * smoothstep((1.+direction@old_direction)/.12)
    direction = unit(old_direction+aim_weight*(direction-old_direction), old_direction)
    low, high = reach_interval(a, b)
    distance = min(max(radius, low), high)
    aim = swing(old_direction, direction)
    along = (a*a - b*b + distance*distance) / (2*distance)
    requested_height = math.sqrt(max(0., a*a - along*along))
    cue = knee_cue(old_upper, old_direction, g[upper]@hinge, a, requested_height)
    cue_length = float(np.linalg.norm(cue))
    # Two opposed cues can cancel. In that neighbourhood, ask for less bend
    # rather than normalizing an unstable direction to full amplitude.
    fit = smoothstep(cue_length/.55)
    distance = (a+b) + fit*fit*(distance-(a+b))
    along = (a*a - b*b + distance*distance) / (2*distance)
    height = math.sqrt(max(0., a*a - along*along))
    pole = (height/max(cue_length, 1e-9)) * (aim@cue)
    first = along*direction+pole
    second = distance*direction-first
    toe_local = g[ankle].T @ g[toe]
    tip_local = g[toe].T @ g[tip]
    g[upper] = swing(aim@old_upper, first) @ aim @ g[upper]
    g[lower] = swing(aim@old_lower, second) @ aim @ g[lower]
    g[ankle] = ankle_rotation
    p[lower], p[ankle] = p[upper] + first, p[upper] + first + second
    p[toe] = p[ankle] + g[ankle] @ skeleton.offsets[toe]
    g[toe] = g[ankle] @ toe_local
    p[tip] = p[toe] + g[toe] @ skeleton.offsets[tip]
    g[tip] = g[toe] @ tip_local


def travel_span(skeleton):
    hips, ankles = np.array(skeleton.legs)[:, (0, 2)].T
    hip_width = np.linalg.norm(skeleton.rest[hips[0]]-skeleton.rest[hips[1]])
    neutral_leg_span = np.linalg.norm(skeleton.rest[ankles]-skeleton.rest[hips], axis=1).mean()
    return float(neutral_leg_span + hip_width)


def positive_lift(depth, width):
    if width > 0. and -width < depth < width:
        return (depth + width)**2 / (4. * width)
    return max(0., depth)


def soften_extension(origin, ankle, fk_ankle, lengths, strength):
    """Leave room for FK knee flexion as an ankle goal approaches full extension."""
    vector = ankle - origin
    distance = float(np.linalg.norm(vector))
    a, b = lengths
    fk_radius = float(np.linalg.norm(fk_ankle - origin))
    if distance <= fk_radius or distance <= 1e-9:
        return ankle
    fk_angle = math.acos(max(-1., min(1., (fk_radius**2 - a*a - b*b) / (2.*a*b))))
    limit = math.sqrt(a*a + b*b + 2.*a*b*math.cos(fk_angle*strength))
    width = max(0., limit - fk_radius) * strength
    if distance <= limit - width:
        return ankle
    radius = limit - width * math.exp(-(distance - limit + width) / width) if width > 1e-9 else limit
    if radius <= 0.:
        return origin.copy()
    # Project onto the softened reach sphere with a continuous directional
    # metric. Upright goals resist horizontal movement; horizontal goals use
    # radial correction. Unlike a height-only solution, this has no tangent
    # feasibility boundary or direction-switching angle.
    horizontal = float(vector[0]**2 + vector[2]**2)
    mobility = horizontal / (distance*distance)

    def squared_error(multiplier):
        return (horizontal/(1. + multiplier*mobility)**2 +
                vector[1]**2/(1. + multiplier)**2 - radius*radius)

    low, high = 0., max(1., distance/radius - 1.)
    while squared_error(high) > 0.:
        high *= 2.
    for _ in range(40):
        middle = .5*(low+high)
        if squared_error(middle) > 0.:
            low = middle
        else:
            high = middle
    multiplier = .5*(low+high)
    corrected = vector.copy()
    corrected[::2] /= 1. + multiplier*mobility
    corrected[1] /= 1. + multiplier
    return origin + corrected


class GuidedLegReach:
    def __init__(self, source, target, *, gain=None):
        self.target = target
        self.source = source
        self.source_hips = [leg[0] for leg in source.legs]
        self.source_ankles = [leg[2] for leg in source.legs]
        self.target_ankles = [leg[2] for leg in target.legs]
        self.hinges = []
        for leg in target.legs:
            hip, knee, ankle = leg[:3]
            line = unit(target.rest[ankle] - target.rest[hip], -UP)
            self.hinges.append(unit(np.cross(line, rest_bend(target, leg[:3], leg=True)), bone_frame(line)[:, 0]))
        feet = {joint for leg in target.legs for joint in leg[2:]}
        self.foot_children = []
        for joint, parent in enumerate(target.parents):
            if joint not in feet and parent in feet:
                self.foot_children.append((joint, parent))
                feet.add(joint)
        self.gain = gain if gain is not None else travel_span(target) / travel_span(source)
        self.src_root = source.rest[0]
        self.root_offset = target.rest[0] - self.gain * self.src_root

        src_hips = source.rest[[leg[0] for leg in source.legs]]
        dst_hips = target.rest[[leg[0] for leg in target.legs]]
        src_center, dst_center = src_hips.mean(axis=0), dst_hips.mean(axis=0)
        # Carry a portion of the differing pelvis-to-socket offset through hip pitch and roll.
        self.hip_pivot = .65 * (self.gain * (src_center-self.src_root) - (dst_center-target.rest[0]))
        width_offset = (dst_hips-dst_center)[:, 0] - self.gain * (src_hips-src_center)[:, 0]
        ankle_height = self.gain * np.asarray(source.soles)[..., 1].mean() - np.asarray(target.soles)[..., 1].mean()
        self.foot_offset = np.column_stack((width_offset, np.full(2, ankle_height), np.zeros(2)))
        self.leg_scale = np.sum(target.lengths, axis=1) / np.sum(source.lengths, axis=1)
        self.leg_span_offset = (target.rest[self.target_ankles] - dst_hips
                                - self.leg_scale[:, None] * (source.rest[self.source_ankles] - src_hips))

    def targets(self, source, planar_travel=None, *, hip_offset=0.):
        root = self.gain * source.positions[0] + self.root_offset
        root += source.rotations[0] @ self.hip_pivot - self.hip_pivot
        feet = self.gain * source.positions[self.source_ankles]
        feet += (source.rotations[self.source_ankles] @ self.foot_offset[..., None])[..., 0]
        if planar_travel is not None:
            displacement = (planar_travel-self.gain) * (source.positions[0, ::2]-self.src_root[::2])
            root[::2] += displacement
            feet[:, ::2] += displacement
        root[1] += hip_offset
        return root, feet

    def floor_goal(self, side, ankle, rotation, *, stiffness, markers, softness):
        if markers is None:
            markers = self.target.soles[side]
        points = markers @ rotation.T
        heights = ankle[1] + points[:, 1] - self.target.floor
        depth = -heights.min()
        if depth <= -softness:
            return ankle, rotation
        if stiffness >= 1.:
            return ankle + positive_lift(depth, softness) * UP, rotation

        # Pivot near the lower support point and roll only when the other point is also near the floor.
        weight = smoothstep(depth/(.015 + 3.*softness)) * (1.-smoothstep((heights.max()-.020)/.055))
        # A sole facing away from the floor has no meaningful flattening
        # direction; retain its FK rotation through inverted poses.
        weight *= (1.-stiffness)*smoothstep(float((rotation@UP)@UP))
        corrected = rotation_fraction(swing(rotation @ UP, UP), weight) @ rotation
        heel_weight = smoothstep(.5 + (heights[1]-heights[0])/.016)
        support = heel_weight*markers[0] + (1.-heel_weight)*markers[1]
        ankle = ankle + (rotation-corrected) @ support
        clearance = ankle[1] + (markers @ corrected.T)[:, 1].min() - self.target.floor
        return ankle + positive_lift(-clearance, softness) * UP, corrected

    def ankle_bend_goal(self, source, side, origin, position, knee_bend):
        if knee_bend > 0.:
            source_ankle, source_hip = self.source_ankles[side], self.source_hips[side]
            relative = source.positions[source_ankle] - source.positions[source_hip]
            local_goal = (origin + self.leg_scale[side]*relative +
                          source.rotations[source_hip] @ self.leg_span_offset[side])
            clearance = self.source.sole(source, side)[:, 1].min() - self.source.floor
            free = smoothstep((clearance - .015) / (.14 * sum(self.source.lengths[side])))
            position = position + knee_bend*free*(local_goal - position)
        return position

    def solve_ankle(self, source, pose, side, ankle, position, weight, rotation_weight, *,
                    floor_contact, foot_stiffness, markers, knee_extension, knee_bend):
        rotation = pose.rotations[ankle].copy()
        ankle_fk = pose.positions[ankle]
        hip, shin, *_ = self.target.legs[side]
        origin = pose.positions[hip]
        lengths = self.target.lengths[side]
        if weight > 0.:
            position = self.ankle_bend_goal(source, side, origin, position, knee_bend)
        if weight < 1.:
            position = ankle_fk + weight * (position - ankle_fk)
        if weight > 0. and knee_extension > 0.:
            position = soften_extension(origin, position, ankle_fk, lengths, knee_extension)
        if rotation_weight < 1. and np.linalg.norm(position - ankle_fk) > 1e-9:
            preview = Pose(pose.positions.copy(), pose.rotations.copy())
            place_leg(preview, self.target, side, self.hinges[side], position, rotation)
            inherited = preview.rotations[shin] @ pose.rotations[shin].T @ rotation
            rotation = rotation_fraction(rotation @ inherited.T, rotation_weight) @ inherited
        before_floor = rotation
        if floor_contact:
            position, rotation = self.floor_goal(side, position, rotation,
                                                 stiffness=foot_stiffness,
                                                 markers=markers,
                                                 softness=.020 * max(knee_extension, knee_bend) * sum(lengths))
        if weight == 0. and np.array_equal(rotation, before_floor) and np.linalg.norm(position - ankle_fk) <= 1e-9:
            return
        place_leg(pose, self.target, side, self.hinges[side], position, rotation)

    def solve(self, source, fk, *, floor_contact=False, planar_travel=None, hip_offset=0., foot_stiffness=0.,
              ankle_position_reach=(1., 1.), ankle_rotation_reach=(1., 1.), contact_soles=None,
              knee_extension=0., knee_bend=0.):
        root, goals = self.targets(source, planar_travel, hip_offset=hip_offset)
        pose = Pose(fk.positions + (root-fk.positions[0]), fk.rotations.copy())
        for side, ankle in enumerate(self.target_ankles):
            self.solve_ankle(
                source, pose, side, ankle, goals[side], ankle_position_reach[side],
                ankle_rotation_reach[side], floor_contact=floor_contact, foot_stiffness=foot_stiffness,
                markers=None if contact_soles is None else contact_soles[side],
                knee_extension=knee_extension, knee_bend=knee_bend)
        for joint, parent in self.foot_children:
            rotation = pose.rotations[parent] @ fk.rotations[parent].T
            pose.positions[joint] = pose.positions[parent] + rotation @ (fk.positions[joint]-fk.positions[parent])
            pose.rotations[joint] = rotation @ fk.rotations[joint]
        return pose


class StagedLegReach(GuidedLegReach):
    def place(self, pose, side, goal, weight, extension):
        if weight <= 0.:
            return
        hip, _, ankle = self.target.legs[side][:3]
        if extension > 0.:
            goal = soften_extension(pose.positions[hip], goal, pose.positions[ankle],
                                    self.target.lengths[side], extension)
        goal = pose.positions[ankle]+weight*(goal-pose.positions[ankle])
        relax_limb(pose, self.target.legs[side][:3], self.target.lengths[side],
                   self.hinges[side], goal, preserve_pose=True)

    def solve_ankle(self, source, pose, side, ankle, position, weight, rotation_weight, *,
                    floor_contact, foot_stiffness, markers, knee_extension, knee_bend):
        hip, knee, _, toe, tip = self.target.legs[side]
        p, g = pose.positions, pose.rotations
        original = g[ankle].copy()
        original_knee = g[knee].copy()
        toe_local, tip_local = original.T @ g[toe], g[toe].T @ g[tip]
        goal = self.ankle_bend_goal(source, side, p[hip], position, knee_bend)
        self.place(pose, side, goal, weight, knee_extension)
        inherited = g[knee] @ original_knee.T @ original
        rotation = original if rotation_weight == 1. else (
            rotation_fraction(original @ inherited.T, rotation_weight) @ inherited)
        if floor_contact:
            adjusted, rotation = self.floor_goal(
                side, p[ankle], rotation, stiffness=foot_stiffness,
                markers=markers, softness=.020*max(knee_extension, knee_bend)*sum(self.target.lengths[side]))
            place_floor(pose, self.target, side, self.hinges[side], adjusted)
        g[ankle] = rotation
        p[toe] = p[ankle] + rotation @ self.target.offsets[toe]
        g[toe] = rotation @ toe_local
        p[tip] = p[toe] + g[toe] @ self.target.offsets[tip]
        g[tip] = g[toe] @ tip_local
