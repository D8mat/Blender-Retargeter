"""Drive the standard Auto-Rig Pro humanoid through its FK controls."""

import re

from .naming import FINGERS


PARTS = {'Shoulder': 'c_shoulder', 'Arm': 'c_arm_fk', 'ForeArm': 'c_forearm_fk', 'Hand': 'c_hand_fk',
         'Leg': 'c_thigh_fk', 'Shin': 'c_leg_fk', 'Foot': 'c_foot_fk', 'ToeBase': 'c_toes_fk'}
BODY = {'Hips': 'c_root_master.x', 'Head': 'c_head.x'} | {
    side + role: f'{name}.{side[0].lower()}' for side in ('Left', 'Right') for role, name in PARTS.items()
}
SWITCHES = tuple(f'c_{part}_ik.{side}' for part in ('hand', 'foot') for side in ('l', 'r'))
SWITCH = 'ik_fk_switch'
LABEL = 'Auto-Rig Pro FK'


def layout(rig):
    if rig is None or not rig.data.get('has_match_to_rig'):
        return None
    bones = rig.pose.bones
    if 'c_traj' not in bones or any(name not in bones for role, name in BODY.items() if not role.endswith('ToeBase')):
        return None
    if any(name not in bones or SWITCH not in bones[name] for name in SWITCHES):
        return None
    spine = sorted(name for name in bones.keys() if re.fullmatch(r'c_spine_\d\d\.x', name))
    neck = sorted((name for name in bones.keys() if re.fullmatch(r'c_subneck_\d+\.x', name)),
                  key=lambda name: int(name.rsplit('_', 1)[1].split('.')[0]))
    if not spine or 'c_neck.x' not in bones:
        return None
    neck.append('c_neck.x')
    return {role: name if name in bones else '' for role, name in BODY.items()}, spine, neck


def finger_layout(rig):
    """Map only ARP's user-facing phalanx controls."""
    bones = rig.pose.bones
    result = {}
    for side in ('Left', 'Right'):
        suffix = side[0].lower()
        if f'hand.{suffix}' not in bones:
            continue
        for digit in FINGERS:
            for segment in range(1, 4):
                name = f'c_{digit.lower()}{segment}.{suffix}'
                if name in bones:
                    result[f'{side}{digit}{segment}'] = name
    return result
