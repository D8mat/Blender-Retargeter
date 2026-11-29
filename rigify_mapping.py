"""Bone layouts of the standard generated Rigify Human and Basic Human rigs."""

from .naming import FINGERS


LABEL = 'Rigify FK'
SWITCH = 'IK_FK'
SWITCHES = tuple(f'{part}_parent.{side}' for part in ('upper_arm', 'thigh') for side in ('L', 'R'))
PARTS = dict(zip(
    ('Shoulder', 'Arm', 'ForeArm', 'Hand', 'Leg', 'Shin', 'Foot', 'ToeBase'),
    ('shoulder', 'upper_arm', 'forearm', 'hand', 'thigh', 'shin', 'foot', 'toe'),
))
AXIAL = ('spine', *(f'spine.{index:03d}' for index in range(1, 7)))


def layout(rig, *, target=False):
    if rig is None or not rig.data.get('rig_id'):
        return None
    bones = rig.pose.bones
    if any(name not in bones or SWITCH not in bones[name] for name in SWITCHES):
        return None
    if not all(f'DEF-{name}' in bones for name in AXIAL):
        return None
    if target:
        body = {'Hips': 'torso', 'Head': 'head'}
        spine, neck = ([f'tweak_{name}' for name in AXIAL[1:4]], [f'tweak_{name}' for name in AXIAL[4:6]])
    else:
        body = {'Hips': 'DEF-spine', 'Head': 'DEF-spine.006'}
        spine, neck = ([f'DEF-{name}' for name in AXIAL[1:4]], [f'DEF-{name}' for name in AXIAL[4:6]])
    for side in ('Left', 'Right'):
        suffix = side[0]
        for role, part in PARTS.items():
            if target:
                stem = part if role == 'Shoulder' else f'{part}_fk'
            else:
                stem = f'DEF-{part}'
            body[side + role] = f'{stem}.{suffix}'
    if all(name in bones for name in (*body.values(), *spine, *neck)):
        return body, spine, neck
    return None


def finger_layout(rig, *, target=False):
    bones = rig.pose.bones
    result = {}
    for side in ('Left', 'Right'):
        for digit in FINGERS:
            stem = 'thumb' if digit == 'Thumb' else f'f_{digit.lower()}'
            for segment in range(1, 4):
                name = f'{stem}.{segment:02d}.{side[0]}'
                if not target:
                    name = f'DEF-{name}'
                if name in bones:
                    result[f'{side}{digit}{segment}'] = name
    return result
