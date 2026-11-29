"""Manage temporary FK switch drivers and restore the rig's original values."""

from . import arp_fk


SNAPSHOT = '_toyxyz_fk_switches'
TARGET = '_toyxyz_fk_rig'
VALUE_PATH = '["_toyxyz_fk_value"]'
PROPERTY = '_toyxyz_fk_property'


def switch_path(bone, property_name):
    return bone.path_from_id() + f'["{property_name}"]'


def preview_drivers(rig):
    if not rig.animation_data:
        return ()
    return tuple(curve for curve in rig.animation_data.drivers
                 if any(var.name == 'toyxyz_fk' and var.targets[0].data_path == VALUE_PATH
                        for var in curve.driver.variables))


def force_fk(rig, helper, controls):
    property_name = controls.SWITCH
    paths = {name: switch_path(rig.pose.bones[name], property_name) for name in controls.SWITCHES}
    drivers = rig.animation_data.drivers if rig.animation_data else ()
    if any(curve.data_path in paths.values() for curve in drivers):
        raise ValueError(f'{controls.LABEL} already has a switch driver. Remove it before connecting.')
    if SNAPSHOT not in helper:
        helper[SNAPSHOT] = {name: float(rig.pose.bones[name][property_name]) for name in paths}
        helper[PROPERTY] = property_name
        helper[TARGET] = rig
        helper['_toyxyz_fk_value'] = 1.
    for path in paths.values():
        driver = rig.driver_add(path).driver
        # The constant survives history restoration. The variable identifies the owner.
        driver.type = 'SCRIPTED'
        driver.expression = '1.0'
        variable = driver.variables.new()
        variable.name = 'toyxyz_fk'
        variable.type = 'SINGLE_PROP'
        variable.targets[0].id = helper
        variable.targets[0].data_path = VALUE_PATH
    rig.update_tag(refresh={'OBJECT'})


def release_fk(helper):
    rig = helper.get(TARGET)
    if rig is None or not rig.animation_data:
        return
    property_name = helper.get(PROPERTY, arp_fk.SWITCH)
    drivers = rig.animation_data.drivers
    for name, value in helper[SNAPSHOT].items():
        bone = rig.pose.bones.get(name)
        if bone is None:
            continue
        path = switch_path(bone, property_name)
        curve = drivers.find(path)
        if curve is not None and any(var.name == 'toyxyz_fk' and var.targets[0].id == helper
                                     for var in curve.driver.variables):
            rig.driver_remove(path)
            bone[property_name] = value
    rig.update_tag(refresh={'OBJECT'})
