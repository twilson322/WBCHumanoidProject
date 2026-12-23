"""Builds the walking plant from Apptronik's published Apollo model (Apache 2.0, MuJoCo Menagerie).

The published model drives every joint with a stiff position servo, whose derivative gain is stored
as joint damping. This version replaces the servos with torque motors that keep the published torque
limits, joint friction and rotor inertia, drops the visual meshes, lowers the floor friction from
2.0 to 0.8 and adds the sensors the controller reads.
"""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

FLOOR_FRICTION = 0.8
LEG_AND_WAIST_DAMPING = 2.0
ARM_AND_NECK_DAMPING = 0.5
SOLE_HALF_THICKNESS = 0.009

source = Path(sys.argv[1])
root = ET.parse(source / "apptronik_apollo.xml").getroot()

root.remove(root.find("asset"))
root.find("compiler").attrib.pop("meshdir")
root.find("compiler").attrib.pop("texturedir")
ET.dump(root.find("option"))
root.find("option").set("timestep", "0.0005")
for parent in root.iter():
    for child in list(parent):
        if child.tag == "geom" and child.get("mesh") or child.tag == "camera":
            parent.remove(child)

for joint in root.find("worldbody").iter("joint"):
    if joint.get("name") == "floating_base":
        continue
    heavy = any(part in joint.get("name") for part in ("hip", "knee", "ankle", "torso"))
    joint.set("damping", str(LEG_AND_WAIST_DAMPING if heavy else ARM_AND_NECK_DAMPING))

actuator = root.find("actuator")
for servo in list(actuator):
    actuator.remove(servo)
    ET.SubElement(
        actuator,
        "motor",
        name=servo.get("name"),
        joint=servo.get("joint"),
        ctrlrange=servo.get("forcerange"),
        ctrllimited="true",
    )

for body in root.find("worldbody").iter("body"):
    for side in "lr":
        if body.get("name") == f"{side}_foot_link":
            sole = next(g for g in body.iter("geom") if g.get("name") == f"collision_{side}_sole")
            ET.SubElement(body, "site", name=f"{side}_ankle", pos="0 0 0")
            sole.set("class", "collision")

world = root.find("worldbody")
ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05")
contact = ET.SubElement(root, "contact")
for side in "lr":
    ET.SubElement(
        contact,
        "pair",
        geom1=f"collision_{side}_sole",
        geom2="floor",
        condim="4",
        solref="0.008 1",
        friction=f"{FLOOR_FRICTION} {FLOOR_FRICTION} 0.01 0.0001 0.0001",
    )
ET.SubElement(
    contact,
    "pair",
    geom1="collision_capsule_body_l_thigh",
    geom2="collision_capsule_body_r_thigh",
    condim="1",
)
ET.SubElement(
    contact,
    "pair",
    geom1="collision_capsule_body_l_shin",
    geom2="collision_capsule_body_r_shin",
    condim="1",
)
for part in ("collision_cylinder_torso", "collision_capsule_body_pelvis"):
    ET.SubElement(contact, "pair", geom1=part, geom2="floor", condim="3")

sensor = root.find("sensor")
for item in list(sensor):
    sensor.remove(item)
ET.SubElement(sensor, "gyro", name="imu_gyro", site="imu")
ET.SubElement(sensor, "accelerometer", name="imu_accel", site="imu")
for side in "lr":
    ET.SubElement(sensor, "force", name=f"{side}_foot_force", site=f"{side}_ankle")
    ET.SubElement(sensor, "torque", name=f"{side}_foot_torque", site=f"{side}_ankle")
root.remove(root.find("keyframe"))

ET.indent(root)
ET.ElementTree(root).write(Path(__file__).parent.parent / "model/apollo.xml")
