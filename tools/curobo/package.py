"""Export the installed Tron2 GUI model and the same collision/seed code used on Mac."""

import argparse
import inspect
import shutil
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from tron2_pose_studio.gripper import allow_closed_pads
from tron2_pose_studio.reach import seeds, world
from tron2_pose_studio.reach.batch import settings
from tron2_pose_studio.reach.limits import CURRENT
from tron2_pose_studio.reach.seeds import Solver
from tron2_pose_studio.reach.world import Scene, Task


def arm(source, task, letter, out):
    model = ET.parse(source)
    link = letter + "_ee_link"
    chain = []
    while link != "base_Link":
        j = next(j for j in model.findall("joint") if j.find("child").get("link") == link)
        chain.insert(0, j)
        link = j.find("parent").get("link")
    root = ET.Element("robot", name="TRON2_" + task.side)
    ET.SubElement(root, "link", name=link)
    names = []
    for j in chain:
        if j.get("type") == "revolute":
            k = len(names)
            names.append(j.get("name"))
            for key, val in zip(["lower", "upper"], task.bounds[:, k]):
                j.find("limit").set(key, str(val))
        child = j.find("child").get("link")
        if j == chain[0]:
            x, y, z = map(float, j.find("axis").get("xyz").split())
            assert x == 0 and np.linalg.norm([y, z]) > 0.9999
            a = np.arctan2(z, y)
            assert np.max(np.abs(np.fromstring(j.find("origin").get("rpy"), sep=" "))) == 0
            j.find("origin").set("rpy", f"{a} 0 0")
            j.find("axis").set("xyz", "0 1 0")
            j.find("child").set("link", "pitch_local")
            ET.SubElement(root, "link", name="pitch_local")
            root.append(j)
            j = ET.fromstring(
                f'<joint name="restore_frame" type="fixed"><parent link="pitch_local"/><child link="{child}"/><origin xyz="0 0 0" rpy="{-a} 0 0"/></joint>'
            )
        root.append(j)
        ET.SubElement(root, "link", name=child)
    ET.indent(root)
    ET.ElementTree(root).write(out / (letter + ".urdf"))
    assert len(names) == 7
    s = Solver(task)
    mj.mj_saveModel(s.m, str(out / (letter + ".mjb")))
    w = s.world
    samples = np.vstack([task.start, np.random.default_rng(287).uniform(*task.bounds, size=(100, 7))])

    def pose(q):
        pos, r = w.fk(q)
        return np.r_[pos, Rotation.from_matrix(r).as_quat(scalar_first=True)]

    cfg = settings(task)["scene"]
    np.savez(
        out / (letter + ".npz"),
        axes=s.axes,
        first=s.ids[0],
        site=s.site.id,
        lo=s.lo,
        hi=s.hi,
        names=names,
        start=task.start,
        xml=cfg["xml_sha256"],
        urdf=cfg["urdf_sha256"],
        samples=samples,
        poses=np.array([pose(q) for q in samples]),
    )


def build(xml, assembly, oem, out):
    assert mj.__version__ == "3.5.0"
    out.mkdir(exist_ok=True)
    (out / "xml").mkdir(exist_ok=True)
    shutil.copy(xml, out / "xml/robot_grasper.xml")
    shutil.copytree(xml.parent.parent / "meshes", out / "meshes", dirs_exist_ok=True)
    task = Task(
        Scene(str(xml), str(assembly), (), table_enabled=False),
        limits=CURRENT,
        offset=0,
    )
    for side in ["left", "right"]:
        arm(oem, replace(task, side=side), side[0].upper(), out)
    src = Path(world.__file__).parent
    for f in ["scan_kernel.cc", "native.py", "obstacles.py"]:
        shutil.copy(src / f, out / f)
    body = """from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
"""
    for name in ("CAM_SIZE", "PLATE", "JAW_SIDE", "_JAW_TABLE", "_RIGID_TABLE"):
        body += name + "=" + repr(getattr(world, name)) + "\n"
    for obj in (allow_closed_pads, world.model, seeds.rotate, seeds.shoulders):
        body += inspect.getsource(obj) + "\n"
    body += "class Bank:\n" + inspect.getsource(Solver.bank) + inspect.getsource(Solver.seeds)
    (out / "shared.py").write_text(body)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["xml", "assembly", "oem", "out"]:
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
