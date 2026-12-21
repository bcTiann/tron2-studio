"""LimX tron2-robot-description 6c01fc07eb0d004bc9c79a3466bb0542fbe0daf7."""

from pathlib import Path
import xml.etree.ElementTree as ET
import hashlib, os

root = Path(__file__).resolve().parent
src = root / "tron2a/DACH_TRON2A/urdf/robot_grasper.urdf"
tree = ET.parse(src)
tree.getroot().set("name", "TRON2")
hashes = {
    line.split()[1]: line.split()[0]
    for line in (root / "hashes").read_text().splitlines()
}
used = set()
for mesh in tree.iter("mesh"):
    rel = mesh.get("filename").removeprefix("package://robot_description/")
    raw = (root / rel).read_bytes()
    assert (
        hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        == hashes[rel]
    ), rel
    used.add(rel)
    mesh.set("filename", "../meshes/" + Path(rel).name)
print("Verified meshes:", len(used))
prepared = src.with_name("TRON2.urdf")
tree.write(prepared, encoding="utf-8", xml_declaration=True)
dst = root / "usd/TRON2.usd"
dst.parent.mkdir(exist_ok=True)
from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "active_gpu": int(os.environ.get("CUDA_VISIBLE_DEVICES", "0")),
        "multi_gpu": False,
    }
)
import omni.kit.commands as kit
from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.asset.importer.urdf")
from pxr import Usd

ok, c = kit.execute("URDFCreateImportConfig")
c.fix_base = True
c.merge_fixed_joints = False
c.import_inertia_tensor = True
c.self_collision = False
c.parse_mimic = True
c.make_default_prim = True
c.create_physics_scene = False
c.distance_scale = 1.0
ok, path = kit.execute(
    "URDFParseAndImportFile",
    urdf_path=str(prepared),
    import_config=c,
    dest_path=str(dst),
)
assert ok and dst.exists(), path
from tune import tune, clean_visuals

clean_visuals(dst, tree)
stage = Usd.Stage.Open(str(dst))
tune(stage)
print("CONVERTED", dst, flush=True)
app.close()
