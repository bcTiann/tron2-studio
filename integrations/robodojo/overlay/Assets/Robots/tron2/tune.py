def tune(stage):
    import math
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from pxr import UsdPhysics, PhysxSchema

    tree = ET.parse(
        Path(__file__).parent / "tron2a/DACH_TRON2A/urdf/robot_grasper.urdf"
    )
    for j in tree.iter("joint"):
        if j.get("type") == "fixed":
            continue
        n = j.get("name")
        p = stage.GetPrimAtPath("/TRON2/joints/" + n)
        assert p, n
        if j.find("mimic") is not None:
            limit = j.find("limit")
            scale = 180 / math.pi if j.get("type") == "revolute" else 1.0
            for bound in ["lower", "upper"]:
                p.GetAttribute("physics:" + bound + "Limit").Set(
                    float(limit.get(bound)) * scale
                )
            axis = "rot" + p.GetAttribute("physics:axis").Get()
            m = PhysxSchema.PhysxMimicJointAPI(p, axis)
            ref = j.find("mimic")
            m.CreateReferenceJointRel().SetTargets(
                ["/TRON2/joints/" + ref.get("joint")]
            )
            m.CreateReferenceJointAxisAttr().Set("rotX")
            # URDF linear followers use metres per radian, USD uses metres per degree.
            ratio = float(ref.get("multiplier"))
            m.CreateGearingAttr().Set(
                -math.radians(ratio) if j.get("type") == "prismatic" else -ratio
            )
            p.GetAttribute("physxMimicJoint:" + axis + ":naturalFrequency").Set(0.0)
            p.GetAttribute("physxMimicJoint:" + axis + ":dampingRatio").Set(1.0)
        else:
            d = UsdPhysics.DriveAPI(p, "angular")
            kp, kd = (
                (5000, 120)
                if n.startswith("proximal")
                else (2200, 48)
                if n.startswith("elbow")
                else (180, 6)
                if n.startswith("grasper")
                else (450, 12)
            )
            d.GetTypeAttr().Set("force")
            d.GetStiffnessAttr().Set(math.radians(kp))
            d.GetDampingAttr().Set(math.radians(kd))
    a = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath("/TRON2/root_joint"))
    a.CreateSolverPositionIterationCountAttr(32)
    a.CreateSolverVelocityIterationCountAttr(4)
    stage.GetRootLayer().Save()


def clean_visuals(dst, tree):
    # The importer creates dangling visual references for frames with no mesh.
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(dst.parent / "configuration/TRON2_base.usd"))
    for link in tree.iter("link"):
        if link.find("visual") is None:
            spec = layer.GetPrimAtPath("/TRON2/" + link.get("name") + "/visuals")
            if spec is not None:
                spec.referenceList.ClearEdits()
    layer.Save()
