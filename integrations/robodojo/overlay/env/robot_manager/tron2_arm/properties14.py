import csv
from pathlib import Path
import numpy as np


def checked(view, ids, names, enabled):
    with Path(__file__).with_name("parameters14.csv").open() as f:
        by_name = {r["name"]: r for r in csv.DictReader(f)}
    assert len(ids) == len(set(ids)) == len(by_name) == 14
    rows = [by_name[n] for n in names[:14]]
    fc = np.array([float(r["MJCF_frictionloss_Nm"]) for r in rows])
    fv = np.array([float(r["MJCF_damping_Nms_rad"]) for r in rows])
    armature = np.array([float(r["MJCF_armature_kgm2"]) for r in rows])
    desired = np.stack((fc, fc, fv), axis=1) * int(enabled)
    actual = view.get_dof_friction_properties()[0, ids].cpu().numpy().copy()
    np.testing.assert_allclose(actual, desired, atol=1e-7)
    np.testing.assert_allclose(view.get_dof_armatures()[0, ids].cpu().numpy(), armature, atol=1e-7)
    return actual
