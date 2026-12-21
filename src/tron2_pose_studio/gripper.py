"""Crank range in DACH_TRON2A robot_grasper.urdf and robot_grasper.xml."""

CRANK_LIMITS_RAD = (-0.09522, 0.77302)


def drive_from_opening(opening):
    """Map normalized feedback to the mechanical stroke, including travel below zero."""
    lower, upper = CRANK_LIMITS_RAD
    return lower + (upper - lower) * opening


def allow_closed_pads(spec):
    """Planning only. Fully closed pads of a single mechanism touch by design.

    The OEM STL surfaces overlap at the closed stop. Keep the complete pose
    for collisions with the desk, opposite gripper, arms and other bodies.
    """
    for side in "LR":
        spec.add_exclude(
            bodyname1=f"grasper_{side}_jaw_left_Link",
            bodyname2=f"grasper_{side}_jaw_right_Link",
        )
