"""TRON2 parallel grippers. 0 = closed, 1 = open.

2.8.7 DACH_TRON2A robot_grasper.urdf, crank limits and jaw follower.
Drive limits describe the full mechanism. Firmware may stop earlier.
"""

CLOSED_RAD = -0.09522
OPEN_RAD = 0.77302
GRIPPER_SCALE = (CLOSED_RAD, OPEN_RAD)
JAW_TRAVEL_M_PER_RAD = 0.048992


def drive_from_opening(opening):
    """Convert normalized openings to radians (scalar, NumPy or torch)."""
    return CLOSED_RAD + opening * (OPEN_RAD - CLOSED_RAD)


def opening_from_drive(radians):
    """Inverse calibration. Preserve measured excursions beyond the command range."""
    return (radians - CLOSED_RAD) / (OPEN_RAD - CLOSED_RAD)


def joint_names(side):
    return f"grasper_{side}_drive_Joint", f"grasper_{side}_crank_right_Joint"


class Tron2Grippers:
    """Bind once to an articulation. Last dimension is joint index, L before R.

    For Isaac Lab policies, write normalized actions (..., 2) into a full
    position target buffer. Pass side=0 or 1 for a single arm (...,).
    The passive crank follows 1:1. Do not drive the passive jaw sliders.
    """

    def __init__(self, names):
        pairs = [joint_names(s) for s in "LR"]
        self.drives = [names.index(drive) for drive, _ in pairs]
        self.cranks = [names.index(crank) for _, crank in pairs]

    def set_opening(self, target, opening, *, side=None):
        drive = drive_from_opening(opening)
        if side is None:
            target[..., self.drives] = drive
            target[..., self.cranks] = drive
        else:
            target[..., self.drives[side]] = drive
            target[..., self.cranks[side]] = drive

    def opening(self, positions):
        return opening_from_drive(positions[..., self.drives])
