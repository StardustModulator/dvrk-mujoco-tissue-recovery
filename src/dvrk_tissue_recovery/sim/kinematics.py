"""Tool-center FK and bounded Cartesian servos without moving the plant."""
from __future__ import annotations

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

# The assembled scene prepends one prescribed slide to the Classic joints.
# Actuator indices are unchanged. All these joints have one scalar DOF.
MOUNT = 0
ARM = slice(1, 7)
WRIST = 6
JAW_1, JAW_2 = 7, 8
DRIVEN = slice(1, 9)


def tool_pose(model: mj.MjModel, data: mj.MjData) -> np.ndarray:
    """Blade bisector at the center of the contact pads, in world coordinates."""
    wrist = model.jnt_bodyid[WRIST]
    pose = np.eye(4)
    pose[:3, :3] = data.xmat[wrist].reshape(3, 3)
    pose[:3, 3] = data.xpos[wrist] + .0069 * pose[:3, 1]
    return pose


class Kinematics:
    def __init__(self, model: mj.MjModel, data: mj.MjData):
        self.model, self.data = model, data
        self._scratch = mj.MjData(model)
        self._jac = np.empty((6, model.nv))

    def jacobian(self, data: mj.MjData, pose: np.ndarray) -> np.ndarray:
        mj.mj_jac(self.model, data, self._jac[:3], self._jac[3:],
                  pose[:3, 3].copy(), self.model.jnt_bodyid[WRIST])
        return self._jac[:, ARM]

    def forward(self, jp: np.ndarray) -> np.ndarray:
        d = self._scratch
        d.qpos[MOUNT] = self.data.qpos[MOUNT]
        d.qpos[ARM] = jp
        mj.mj_kinematics(self.model, d)
        return tool_pose(self.model, d)

    def inverse(self, goal: np.ndarray, jp: np.ndarray) -> np.ndarray:
        """Iterate from the last commanded branch, respecting physical stops."""
        for _ in range(30):
            pose = self.forward(jp)
            rotation = Rotation.from_matrix(goal[:3, :3] @ pose[:3, :3].T)
            error = np.concatenate((goal[:3, 3] - pose[:3, 3], rotation.as_rotvec()))
            if np.linalg.norm(error) < 1e-10:
                break
            mj.mj_comPos(self.model, self._scratch)
            jac = self.jacobian(self._scratch, pose)
            dq = np.linalg.lstsq(jac, error, rcond=1e-5)[0]
            jp = np.clip(jp + dq, *self.model.jnt_range[ARM].T)
        return jp
