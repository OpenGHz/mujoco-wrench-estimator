"""Self-contained demo of :class:`WrenchEstimator` in pure simulation.

No hardware and no external model files required: a small 6-DoF arm is defined
inline below. We pick a configuration and a *known* external wrench applied at
the end-effector, synthesize the joint torques a real robot would measure under
that load, and then check that the estimator recovers the wrench from those
torques alone.

Run:
    python examples/estimate_in_simulation.py
"""

import mujoco
import numpy as np

from wrench_estimator import WrenchEstimator

np.set_printoptions(precision=4, suppress=True, linewidth=120)

NDOF = 6
EE_BODY = "ee"

# A minimal serial 6-DoF arm. Alternating joint axes keep the end-effector
# Jacobian full-rank so the applied force is fully observable from joint torques.
ARM_XML = """
<mujoco model="demo_arm">
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link1" pos="0 0 0.1">
      <joint name="j1" type="hinge" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 0 0 0.2" size="0.04" mass="1"/>
      <body name="link2" pos="0 0 0.2">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.035" mass="0.9"/>
        <body name="link3" pos="0.2 0 0">
          <joint name="j3" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.03" mass="0.8"/>
          <body name="link4" pos="0.2 0 0">
            <joint name="j4" type="hinge" axis="1 0 0"/>
            <geom type="capsule" fromto="0 0 0 0.15 0 0" size="0.025" mass="0.6"/>
            <body name="link5" pos="0.15 0 0">
              <joint name="j5" type="hinge" axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 0.1 0 0" size="0.02" mass="0.4"/>
              <body name="link6" pos="0.1 0 0">
                <joint name="j6" type="hinge" axis="1 0 0"/>
                <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.018" mass="0.3"/>
                <body name="ee" pos="0.06 0 0">
                  <geom type="sphere" size="0.02" mass="0.1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="j1"/><motor joint="j2"/><motor joint="j3"/>
    <motor joint="j4"/><motor joint="j5"/><motor joint="j6"/>
  </actuator>
</mujoco>
"""


def main() -> None:
    model = mujoco.MjModel.from_xml_string(ARM_XML)
    estimator = WrenchEstimator(model, ndof=NDOF, ee_body_name=EE_BODY)

    # An arbitrary, non-singular arm configuration (held still, so dq = 0).
    q = np.array([0.3, -0.7, 0.9, 0.4, -0.5, 0.2])
    dq = np.zeros(NDOF)

    # Ground-truth external wrench [fx, fy, fz, tx, ty, tz] at the EE.
    wrench_true = np.array([5.0, -3.0, 12.0, 0.0, 0.0, 0.0])

    # --- Synthesize the torques a real robot would report under this load ---
    # tau_measured = tau_to_hold_pose (gravity/bias)  +  J^T @ wrench_external
    data = mujoco.MjData(model)
    data.qpos[:NDOF] = q
    data.qvel[:NDOF] = dq
    mujoco.mj_forward(model, data)
    # Inverse dynamics with qacc=0 == torque needed to hold the pose.
    data.qacc[:] = 0.0
    mujoco.mj_inverse(model, data)
    tau_model = data.qfrc_inverse[:NDOF].copy()

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY)
    mujoco.mj_jac(model, data, jacp, jacr, data.xpos[ee_id], ee_id)
    jac = np.vstack((jacp[:, :NDOF], jacr[:, :NDOF]))

    tau_measured = tau_model + jac.T @ wrench_true

    # --- Estimate the wrench back from the (synthetic) measured torques ---
    estimator.update_state(q, dq, tau_measured)
    wrench_est = estimator.get_ext_wrench()

    print("Ground-truth wrench:", wrench_true)
    print("Estimated wrench:   ", wrench_est)
    print("Max abs error:      ", np.max(np.abs(wrench_est - wrench_true)))

    assert np.allclose(wrench_est, wrench_true, atol=1e-6)
    print("\nOK: estimated wrench matches the applied wrench.")


if __name__ == "__main__":
    main()
