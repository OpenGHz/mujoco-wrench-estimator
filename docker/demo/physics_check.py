"""Independent physics check of WrenchEstimator (replication demo).

The upstream example synthesizes the "measured" torques with the same formula the
estimator inverts. Here the torques come from a MuJoCo simulation instead: a 6-DoF
arm under a joint-space PD + gravity-compensation controller is let to settle while
an external load acts on its end-effector, and the actuator torques at rest are
fed to the estimator together with q and dq.

Cases:
  1. constant external wrench (xfrc_applied) on the end-effector body;
  2. the end-effector pushed against a rigid wall (contact force from the solver);
  3. case 1 with Gaussian torque noise, single sample vs. a 100-sample average;
  4. (informational) the arm moving with no load: error caused by qacc != 0.

Sign convention of the estimator: tau_measured = tau_model + J^T w, so w is the
wrench the arm exerts on the environment, i.e. minus the wrench acting on the arm.

Exit status 0 when cases 1-3 are within tolerance, 1 otherwise.
"""

import sys

import mujoco
import numpy as np

from wrench_estimator import WrenchEstimator

np.set_printoptions(precision=4, suppress=True, linewidth=120)

NDOF = 6
EE_BODY = "ee"

# Same arm as examples/estimate_in_simulation.py, plus joint damping and rotor
# armature (for a stable, settling simulation),
# collisions only between the end-effector sphere and an optional wall.
ARM_XML = """
<mujoco model="check_arm">
  <option gravity="0 0 -9.81" timestep="0.001" integrator="implicitfast"/>
  <default>
    <joint damping="1" armature="0.05"/>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    {wall}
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
                  <geom name="ee_geom" type="sphere" size="0.02" mass="0.1"
                        contype="1" conaffinity="1"/>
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

Q0 = np.array([0.3, -0.7, 0.9, 0.4, -0.5, 0.2])
KP = np.array([400.0, 400.0, 300.0, 100.0, 100.0, 50.0])
KD = np.array([20.0, 20.0, 15.0, 5.0, 5.0, 2.5])  # on top of joint damping


def pd_gravity(model, data, q_des):
    """Joint PD around q_des plus bias (gravity/Coriolis) compensation."""
    del model
    q = data.qpos[:NDOF]
    dq = data.qvel[:NDOF]
    data.ctrl[:] = KP * (q_des - q) - KD * dq + data.qfrc_bias[:NDOF]


def settle(model, data, q_des, seconds=4.0):
    data.qpos[:NDOF] = Q0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    for _ in range(int(seconds / model.opt.timestep)):
        pd_gravity(model, data, q_des)
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    # Measured joint torque = torque delivered by the actuators.
    return data.qfrc_actuator[:NDOF].copy()


def ee_pos(model, q):
    data = mujoco.MjData(model)
    data.qpos[:NDOF] = q
    mujoco.mj_kinematics(model, data)
    return data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY)].copy()


def estimate(model, data, tau, est_model=None):
    """Run the estimator on the state of data; est_model is the arm-only model."""
    est = WrenchEstimator(est_model or model, ndof=NDOF, ee_body_name=EE_BODY)
    est.update_state(data.qpos[:NDOF], data.qvel[:NDOF], tau)
    return est.get_ext_wrench()


def report(name, w_true, w_est, tol_f, tol_t):
    ef = np.max(np.abs(w_est[:3] - w_true[:3]))
    et = np.max(np.abs(w_est[3:] - w_true[3:]))
    ok = ef <= tol_f and et <= tol_t
    print(f"[{name}] reference wrench (arm on env): {w_true}")
    print(f"[{name}] estimated wrench             : {w_est}")
    print(f"[{name}] max |err| force {ef:.2e} N (tol {tol_f}), torque {et:.2e} Nm "
          f"(tol {tol_t}) -> {'OK' if ok else 'FAIL'}")
    return ok


def case_applied(rng):
    model = mujoco.MjModel.from_xml_string(ARM_XML.format(wall=""))
    data = mujoco.MjData(model)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY)
    w_on_arm = np.array([4.0, -6.0, 9.0, 0.3, -0.2, 0.5])
    data.xfrc_applied[ee_id] = w_on_arm  # applied at the ee CoM == ee origin here
    tau = settle(model, data, Q0)
    print(f"[applied] residual |dq| after settling: {np.linalg.norm(data.qvel):.1e}")
    ok = report("applied", -w_on_arm, estimate(model, data, tau), 1e-3, 1e-4)

    noise = 0.05  # Nm, std of torque noise
    single = estimate(model, data, tau + rng.normal(0, noise, NDOF))
    avg = np.mean([estimate(model, data, tau + rng.normal(0, noise, NDOF))
                   for _ in range(100)], axis=0)
    e1 = np.max(np.abs(single + w_on_arm))
    e100 = np.max(np.abs(avg + w_on_arm))
    ok_noise = e100 < e1 and e100 < 0.3
    print(f"[noise] torque noise std {noise} Nm: max |err| single {e1:.3f}, "
          f"100-sample mean {e100:.3f} -> {'OK' if ok_noise else 'FAIL'}")
    return ok and ok_noise


def contact_wrench_on_ee(model, data):
    """Sum of contact wrenches acting on the ee geom, about the ee body origin."""
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ee_geom")
    w = np.zeros(6)
    f6 = np.zeros(6)
    for i in range(data.ncon):
        con = data.contact[i]
        if gid not in (con.geom1, con.geom2):
            continue
        mujoco.mj_contactForce(model, data, i, f6)
        frame = con.frame.reshape(3, 3)
        f = frame.T @ f6[:3]  # force of geom1 on geom2, world frame
        tq = frame.T @ f6[3:]
        if con.geom1 == gid:
            f, tq = -f, -tq
        w[:3] += f
        w[3:] += tq + np.cross(con.pos - data.xpos[ee_id], f)
    return w, data.ncon


def case_wall():
    # The estimator gets the arm-only model, as on a real robot: if the wall were in
    # its model, mj_inverse would attribute the contact force to tau_model.
    arm_model = mujoco.MjModel.from_xml_string(ARM_XML.format(wall=""))
    p0 = ee_pos(arm_model, Q0)
    # Wall face 5 mm in front of the sphere (+x), target 1.5 cm behind the face.
    face = p0[0] + 0.02 + 0.005
    wall = (f'<geom name="wall" type="box" size="0.01 0.3 0.3" '
            f'pos="{face + 0.01} {p0[1]} {p0[2]}" contype="1" conaffinity="1"/>')
    model = mujoco.MjModel.from_xml_string(ARM_XML.format(wall=wall))
    data = mujoco.MjData(model)
    data.qpos[:NDOF] = Q0
    mujoco.mj_forward(model, data)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY)
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, None, ee_id)
    q_des = Q0 + np.linalg.pinv(jacp) @ np.array([0.02, 0.0, 0.0])
    tau = settle(model, data, q_des)
    w_on_arm, ncon = contact_wrench_on_ee(model, data)
    print(f"[wall] contacts {ncon}, contact force on ee {w_on_arm[:3]} N")
    if ncon == 0 or abs(w_on_arm[0]) < 1.0:
        print("[wall] FAIL: no significant contact")
        return False
    ok = report("wall", -w_on_arm, estimate(model, data, tau, arm_model), 1e-2, 1e-3)
    naive = estimate(model, data, tau)
    print(f"[wall] (informational) estimator given the model WITH the wall: {naive}")
    return ok


def case_moving():
    model = mujoco.MjModel.from_xml_string(ARM_XML.format(wall=""))
    data = mujoco.MjData(model)
    data.qpos[:NDOF] = Q0
    worst = 0.0
    for k in range(2000):
        t = k * model.opt.timestep
        q_des = Q0 + 0.3 * np.sin(2 * np.pi * 1.0 * t)
        pd_gravity(model, data, q_des)
        mujoco.mj_step(model, data)
        if k % 100 == 99:
            mujoco.mj_forward(model, data)
            w = estimate(model, data, data.qfrc_actuator[:NDOF].copy())
            worst = max(worst, np.max(np.abs(w[:3])))
    print(f"[moving] no load, 1 Hz 0.3 rad sinusoid: max spurious force "
          f"{worst:.2f} N (informational: the estimator assumes qacc = 0)")


def main():
    rng = np.random.default_rng(0)
    print(f"[physics] mujoco {mujoco.__version__}")
    results = [case_applied(rng), case_wall()]
    case_moving()
    ok = all(results)
    print(f"[physics] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
