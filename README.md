# mujoco-wrench-estimator

Estimate the external **wrench** (force + torque) acting on a robot arm's
end-effector from nothing but its joint states and measured joint torques —
using a MuJoCo model of the arm for the dynamics.

No force/torque sensor required. If you can read joint positions, velocities,
and torques (or currents you can convert to torque), and you have a MuJoCo model
of your arm, you can estimate the contact wrench at the tool.

## How it works

For an arm holding (or slowly moving through) a configuration, the measured
joint torque splits into the torque predicted by the model and a residual caused
by external contact:

```
tau_measured = tau_model(q, dq) + Jᵀ · w_ext
```

- `tau_model` is computed with MuJoCo inverse dynamics at zero acceleration
  (gravity, Coriolis, and bias torques needed to hold the state).
- `J` is the 6×n end-effector Jacobian (stacked translational + rotational).
- `w_ext = [fx, fy, fz, tx, ty, tz]` is the external wrench at the EE.

The estimator solves for the wrench in a least-squares sense:

```
w_ext = (Jᵀ)⁺ · (tau_measured − tau_model)
```

The accuracy of the estimate is bounded by how well your MuJoCo model captures
the real arm's mass/inertia and joint friction, and by the conditioning of the
Jacobian (avoid singular configurations).

## Installation

```bash
pip install mujoco-wrench-estimator
```

Or from source:

```bash
git clone https://github.com/OpenGHz/mujoco-wrench-estimator.git
cd mujoco-wrench-estimator
pip install -e .
```

Requires Python 3.10–3.12, `numpy`, and `mujoco>=2.3.7`.

## Usage

```python
import mujoco
from wrench_estimator import WrenchEstimator

# Load your arm model and tell the estimator how many actuated joints it has
# and which body is the end-effector.
model = mujoco.MjModel.from_xml_path("path/to/your_arm.xml")
estimator = WrenchEstimator(model, ndof=6, ee_body_name="link6")

# Each control cycle, feed the latest joint state and measured torque.
estimator.update_state(q, dq, tau)        # q, dq, tau are length-ndof arrays
wrench = estimator.get_ext_wrench()       # [fx, fy, fz, tx, ty, tz] at the EE
force, torque = wrench[:3], wrench[3:]
```

Notes:

- `ndof` is the number of actuated arm joints used for estimation. Extra DoFs in
  the model (e.g. a gripper) are ignored — only the first `ndof` joints are used.
- `tau` must be the **joint torque**. If your hardware reports motor current,
  convert it to torque first (e.g. divide by a per-joint torque constant).
- The wrench is expressed in the **world frame** at the end-effector origin.

## Runnable example

A fully self-contained demo (no hardware, no external model files — a small
6-DoF arm is defined inline) that applies a known wrench and checks the
estimator recovers it:

```bash
python examples/estimate_in_simulation.py
```

Expected output:

```
Ground-truth wrench: [ 5. -3. 12.  0.  0.  0.]
Estimated wrench:    [ 5. -3. 12. -0. -0. -0.]
Max abs error:       2.6e-14

OK: estimated wrench matches the applied wrench.
```

## Using it on real hardware

The estimator only needs three readings per cycle from your robot driver:

```python
while True:
    estimator.update_state(
        robot.get_joint_pos(),   # q
        robot.get_joint_vel(),   # dq
        robot.get_joint_torque() # tau (convert from current if needed)
    )
    wrench = estimator.get_ext_wrench()
    ...
```

For best results, average the estimate over a short window to suppress noise,
and keep the arm away from kinematic singularities.

## API

### `WrenchEstimator(mj_model, ndof, ee_body_name)`

- `mj_model`: a loaded `mujoco.MjModel` of the arm.
- `ndof`: number of actuated arm joints to use for estimation.
- `ee_body_name`: name of the end-effector body in the model.

### `update_state(q, dq, tau=None)`

Set the current joint positions, velocities, and (optionally) measured torques,
then run forward kinematics/dynamics. `tau` is required before calling
`get_ext_wrench()`.

### `get_ext_wrench() -> np.ndarray`

Return the estimated external wrench `[fx, fy, fz, tx, ty, tz]` at the
end-effector in the world frame.

## License

MIT — see [LICENSE](LICENSE).
