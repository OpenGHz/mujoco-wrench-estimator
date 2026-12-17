---
venue: IROS
year: 2026
repo: OpenGHz__mujoco-wrench-estimator
url: https://github.com/OpenGHz/mujoco-wrench-estimator
commit: 6e7c0ab
paper: "FILIC: Dual-Loop Force-Guided Imitation Learning with Impedance Torque Control for Contact-Rich Manipulation Tasks"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/demo/run_demo.sh, docker/demo/physics_check.py
base_image: python:3.12-slim-bookworm
gpu_required: "no"
data: synthetic
demo: upstream round-trip example plus MuJoCo simulation check (applied ee wrench, ee pushing a wall, torque noise, moving arm)
run_command: docker build -t osrr/openghz__mujoco-wrench-estimator:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/openghz__mujoco-wrench-estimator:demo
result: partial
result_detail: "upstream example err 3.4e-14; simulated applied wrench recovered to 5e-14, wall contact (98 N) to 3.6e-4 N; noise 0.41 -> 0.10 N with 100-sample mean; only the estimator is released, the FILIC policy/controller and robot experiments are not"
fixes: none to upstream code; demo-only arm needs joint armature/damping and implicitfast integrator to simulate stably; estimator must be given the arm-only model (with the wall in the model the contact goes into tau_model and the estimate is ~0)
image_size: 234 MB
build_minutes: 1
work_minutes: 30
date: "2026-12-17"
---

## Summary

The repository contains only the force-estimation component of FILIC: a ~60-line `WrenchEstimator`
class that computes the external end-effector wrench as `pinv(J^T)(tau_measured - tau_model)`,
with `tau_model` from MuJoCo inverse dynamics at zero acceleration. It installs with pip and
needs no GPU. The upstream example passes (error 3.4e-14), but it synthesizes the torques with
the same formula the estimator inverts. So I added an independent check in which the torques come
from a MuJoCo simulation of a PD + gravity-compensated arm at rest under load. The estimator
recovered a constant applied wrench to machine precision and a 98 N wall contact force from the
solver to 3.6e-4 N. Result `partial`: the released code works, but the paper's main contribution
(dual-loop force-guided imitation learning, impedance torque control, real-robot contact-rich
tasks) is not in the repository, so none of the paper's results could be checked.

## Repository

- `wrench_estimator/wrench_estimator.py`: `WrenchEstimator(mj_model, ndof, ee_body_name)`,
  `update_state(q, dq, tau)`, `get_ext_wrench()`.
- `examples/estimate_in_simulation.py`: inline 6-DoF arm with a round-trip check.
- `pyproject.toml`: Python 3.10-3.12, `numpy`, `mujoco>=2.3.7`. Single commit `6e7c0ab init`.
  No Dockerfile, no tests, no data, and no learning code (so this is not `skipped_nn`).

## Steps

1. Read the README, package and example.
2. `Dockerfile` on `python:3.12-slim-bookworm` with pinned `numpy==2.2.6` and `mujoco==3.3.7`,
   `pip install .`, non-root `USER demo`, and `CMD bash docker/demo/run_demo.sh`. The build took
   under a minute. Containers ran with `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`. Nothing is
   compiled, so the -j3 limit did not apply.
3. Wrote `docker/demo/physics_check.py`, an independent check:
   - First run: the simulation blew up (`Nan, Inf or huge value in QACC at DOF 5`). The distal
     links have tiny inertia, which is too stiff for the PD gains at dt = 1 ms. Fixed in the demo
     model only by adding joint `armature="0.05"` and `damping="1"` and using the `implicitfast`
     integrator. `mj_inverse` at qacc = 0 does not depend on armature, so the estimator's
     equations are unchanged.
   - Wall case, first try: the estimate was ~0 against a 140 N contact. The estimator had been
     given the model that contains the wall, so `update_state` → `mj_forward` detects the contact,
     and `mj_inverse` puts the contact constraint force into `tau_model`. Giving the estimator the
     arm-only model, as on a real robot, gives the correct result. The demo prints both runs, and
     the arm-only-model requirement is recorded as a usage note.
4. `docker/demo/run_demo.sh` runs the upstream example, then the physics check, and prints
   `[demo] RESULT: PASS|FAIL`. Exit status is 0 or 1. Pyflakes reports nothing on the added script.

## Result

```
[demo] 1/2 upstream example: examples/estimate_in_simulation.py
Ground-truth wrench: [ 5. -3. 12.  0.  0.  0.]
Estimated wrench:    [ 5. -3. 12. -0. -0.  0.]
Max abs error:       3.375077994860476e-14
OK: estimated wrench matches the applied wrench.
[demo] 2/2 physics check: docker/demo/physics_check.py
[physics] mujoco 3.3.7
[applied] residual |dq| after settling: 4.2e-14
[applied] reference wrench (arm on env): [-4.   6.  -9.  -0.3  0.2 -0.5]
[applied] estimated wrench             : [-4.   6.  -9.  -0.3  0.2 -0.5]
[applied] max |err| force 4.88e-14 N (tol 0.001), torque 6.16e-15 Nm (tol 0.0001) -> OK
[noise] torque noise std 0.05 Nm: max |err| single 0.412, 100-sample mean 0.097 -> OK
[wall] contacts 1, contact force on ee [-98.4515   0.5777  -1.6979] N
[wall] reference wrench (arm on env): [98.4515 -0.5777  1.6979 -0.     -0.0329 -0.0112]
[wall] estimated wrench             : [98.4517 -0.5777  1.6975  0.     -0.0329 -0.0112]
[wall] max |err| force 3.57e-04 N (tol 0.01), torque 5.24e-05 Nm (tol 0.001) -> OK
[wall] (informational) estimator given the model WITH the wall: [ 0.0015 -0.0008 -0.004   0.      0.     -0.    ]
[moving] no load, 1 Hz 0.3 rad sinusoid: max spurious force 16.72 N (informational: the estimator assumes qacc = 0)
[physics] PASS
[demo] RESULT: PASS
```

The whole run takes about 1 s on the CPU. The image is 234 MB.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/OpenGHz__mujoco-wrench-estimator.git
cd OpenGHz__mujoco-wrench-estimator
docker build -t mujoco-wrench-estimator:demo .
docker run --rm mujoco-wrench-estimator:demo
```

## Limitations / notes

- Only the wrench estimator is released. The FILIC imitation-learning policy, the impedance
  torque controller, robot models and the real-robot experiments are not, so no paper result
  was reproduced. The check is limited to the estimator's correctness in simulation.
- Sign convention: `get_ext_wrench()` returns the wrench the arm exerts on the environment,
  i.e. minus the force acting on the arm. The README calls it "the external wrench", which
  could be read the other way.
- The model given to the estimator must not include environment objects that touch the arm.
  Otherwise the contact forces end up in `tau_model` and the estimate is ~0.
- The estimator assumes qacc = 0. On a 1 Hz, 0.3 rad sinusoidal motion with no load, it shows
  spurious forces up to 16.7 N. The README already says to use it when the arm is holding still
  or moving slowly.

## Reviewer note (2026-12-17)

Partial is correct: the repository releases only the MuJoCo wrench estimator, not the paper's force-guided imitation-learning policy, impedance controller or real-robot experiments, so no paper result was checked. Verified in the source: examples/estimate_in_simulation.py builds `tau_measured = tau_model + jac.T @ wrench_true` with the same zero-acceleration `mj_inverse` the estimator uses, so its 1e-14 error is a round trip by construction; the added physics_check.py (torques from a simulated, position-controlled arm under an applied wrench and a wall contact) is the independent test. With `tau = tau_model + Jᵀw` (README), `w` is the wrench the arm applies to the environment, i.e. minus the force on the arm. The README's zero-acceleration assumption ("holding (or slowly moving through) a configuration") explains the 16.7 N spurious force on a 1 Hz sinusoid.
