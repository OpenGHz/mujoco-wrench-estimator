# Headless CPU demo for mujoco-wrench-estimator (end-effector wrench estimation from
# joint torques with a MuJoCo model; component of the FILIC paper, IROS 2026).
#
# Build (from the repository root):
#   docker build -t mujoco-wrench-estimator:demo .
# Run the demo (upstream example + simulated-contact check, ~10 s, no GPU needed;
# prints "[demo] RESULT: PASS|FAIL" and exits 0|1):
#   docker run --rm mujoco-wrench-estimator:demo
# Interactive shell:
#   docker run --rm -it mujoco-wrench-estimator:demo bash
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /opt/mujoco-wrench-estimator
COPY . .
RUN pip install --no-cache-dir "numpy==2.2.6" "mujoco==3.3.7" && \
    pip install --no-cache-dir . && \
    useradd --create-home --uid 1000 demo

USER demo
CMD ["bash", "docker/demo/run_demo.sh"]
