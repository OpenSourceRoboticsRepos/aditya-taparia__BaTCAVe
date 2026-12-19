# BaTCAVe (IROS 2025) replication image.
#
# Build:
#   docker build -t osrr/aditya-taparia__batcave:demo .
#
# Default demo (GPU, ~15 min): Experiment 2 on Lift Cube. Downloads the robomimic
# lift/ph low_dim dataset (22 MB), trains the BC policy (500 epochs x 100 steps, as
# in the paper), runs one simulated rollout in robosuite, then computes BaTCAVe
# scores (mean +- std) of the four state concepts for the 7 action dimensions:
#   docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
#       -v "$PWD/results:/results" osrr/aditya-taparia__batcave:demo
#
# Experiment 1 (JetBot obstacle avoidance, AlexNet fine-tuning + BaTCAVe, ~25 min):
#   docker run --rm --gpus all -v "$PWD/results:/results" \
#       osrr/aditya-taparia__batcave:demo bash docker/run_exp1.sh
#
# Short smoke test of both experiments (few epochs / samples, ~5 min):
#   docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -e BATCAVE_QUICK=1 \
#       osrr/aditya-taparia__batcave:demo bash docker/run_demo.sh
#
# Outputs go to $BATCAVE_OUT (default /results). Experiments 3 and 4 cannot be run:
# their model code, checkpoints and roll-outs are not in the repository.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    TORCH_HOME=/opt/torch_home \
    MPLBACKEND=Agg \
    BATCAVE_OUT=/results

RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libgl1 libglib2.0-0 libgomp1 ffmpeg \
        build-essential cmake linux-libc-dev \
    && rm -rf /var/lib/apt/lists/*

# captum 0.7.0 is the version the patched utils/tcav.py is based on (the patch only
# adds train_bcav and the BTCAV class). robomimic 0.3.0 matches the low_dim_v141
# dataset names used in Exp 2; robosuite 1.4.1 + mujoco 2.3.7 is its simulator.
RUN pip install --no-cache-dir \
        "numpy==1.26.4" captum==0.7.0 robomimic==0.3.0 robosuite==1.4.1 mujoco==2.3.7 \
        h5py pandas scikit-learn scipy matplotlib opencv-python-headless \
        imageio imageio-ffmpeg nbconvert nbclient ipykernel tensorboard tensorboardX \
        psutil termcolor tqdm

WORKDIR /opt/batcave
COPY . /opt/batcave

# README step: replace captum/concept/_core/tcav.py and captum/concept/__init__.py.
# robomimic 0.3.0 imports mujoco_py only for an exception name: install a tiny shim.
RUN CAPTUM_DIR=$(python -c "import captum, os; print(os.path.dirname(captum.__file__))") \
    && cp utils/tcav.py "$CAPTUM_DIR/concept/_core/tcav.py" \
    && cp utils/__init__.py "$CAPTUM_DIR/concept/__init__.py" \
    && SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])") \
    && mkdir -p "$SITE/mujoco_py" && cp docker/mujoco_py_shim.py "$SITE/mujoco_py/__init__.py" \
    && python -c "from captum.concept import BTCAV; print('BTCAV ok')" \
    && python -c "import torchvision; torchvision.models.alexnet(weights='IMAGENET1K_V1')" \
    && useradd -m -u 1000 batcave \
    && mkdir -p /results && chown -R batcave /results /opt/torch_home

USER batcave
CMD ["bash", "docker/run_exp2.sh"]
