<div align="center">

<h1>Trace-WAM</h1>

<h3>Learning to Act via 3D Motion Prediction for World Action Models</h3>

<p>
  <strong>Xu Hu</strong><sup>1,2</sup> &middot;
  <strong>Changjie Wu</strong><sup>2</sup> &middot;
  <strong>Linzhe Shi</strong><sup>2</sup> &middot;
  <strong>Hang Zhang</strong><sup>2</sup> &middot;
  <strong>Chen Yang</strong><sup>2,3</sup><br>
  <strong>Lingjun Zhang</strong><sup>2,3</sup> &middot;
  <strong>Guowen Zhang</strong><sup>1</sup> &middot;
  <strong>Mu Xu</strong><sup>2</sup> &middot;
  <strong>Junran Peng</strong><sup>5</sup> &middot;
  <strong>Qing Li</strong><sup>1,&dagger;</sup> &middot;
  <strong>Zhaoxiang Zhang</strong><sup>4,&dagger;</sup>
</p>

<p>
  <sup>1</sup>The Hong Kong Polytechnic University &nbsp;&nbsp;
  <sup>2</sup>AMAP, Alibaba Group &nbsp;&nbsp;
  <sup>3</sup>Tsinghua University<br>
  <sup>4</sup>NLPR, Institute of Automation, Chinese Academy of Sciences (CASIA) &nbsp;&nbsp;
  <sup>5</sup>University of Science and Technology Beijing<br>
  <sup>&dagger;</sup> Corresponding authors.
</p>

<p>
  <a href="https://arxiv.org/abs/2610.36840"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b.svg" alt="Paper"></a>
  <a href="https://trace-wam.github.io/"><img src="https://img.shields.io/badge/Project-Page-9e1b32.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/HXX/Trace-WAM"><img src="https://img.shields.io/badge/Checkpoints%20%26%20Data-HuggingFace-FFD21E.svg" alt="Checkpoints and Data"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License"></a>
</p>

</div>

## Overview

<div align="center">
  <img src="assets/overview.jpg" alt="Trace-WAM Overview" width="100%">
</div>

**Trace-WAM** augments World Action Models with future 3D motion prediction as a training-time auxiliary objective in a three-branch Mixture-of-Transformer (Tri-MoT) architecture, strengthening action representations for robot manipulation while retaining fast current-observation inference with zero test-time overhead.

## Installation

### 1. Core Environment

```bash
conda create -n tracewam python=3.10 -y
conda activate tracewam
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"
```

### 2. Simulation Environments (for Evaluation)

- **LIBERO** ([Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)):

```bash
mkdir -p third_party
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
pip install -r third_party/LIBERO/requirements.txt
pip install -e third_party/LIBERO
```

- **LIBERO-Plus** ([sylvestf/LIBERO-plus](https://github.com/sylvestf/LIBERO-plus), assets from [Sylvest/LIBERO-plus](https://huggingface.co/datasets/Sylvest/LIBERO-plus)):

```bash
git clone https://github.com/sylvestf/LIBERO-plus.git third_party/LIBERO-plus
pip install scikit-image
huggingface-cli download Sylvest/LIBERO-plus assets.zip --repo-type dataset --local-dir third_party/LIBERO-plus
unzip -o third_party/LIBERO-plus/assets.zip -d third_party/LIBERO-plus/libero/libero/
```

- **RoboCasa-GR1** ([robocasa-gr1-tabletop-tasks](https://github.com/robocasa/robocasa-gr1-tabletop-tasks), [robosuite v1.5.1](https://github.com/ARISE-Initiative/robosuite/releases/tag/v1.5.1), [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)) — install in a separate Conda environment:

```bash
conda create -c conda-forge -n robocasa python=3.10 -y
conda activate robocasa

wget https://github.com/ARISE-Initiative/robosuite/archive/refs/tags/v1.5.1.zip -O third_party/robosuite-1.5.1.zip
unzip third_party/robosuite-1.5.1.zip -d third_party/
pip install -e third_party/robosuite-1.5.1

git clone https://github.com/robocasa/robocasa-gr1-tabletop-tasks.git third_party/robocasa-gr1-tabletop-tasks
pip install -e third_party/robocasa-gr1-tabletop-tasks
pip install opencv-python imageio imageio-ffmpeg
python third_party/robocasa-gr1-tabletop-tasks/robocasa/scripts/download_tabletop_assets.py -y
```

## Model & Data Preparation

### 1. Download Wan2.2-TI2V-5B Base Weights

```bash
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir ./checkpoints/Wan2.2-TI2V-5B
```

### 2. Initialize the 1024-dim Expert Backbone

Both the **Motion Expert** (`GridPatchMotionDiT`) and **Action Expert** (`ActionDiT`) initialize their 30-layer Transformer backbones ($d=1024, d_{\text{ffn}}=4096$) from the same interpolated Wan2.2-5B DiT weights:

```bash
DIFFSYNTH_MODEL_BASE_PATH=./checkpoints \
python scripts/preprocess_expert_backbone.py \
  --model-config configs/model/tracewam.yaml \
  --output checkpoints/ExpertDiT_linear_interp_Wan22_alphascale_1024hdim.pt
```

### 3. Precompute Text Embeddings (LIBERO / RoboCasa-GR1)

Precomputing UMT5 embeddings allows training with `model.load_text_encoder=false` to save GPU memory:

```bash
# LIBERO
DIFFSYNTH_MODEL_BASE_PATH=./checkpoints \
python scripts/precompute_text_embeds.py task=libero_tracewam

# RoboCasa-GR1 (multi-GPU optional via torchrun)
DIFFSYNTH_MODEL_BASE_PATH=./checkpoints \
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  scripts/precompute_text_embeds.py task=robocasa_gr1_fewshot_tracewam
```

### 4. Datasets

- **LIBERO (Raw + 3D Motion Annotations)**: Download directly from [HXX/Trace-WAM](https://huggingface.co/HXX/Trace-WAM/tree/main/data):

```bash
huggingface-cli download HXX/Trace-WAM --include "data/**" --local-dir .
tar -xf data/libero.tar -C data/
tar -xf data/libero_motion.tar -C data/
```

- **RoboCasa-GR1**: Raw demonstrations are from [nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim) (24 `gr1_unified.*` tabletop tasks). Our preprocessed data and 3D motion annotations will be uploaded soon.

Expected relative paths under `./data/`:

- `./data/libero/libero_{spatial,object,goal,10}_no_noops_lerobot/` (+ `./data/libero/dataset_stats.json`)
- `./data/libero_motion/libero_{spatial,object,goal,10}_no_noops_lerobot/`
- `./data/robocasa_gr1/` (`manifest.json`, `stats_{few,full}.json`, `motion_stats_{few,full}.json`, and 24 `gr1_unified.<task>/` directories)
- `./data/text_embeds_cache/{libero,robocasa_gr1}/`

## Training

`scripts/train_zero1.sh` takes `<nproc_per_node>` as the first argument followed by Hydra overrides.

### LIBERO (2-Camera, 26,000 Steps, 2,000-Step Warmup)

```bash
DIFFSYNTH_MODEL_BASE_PATH=./checkpoints \
bash scripts/train_zero1.sh 8 \
  task=libero_tracewam \
  output_dir=./runs/libero_tracewam \
  data.train.pretrained_norm_stats=./data/libero/dataset_stats.json
```

### RoboCasa-GR1 Few-Shot (10% Split, 26,000 Steps)

```bash
DIFFSYNTH_MODEL_BASE_PATH=./checkpoints \
bash scripts/train_zero1.sh 8 \
  task=robocasa_gr1_fewshot_tracewam \
  output_dir=./runs/robocasa_gr1_fewshot_tracewam
```

### RoboCasa-GR1 Full-Data (50,000 Steps)

```bash
DIFFSYNTH_MODEL_BASE_PATH=./checkpoints \
bash scripts/train_zero1.sh 8 \
  task=robocasa_gr1_full_tracewam \
  output_dir=./runs/robocasa_gr1_full_tracewam
```

Optional Weights & Biases logging can be enabled by setting `WANDB_API_KEY` in your environment and passing `wandb.enabled=true`.

## Evaluation

Download the pretrained checkpoints from [HXX/Trace-WAM](https://huggingface.co/HXX/Trace-WAM/tree/main/checkpoints):

```bash
huggingface-cli download HXX/Trace-WAM --include "checkpoints/**" --local-dir .
```

### LIBERO (4 Suites: Spatial, Object, Goal, Long/10)

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_tracewam \
  ckpt=./checkpoints/libero_tracewam/checkpoints/weights/step_026000.pt \
  EVALUATION.dataset_stats_path=./checkpoints/libero_tracewam/dataset_stats.json \
  EVALUATION.output_dir=./evaluate_results/libero/tracewam \
  MULTIRUN.num_gpus=4 \
  MULTIRUN.max_tasks_per_gpu=2
```

### LIBERO-Plus (Zero-Shot Generalization)

```bash
python scripts/eval/libero_plus/run_eval.py \
  --task-name libero_tracewam \
  --ckpt ./checkpoints/libero_tracewam/checkpoints/weights/step_026000.pt \
  --dataset-stats ./checkpoints/libero_tracewam/dataset_stats.json \
  --output-dir ./evaluate_results/libero_plus/tracewam \
  --model-gpus 0,1 \
  --env-gpus 2,3
```

### RoboCasa-GR1 (ID & 3 OOD Suites)

Set `EVAL_SUITE` to `id` (24 tasks), `ood_object_appearance` (18 tasks), `ood_container_combination` (14 tasks), or `ood_object_type` (32 tasks):

```bash
RUN_DIR=./checkpoints/robocasa_gr1_fewshot_tracewam \
CHECKPOINT=./checkpoints/robocasa_gr1_fewshot_tracewam/checkpoints/weights/step_026000.pt \
DATA_ROOT=./data/robocasa_gr1 \
OUTPUT_ROOT=./evaluate_results/robocasa_gr1/fewshot_id \
EVAL_SUITE=id \
MODEL_GPU_IDS=0,1 \
SIM_GPU_IDS=2,3 \
TRACEWAM_PYTHON=$(which python) \
ROBOCASA_PYTHON=/path/to/robocasa/bin/python \
bash scripts/eval/robocasa_gr1/run.sh
```

## Citation

If you find Trace-WAM useful for your research, please consider citing:

```bibtex
@article{hu2026trace,
  title={Trace-WAM: Learning to Act via 3D Motion Prediction for World Action Models},
  author={Hu, Xu and Wu, Changjie and Shi, Linzhe and Zhang, Hang and Yang, Chen and Zhang, Lingjun and Zhang, Guowen and Xu, Mu and Peng, Junran and Li, Qing and others},
  journal={arXiv preprint arXiv:2610.36840},
  year={2026}
}
```

## Acknowledgements

This codebase builds upon [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Fast-WAM](https://github.com/yuantianyuan01/Fast-WAM), [LeRobot](https://github.com/huggingface/lerobot), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), and [RoboCasa](https://github.com/robocasa/robocasa).

## License

This project is released under the [MIT License](LICENSE).
