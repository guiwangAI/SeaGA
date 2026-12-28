# SeaGA: Geometry-Aware Gaussian Splatting for Underwater Reconstruction and Rendering

[Build](#build) · [Data](#data) · [Training](#train-and-evaluate) · [Rendering](#render-a-camera-pose)

SeaGA reconstructs underwater scenes from posed photographs and renders novel views. It uses covisibility to seed the Gaussian cloud, round-trip reprojection to weight depth supervision, and water-path differences to fuse texture detail across views.

| Component | Implementation | Role |
| --- | --- | --- |
| **CPCD** · Covisibility-Guided Point Cloud Densification | [Block matching](seaga/cpcd/blocks.py) · [Initialization](seaga/cpcd/initialization.py) | Select covisible cameras, backproject confident matches and merge the new points with the COLMAP cloud. |
| **GCDS** · Geometric Consistency-Guided Depth Supervision | [Stereo](seaga/gcds/stereo.py) · [Consistency](seaga/gcds/consistency.py) · [Alignment](seaga/gcds/depth_prior.py) · [Loss](seaga/gcds/supervision.py) | Measure bidirectional reprojection error, align a monocular prior to stereo estimates and supervise rendered inverse depth. |
| **WPTF** · Water-Path-Aware Texture Fusion | [Surfaces](seaga/wptf/surfaces.py) · [Water path](seaga/wptf/water_path.py) · [Fusion](seaga/wptf/fusion.py) | Encode high-frequency residuals on local surfaces and combine projected features using geometric support and differences in light path length. |

The repository includes the complete implementation of SeaGA, CUDA kernels and build scripts. Supply the datasets, external network weights and any trained scene models separately.

## Quick start

Run commands from the directory containing `build.sh`. The following checks work without a GPU.

```bash
python -m seaga --help
python -m seaga --dry-run all
```

The dry run lists the stages of a fresh run.

## Build

The reference environment uses Linux, Python 3.10, PyTorch 2.1.2, torchvision 0.16.2, CUDA Toolkit 11.8 and an RTX A6000. Install a compatible C++ compiler and make sure `nvcc` is on the search path.

```bash
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
CUDA_ARCH=86 bash build.sh --extensions
python -m seaga.training.water_ops
```

Set `CUDA_ARCH` to the compute capability of the target GPU with the decimal point removed. The default is `86`. The build reuses existing binaries. Use a clean build directory and a matching Python environment when changing GPU architectures or PyTorch builds.

The `--extensions` flag installs missing copies of simple-knn, fused-ssim and diff-gaussian-rasterization from [third_party/extensions](third_party/extensions). The build then compiles SeaGA's kernels and its local tile rasterizer. The last command checks the fused water operator and gradients on synthetic GPU inputs.

## Data

Each scene needs a COLMAP model with `cameras.bin`, `images.bin` and `points3D.bin` under `sparse/0/`. Keep the image filenames identical to the registered COLMAP names.

| Dataset | Input relative to the supplied root | Camera | Final iterations |
| --- | --- | --- | ---: |
| SeaThru-NeRF | `<scene>/images_wb/*.png` and `<scene>/sparse/0/` | One OPENCV camera per scene | 30,000 |
| SaltPond | `rgb/*.png` and `sparse/0/` | One centered PINHOLE camera, 260 registered images | 20,000 |

Use the dataset spellings `Curasao`, `IUI3-RedSea`, `JapaneseGradens-RedSea` and `Panama`. The SaltPond scene identifier is `saltpond`. Its prepared images are at most 1600 pixels wide.

Set `DEPTH_ANYTHING_V2` to a Depth Anything V2 checkout containing `depth_anything_v2/dpt.py` and `checkpoints/depth_anything_v2_vitl.pth`. Shared fitting and evaluation also use VGG16, AlexNet and LPIPS weights. For offline use, populate the PyTorch weight cache in advance.

## Train and evaluate

Replace the sample paths with the dataset roots. The first shared fit uses all five scenes. The `all` command runs preparation, shared fitting, final training, export and evaluation.

```bash
export CUDA_VISIBLE_DEVICES=0
export DEPTH_ANYTHING_V2=/path/to/Depth-Anything-V2
python -m seaga all --sea-raw /data/SeaThru-NeRF --salt-raw /data/SaltPond
```

To run individual stages, use the same output root throughout. Once the shared parameters are available, choose one or more scenes for training and evaluation.

```bash
python -m seaga prepare --sea-raw /data/SeaThru-NeRF --salt-raw /data/SaltPond
python -m seaga shared
python -m seaga train Panama saltpond
python -m seaga eval Panama saltpond
python -m seaga time Panama saltpond
python -m seaga verify Panama saltpond
```

| Stage | Work and output under `outputs/` |
| --- | --- |
| `prepare` | Prepare cameras and image splits in `prepared/<scene>/`. Store block graphs, stereo targets and camera banks in `cache/`. |
| `shared` | Fit 7,000-step auxiliary geometry for each scene. Learn the texture head and frequency response on training-side views. Save shared parameters under `shared/`. |
| `train` | Optimize final geometry, fit the local surface representation and export `models/<scene>/`. |
| `eval` | Save floating-point predictions and `metrics/<scene>/metrics.json`. The first three scores are PSNR, SSIM and VGG LPIPS with inputs scaled to [−1, 1]. |
| `time` | Measure 20 rendering passes after warm-up and save `timing/<scene>/timing.json`. This command also uses `nvidia-smi`. |
| `verify` | Render in an isolated process and compare against saved predictions. See `verification/<scene>/verify.json` and `preview.png`. |

**Data split.** Every eighth sorted image is reserved for testing. The auxiliary models withhold additional cameras from the training split. Across the five scenes, 32 of these views train a calibration head and five calibrate the detail gains. All 37 then train the deployment head. Both heads train for eight epochs. This calibration is part of the main training pipeline.

**Output directories.** Pass global options before the command, for example `python -m seaga --output /runs/sea all --sea-raw /data/SeaThru-NeRF --salt-raw /data/SaltPond`. For separate disks use `--sea-work` and `--salt-work`. Completed stages reuse cached files. Use a fresh root if inputs or settings change. Keep the exact prepared `split.json` with the model for evaluation as the loader checks its file hash.

## Render a camera pose

After building, you can render directly from a deployed scene and a matching world-to-camera pose. The renderer reads intrinsics and resolution from the scene.

```bash
python -m seaga render outputs/models/Curasao /path/to/pose.json outputs/images/Curasao.png
```

Each deployed directory contains six files. Keep the output image outside the model directory.

| File | Contents |
| --- | --- |
| `cloud.pt` | Gaussian centers, covariance, opacity and base color |
| `water.pt` | View-dependent water field |
| `field.pt` | Local surfaces, texture dictionary and camera geometry |
| `head.pt` | Shared texture fusion head |
| `response.json` | Frequency gains for texture reconstruction |
| `model.json` | Model settings, point count, training steps and split hash |

The camera pose should be provided as a JSON file containing a 3 × 3 rotation matrix `R` and a three-element translation vector `t`, following the world-to-camera convention `X_camera = R @ X_world + t`.

## Project layout and credits

The [CLI](seaga/cli.py) schedules each stage. [Scene paths](seaga/paths.py) define all output locations. The [training](seaga/training), [rendering](seaga/rendering) and [evaluation](seaga/evaluation) packages use the same camera conventions. Native kernels are in [seaga/native](seaga/native). Build scripts in [scripts](scripts) apply rasterizer changes to temporary source copies.

The rasterizer includes all the GLM headers it uses. The bundled Gaussian Splatting code, LPIPS implementation, extensions and GLM headers retain their respective notices. See the [Gaussian Splatting license](third_party/gaussian_splatting/LICENSE.md), the license files in [each extension](third_party/extensions) and the [GLM notice](third_party/extensions/diff-gaussian-rasterization/third_party/glm/copying.txt).
