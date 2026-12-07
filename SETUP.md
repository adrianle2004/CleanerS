# Setting up on a new machine

From nothing to a reproduced NYU score: GitHub for the code, a private Hugging Face
dataset repo for everything else (datasets, RealSense recordings, checkpoints).
[DATA.md](DATA.md) says what lives where and why, and
[USEFUL_COMMANDS.md](USEFUL_COMMANDS.md) is every command in the repo once this
page is done with.

| | |
| --- | --- |
| Code | https://github.com/adrianle2004/CleanerS (public fork of `fereenwong/CleanerS`) |
| Data | https://huggingface.co/datasets/adrianle2004/cleaners-data (**private**) |
| Verified on | Ubuntu, RTX 3050 Ti laptop, driver 595, CUDA 12.0 `nvcc`, conda env `CleanerS` (py3.7) |

## 1. Workspace and code

The code expects `data/` **next to** the repo, so make a parent folder:

```bash
mkdir -p ~/CleanerS && cd ~/CleanerS
git clone git@github.com:adrianle2004/CleanerS.git
cd CleanerS
git remote add upstream https://github.com/fereenwong/CleanerS.git   # the original, for updates
```

## 2. Python environment (`CleanerS`, py3.7)

The model stack is old and pinned: torch 1.10.1 + CUDA 11.1 + mmcv-full 1.5.0. The
conda torch ships its own CUDA runtime, so it runs on a newer driver.

```bash
conda create -n CleanerS python=3.7 -y
conda activate CleanerS
conda install pytorch==1.10.1 torchvision==0.11.2 torchaudio==0.10.1 cudatoolkit=11.1 -c pytorch -c conda-forge -y
pip install mmcv-full==1.5.0 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.10/index.html
pip install -r requirements.txt
pip install pickle5            # Occ-ScanNet GT pickles are protocol 5
pip install open3d==0.17.0     # only for the viewers and the GT tools (box_editor, fuse_scan, ...)
```

Check:

```bash
python -c "import torch, mmcv, mmseg; print(torch.__version__, torch.cuda.is_available(), mmcv.__version__)"
# 1.10.1 True 1.5.0
```

## 3. Data from Hugging Face

`tools/hf_data.py` and `tools/get_inference.py` need a **newer** python than the env above; the base conda
python (or any python >= 3.9) is fine. Use a token from
https://huggingface.co/settings/tokens: *read* is enough to pull, *write* to push.

```bash
conda deactivate                         # back to base python
pip install huggingface_hub
hf auth login
cd ~/CleanerS/CleanerS
```

Then pick one of the two downloads below.

### 3a. Just running the model: ~0.4 GB

To run CleanerS on the camera or a recorded sweep, you need the trained model
and the backbone its cfg loads, not the datasets:

```bash
python3 tools/get_inference.py                   # the two checkpoints, 0.37 GB
python3 tools/get_inference.py --bag room07      # + a recorded sweep (1.6 GB), if you have no D455
python3 tools/get_inference.py --bag all         # + every sweep (room06/07/08, 5.2 GB)
python3 tools/get_inference.py --dry-run         # list what it would fetch
```

Each file goes straight to where the commands expect it, so nothing needs moving:

```
~/CleanerS/CleanerS/checkpoint/              CleanerS_ckpt.pth, mit_b2.pth
~/CleanerS/CleanerS/captures/<room>/scan/    scan.bag             (with --bag)
```

That is enough for `run_live` on a D455 or a `.bag` ([section 6](#6-optional-the-d455-camera))
and for `run_inference` on the captures already in git (`captures/<room>/`).
It is **not** enough for the NYU check in section 4, ScanNet, or training,
which read `~/CleanerS/data/`; for those, use 3b. Files already in place with
the right size are skipped, so rerun it if the connection drops.

### 3b. Everything: ~24 GB

Needed to reproduce the paper's numbers (section 4), score ScanNet, or train:

```bash
python3 tools/hf_data.py pull            # ~24 GB
# python3 tools/hf_data.py pull --skip-images  # ~9 GB: leaves out ScanNet posed_images,
#                                              # needed only for run_scannet.py
```

Say `python3`, not `python`: inside an activated `CleanerS` shell `python` is
3.7 and fails with `ModuleNotFoundError: No module named
'huggingface_hub.errors'`.

It fills in:

```
~/CleanerS/data/                         NYU, NYUCAD, Scannet, utils, symlink trees
~/CleanerS/CleanerS/checkpoint/          CleanerS_ckpt.pth, Teacher_ckpt.pth, mit_b2.pth
~/CleanerS/CleanerS/captures/room0{6,7,8}/scan/      scan.bag, room*.ply
```

It only fetches what is missing, so rerun it if the connection drops.

## 4. Check it: reproduce NYU test

Needs the full download (3b). With only 3a, check it with the `.bag` replay
in section 6 instead.

```bash
conda activate CleanerS
cd ~/CleanerS/CleanerS/examples/segmentation
python test_NYU.py --cfg ../../cfgs/NYU/voxelSSC.yaml \
    --pretrained_path ../../checkpoint/CleanerS_ckpt.pth --no_visualize
```

Expected: **SC 74.95, SSC mIoU 47.73** (654 frames, a few minutes). `test_NYU.py`
is run from `examples/segmentation/` because that is what its `--cfg` default
assumes; the inference scripts are run from the repo root instead. Paths inside
the cfgs work either way -- they are resolved against the repo, not the working
directory (`cleaner/utils/paths.py`).

## 5. Optional: the CUDA TSDF encoder

**You probably do not need this.** The fast encoder is
`FrameLoader(encoder='torch')` -- ~90 ms/frame against numpy's ~1.0 s -- and it
needs nothing beyond torch, so it works on any machine with an NVIDIA card.
`run_live` already uses it by default; see
[inference/document/HARDWARE.md](inference/document/HARDWARE.md).

This section is about SSCNet's own `datautil.cu` kernels,
`FrameLoader(encoder='cuda')`, which are kept for comparison and measure
**~1.13 s/frame** here -- slower than scipy, because the transform brute-forces
~15,600 candidates per voxel. (An earlier note in this file claimed 285 ms;
that does not reproduce.) The prebuilt `data/utils/DataProcess*.so` and
`data/utils/build/libdatautil.so` come down with the data and work as-is on a
machine like the one above. Check:

```bash
python -c "from inference.frame_loader import load_cuda_encoder as l; print(l())"
# <module 'DataProcess' ...>   -> usable;   None -> rebuild
```

`encoder='auto'` resolves to `'torch'` whenever a CUDA card is visible and to
`'numpy'` otherwise, so it never picks this path; ask for `encoder='cuda'` by
name.
To rebuild (needs a system CUDA toolkit and gcc-12; `CMakeLists.txt` hardcodes
`/usr/bin/gcc-12`):

```bash
sudo apt install nvidia-cuda-toolkit gcc-12 g++-12 cmake
conda activate CleanerS
cd ~/CleanerS/data/utils
mkdir -p build && (cd build && cmake .. && make)      # -> build/libdatautil.so
python setup_datautil.py build_ext --inplace          # -> DataProcess.cpython-37m-*.so
```

## 6. Optional: the D455 camera

`pyrealsense2` from `requirements.txt` bundles its own librealsense (libusb backend),
so no kernel module is needed. If the camera is not found without `sudo`, install
librealsense's udev rules (`config/99-realsense-libusb.rules` in
https://github.com/IntelRealSense/librealsense into `/etc/udev/rules.d/`, then
`sudo udevadm control --reload-rules && sudo udevadm trigger`) and replug.

```bash
./reconstruction_GT/1_check_camera.sh      # USB 3? IMU?
```

**No camera?** Every room's sweep is recorded, and a `.bag` replays through the
same pipeline the live stream uses -- same alignment, same intrinsics, same
depth scale, plus the accelerometer it was recorded with:

```bash
python -m inference.run_live --cfg ./cfgs/NYU/voxelSSC.yaml \
    --pretrained_path ./checkpoint/CleanerS_ckpt.pth \
    --source bag:captures/room07/scan/scan.bag --display --colour all
```

Results from the two rooms already captured:
[reconstruction_GT/document/FINDINGS.md](reconstruction_GT/document/FINDINGS.md).

Then [USEFUL_COMMANDS.md](USEFUL_COMMANDS.md) lists every command this fork
adds, grouped by what you are trying to do;
[reconstruction_GT/document/README.md](reconstruction_GT/document/README.md) is
the capture → GT → evaluation runbook, and
[inference/document/README.md](inference/document/README.md) the module
reference.

## Optional: the thesis writing (private)

The thesis report, logbook and poster sources live in a separate **private**
repo, cloned into `thesis/` (which this repo git-ignores). It is only for
writing the report: no code, data, inference or evaluation step reads it, and
everything above works without it. It needs access to the private repo.

```bash
cd ~/CleanerS/CleanerS
git clone git@github.com:adrianle2004/cleaners-thesis.git thesis
```

Commit and push thesis changes from inside `thesis/`; they never go to this repo.

## Day-to-day

```bash
# code
git pull                                 # your fork
git fetch upstream                       # the original authors' repo, if it ever changes

# after EVERY commit that touched a capture or a dataset folder
python3 tools/hf_data.py push --dry-run  # anything stale?
python3 tools/hf_data.py push            # send it
```

`captures/*/scan/scan.bag`, `captures/*/scan/room*.ply` and `checkpoint/*.pth` are
git-ignored; everything else under `captures/` (photos, depth, `meta.json`, `gt/`)
is committed normally. Regenerable outputs (`outputs/scannet*`, `custom_visual_pred/`,
`visual_pred/`) are stored nowhere; rebuild them with the scripts that made them.

**The push is not optional.** A commit routinely moves the git half of a
capture while leaving the HF half behind — re-fusing a scan rewrites both
`trajectory.txt` (git) and `room.ply` (HF) — and the mismatch is silent: a
fresh `pull` gives you an annotation that no longer sits on its mesh. Run the
dry-run after committing and push whatever it lists; `DATA.md` has the pairs
that move together.
