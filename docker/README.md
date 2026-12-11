# Running biv-me with Docker

The image contains biv-me, its Python environment (PyTorch for CUDA 12.8, nnU-Net v2), the deep learning
weights, and the demo case.

## Before you start

- **Disk:** about 25 GB free in Docker's data directory for the first build.
- **GPU (optional):** without one, biv-me runs on the CPU, but segmentation is much slower. GPU users need an
  NVIDIA driver that supports CUDA 12.8 (version 570 or newer; `nvidia-smi` shows the supported CUDA version), plus:
  - **Linux:** the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/),
    configured for Docker.
  - **Windows 11 with Docker Desktop (WSL 2):** nothing else. Install the NVIDIA driver on Windows, not inside
    WSL. (Untested.)
  - **macOS:** no GPU support.

  Check it with `docker run --rm --gpus all ubuntu nvidia-smi`, which should print your GPU.

The commands below use `--gpus all`. Leave it out if you have no GPU.

## 1. Build the image

```bash
docker build -t biv-me .
```

The build also downloads the weights (1.75 GB) from the Dropbox link mentioned in the root README.

The built image takes about 19 GB of disk.

## 2. Run the demo

```bash
mkdir -p ~/biv-me-data
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v ~/biv-me-data:/data biv-me demo
```

This copies the bundled `patient1` DICOMs into `~/biv-me-data/dicoms` (if they aren't there yet) and runs
`main.py` on them, which takes about 2–3 minutes on a GPU. The results go to
`~/biv-me-data/fitted-models/test-run/patient1`; compare them with the reference models in the repository at
`demo/fitted-models/example`. Running `demo` again in the same folder skips the case (see
[Running a case again](#running-a-case-again)).

Every command here mounts one host folder (`~/biv-me-data`) at `/data` and runs as your own user
(`--user "$(id -u):$(id -g)"`), so the output files belong to you and not to root.

## 3. Run on your own data

Put each case in its own folder, `~/biv-me-data/dicoms/<case>/`, then process them all:

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v ~/biv-me-data:/data biv-me
```

To run one case, or to use your own config, give the full command:

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v ~/biv-me-data:/data biv-me \
    python main.py -config /data/my-config.toml -case case1
```

### Where the outputs go

```
~/biv-me-data                                (/data in the container)
├── dicoms/<case>/...                        input: one folder of DICOMs per case
├── processing/<batch_ID>/<case>/            intermediate files (view selection, segmentations, images)
├── states/<batch_ID>/<case>/<analyst_id>/   view predictions and logs
├── guidepoints/<batch_ID>/<case>/           GPFiles + SliceInfoFile.txt
├── fitted-models/test-run/<case>/           fitted models (.txt, .vtk), html plots
└── analysis/                                suggested place for analysis outputs
```

`batch_ID` defaults to `test-run`. Fitted models always go to `[output_fitting] output_directory`
(default `/data/fitted-models/test-run`), so if you change `batch_ID`, change that setting too.

### Running a case again

With the default `overwrite = false`, a case is skipped entirely if
`guidepoints/<batch_ID>/<case>` exists. That folder is created as soon as preprocessing starts, so a failed or
interrupted run also leaves the case skipped. To redo a case, either:

- delete `guidepoints/<batch_ID>/<case>` and `fitted-models/test-run/<case>`, or
- set `overwrite = true` in both `[output_pp]` and `[output_fitting]`.

## Change the settings

The image uses its own config, `docker/config.toml` in the repository. It matches the demo config except:

- **All paths are under `/data`**, so results are saved in `~/biv-me-data`.
- **`correct_mode = "automatic"`**, because the container has no screen for the view-correction window (see
  [Manual view correction](#manual-view-correction-gui)).

To use different settings:

1. Save a copy of the image's config to `~/biv-me-data`:

   ```bash
   docker run --rm biv-me cat configs/config.toml > ~/biv-me-data/my-config.toml
   ```

2. Edit `~/biv-me-data/my-config.toml`. Keep every path under `/data` or inside the image: the container can't
   see the rest of your disk.
3. Run with `-config /data/my-config.toml`, as in [step 3](#3-run-on-your-own-data). The container sees
   `~/biv-me-data` as `/data`.

## Analysis

The scripts and options are the same as in the main README, except for paths: give `-mdir` and `-o` a path under
`/data`, such as `-o /data/analysis/volumes`. The results then appear in `~/biv-me-data/analysis/volumes`. A
relative path like the main README's `-o example_volumes` writes inside the container, and the results are deleted
when it exits.

```bash
docker run --rm --user "$(id -u):$(id -g)" -v ~/biv-me-data:/data biv-me \
    python analysis/compute_volume.py -mdir /data/fitted-models/test-run -p 1 -o /data/analysis/volumes
docker run --rm --user "$(id -u):$(id -g)" -v ~/biv-me-data:/data biv-me \
    python analysis/compute_global_circumferential_strain.py -mdir /data/fitted-models/test-run -p 1 -ed 0 -o /data/analysis/strains
docker run --rm --user "$(id -u):$(id -g)" -v ~/biv-me-data:/data biv-me \
    python analysis/compute_global_longitudinal_strain.py -mdir /data/fitted-models/test-run -p 1 -ed 0 -o /data/analysis/strains
docker run --rm --user "$(id -u):$(id -g)" -v ~/biv-me-data:/data biv-me \
    python analysis/compute_wall_thickness.py -mdir /data/fitted-models/test-run -o /data/analysis/thickness
```

Volumes and strains take seconds. Wall thickness is much slower: about 6–7 minutes for the 25-frame demo case.

The main README's postprocessing script `detect_intersection.py` is not available. It was removed from the code
in commit `a8b7c21`.

## Interactive notebook

1. Put a case in `~/biv-me-data/dicoms/<case>/`. For the demo case, run this from the repository folder:

   ```bash
   mkdir -p ~/biv-me-data/dicoms && cp -r demo/dicoms/patient1 ~/biv-me-data/dicoms/
   ```

2. Start JupyterLab:

   ```bash
   docker run --rm --gpus all --user "$(id -u):$(id -g)" -v ~/biv-me-data:/data -p 127.0.0.1:8888:8888 biv-me notebook
   ```

3. Open the `http://127.0.0.1:8888/lab?token=...` link printed in the terminal, then open `main_interactive.ipynb`.
   For your own data, change the cell that sets `case = 'patient1'`. To use your own config, change the cell that
   sets `config_file` to `'/data/my-config.toml'`.
4. Stop JupyterLab with Ctrl+C in the terminal.

Good to know:

- The notebook stops if the case has already been processed in `~/biv-me-data`, for example by `demo`. To run
  it again, delete `processing/test-run/<case>` and `guidepoints/test-run/<case>` there.
- Your results in `~/biv-me-data` are kept, but edits to the notebook itself are lost when the container stops.
  To keep them, use **File > Download** in JupyterLab, and upload the file again next time.
- `-p 127.0.0.1:8888:8888` makes JupyterLab reachable only from your own machine. A plain `-p 8888:8888` would
  publish it on every network interface.

## Manual view correction (GUI)

By default the container picks the views automatically. To check and correct them yourself in a window, you need a
config with `correct_mode = "manual"`, and the container must be able to open windows on your screen.
`correct_mode = "adaptive"` opens the window only when a view is missing or uncertain, and needs the same setup.

1. Create the config once:

   ```bash
   docker run --rm biv-me cat configs/config.toml \
       | sed 's/^correct_mode = "automatic"/correct_mode = "manual"/' > ~/biv-me-data/manual-config.toml
   ```

   For adaptive mode, change `correct_mode = "manual"` to `correct_mode = "adaptive"` in this command. Keep the
   file name, so the commands below work as they are.
2. Run the command for your system (below). Use a case that hasn't been processed yet: a processed case is skipped
   and the window never opens (see [Running a case again](#running-a-case-again)).
3. When the window opens, check the views, click **Press to save view selections**, and close the window. The
   pipeline then continues with segmentation and fitting. Your choices are saved in `states/` (see
   [Where the outputs go](#where-the-outputs-go)).

**Linux** (tested on an X11 desktop):

```bash
xhost +local:
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v ~/biv-me-data:/data \
    -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix biv-me \
    python main.py -config /data/manual-config.toml
xhost -local:    # revoke display access afterwards
```

`xhost +local:` lets any local process open windows on your display until you run `xhost -local:` or log out.

**Windows 11 with Docker Desktop (WSL 2)** (untested). Run from a WSL terminal so the window shows through WSLg:

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v ~/biv-me-data:/data \
    -e DISPLAY -e WAYLAND_DISPLAY -e XDG_RUNTIME_DIR \
    -v /tmp/.X11-unix:/tmp/.X11-unix -v /mnt/wslg:/mnt/wslg biv-me \
    python main.py -config /data/manual-config.toml
```

PowerShell is not supported by these commands (`$(id -u)` only works in a Linux shell); use a WSL terminal.

## Testing the image

```bash
docker/smoke_test.sh            # tests biv-me:latest; pass another tag as the first argument
```

It runs `demo` on the GPU, checks the outputs (GPFiles, one model per frame, html plots, file ownership),
checks LV/RV volumes are within 2% of `demo/fitted-models/example`, and runs the pytest suite inside the image.
biv-me doesn't need to be installed on the host.
