# Marine Edge

How much fish detection accuracy do we lose by running a smaller model on a CPU?

On 40 labelled underwater images, a mixed INT8 version of YOLO11n missed one more fish than FP32 and produced two fewer false positives. Under simulated blur it missed five more fish. The extra throughput is useful, but I would keep FP32 as the reference for a field trial.

![Three temporary fish tracks in a grayscale MOUSS survey frame](demo/preview.jpg)

[Watch the short tracking demo](demo/tracks.mp4) · [Read the experiment](EXPERIMENT.md) · [Inspect the raw timings](reports/fp32.csv)

## Start here

Extract the entire archive and open **index.html** in Edge or Chrome. Switch the tracking demo between FP32 and Mixed INT8, open the corresponding track log, select a benchmark condition and adjust the review costs. The two clips show the same 34 frames. The benchmark table measures single-pass detection separately. The page reads the bundled benchmark. There is no sign-in, upload or remote inference service.

To run inference, use 64-bit Python 3.12. No NVIDIA GPU, model download or API token is needed. The first package installation needs internet access. From an Anaconda Prompt on Windows, change into the extracted folder containing monitor.py and run these commands.

    conda create -n marineedge python=3.12 -y
    conda activate marineedge
    python -m pip install --only-binary=:all: -r requirements.txt
    python monitor.py --out runs/first

For Linux, create an isolated environment with python3.12 -m venv .venv and activate it with source .venv/bin/activate. Use the same pip and monitor commands above.

Open runs/first/tracks.mp4 and compare the IDs with tracks.csv. Tracking uses extra image crops to recheck missing or merged detections. The benchmark measures the single-pass detector only. The monitor refuses to overwrite an existing directory. Choose a fresh output name each time. The included 34-frame sequence plays at 5 fps for inspection. Playback speed is independent of measured inference throughput.

### Process a local recording

    python monitor.py --input "D:\Footage\survey.mp4" --model int8 --limit 600 --fps 25 --out runs/survey01

Use a trusted local MP4, MOV or AVI. Set --fps to the intended output playback rate. Audio is discarded. The CSV uses one-based frame numbers and pixel coordinates in the original image. A weak match means that an existing track continued with lower confidence. A blank ID means there was no visible track. A new ID can refer to a fish seen earlier.

### Repeat the comparison

    python benchmark.py
    python dashboard.py

Open http://127.0.0.1:8766 and refresh after a benchmark. Stop the optional server with Ctrl+C. GET /api/metrics returns the same numbers as reports/metrics.json. The server displays the bundled tracking example and latest local benchmark. It does not publish new recordings. Benchmark runs replace the CSV, JSON and JS files in reports. The original measurements remain in EXPERIMENT.md.

### Rebuild the model and test

    python -m pip install --only-binary=:all: -r requirements-dev.txt
    python calibrate.py
    python -m pytest -q

Calibration writes reports/rebuilt-int8.onnx separately. Compare it with models/fish-int8.onnx using Get-FileHash in PowerShell. The bundled model and the rebuild matched byte for byte in the reference environment. Library and CPU differences can change calibration. The monitor only loads the two packaged models. Use the original archive to recover any damaged asset.

## Pipeline

~~~mermaid
flowchart TD
    A[Local frames] --> B[Grayscale and letterbox]
    B --> C[OpenVINO CPU inference]
    C --> D[Box filtering and coordinate mapping]
    D --> E[Kalman prediction and two-stage association]
    E --> F[Annotated video and track log]
    D --> G[Match detections to labelled boxes]
    G --> H[Per-frame logs and benchmark dashboard]
    I[16 calibration images] --> J[ONNX Runtime quantisation]
    J --> C
~~~

The upstream detector is Michael Akridge’s pretrained grayscale YOLO11n. This repository adds the CPU comparison, calibration workflow, tracking implementation, local reporting and cost model. See [attribution and terms](NOTICE.md) before redistribution. See [local use and safety](SECURITY.md) before working with private footage.
