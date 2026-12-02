# LocateAnything: Open-Vocabulary Grounding in X-AnyLabeling

## Overview

[LocateAnything](https://huggingface.co/nvidia/LocateAnything-3B) is a vision-language grounding model that returns boxes and points using normalized coordinates. X-AnyLabeling integrates it through X-AnyLabeling-Server, so inference runs in a dedicated server environment and the client receives standard annotation shapes.

LocateAnything supports several remote tasks:

| Task | Input | Output |
| --- | --- | --- |
| Detection | Object categories such as `person, car, bicycle` | Rectangle boxes |
| Grounding | A natural-language phrase such as `people wearing red shirts` | Rectangle boxes |
| Pointing | A phrase such as `the traffic light` | Point shapes |
| Text Detection | No text prompt | Text boxes with recognized text stored in shape descriptions |

## Visual Demo

<table>
<tr>
<td width="60.4%" align="center" valign="top">
<video src="https://github.com/user-attachments/assets/814e042c-baf4-41ba-b7c9-655e909f82d6" autoplay loop muted playsinline controls width="100%"></video>

<b>Dense Object Detection</b><br>
<sub>LocateAnything performs diverse localization tasks under a unified VLM — document understanding, GUI grounding, dense object detection, and OCR.</sub>
</td>
<td width="39.6%" align="center" valign="top">
<video src="https://github.com/user-attachments/assets/154b5f61-e26e-451b-9518-88c63d437cc4" autoplay loop muted playsinline controls width="100%"></video>

<b>Fast Decoding Speed</b><br>
<sub>Parallel Box Decoding (PBD) vs. Quantized Coordinate Decoding — PBD predicts each bounding box atomically in a single forward pass for substantially faster throughput.</sub>
</td>
</tr>
</table>

## Server-side

### Installation

Create or reuse a dedicated environment for LocateAnything. Do not install it through the server `[all]` extra, because LocateAnything requires `transformers>=4.50,<5`, while some other server models require Transformers 5.x.

```bash
conda activate locateanything
cd /path/to/X-AnyLabeling-Server

pip install --upgrade uv
uv pip install -e .[locateanything]
```

Make sure PyTorch is installed with the CUDA version that matches your machine. The server extra installs the X-AnyLabeling-Server core dependencies plus:

```text
transformers>=4.50,<5
peft
```

### Enable the Model

In X-AnyLabeling-Server, enable LocateAnything in `configs/models.yaml`:

```yaml
enabled_models:
  - locateanything
```

The model config is located at:

```text
configs/auto_labeling/locateanything.yaml
```

Common parameters:

| Parameter | Default | Description |
| --- | --- | --- |
| `model_path` | `nvidia/LocateAnything-3B` | Hugging Face model id or local model path |
| `device` | `cuda` | PyTorch device, for example `cuda`, `cuda:0`, `cuda:1`, or `cpu` |
| `dtype` | `bfloat16` | Inference dtype |
| `max_image_size` | `1024` | Resize the long edge before inference |
| `max_new_tokens` | `512` | Maximum generation length |
| `generation_mode` | `hybrid` | Supported values: `fast`, `slow`, `hybrid` |
| `temperature` | `0.7` | Sampling temperature used by the original worker default |
| `verbose` | `false` | Print generation statistics in server logs |

Start the server:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Usage

Launch X-AnyLabeling, press `Ctrl+A` or click the `AI` button in the left menu bar to open the auto-labeling panel. In the model dropdown list, select `Remote-Server`, then choose `LocateAnything`.

### Detection

Use this mode when you want to find one or more object categories.

1. Select **Detection** in the task dropdown.
2. Enter object names in the text field, for example `person`, `car`, or `bicycle`.
3. Separate multiple categories with periods: `person.car.bicycle`.
4. Click **Send** to run inference.

> [!NOTE]
> LocateAnything may produce weaker results when detecting multiple target categories in one prompt. For practical annotation work, single-target detection is recommended when accuracy matters.
>
> The default `max_image_size` is set to `1024` as a conservative value for GPUs with limited memory, such as an RTX 3060 with about 11 GB VRAM. Increasing the inference resolution can improve detail, but when the visual tokens approach the GPU memory limit, prefill latency can increase sharply. In local tests, prefill time increased from roughly 1-2 seconds to about 100+ seconds at a much larger resolution. Tune `max_image_size` according to your GPU memory.
>
> If you request many targets or expect many output boxes, increase `max_new_tokens` accordingly.

### Grounding

Use this mode when the target is better described as a phrase.

1. Select **Grounding** in the task dropdown.
2. Enter a phrase such as `people wearing red shirts`.
3. Click **Send** to run inference.

### Pointing

Use this mode when you want point annotations instead of boxes.

1. Select **Pointing** in the task dropdown.
2. Enter a phrase such as `the search button` or `the traffic light`.
3. Click **Send** to run inference.

### Text Detection

Use this mode to detect scene text.

1. Select **Text Detection** in the task dropdown.
2. Click **Run**.

Text detection returns rectangle shapes with label `object`. Recognized text is stored in each shape's `description` field.

## Notes

- The model outputs coordinates as integers in `[0, 1000]`; the server maps them back to the original image size.
- Reducing `max_image_size` can greatly reduce prefill latency and GPU memory usage.
- Keep LocateAnything in a separate server environment from models that require Transformers 5.x.

## Single-Image Grounding Workflow

This section covers the workflow currently supported in X-AnyLabeling. Other
LocateAnything tasks remain available on the server but are not exposed by the
client yet.

### Behavior

Select **Remote-Server → LocateAnything**. The client then:

- locks the task to **Grounding** and hides the task dropdown;
- shows the text prompt field and **Send** button;
- hides the **Replace / Preserve** toggle and always appends, so existing
  annotations are never removed by a grounding run;
- reports `Added N annotation(s).` on success and `No matching objects found.`
  when nothing matched;
- rejects an empty prompt without contacting the server;
- refuses batch runs (`Auto Run`) for this model;
- leaves annotations untouched on connection errors, timeouts, HTTP errors and
  malformed responses.

Labels use the prompt text you typed, so one run cannot introduce unexpected
class names. Nothing is auto-saved; use the normal save action.

### Local Setup

Run the server from a trusted checkout of
[X-AnyLabeling-Server](https://github.com/CVHub520/X-AnyLabeling-Server), in its
own environment. Example paths from a Windows CUDA setup:

```bat
REM once, in the server checkout
D:\venvs\locateanything\Scripts\python.exe -m pip install -e ".[locateanything]"
```

Enable the model in `configs/models.yaml`:

```yaml
enabled_models:
  - locateanything
```

Point `configs/auto_labeling/locateanything.yaml` at local weights. Use forward
slashes; backslashes need escaping in YAML:

```yaml
params:
  model_path: "D:/yoloModel/LocateAnything-3B"
  device: "cuda"
  dtype: "bfloat16"
  task: "grounding"
  max_image_size: 1024
  max_new_tokens: 512
  generation_mode: "hybrid"
```

Then start it, bound to the loopback interface:

```bat
D:\venvs\locateanything\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In X-AnyLabeling, open the remote server settings and use
`http://127.0.0.1:8000` as the server URL. The request timeout in
`anylabeling/configs/auto_labeling/remote_server.yaml` is 180 seconds, which
covers a first-call model warm-up.

`max_image_size` trades accuracy against latency. Measured on an RTX 5080
Laptop (15.9 GiB) with a 1280x720 image: about 5.7 s at 1024, versus about 49 s
with resizing disabled. Disabling the downscale also raised prefill to ~47 s and
was not more accurate in practice.

### Verifying the Setup

Check that the server exposes the model and its tasks:

```bat
curl http://127.0.0.1:8000/v1/models
```

The `locateanything` entry must list a `grounding` task whose widgets include
`edit_text`, `button_send` and `toggle_preserve_existing_annotations`.

Notes for this integration:

- The server response for the grounding path omits a `replace` field. The
  client forces append mode for LocateAnything, which is what keeps existing
  annotations safe.
- LocateAnything is released for academic and non-profit research and
  development use only. See the
  [model card](https://huggingface.co/nvidia/LocateAnything-3B) for the license.

