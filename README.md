# Video Gaze Object Tracker

Finds where people in a video are looking and which objects hold their attention.

Give it an ordinary video file. It detects each person's head, estimates where in the scene they're looking, and matches that point to a detected object or another person. It doesn't need an eye tracker, special glasses or calibration.

## What you get

Results are saved in `results/<video name>/`:

| File | Contents |
|---|---|
| `annotated.mp4` | The video with each person's gaze line, gaze point and current target |
| `time_per_object.csv` | Seconds, share of time, number of looks and longest look, per person and object |
| `looks.csv` | Every separate look, with its start, end and duration |
| `gaze_data.csv` | Raw data for each person in each analysed frame |
| `heatmaps/` | Where attention landed, as one image per shot and one per person |

A summary is also printed when it finishes:

```
Person     Looked at            Seconds   Share  Looks
Person 1   Person 2                 3.0     77%      2
Person 1   laptop                   0.6     15%      2
Person 1   Person 3                 0.3      8%      1
```

## Install

You need Python 3.10 or newer.

```bash
git clone https://github.com/syedjafri06193/Video-Gaze-Object-Tracker-proj.git
cd Video-Gaze-Object-Tracker-proj
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads about 77 MB of models into `models/`. After that it works offline, and your videos never leave your computer.

Installing [ffmpeg](https://ffmpeg.org) is optional but recommended (`brew install ffmpeg` on a Mac). With it, the annotated video keeps its sound and plays in any player.

## Use

```bash
python -m gaze_tracker my_video.mp4
```

For a quicker first look, analyse every third frame:

```bash
python -m gaze_tracker my_video.mp4 --every 3
```

### Options

| Option | What it does | Default |
|---|---|---|
| `-o`, `--output` | Results folder | `results/<video name>` |
| `--model` | `small`, `medium` or `large` gaze model; larger is more accurate and slower | `small` |
| `--every N` | Analyse every Nth frame | `1` |
| `--region NAME:X1,Y1,X2,Y2` | Add a fixed area as a target (see below) | none |
| `--in-frame` | Gaze scoring below this counts as outside the frame, from 0 to 1 | `0.5` |
| `--device` | `cpu`, `cuda` or `coreml` | `cpu` |
| `--no-video` | Skip the annotated video | off |
| `--no-glow` | Draw lines and boxes without the heatmap glow | off |
| `--models-dir` | Where models are stored | `models` |

### Track something the detector doesn't know

The object detector knows [80 everyday things](gaze_tracker/models.py), such as laptops, cups, books, phones and TVs. For anything else that stays still on screen, such as a poster or a shelf, mark its area yourself:

```bash
python -m gaze_tracker my_video.mp4 --region "poster:0.10,0.20,0.35,0.60"
```

The numbers are left, top, right and bottom, as fractions of the frame from 0 to 1. Repeat `--region` to add more areas. Regions don't follow camera movement.

### Speed

On a 2-core cloud machine with no graphics card, the small model took about 1.3 seconds per analysed frame. Use `--every` to cut that down.

- **NVIDIA:** replace `onnxruntime` with `onnxruntime-gpu`, then add `--device cuda`.
- **Mac:** try `--device coreml`.

Neither GPU option has been tested yet.

## How it works

1. **Find heads and objects.** A DEIMv2 model finds heads and YOLOX-S finds objects.
2. **Follow them.** A tracker keeps the same ID on each head and object from frame to frame, and starts again when the video cuts to a new shot.
3. **Estimate gaze.** A Gaze-LLE model produces a heatmap of where each person is probably looking, plus a score for whether that is inside the frame.
4. **Match gaze to a target.** The heatmap's peak is the gaze point. A face there comes first, then the smallest object box containing it, then the nearest box within 2% of the frame's diagonal. A person's own body never counts.
5. **Clean up.** A 0.3-second majority vote removes flicker, and heads visible for under 0.25 seconds are dropped.

```
gaze_tracker/
  cli.py        command line options and summary
  models.py     model downloads and wrappers
  tracking.py   IDs across frames
  matching.py   heatmap to gaze point to target
  pipeline.py   first pass: analyse the video
  outputs.py    second pass: CSVs, heatmaps, annotated video
tests/          unit tests
```

Run the tests with `pip install pytest && python -m pytest`.

## Reading the results

- **`(no object)`** means the person is looking at something in the frame that wasn't detected.
- **`(outside frame)`** means they're probably looking at something off camera.
- **`person`** is someone whose head wasn't tracked, so they have no number.
- **Share** is the share of the time that person's head was visible.

## Limitations

- Gaze is an estimate based on the head, face and scene. It can't reliably separate small objects that sit close together.
- Objects outside the 80 known types may get the wrong name. In testing, desk phones were labelled "laptop".
- People get new numbers after each cut, or after about a second out of view. It doesn't recognise faces.
- Heatmaps assume the camera stays still within a shot.
- Clear footage with visible faces works best.

Don't use the results alone to judge someone's attention, honesty or performance, and get people's consent before analysing them.

## Credits

- [Gaze-LLE](https://github.com/fkryan/gazelle) by Ryan et al., CVPR 2025 (MIT)
- [gazelle-dinov3](https://github.com/PINTO0309/gazelle-dinov3) by Katsuya Hyodo: the gaze and head models used here (MIT)
- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) by Megvii (Apache 2.0)

The gaze models build on Meta's DINOv3, which has its own licence. Check its terms before any commercial use.
