# MediGesture

Translate a gesture into a short phrase with a webcam. This is a student demo.
Confirm every phrase with the signer. The app can confuse similar movements,
particularly in poor light. It cannot diagnose a condition.

## Run on Windows

1. Use 64-bit Python 3.10 or 3.11. Python 3.10.11 works with the pinned package versions.
2. Extract the **entire runnable ZIP** to a new directory. Keep `focus10.npz` beside
   `webcam_demo.py`. Double-click **run_windows.bat**. The first start needs internet
   for installation. The launcher detects `python.exe` even when `py` is unavailable.
3. Confirm that the title says **Focus 10 + Idle**. Face the camera, centered,
   with your shoulders, elbows and both hands in view. Keep your hands down.
   Press **I** and stay still for 30 frames. Wait for **Idle calibrated**.
4. Do one gesture for about 2–3 seconds, then lower both hands. Wait for **Idle**
   before the next gesture. If the banner says **Too dark**, move a light in front
   of you. A bright window behind you can hide details in your fingers.

If the camera is busy, close other camera apps. To try another camera or the original
20-gesture model, open PowerShell in the extracted folder and use one of these commands.

```powershell
.\run_windows.bat --camera 1
.\run_windows.bat --legacy
```

## Running from source

The source branch keeps private checkpoints and recording manifests out of Git.
Copy your own `focus10.npz` beside the demo, use `--weights path/to/model.npz`, or
train the model below. The default script loads Focus 10 when present. Without
the file, an available legacy bundle starts with a console warning and **Legacy 20**
in the title. The original Keras models require Git LFS. The runnable package
already contains both modes.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe webcam_demo.py
```

For a legacy Git checkout, use `git lfs install` and `git lfs pull`. A small LFS
pointer is insufficient. Only load trusted legacy bundles since they include pickles.

## Controls and feedback

| Key | Action |
| --- | --- |
| I | Learn your neutral posture for this session. Rest your hands on your desk or lap. |
| C | Clear calibration and gesture history. |
| D | Toggle debug scores, frame brightness, FPS and mode. These scores are model outputs. |
| L | Toggle automatic low-light boost. The blackout warning remains active. |
| M | Toggle Strict and Sensitive. Sensitive can display more incorrect labels. |
| Q or Esc | Quit. |

**Idle** means arms are lowered or your calibrated rest pose matches for six
consecutive frames. **I need rest** is a separate deliberate gesture. Lost
tracking, darkness, an unsupported movement and a close prediction have their own
states. **Unclear** means to lower your arms, wait for Idle and repeat. Only
debug mode shows the top guesses for uncertain results.

No video or keypoints are stored during normal webcam use. The optional command
`python webcam_demo.py --save-idle Dataset_Keypoints/Idle` saves one raw
keypoint clip per successful I-key calibration in that folder.

## Focus 10

The ten phrases are need rest, cough, fever, stomach pain, chest pain, shoulder
pain, throat infection, tingling hands, arm pain and headache. The network handles
other examples with an internal rejection output. Idle comes from the posture
detector and optional session calibration.

The input has 33 pose points with visibility and two hands with 21 points each.
The feature encoder uses shoulder-relative coordinates, torso height and hand
contact distances. Pose fingertips cover missing hand detail. A temporal
convolution and self-attention layer process 22 frames at a time. The webcam
averages predictions from both handedness views. Strict mode requires a minimum
score of 0.70, a margin of 0.30 and five consecutive decisive predictions.
The legacy model uses 30 frames, a 0.55 threshold, a 0.30 margin and three
predictions. Sensitive mode uses 0.45, 0.18 and two predictions.

The camera limits the long dimension to 640 pixels and meters the center when
the background is much brighter. Dim frames receive gamma correction, bilateral
denoising and local contrast enhancement. Near-black frames clear the prediction.
The mirror effect applies only to the preview.

## Train and evaluate on your own recordings

Use a folder per label and a unique name per clip. Keep all signs in
`focus_model.LABELS` except `Other`, plus examples of other gestures in
separate folders. Match the exact spellings in `classes.txt`, including
`I_have_headche`. Collect at least five distinct recordings per folder, preferably
many more across people, rooms and camera positions. Keep a separate group of
signers for checking performance on new people.

```powershell
python extract_keypoints.py --input_dir Dataset --output_dir Dataset_Keypoints
python dim_replay.py Dataset DimTrain --training-blur --gain 0.25
python train_focus.py Dataset_Keypoints --dim DimTrain --manifest local_split.json --new-split --output retrained.npz
python evaluate_focus.py Dataset_Keypoints --manifest local_split.json --weights retrained.npz --split val
python dim_replay.py Dataset DimTest --gain 0.22
python evaluate_focus.py Dataset_Keypoints --manifest local_split.json --weights retrained.npz --split test --variant DimTest
python webcam_demo.py --weights retrained.npz
python -m unittest discover -s tests -v
```

Review flagged duplicate recordings before training. Keep each dim replay at the
same relative path as its source keypoints. Use separate output folders. A split
is assigned to the source before sampling windows or fitting normalization.
A new manifest checks clip content and prevents accidental changes to the split.
Omit `--new-split` to reuse it. Validation selects the checkpoint. Reserve the
test split until the settings are fixed. Dim replays are synthetic stress tests
and do not demonstrate performance on a particular webcam.

The evaluation counts the most frequent confirmed phrase in each clip. A tie
or no confirmed phrase counts as an abstention. The last column counts clips
with any wrong display, even if the most frequent phrase was correct. For Other,
abstention is the desired outcome.

## Legacy tools

`train_model.py`, `train_transformer.py`, `check_current_accuracy.py`, the old
evaluation documents and graphs belong to the earlier experiments. They do not
measure Focus 10. Use `--model-dir` for a custom Keras bundle, keeping its
class file, scaler and model together. The PyTorch experiment has separate
requirements.
