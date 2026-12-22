# MediGesture

Webcam demo for 20 gesture labels and Idle. The demo translates a gesture into
a phrase. Ask the signer to confirm it before relying on the translation.

## Start on Windows

Use 64-bit Python 3.10 or 3.11. The Windows py launcher is optional. In the extracted
runnable package, double-click **run_windows.bat**. The first run creates a
virtual environment and installs packages using the internet. Later runs reuse it.

For a Git checkout, fetch the actual model weights first. A 132-byte .keras file
is only a Git LFS pointer. The runnable package already includes the weights.

```sh
git lfs install
git lfs pull
```

For manual setup in a Python 3.10 or 3.11 environment, run the following commands.

```sh
python -m pip install -r requirements.txt
python webcam_demo.py
```

Use the original model, scaler and label file together. Only load model bundles
and pickle files from sources you trust. The separate PyTorch training experiment
uses requirements-torch.txt and does not supply the webcam checkpoint.

## Check the camera

1. Face the camera with your shoulders and elbows visible. Keep both hands down.
   After six consecutive resting frames, the banner should show **Idle - no gesture**.
2. If you rest your hands on a desk, press **I** while resting and stay still
   for the 30-frame calibration. **C** clears that profile. It lasts one session.
3. Perform a sign through the buffering period. Keep the active hand visible.
   The published checkpoint uses 30 frames. Three consistent, decisive windows
   confirm a label. Return to rest between signs.
4. **Unclear** means repeat the sign. The banner shows the closest match and
   why it was held back (low confidence, close match, or hand not near head).
   **D** toggles raw model rankings, frame luminance, FPS, and mode.
   **L** toggles adaptive low-light boost (on by default; only activates in dim
   rooms). **M** switches between **Strict** (`0.55 / 0.30 / 3`) and
   **Sensitive** (`0.45 / 0.18 / 2`). **Q** or Escape closes the demo.

If tracking is lost, the demo clears the last gesture. It distinguishes a missing
person, untracked hands (tolerating brief 1-2 frame dim-light flickers), uncertain
predictions, and Idle. A stationary hand at the forehead can still be a sign.
For another camera use `--camera 1`. Use `--sensitive` to start in Sensitive
mode, `--no-low-light` to turn off adaptive low-light boost, or `--det-conf` /
`--track-conf` (defaults `0.45` / `0.35`) to tune MediaPipe confidence.
The default Strict settings `--threshold 0.55 --margin 0.30 --stable 3` require
a confident winner and a clear gap to second place on both instantaneous and
smoothed scores. Loosening thresholds can increase false labels.

## Diagnose a dataset

The input is raw MediaPipe keypoints in Dataset_Keypoints/<class>/<video>.npy.
Each row has 132 pose and 126 hand features. Use the exact folder names from
classes.txt, including I_have_headche. The UI corrects the spelling for display.

```sh
python -m unittest discover -s tests -v
python check_current_accuracy.py --keypoints_dir Dataset_Keypoints --audit-only
python check_current_accuracy.py --keypoints_dir Dataset_Keypoints --report replay.json
```

The audit lists potential duplicate recordings. Similar trajectories are leads
for manual review. They do not establish which label is correct. The replay
compares both webcam policies on the same model outputs and counts near ties.
The original checkpoint has no saved video split, so this is a diagnostic.
With a new bundle the saved validation list is used unless you pass `--all`.

## Optional retraining

The shipped weights stay unchanged. For new training, use several people,
camera distances and postures. Capture genuine neutral recordings, including
seated rest and natural small movements. Trim active gesture recordings to the
sign. Include at least two distinct videos per class to allow a split. For a
test of new users, reserve separate signers outside this training directory.

```sh
python extract_keypoints.py --input_dir Dataset --output_dir Dataset_Keypoints
python webcam_demo.py --save-idle Dataset_Keypoints/Idle
python train_model.py --keypoints_dir Dataset_Keypoints --output-dir trained
python check_current_accuracy.py --keypoints_dir Dataset_Keypoints --model-dir trained
python webcam_demo.py --model-dir trained
```

With --save-idle, each successful I calibration writes one raw keypoint clip
to the indicated directory. Normal use saves no video or keypoints. Review any
conflicting labels before training. Training splits whole recordings before
generating windows or augmenting. It uses only real Idle clips. The scaler is
fitted on training windows. Use a fresh output directory for each run.
