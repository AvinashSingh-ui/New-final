# MediGesture

Translate one of 20 gestures into a short phrase using a webcam. This student
demo can confuse gestures. Ask the signer to confirm the phrase before using it.
The app does not diagnose illness.

## Start on Windows

1. Install 64-bit Python 3.10 or 3.11. Extract the entire runnable ZIP into
   a fresh folder. Keep the model files together.
2. Double-click **run_windows.bat**. The first start needs internet to install
   packages. The launcher works with python.exe even when py is missing.
3. Check that the title says **Full 20 + Idle (hybrid)**. Center yourself with
   your head, shoulders, elbows and hands visible. Step back for lower body gestures.
4. Rest your hands on your desk or lap, press **I** and stay still for 30 frames.
   Wait for **Idle calibrated**. Perform one sign for 2–3 seconds and lower your
   arms. Wait for **Idle** before the next sign.

**Low-light boost** starts automatically. It brightens dim frames, reduces noise,
and enhances local contrast before landmark detection. The badge appears when
the filter is active. If the screen says **Too dark**, add a little front light.
Use **D** to see brightness, scores and frame rate. The scores are model outputs,
not measured accuracy. **Unclear** means to return to Idle and repeat.

| Key | Action |
| --- | --- |
| I / C | Calibrate resting posture / clear it |
| D | Toggle diagnostic information |
| L | Toggle automatic low-light enhancement |
| M | Switch Strict / Sensitive. Sensitive can produce more false labels. |
| Q or Esc | Quit |

Normal webcam use saves no video or keypoints. The optional argument
`--save-idle Dataset_Keypoints/Idle` writes a keypoint clip after each successful
calibration. Close other apps using the camera if it will not start.

## Check your webcam

Double-click **test_all_20.bat** or run `python webcam_demo.py --verify`.
Calibrate with I and wait for the message to clear. Follow each prompt and
press **Space**. After one second, perform the gesture for about 3.5 seconds.
Hold the pose or repeat the movement until the result appears. Lower your
hands before starting the next test. The check includes Idle and all 20
gestures. Q exits early. A trial without a clear result stays unclear.

Each run saves a local `camera_check_*.csv` with the prompt, prediction,
other labels shown, frame count and measured brightness. The prompt does
not enter the classifier. No video is written. Run this once in your usual
light and once in dim light to compare results for your own camera.

### Telling similar signs apart

In this dataset, for **headache** raise your hands to your forehead or temples,
then open them outwards. For **ear pain** point near the ears at ear height,
then open your hands. Show the initial contact location clearly before
opening your hands. For **eye pain** point just below your eyes without
touching them. For **fever** hold a flat palm across the forehead.
These are examples from this project, not a universal signing system.

## Supported gestures

| | Phrase | | Phrase |
| ---: | --- | ---: | --- |
| 1 | Need medicine | 11 | Shoulder pain |
| 2 | Need rest | 12 | Throat infection |
| 3 | Feel dizzy | 13 | Headache |
| 4 | Feel nauseous | 14 | Tingling hands |
| 5 | Back pain | 15 | Arm pain |
| 6 | Body itching | 16 | Cough |
| 7 | Chest pain | 17 | Stomach pain |
| 8 | Ear pain | 18 | Vomiting |
| 9 | Eye pain | 19 | Knee pain |
| 10 | Fever | 20 | Shivering |

Idle is separate. The spelling of every dataset folder must match
`classes.txt`, including `I_have_headche`.

## Models

- The runnable package includes **gestures.npz** and the original Keras
  checkpoint and scaler. The new temporal network learned 19 gestures and Idle from
  clean keypoints and synthetic dim replays where available. No usable
  dizziness clips were available. **Feel dizzy** still uses the original
  checkpoint. Its recognition quality is unverified. The new Idle class uses
  reviewed resting intervals removed from gesture training windows. The app
  also checks arm position and offers session calibration.
- Both models see the same 22-frame interval. The original network receives
  30 resampled positions. The new network averages original and mirrored views.
  The new 124-feature encoder includes signed vertical offsets and distances
  from wrists and fingertips to eyes, ears and an estimated forehead location.
  The blend preserves the original dizziness score. For the other 20 outputs
  (19 signs plus Idle), the two models have equal weight.
  Strict mode requires four consecutive predictions with score at least 0.60
  and a lead of at least 0.25 over the next label. A direct switch between
  ear pain and headache requires eight consistent predictions. Returning to
  Idle clears this requirement. Brief wrist jitter is tolerated while the
  arms are down. Persistent low movement remains eligible for recognition.
- A portable checkpoint trained with all 20 signs works by itself. Adding
  `--idle-clips` when training includes a learned Idle class too. Incorrect label order or incompatible weights
  stop loading.
- The GitHub branch keeps personal recordings, split manifests and new weights
  private. For a source checkout, copy the runnable package's `gestures.npz`
  beside `webcam_demo.py` and run `git lfs install` and `git lfs pull` to
  obtain the original Keras files. Only load trusted Keras bundles and scalers.
  Without the portable weights the app starts **Legacy 20 + Idle** with a
  console notice. A Git LFS pointer alone cannot run inference.

Optional PowerShell commands are shown below.

```powershell
.\run_windows.bat --camera 1
.\run_windows.bat --legacy
.\run_windows.bat --focus10
.\run_windows.bat --weights path\to\gestures.npz
```

The old ten-sign mode needs `focus10.npz`. A custom Keras bundle can be
opened with `--model-dir`. Keep its classes, model and scaler together.

## Train and replay

Use a separate folder per label, unique clip names and at least five distinct
recordings per gesture. Capture a variety of signers and lighting. Reserve
different signers for final evaluation when possible. For a new dataset with
all 20 gestures, use the following in a Python 3.10 or 3.11 environment.

```powershell
python -m pip install -r requirements.txt
python extract_keypoints.py --input_dir Dataset --output_dir Dataset_Keypoints
python dim_replay.py Dataset DimTrain --gain 0.22
python train_focus.py Dataset_Keypoints --full --dim DimTrain --manifest local_split.json --new-split --output retrained.npz
python evaluate_focus.py Dataset_Keypoints --full --manifest local_split.json --weights retrained.npz --split val --variant DimTrain
python dim_replay.py Dataset DimTest --gain 0.14
python evaluate_focus.py Dataset_Keypoints --full --manifest local_split.json --weights retrained.npz --split test --variant DimTest
python webcam_demo.py --weights retrained.npz
python -m unittest discover -s tests -v
```

Review duplicates and conflicting labels before creating a split. Store
variants under the same relative filenames in separate directories. The split
applies to each recording before windowing or augmentation. Keep it fixed
and omit `--new-split` for repeated runs. The loader verifies fingerprints.
Select settings on validation data and reserve test data for the final report.

For dedicated recordings of resting posture, supply an `Idle` folder and
add `--idle-clips` to the training command. Alternatively, pass
`--rest-segments rest_split.json` with the matching original manifest and
recordings. The annotation file maps the SHA-256 digest of each reviewed
little-endian float32 recording to its split, inclusive start frame and
exclusive stop frame. Training removes the reviewed intervals from symptom
windows. Add the same option to evaluation to score these spans separately.
An Idle trial must end in Idle with no confirmed symptom. The trainer also
accepts `--extra-dim` for a second folder of training-only replays.

If only dizziness data is missing, use `--partial` instead of `--full` during
training. This produces a supplement that needs the original Keras checkpoint
for full webcam inference. Evaluate that combination with `--full` and the
supplement alone with `--specialist`. The original checkpoint may have seen
test recordings. Only the supplement has a known recording split. Without
either training flag the previous Focus 10 training workflow remains available.

The replay report counts the most frequent confirmed label per recording.
A tie or no confirmation counts as an abstention. The last column records
any incorrect display, including a transient error before a correct result.
A class with zero clips has no evaluation evidence. Synthetic dimming uses
pixel gain, noise and blur. It cannot establish performance in a specific room.
Archived plots and earlier training scripts describe historical experiments.
