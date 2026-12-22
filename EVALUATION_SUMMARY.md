# Interpreting the MediGesture evaluation

## Historical plots

The archived confusion matrix in evaluation_graphs/01_confusion_matrix.png shows
about **0.01 on the Idle diagonal**. Its labels were created using a flawed
procedure. The previous trainer labeled the first and last windows of gesture
recordings as Idle while also using those windows as gestures. It split overlapping
windows after augmentation, which could put frames of a single recording in
both training and validation. The old web camera code also hid the Idle label.

These graphs cannot establish real-world Idle recall. The current code preserves
the original weights and handles resting posture independently of the network.
No new accuracy claim is implied by this change.

## Evaluation with the updated code

Use the commands in README.md. The replay reports the following measures.

- **Raw classifier scores** compare the network's top class with the folder
  label for each window. Adjacent windows share most of their frames.
- **Clips with a match** count recordings with at least one matching label.
- **Clips with another gesture** count recordings that emit a different
  non-Idle gesture at least once. A clip can count in both categories.
- **Close pairs** count windows with a top-two probability gap below 0.30.
  The display can withhold a label even when the model has a top choice.

Inspect abstentions and missed signs along with errors. For example, a silent
display can produce no incorrect symptoms while missing every sign. Count
false symptom displays during separately labeled neutral recordings and check
the time taken to return to Idle. Keep recordings from new users separate
from development and tuning data for a final evaluation.
