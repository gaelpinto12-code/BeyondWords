# Multimodal Emotion Recognition — project handover

Status: December 2026. Research experiments 1–3 completed; experiment 4 and application planned. This repository is documentation, not a runnable implementation. See [proposal](PROJECT_PROPOSAL.md) and [exam preparation](PROJECT_QA.md).

## Purpose and scope
Classify expressed emotion in a four-second video of one speaking person into Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised (indices 0–7). Two independently trained CNNs analyze audio and face frames; late fusion combines their scores. The social motivation is assisting people who find social cues difficult, not diagnosis or reliable inference of internal feelings. The app is planned in English; the proposal is Hebrew.

## Data and reproducibility
RAVDESS: https://zenodo.org/records/1188976 ; paper https://doi.org/10.1371/journal.pone.0196391 . Speech only: 24 actors, 60 performances each, 1440 matched WAV/MP4 pairs. Neutral 96, others 192 each. Filename modality-channel-emotion-intensity-statement-repetition-actor; match modalities 03 and 02 by remaining fields, channel 01. Labels are acted expressions. English, controlled recordings, limited actors and fixed phrases limit external validity. Check dataset licensing before redistribution.

Colab notebook: `RAVDESS_Emotion_Recognition.ipynb`. Drive root `/content/drive/MyDrive/RAVDESS`. Actual full experiment directory `Experiment_3_Full_Dataset`, not `Experiment_3` (abandoned plan). Earlier `Experiment_1`, `Experiment_2` contain trained weights and evaluations. Mount Drive and check GPU (T4 used). Do not overwrite existing experiments. The notebook, weights and datasets are not included here.

Audio preprocessing: librosa load at 16000 Hz; fix length 64000 samples; Mel spectrogram 64 bands, FFT 1024, hop 256; power_to_db(ref=np.max); clip((mel+80)/80,0,1); float32 with channel axis. Shape (1,64,251).

Video: OpenCV, eight frame positions evenly spaced from 20% to 80% of frame count; crop rows 5–80%, columns 25–75%; grayscale; resize 96×96; divide by 255; float32 shape (8,1,96,96). Fixed crop, not a learned face detector. Reject unreadable input. For app audio extraction from uploaded MP4 still needs implementation and validation.

Both models: Conv2d 1→16, ReLU, MaxPool2d(2); Conv2d 16→32, ReLU, MaxPool2d(2); Conv2d 32→64, ReLU; AdaptiveAvgPool2d(4,4), flatten; Linear 1024→64, ReLU, Dropout .2, Linear 64→8. All convolutions kernel 3 padding 1. Video applies shared features to each frame, averages feature vectors, then classifies. Each 89,416 parameters. No pretrained weights. CrossEntropyLoss on logits, AdamW lr .001 in recorded training workflow, 100 epochs. Verify actual batch size and optimizer settings in notebook before claiming exact reproducibility. Fusion averages softmax vectors 50/50, then argmax.

## Experiments
| Experiment | Train | Original test | Audio accuracy | Video | Fusion |
|---|---|---|---|---|---|
| 1 | 16, actors 1–2 | 8, actor 3 | 25% | 0% | 25% |
| 2 | 120, actors 1–2 | 8, actor 3 | 37.5% | 12.5% | 25% |
| 3 | 1140, 19 actors | 300, 5 actors | 46.33% | 31.33% | 50.67% |

Experiment 3 test actors 5,7,10,13,24; train actors 1,2,3,4,6,8,9,11,12,14,15,16,17,18,19,20,21,22,23. No overlap. Neutral 76/20 train/test; others 152/40. Train accuracy 91.84% audio, 84.91% video. Large train/test gaps.

Common 300-example test (same five actors, unseen by all three original models; no retraining):

| Experiment | Audio acc / macro F1 | Video acc / macro F1 | Fusion acc / macro F1 |
|---|---|---|---|
| 1 | .1533 / .1283 | .1500 / .0992 | .1500 / .1213 |
| 2 | .2033 / .1895 | .2000 / .1500 | .2000 / .1764 |
| 3 | .4633 / .4330 | .3133 / .3011 | .5067 / .4797 |

Experiment 3 correct counts 139,94,152. Macro precision .4403/.3462/.4923; recall .4406/.3125/.4906. Fusion fixes 22 audio errors, harms 9 correct audio predictions, net +13. Both correct 44; audio only 95; video only 50; both wrong 111. Fusion correct in these groups 44,86,19,3 respectively. Sad→Calm 15 and Fearful→Surprised 14 are prominent combined confusions. Random uniform baseline 12.5%, majority 13.33%. Data amount, actor diversity and update count are confounded. Single split, no significance claim.

## Recovering research artifacts
Look for `audio_model.pth`, `video_model.pth`, `processed_data.pt`, `experiment_samples.csv`, `test_results.csv`, `training_comparison.png`, `confusion_matrices.png`, `evaluation_metrics.csv`. Experiment 3 also has `model_definitions.py`, `common_test_comparison.csv`, `common_test_accuracy.png`, `common_test_f1.png`, `fusion_error_analysis.csv`, `fusion_corrected_samples.csv`, `fusion_harmed_samples.csv`, `fusion_error_analysis.png`. Verify actual filenames on Drive. Earlier experiments have recovered history CSV/JSON with only 11 recorded epochs (1,10,…100), not full numeric histories; original graphs retained. Experiment 3 full history reported saved. `processed_data.pt` is about 493 MiB; X_audio (1440,1,64,251), X_video (1440,8,1,96,96), Y (1440,), test_mask. Inspect keys and verify metadata alignment before splitting.

```python
from pathlib import Path
import runpy, torch
exp = Path('/content/drive/MyDrive/RAVDESS/Experiment_3_Full_Dataset')
data = torch.load(exp/'processed_data.pt', map_location='cpu', weights_only=True)
print(data.keys())
classes = runpy.run_path(str(exp/'model_definitions.py'))
audio = classes['AudioCNN']()
audio.load_state_dict(torch.load(exp/'audio_model.pth', map_location='cpu', weights_only=True))
audio.eval()
```

Run trusted local code only. This snippet requires the existing Drive files; it is not a complete training script.

## Next experiment (not run)
Reuse processed tensors. Split existing 19 training actors into 15 train (900) and 4 validation (240), retaining 5 original test actors (300) for historical comparison. Select validation actors reproducibly, record IDs. Train baseline on new split; compare one change at a time (audio time/frequency masking, small visual augmentation, dropout, early stopping, fusion weights). Augment training only. Choose hyperparameters on validation only. Original test has already been inspected; use fresh external data or an appropriate actor-level evaluation protocol for an independent final claim. Keep seeds, configs, best checkpoints and complete histories.

## Planned engineering
Android Java app (Android Studio), local Python Flask backend, HTTPS/TLS over local network, REST, multipart video upload and JSON response. Firebase Authentication email/password and Cloud Firestore for optional history. Firebase needs internet. No public cloud backend or Play Store publication in current scope. Verify Firebase ID token server-side and authorize every user-specific operation; Admin SDK bypasses Firestore rules. Trust local TLS certificate properly; never disable verification. Validate media size, duration and streams; handle errors; delete temporary files even on failure. Load weights once, inference mode, measure latency and concurrent requests. No permanent raw user media. Use separate accounts for access and load tests.

Screens: login/register, home, record/upload, processing, results (three predictions and all eight scores per model/fusion), history. Scores are not calibrated certainty of inner emotion. Suggested API POST /predict, POST /history, GET /history (not final). Suggested Firestore `users/{uid}/history/{analysisId}` stores UID, ID, timestamp, three labels and three eight-score vectors. OOP separation of presentation, logic, data; possible classes AudioProcessor, VideoProcessor, EmotionPredictor, FusionModel, DatabaseManager (proposed, not implemented).

## Handover checklist
- Obtain notebook, saved weights, processed data and experiment outputs from original owner; verify hashes and versions.
- Preserve approved proposal text and official form; fill institution/student/mentor/coordinator details and signatures offline.
- Confirm mentor's final deadline and scope; proposal schedule targets May 2027 provisionally.
- Complete controlled improvement experiments, then backend, Android, auth/history, integration, security and load testing.
- Record actual test evidence, limitations, code explanations, architecture and results in final project book.
- Do not commit credentials, tokens, service account JSON, private videos, personal IDs or datasets. Keep documentation repository private.

Source boundary: proposal converted from supplied Word; experimental details reconstructed from prior project conversation, not independently rerun or checked against Drive. Planned features are not claims of implementation. Official procedure and rubric were supplied separately; example proposals are not redistributed.
