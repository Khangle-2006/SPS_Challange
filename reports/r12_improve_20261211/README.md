# OD and MCD readers for Rounds 1 and 2

The [main results table](../../README.md#original-videos-and-seven-test-conditions) compares both readers on matching observations within each row. This directory contains deployment code, fitted reader parameters, a scorer and aggregate measurements from December 11, 2026. Individual recordings and participant-level reference data stay with the data providers and authorized research users.

## Recorded video inference

Follow the [installation and video commands](../../README.md#run-the-updated-readers) from the repository root. The examples below use `STUDY=reports/r12_improve_20261211`. Each invocation needs a fresh output directory. Both entry points accept `--round 1` or `--round 2` and use the same HR reader in both rounds.

| Input | OD | MCD |
|---|---|---|
| Entry point | [predict_od_video.py](od_oxygen/predict_od_video.py) | [predict_mcd_rounds.py](predict_mcd_rounds.py) |
| Capture information | Required `--activity Resting`, `Task` or `Walking` | Optional `--clock` for a source-bound acquisition clock. Defaults to video timestamps. |
| Condition | `native`, `C1`–`C7`, or `unknown` | `native`, `C1`–`C7`, or `auto` for spectral routing |
| C3 initial face | `--seed-box X0 Y0 X1 Y1` | `--target-box X0 Y0 X1 Y1` |
| Reuse a previous extraction | `--reuse-round1 output/od_r2/round1` | `--reuse-round1 output/mcd_r2/pulse/round1` |

`--condition` selects processing for footage already captured or transformed under the chosen condition. The tables use the known condition. In C3, draw the box around the target in the first displayed frame after orientation correction. Coordinates are left, top, right and bottom in pixels. Use the same video and tracker settings to reuse a cache. Supply the timestamp file or capture metadata on the first run.

For a transcoded OD video, use `--source-bitrate` for the original stream bitrate in bits per second. The optional `--source-capture-json` accepts the original stream metadata described in [the OD capture reader](od_hr/condition_round1.py). MCD clock archives contain `t`, `source_valid`, `window_start`, `window_eligible` and the input file's `source_sha256`.

Read the summary in `result.json` and the estimates in `processed_output.csv`. The updated estimates are `hr_bpm` and `spo2_pct`. A missing HR with `hr_abstain=true` means the pulse signal was insufficient. On MCD, `oxygen_optical_support=false` identifies an oxygen fallback. On OD the first oxygen endpoint needs at least 10 seconds of observed timestamps. The last endpoint is capped at 30 seconds.

### What changed

- **OD pulse rate.** [The HR reader](od_hr/predict.py) starts from OD joint with the correlated-family refinement. It scores candidate frequencies using the five spectra from POS, CHROM and three neural experts. The update also considers agreement with motion-adjusted color signals, exposure and camera information. It produces one pulse estimate per video.
- **OD SpO₂.** [The oxygen reader](od_oxygen/reader.py) combines color and pulse features from the forehead, cheeks and facial oval. It uses the first and last supported endpoints, adjusts for activity and compares regions of the face. The C1 correction estimates color loss after dimming and clipping. C7 uses paired clean and masked training features.
- **MCD pulse rate.** [The HR reader](mcd_hr/reader.py) uses the P4m CNN, POS, CHROM, FacePhys and two ME waveforms. It combines scores from grouped and individual spectra, then uses preceding and following valid windows. C1 adds regional color and motion evidence. C7 narrows the allowed rate transitions. The reported estimates use the frozen full-recording policy. The optional `--short-mask-policy baseline` retains P4m for masked stretches of up to three valid windows.
- **MCD SpO₂.** [The correction model](mcd_oxygen/oxygen_restoration.py) uses 12 features of the color ratios, green-channel power and inter-channel agreement. An 80-tree model learns the change in the previous reader's output between clean and transformed training windows. It adjusts each prediction by up to 0.9 percentage points. At inference it sees only the supplied video.

## Evaluation

### Original videos

| Dataset and split | Parameter | Paired observations | People | Updated MAE | RMSE | Bias | Pearson r | 95% limits of agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| OD development | HR | 218 videos | 158 | 7.836 | 11.522 | −1.291 | 0.7296 | [−23.804, 21.221] |
| OD historical holdout | HR | 71 of 72 videos | 40 | 9.232 | 11.166 | −0.037 | 0.6695 | [−22.400, 22.325] |
| OD historical holdout | SpO₂ | 72 videos | 41 | 1.989 | 2.310 | +0.177 | 0.6580 | [−4.452, 4.806] |
| MCD participant folds | HR | 1,959 windows | 60 | 1.373 | 3.796 | −0.058 | 0.9636 | [−7.499, 7.384] |
| MCD participant folds | SpO₂ | 119 visits | 60 | 0.836 | 1.357 | +0.057 | 0.1533 | [−2.614, 2.727] |

HR errors and limits use bpm. SpO₂ errors and limits use percentage points. The separate [OD development oxygen comparison](results/od_oxygen_dev.csv) gave 2.051 → 2.037 on 218 recordings for the selected `contrast` model. Two older development traces used oxygen endpoints beyond 30 seconds. The raw-video evaluation uses the 30-second cap. OD holdout was examined in previous experiments and is exploratory. The [OD HR table](results/od_hr_metrics.csv) also gives the measured SD across participants.

MCD uses participant-disjoint folds and compares HR with contact PPG in the corresponding 10 seconds. Each visit has one reference SpO₂ reading. Its estimate is the median across predicted windows. On native MCD, participant-weighted HR MAE decreased from 1.511 to 1.373 bpm while pooled RMSE rose from 3.707 to 3.796 bpm. The two statistics weight large window errors differently.

### Coverage by condition

Each entry gives **paired observations / people**. The columns count OD videos, OD videos, MCD HR windows and MCD visits, respectively.

| Input | OD HR, dev | OD SpO₂, holdout | MCD HR | MCD SpO₂ |
|---|---:|---:|---:|---:|
| native | 218 / 158 | 72 / 41 | 1959 / 60 | 119 / 60 |
| C1 | 197 / 137 | 72 / 41 | 592 / 34 | 38 / 34 |
| C2 | 199 / 139 | 72 / 41 | 618 / 34 | 38 / 34 |
| C3 | 211 / 151 | 72 / 41 | 1937 / 60 | 12 / 12 |
| C4 | 200 / 140 | 72 / 41 | 618 / 34 | 38 / 34 |
| C5 | 218 / 158 | 72 / 41 | 1929 / 60 | 119 / 60 |
| C6 | 197 / 137 | 72 / 41 | 618 / 34 | 38 / 34 |
| C7 | 197 / 137 | 72 / 41 | 618 / 34 | 38 / 34 |

The [primary CSV](results/condition_metrics.csv) contains all 32 comparisons. For a fixed group, the [eight-person OD check](results/od_paired_eight.csv) used both outputs on 56 transformed video inputs. The [12-person MCD check](results/mcd_all_conditions_same_inputs.csv) used the same 169 windows and 12 visits across all views. The [per-condition MCD comparison](results/mcd_both_channels.csv) also restricts each row to visits with both outputs.

| Test | Implementation and interpretation |
|---|---|
| C1 | Apply gain 0.25 and Gaussian noise of variance 0.01 on a 0–1 scale. The OD oxygen experiment adds noise around the face. Localize the face on a brightened copy and measure the degraded pixels. |
| C2 | Apply simulated patches anchored to facial landmarks. Skin tone coverage depends on the participants and capture conditions. |
| C3 | Add a larger distractor and initialize the designated target once. Across 72 OD oxygen videos the number of frames assigned to the distractor fell from 7,307 to zero. The seeded tracker abstained on 1,182 frames. |
| C4 | Downsample to fit QVGA while retaining the display aspect ratio. |
| C5 | Subsample face inputs to target 10 fps. Irregular source timing can produce short bursts. The encoded-video check below measures a separate transport scenario. |
| C6 | Sharpen the image to simulate more visible skin texture. The real-age check uses unmodified video. |
| C7 | Cover the lower face with a blue mask aligned to facial landmarks. |

The [matched native comparisons](results/matched_native_penalty.csv) pair each condition with the same original recording and timestamp. For example, on the 592 MCD C1 windows, the updated HR error was 1.158 bpm on the original input and 9.572 bpm with dimming and noise. In an additional short-clip C7 check, 18 usable windows from nine people gave 3.320 → 4.978 bpm. The result on longer recordings did not transfer to these clips.

### Repeat the OD oxygen simulations

The following command takes two original videos of different people. It returns predictions for the target under the original view and C1–C7. It generates both C3 tracks so the previous output uses automatic selection and the updated output uses the initial target location. The filename stem determines the random seed for noise and patch placement. Preserve that name, the original pixels and the distractor choice to replay the same inputs.

```bash
.venv/od/bin/python "$STUDY/od_oxygen/evaluate_views.py" \
  --video /path/to/target.mp4 --activity Resting \
  --distractor /path/to/other.mp4 --output output/od_oxygen_views.csv
```

This experiment produces one oxygen estimate per view. For HR and joint predictions use the recorded-video commands above. The simulation uses the repository's [pixel operations](../claude_research_20261119_constraints/code/constraint_ops.py).

### C5 video transport

The [H.264 experiment](results/c5_full_frame.csv) encodes full frames at 10 fps and checks a maximum of 500 kbit of video payload in a sliding second. On the first eight OD videos the updated HR MAE was 16.285 bpm after full-frame encoding and 9.910 bpm with subsampled crops. The first five MCD videos provided 10 PPG-supported windows for a full-frame MAE of 5.190 bpm. All five visits contributed a spot oxygen measurement.

[Transport comparison](results/c5_face_transport.csv) holds the reader fixed and compares full frames with 256 × 256 tracked face crops at the same encoder settings. On OD the change in HR MAE was 16.285 → 9.810 bpm on the first eight people and 9.311 → 10.995 bpm on four additional people. MCD changed from 5.190 to 4.655 bpm on the first five people and 8.894 to 6.548 on four additional people. One of the added MCD source videos had a decoder warning. Excluding that recording changed the latter comparison to 6.936 → 8.244 bpm. [Effect of capture metadata on OD](results/c5_capture_context.csv)

```bash
.venv/frontend/bin/python "$STUDY/encode_c5.py" --video /path/to/od.mp4 --output output/od_c5
.venv/frontend/bin/python "$STUDY/encode_c5.py" --video /path/to/mcd.avi \
  --mcd-clock /path/to/camera_timestamps.txt --output output/mcd_c5
```

The `whole/` and `face/` directories contain `10fps.mp4` and `transport.json`. Supply each video with `--condition C5`. For OD use the original stream bitrate. For MCD supply the corresponding output directory's `clock.npz` with `--clock`. MCD uses the first 30 seconds including the endpoint and requires one timestamp per decoded source frame. OD uses the full recording. Re-encoding can change the video bytes, bitrate and model inputs. The published scores refer to the original encoded streams. Each transport receipt records the new stream hash, frame count and peak payload.

### Age and oxygen range

Three additional MCD participants aged 64, 77 and 83 contributed 48 reference-supported windows. HR MAE changed from 1.126 to 1.198 bpm, and SpO₂ MAE on the three spot measurements changed from 1.738 to 1.750 pp. These observations address a different question from the C6 sharpening experiment.

On OD, [all eight low-reference recordings](results/od_low_saturation.csv) had estimates above 92% for every view. Their updated MAE was 4.152 pp on the original recordings and 6.126 pp in C7. [OD oxygen by reference range and tracking choice](results/od_oxygen_subgroups.csv) includes the seeded-only comparison. Native MCD spot readings are concentrated at 98–99% (97 of 119). A constant 98% estimate achieves 0.858 pp MAE. Two additional participants with 91% references received estimates near 98%.

## Score paired predictions

Use [score_conditions.py](score_conditions.py) to compare predictions on the same reference measurements. Supply one row per observation. A missing reference or either missing estimate removes the observation from both readers. The header for a mixed file is

```csv
dataset,parameter,cohort,unit,condition,person,recording,ref,base,candidate,tick
```

Use `HR` or `SpO2` for the parameter, `native` or `C1`–`C7` for the condition and `video`, `visit` or `10-s window` for the unit. Use stable participant and recording keys. For windows, `tick` is the unique start time within the recording. Leave it empty for video or visit scores. For MCD oxygen, calculate the visit median before scoring.

```bash
.venv/od/bin/python "$STUDY/score_conditions.py" \
  --pairs /path/to/paired.csv --output output/condition_metrics.csv
```

For authorized copies of the original prediction exports, replace `--pairs /path/to/paired.csv` with `--research-dir /path/to/study`. The loader reads `od_hr/exposure_predictions.csv`, `od_oxygen/hold_pairs.csv`, `mcd_hr/selected_predictions.csv`, `mcd_oxygen/scores2_visits.csv` and `mcd_oxygen/c3_joint_visits.csv`. The 12-visit C3 export supersedes the initial three visits after an overlap check. This mode reproduces the aggregate table from stored predictions. The single-video commands use deployment weights, so reproducing held-out predictions from raw training recordings also requires the original fold-specific fits and data.

MAE averages absolute error within each person, then across people. The paired change is the updated MAE minus the previous MAE. The 95% interval resamples people 10,000 times with seed 42. Pooled RMSE, signed bias (estimate minus reference) and Pearson correlation use individual paired observations. The [agreement calculation](../../score_round1.py) accounts for repeated measurements per person. The intervals are exploratory and do not adjust for model selection or multiple comparisons.
