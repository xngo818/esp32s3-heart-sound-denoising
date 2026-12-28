# Reproducing the ESP32-S3 heart sound experiments

Use this guide with the [project repository](https://github.com/xngo818/esp32s3-heart-sound-denoising). The [original experiment snapshot](https://github.com/xngo818/esp32s3-heart-sound-denoising/tree/23a1f75843638f3e44d98401810d2766c2120fc4) predates the ZIP file. The current release adds instructions, analysis tools, reduced timing records and the RQ1 firmware. The reference weights, classifier and reported results are unchanged.

| Goal | Steps | Inputs |
|---|---|---|
| Check the published tables and redraw five figures | Section 1 | Repository, supplement and Python packages |
| Recompute model outputs and confidence intervals | Sections 1–2 | Original public recordings |
| Train or reproduce the historical checks | Section 3 | Separate working copies with the data split |
| Check the alternative classifier | Section 4 | Completed host evaluation |
| Collect new timings or measure power | Section 5 | ESP32-S3 and the equipment for the selected experiment |
| Identify data sources or check isolated inference | Sections 6–7 | See each section |

OpenAI Codex assisted with programming and analysis. Keep generated audio, individual results, videos and device logs local. The ZIP includes reduced data without participant identifiers.

## 1. Start with a clean public checkout

Use a fresh directory and a POSIX shell. The reference run used Python 3.12.16 on macOS arm64 with cached dependencies. Other platforms may produce different floating-point values. If you already cloned this release, start at `python3.12 verify_results.py` in the repository root. Extract the ZIP only once. For repeat runs, select fresh output directories.

    git clone https://github.com/xngo818/esp32s3-heart-sound-denoising.git
    cd esp32s3-heart-sound-denoising
    python3.12 verify_results.py
    python3.12 -m zipfile -e CW2_Reproduction_Supplement.zip ../cw2-tools
    SUP="$(cd ../cw2-tools/supplement && pwd)"
    python3.12 -m venv pcg_pilot/.venv
    . pcg_pilot/.venv/bin/activate
    python -m pip install -r requirements.txt
    python -m pip check
    python check.py
    python "$SUP/rebuild.py" ../quick-results

Keep the same shell open. In another shell, define `SUP` again with the absolute path to the extracted `supplement` directory and activate the project environment. If you need the original code snapshot, extract the ZIP **before** checking out commit `23a1f75` in a separate working copy. That commit has its own checksum list and older instructions.

The quick run checks the public manifest, recorded aggregate values, supplementary paired timings, deadline counts and seven power windows. It redraws Figures 2, 3, 5, 6 and 7 from archived values. Figures 1 and 4 are LaTeX compositions in the report archive. This path does not run training, recompute scores from audio or measure hardware.

## 2. Test the frozen weights on public recordings

Follow Section 2 of the [project README](https://github.com/xngo818/esp32s3-heart-sound-denoising#2-recreate-the-inputs-locally) **only for data placement** to obtain the intact CirCor v1.0.3 ZIP, official checksums and 62 PhysioNet/CinC 2016 WAVs under their original terms. Use the specified filenames. Begin in the same checkout with no previous evaluation outputs. If you have already completed the host commands in the README, skip duplicate steps and run only the last command below.

    python fixtures.py
    python pcg_data/freeze.py --create
    python pcg_data/development.py
    python pcg_d05/formal.py test 0 1
    python check_holdout.py
    python pcg_e082/tools/prepare.py pcg_e08/full79/pcm
    python "$SUP/rebuild.py" ../host-results --host

The last command adds two line-cancellation controls, recomputes the 2,212 site–condition comparisons per method and compares 553 visit decisions per precision. It also repeats 10,000 stratified paired resamples of people with seed 314. This run should match all 28 interval rows. The generated posthoc_sites.csv contains individual results. Keep it private. A failed digest calls for a comparison of versions and numeric outputs. Never replace the reference hashes to make a check pass.

## 3. Training and the missing calibration step

Keep the preceding checkout unchanged. For training, follow Section 3 of the project README in a separate copy with the reproduced split and empty D02 and D05 results folders. Each copy needs access to `public_data`, `pcg_data/raw`, `pcg_data/v1` and the Python environment at `pcg_pilot/.venv`. The scripts in `pcg_d04/run.sh` call this path directly. Retain pcg_d02/cache/train.npy until completing the next step. Training stops after four epochs without improvement or after 16 epochs, whichever comes first. The reference run completed 16 epochs and selected epoch 13. Compare the TFLite files, classifier arrays and numerical scores. Keras archives include variable object identifiers and a save date.

For the public README’s historical verification instructions, use a third copy with the original D02 files, the reproduced data split, all 62 WAVs and an empty D05 results directory. The training script generates the calibration file locally. The repository excludes it because it contains features derived from the training recordings. After the D04 and D05 validation commands, **before fp16.py**, run from this third copy’s root, setting TRAIN to the absolute path to the training checkout.

    python "$SUP/restore_calibration.py" "$TRAIN"
    (cd pcg_d05 && python fp16.py && python replay.py && python lock_plan.py)
    python pcg_e082/tools/export.py

The helper draws 768 rows using the first random draw from seed 31402, takes columns 0–296 and checks the reference digest before writing. This check covers the 20 FP32 comparisons in fp16.py. The frozen model check in Section 2 does not require this file. To skip training, generate the features with `(cd pcg_d02 && python prepare.py)` in the separate training copy. The calibration helper needs only the resulting training feature array.

## 4. Optional candidate model and systolic annotation checks

Start from a disposable copy of the completed Section 2 checkout. The test table must already exist. Do not run formal.sh on this copy because it also tries to recreate that table. Use a C compiler and uv for the three additional pinned dependencies. The audit ran the steps with cached packages.

    cp "$SUP/pcg_d05/check_window.py" pcg_d05/
    cp -R "$SUP/pcg_d06" .
    python pcg_d05/formal.py train 0 2
    python pcg_d05/formal.py train 1 2
    python pcg_d05/formal.py validation 0 1
    python pcg_d05/report.py
    python pcg_d05/check_window.py
    sh pcg_d06/rebuild06.sh
    cmp pcg_d06/results/metrics.csv "$SUP/data/candidate.csv"

The supplementary D06 audit reads reference_checks.json because the public verified.json lists only the held-out files. The model and selection rule are unchanged. Expect 5 of 16 annotated audible sites without systolic labels in the first two seconds. The 269-feature alternative fails its validation sensitivity requirement. It was never the deployed classifier.

## 5. New hardware experiments

A new timing run requires a physical ESP32-S3, 240 MHz, 16 MB flash, PSRAM off, native USB Serial/JTAG. Use ESP-IDF 5.5.4, esp-tflite-micro 1.4.4 and esp-nn 1.6.0. Start from another fresh copy after Section 2. Set PORT to the board's USB port. Build each named firmware from its project directory with the ESP-IDF shell. Flash only if overwriting the application is intended. Then switch back to the project Python environment in the root. The audit rebuilt firmware and analysed archived traces. It did not flash or acquire new measurements.

### RQ1 and the continuous controls

    cp -R "$SUP/pcg_stream" .
    cp "$SUP/pcg_d05/board_pairs.py" "$SUP/pcg_d05/board_pairs_blank.csv" pcg_d05/
    cp "$SUP/pcg_filters/tools/verify.py" pcg_filters/tools/
    cp pcg_e082/main/noisy.h pcg_stream/main/

First build pcg_stream. The following commands in the ESP-IDF shell illustrate the build and separate optional flash step.

    (cd pcg_stream && idf.py set-target esp32s3 && idf.py build)
    (cd pcg_stream && idf.py -p "$PORT" flash)

After connecting to that firmware, run in order.

    python pcg_stream/tools/acquire.py e05 --port "$PORT"
    python pcg_stream/tools/acquire.py e06 --port "$PORT"
    python pcg_stream/tools/paired_timing.py

E05 supplies the continuous reference. E06 uses the unchanged start of a0007 at three offsets and ten pairs per offset. Check 240,000 aligned float samples before interpreting latency. For the separate continuous filter comparison, build and flash pcg_filters in the same manner, then run the following commands.

    python pcg_filters/tools/capture.py --port "$PORT"
    python pcg_filters/tools/verify.py

### RQ2

Build and flash pcg_e082 using the public README. Disconnect the meter for this timing experiment, close all serial monitors and connect one target via native USB. The public demo runs only examples. Full capture requires the batch baseline and its score file first.

    python pcg_e082/tools/capture.py pcg_e08/full79/pcm pcg_e082/evidence/batch batch --port "$PORT"
    python pcg_e082/tools/verify.py --batch-only
    python pcg_e08/full79/capture_full.py
    python pcg_e08/full79/audit_full.py

The full runner auto-detects a single board. It expects 316 inputs, three starting offsets and both packet durations, or 1,896 timed site runs. The audit compared the released verifier with archived batch and timed logs. Keep fresh results separate from the distributed timing tables. Absolute timing and power can vary.

### USB input power

Use the public two-minute run_meter.py command with the C0 in the only USB power path, classification disabled, and a separate recording of the meter. The serial client closes before the timed window and opens about 0.4 s before its end. Crop three seconds at each edge. For new observations, follow the public instructions for serial.log and readings.csv. The public released_analysis.py also accepts the original frame-reading format. To reproduce selection from an archived session, the directory must contain board/serial.log, the OCR file and a verified video origin with time zone.

    python pcg_power/measurement/released_analysis.py "$SESSION" "$SESSION/digits.csv" "$VIDEO_ZERO" --out "$NEW_ANALYSIS"

The public readings are already selected. The supplement provides window sensitivity and port timing summaries. The original video is private. Reproducing OCR or calibration from the accepted readings alone is impossible.

## 6. Sources and scope

- data/filter_trials.csv has 60 original RQ1 timing rows and per-run equality checks. It omits the original waveforms.
- data/decision_pairs.csv has 948 paired decision and release times in microseconds sorted without subject or recording identifiers. data/eligible_alerts.csv contains event times, reduced to one eligible alert per visit per setting. No cross-file patient key is retained.
- data/durations.csv contains frequency counts of original timing and heap observations. data/spectrum.csv contains the two plotted magnitude curves up to 150 Hz and the next bin for clipping. It contains no phase or waveform. The plot is reproducible from these values. A fresh spectrum requires a new board output.
- data/candidate.csv and data/reference_intervals.csv are numerical comparison targets. data/power_windows.csv and data/port.csv are derived from the second meter session.
- The hardware collectors and the candidate model come from the original project. The figure scripts, post hoc controls, paired estimator and file-checking paths were adapted for this standalone supplement. Existing code locks in the public checkout remain unchanged. rebuild.py writes to the selected output directory. Its quick run does not recover pointwise waveform error or independently measure Table V latency.

## 7. Optional isolated inference test

Use a disposable clone with the original D02 assets, the verified calibration file from Section 3 and the generated clip.h from fixtures.py. Build and flash pcg_esp32s3 in a dedicated hardware run if replicating this earlier firmware. The adapted references.py reads the 8,000 PCM bytes from clip.h and checks the same length and CRC as the original trace. The replay inputs matched the original reference.json byte for byte. This check uses 768 calibration vectors plus 33 a0007 frames.

    mkdir -p pcg_esp32s3/tools && cp "$SUP/pcg_esp32s3/tools/"*.py pcg_esp32s3/tools/
    mkdir isolated
    python pcg_esp32s3/tools/references.py isolated/reference.json
    python pcg_esp32s3/tools/board_check.py isolated --port "$PORT"

Preserve the output and report any failed comparison. In the original session the first comparison with the default host runtime failed its one-code tolerance. Inspect the cause before interpreting it. The separate backend analysis uses the first serial log and a second capture.

    python pcg_esp32s3/tools/kernel_audit.py isolated --port "$PORT"

Omit the port arguments only if serial.log and expanded.log already exist. For the historical 801 frames, TFLM matched BUILTIN_REF exactly. Against AUTO, 1,439 of 104,130 codes differed with a maximum difference of seven codes. This is separate from final alert agreement on unmodified recordings. The audit retained the failed AUTO check. Median invoke time was 3.558 ms. The two golden control calls are excluded.

## 8. Interpreting differences between runs

The firmware contains source paths. Two builds produced 380,928 and 380,960 bytes in different directories. Check the build settings, model, vectors and outputs when comparing builds. New device timings and meter readings can vary. Report them separately from the published runs.

The original power analysis used the interval with the serial port closed. The client reopened it 0.389–0.403 s before the end of each run, inside the discarded final three seconds. The comparison covers the whole board with classification disabled.

Keep the original `SHA256SUMS`, `MANIFEST.sha256` and model locks intact when investigating a mismatch. Compare the released files in an untouched checkout and run training, measurement and exploratory analysis in separate directories.
