# Heart sound denoising and latency on the ESP32-S3

This IOT314TC CW2 prototype processes two-second public heart sound recordings on an ESP32-S3. It compares an INT8 neural filter with Butterworth, Chebyshev I, elliptic and Wiener filters. A separate experiment changes the packet duration while keeping the recording fixed. The firmware replays samples at 2 kHz. The study did not test a live chestpiece or validate a screening device.

[English reproduction guide](Reproduction_Guide.md) · [Download the reproduction supplement (ZIP)](https://github.com/xngo818/esp32s3-heart-sound-denoising/raw/refs/heads/main/CW2_Reproduction_Supplement.zip) · [How to read the results](results/README.md)

**Revision materials** · [Experiment guide](revision/README.md) · [Model card](revision/MODEL_CARD.md) · [Calibration and QAT results](revision/expected/calibration.csv) · [Download Revision_Supplement.zip](https://github.com/xngo818/esp32s3-heart-sound-denoising/raw/refs/heads/main/Revision_Supplement.zip) · [Automated checks](https://github.com/xngo818/esp32s3-heart-sound-denoising/actions/workflows/verify.yml)

**Additional measurements** · [Download Verification_Supplement.zip](https://github.com/xngo818/esp32s3-heart-sound-denoising/raw/refs/heads/main/Verification_Supplement.zip) for 96 instrumented runs, five USB power windows per state across three dates, a host inference comparison and the Table VII comparison. Extract it and run `python verification/verify.py` with Python 3.10 or later. The 96 profiles used the patch described in Section 4 of the revision guide. The power check integrates 78,005 accepted readings from 35 windows. The two earlier archives remain unchanged.

The current checkout includes the revision files. Readers using the [paper's baseline commit](https://github.com/xngo818/esp32s3-heart-sound-denoising/tree/c955ad27edd2d7e21e8ada9dbc9cdc7ea0515600) can apply the revision ZIP as described in the experiment guide. The original CW2 ZIP linked above supplies separate tools for reproducing the baseline and collecting board timings.

**Start with the results.** Run both commands from the repository root with Python 3.12. These checks use only the standard library. They verify file hashes and recalculate the archived comparisons without downloading recordings or contacting a device.

```sh
python3 verify_results.py
python3 revision/check_tables.py
```

| Experiment | Observation | Evidence |
|---|---|---|
| Host comparison, 316 clips per noise | INT8 gained 8.83 dB on average, compared with 4.20 dB for Wiener. Elliptic had the highest balanced accuracy at 53.2%, versus 44.6% for INT8. | [Six-noise means](results/six_noise_means.csv) |
| ESP32-S3, 948 matched pairs | Reducing packets from 800 to 250 ms advanced decisions by a median of 54.1 to 430.8 ms across three starting offsets. At three seconds both schedules detected 1 of 9 positive visits and flagged 9 of 70 controls. | [Timing](results/timing.csv) and [deadlines](results/cutoff_summary.csv) |
| Whole-board USB input, five runs | With classification off, mean ± sample SD was 275.55 ± 1.32 mW for INT8 and 265.88 ± 1.30 mW for Wiener. INT8 used an estimated 20.01 mJ more per replay cycle. | [Five-run measurements](Verification_Supplement.zip) · [First run](results/README.md) |

## Choose a reproduction path

| What you want to check | Where to start | What you need |
|---|---|---|
| Baseline results | `python3 verify_results.py` | Python 3.12 standard library |
| Calibration, quantisation-aware training, synthetic probes and within-window power variation | [Revision checks](revision/README.md#1-check-the-archived-results) | Python 3.12 standard library for archived tables |
| Repeat both timing protocols or measure task counters | [Board runner and optional profiling patch](revision/README.md#3-board-collection-and-verification) | ESP32-S3, prepared inputs and the matching firmware |
| Packet timing, deadlines and five figures | [Guide, Section 1](Reproduction_Guide.md#1-start-with-a-clean-public-checkout) | Python packages and the included ZIP |
| Frozen model and 19,908 held-out results | [Guide, Section 2](Reproduction_Guide.md#2-test-the-frozen-weights-on-public-recordings) | The two public datasets listed below |
| Training, calibration and the D06 candidate | [Guide, Sections 3–4](Reproduction_Guide.md#3-training-and-the-missing-calibration-step) | Separate working copies and several GB of free space |
| New RQ1 and RQ2 trials or power tests | [Guide, Section 5](Reproduction_Guide.md#5-new-hardware-experiments) | Physical ESP32-S3 and, for power only, a USB meter and camera |

The [original experiment snapshot](https://github.com/xngo818/esp32s3-heart-sound-denoising/tree/23a1f75843638f3e44d98401810d2766c2120fc4) predates both supplements. The original `CW2_Reproduction_Supplement.zip` includes the RQ1 streaming firmware, reduced paired timings, additional control analyses and scripts for Figures 2, 3, 5, 6 and 7. Figures 1 and 4 use the report source. Recorded timings let you check the analysis without a board. Collecting new timings requires the device.

## Code map

| Entry point | What it does |
|---|---|
| [pcg_data](pcg_data/freeze.py) | Groups linked CirCor visits before assigning train, validation and test splits |
| [pcg_d02](pcg_d02/train.py) | Trains a 297-input spectral mask and event network and exports INT8 parameters |
| [pcg_d05](pcg_d05/robust.py) | Fits the two-second logistic classifier and compares denoising paths |
| [pcg_esp32s3](pcg_esp32s3/main/pcg_inference.cc) | Provides the shared TensorFlow Lite Micro inference code |
| [pcg_filters](pcg_filters/main/dsp.cc) | Implements Butterworth, Chebyshev I, elliptic and Wiener baselines |
| [pcg_e082](pcg_e082/main/main.cc) | Final firmware for streaming, classification and timed power workloads |
| [pcg_e07](pcg_e07/tools/run_meter.py) and [pcg_power](pcg_power/measurement/analyze_power.py) | Schedule the board and integrate separately observed USB meter readings |
| [pcg_e08/full79](pcg_e08/full79/audit_full.py) | Compares packet timings using the same inputs and model |

## 1. Check the frozen model offline

Use a POSIX shell at the repository root and Python 3.12. Dependency versions reflect the original macOS arm64 host. Use the environment path below because the live classifier invokes that interpreter directly. The ESP-IDF build uses a separate environment.

```sh
python3.12 -m venv pcg_pilot/.venv
. pcg_pilot/.venv/bin/activate
python -m pip install -r requirements.txt
python check.py
```

The test checks the model and classifier lock, compares the TFLite bytes with the firmware array, invokes a stored test vector, compares three packet alignments on synthetic tones and runs 13 regression tests. It requires no recordings or hardware. Run with Python assertions enabled.

To redraw the figures and recalculate the timing statistics without a device, run these commands once in the same shell. Keep `SUP` for the later steps. Use a fresh output directory for each run.

```sh
python -m zipfile -e CW2_Reproduction_Supplement.zip ../cw2-tools
SUP="$(cd ../cw2-tools/supplement && pwd)"
python "$SUP/rebuild.py" ../quick-results
```

## 2. Recreate the inputs locally

Obtain the following datasets under their original PhysioNet terms and keep them local. Create the input directories with `mkdir -p public_data pcg_data/raw` before placing the files.

- [Liu et al., PhysioNet/CinC Challenge 2016, v1.0.0](https://physionet.org/content/challenge-2016/1.0.0/). For a firmware build, put the original file `training-a/a0007.wav` at `public_data/training-a__a0007.wav`. To reproduce the full split, supply the 62 WAVs listed by filename and SHA-256 in [manifest.csv](pcg_pilot/results/manifest.csv). Replace the directory separator with two underscores for each local filename. The files are used for the pilot overlap check. The 60 historical controls are indexed separately in [cw1_manifest.csv](pcg_d05/cw1_manifest.csv).
- [Oliveira et al., CirCor DigiScope v1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) ([data DOI](https://doi.org/10.13026/tshs-mw03)). Save the [intact ZIP](https://physionet.org/content/circor-heart-sound/get-zip/1.0.3/) as `pcg_data/raw/circor.zip` and the [official checksums](https://physionet.org/files/circor-heart-sound/1.0.3/SHA256SUMS.txt) as `pcg_data/raw/SHA256SUMS.txt`.

For the board, run `python fixtures.py`. This uses only the 2016 a0007 input and generates `heart_sound_replay/clip.h` and three local copies of `main/noisy.h`. The mixed clip CRC32 is `f83b4101`. Keep these generated files out of the repository. For the CirCor evaluation, run the following once in a fresh copy.

```sh
python pcg_data/freeze.py --create
python pcg_data/development.py
python pcg_d05/formal.py test 0 1
python check_holdout.py
python pcg_e082/tools/prepare.py pcg_e08/full79/pcm
```

The split checks 10,434 release files and saves the lists under `pcg_data/v1`. To verify existing lists omit `--create`. The test run writes `pcg_d05/results/formal_test_0.csv` only when absent. It uses 316 sites from 79 visits in 75 people. Six added noise conditions plus the unperturbed recordings and nine processing variants produce 19,908 rows. [The 63-row summary](pcg_d05/results/test_summary.csv) uses visit-level decisions. A strict digest mismatch may reflect library or floating-point differences. Inspect differences before reporting replication. Never select new parameters using these test cases.

## 3. Training in a separate working copy

After reproducing the split, preserve the distributed snapshot. Work from a fresh copy with empty `pcg_d02/results` and `pcg_d05/results` folders and no feature cache. Keep the earlier pilot model under `pcg_pilot/results` for the historical baseline. Training generates several gigabytes of local features. Use the active project Python environment.

```sh
(cd pcg_d02 && python prepare.py && python train.py && python export.py)
(cd pcg_d05 && python robust.py && python select_guard.py)
```

D02 saves the checkpoint with the lowest validation loss. Training stops after four epochs without improvement or at the 16-epoch limit. The reference run completed all 16 epochs and selected epoch 13. It writes `mask.keras`, FP32 and INT8 TFLite files, `mask_int8.h` and `golden.h`. The second command fits the final augmented probe and produces `probe.npz`, `selection.csv` and `choice.json`. The distributed model has 50,530 parameters and an INT8 size of 61,232 bytes. The selected guard strength is 0.0. The earlier clean-only probe is defined in `fit.py`.

The historical validation audit uses the original exported models and the same public inputs. Use a third copy with the reference D02 assets and an empty D05 results directory. Supply the same data, split lists and environment in that copy. Set `TRAIN` to the absolute path of your training copy and `SUP` to the extracted supplement directory from Section 1. The calibration helper reconstructs 768 training vectors, verifies their checksum and writes `pcg_d02/results/calibration.npy` before `fp16.py`. The frozen evaluation in Section 2 needs no calibration file.

```sh
(cd pcg_d04 && python fit_probe.py && sh run.sh && python summarize.py)
(cd pcg_d05 && python robust.py && python select_guard.py && python guard_audit.py)
python "$SUP/restore_calibration.py" "$TRAIN"
(cd pcg_d05 && python fp16.py && python replay.py && python lock_plan.py)
python pcg_e082/tools/export.py
```

The last command regenerates `pcg_e082/main/frozen.h` from the checked probe. SOS arrays are generated by `python pcg_filters/tools/coefficients.py` and shared by copying `main/sos.h` to the corresponding E07 and E08.2 main directories. Newly trained models can change quantization, model size and checksums. Validate the input and output contract, CRC values and test vectors before a new build. The historical audit deliberately checks the exact model. Do not substitute new weights silently.

## 4. Hardware path

The final target is ESP32-S3, 240 MHz, 16 MB flash, PSRAM off, native USB Serial/JTAG and RGB on GPIO48. It uses ESP-IDF 5.5.4, esp-tflite-micro 1.4.4 and esp-nn 1.6.0. Use an ESP-IDF shell with component dependencies available. Build after generating the audio headers. Flashing overwrites the board application. Set PORT to the chosen device before flashing.

```sh
cd pcg_e082
idf.py set-target esp32s3
idf.py build
idf.py -p "$PORT" flash
```

From the repository root in the project Python environment, use these commands with the target connected and the serial monitor closed. The classification demo needs the CirCor split. The two default recordings are selected examples. Use the dedicated power command in a separate run with the USB meter connected.

```sh
python pcg_e082/tools/demo.py --port "$PORT"
python pcg_e07/tools/run_meter.py --port "$PORT" --mode all --clip mixed --release-port
```

The demo uses two examples. For the full 60 RQ1 runs and 1,896 RQ2 runs, use the [hardware sequence](Reproduction_Guide.md#5-new-hardware-experiments). It includes the continuous reference, batch baseline and the timed captures.

The meter command runs seven 120 s windows. The board reports timing. Record power separately. For a new session use a separate folder containing `serial.log` and `readings.csv` with columns `window,elapsed_s,power_W,source`, starting at window 1. Run `python pcg_power/measurement/analyze_power.py "$SESSION" --input-type video` after reviewing the alignment. [Observed summary](pcg_power/measurement/comparison.csv) covers one accepted window per mode with classification disabled. For the five-run results in Table V, use the [verification archive](Verification_Supplement.zip). Both measurements cover whole-board USB input power only.

## 5. Provenance and checks

The programmed replay follows the timing concept in IOT314TC Week 5 Lab 9. See [ESP Timer](https://docs.espressif.com/projects/esp-idf/en/v5.5.4/esp32s3/api-reference/system/esp_timer.html). The filters use SciPy design routines. Runtime dependencies retain their own terms. This export removes the personal document name, maps data directories to relative paths and excludes the pilot downloader. The three affected entries in the D05 lock are rehashed for this copy. The model files and classifier parameters are unchanged. The exported verification manifest retains the reference test and summary digests. The E07 tools use CRCs extracted from the original filter traces to avoid publishing waveforms.

## 6. Verification scope and contributions

A clean Python 3.12 environment on macOS arm64 reproduced 19,908 held-out rows and 63 summaries and passed 13 regression tests. Retraining reproduced the FP32 and INT8 TFLite files and the D05 classifier parameters byte for byte. The audit used cached public datasets and dependencies. ESP-IDF 5.5.4 builds of `pcg_e082` differed by 32 bytes with the build path. The hardware checks reanalysed archived runs without flashing the device or taking new measurements.

All final decisions agreed between the board and host on the 316 unmodified clips at the frozen threshold. In a separate 801-frame test the board matched TensorFlow Lite `BUILTIN_REF` exactly. The initial comparison against `AUTO` failed its one-code tolerance. Of 104,130 output codes, 1,439 differed, by at most seven levels. See [the isolated inference test](Reproduction_Guide.md#7-optional-isolated-inference-test).

The author defined the research objectives, proposed the 250 ms packet duration, selected the conventional IIR filters and CirCor dataset, and specified participant-level separation. The author carried out hardware setup, troubleshooting and power-measurement recording, interpreted the findings, and wrote and revised sections of the manuscript. Codex assisted with algorithm design, code generation for training and ESP32-S3 firmware, automated testing, data analysis, and drafting and editing the report. DeepSeek provided feedback on an earlier draft. The author thanks the dataset contributors.

This repository contains code, aggregate results and reduced timing records for a course experiment. Obtain the original audio separately from the linked dataset providers. Keep participant-level files, generated sample headers, device recordings and login details out of version control.
