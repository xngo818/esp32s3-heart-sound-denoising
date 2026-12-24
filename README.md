# Heart sound denoising and latency on the ESP32-S3

This IOT314TC CW2 prototype processes two-second public heart sound recordings on an ESP32-S3. It compares an INT8 neural filter with Butterworth, Chebyshev I, elliptic and Wiener filters. A separate experiment changes the packet duration while keeping the recording fixed. The firmware replays samples at 2 kHz. The study did not test a live chestpiece or validate a screening device.

**Start with the results.** Run the following command from the repository root with Python 3.12. It checks the file manifest, recalculates the six-noise averages and power estimates, and checks the recorded timing summaries. It needs only the Python standard library.

```sh
python3 verify_results.py
```

| Experiment | Observation | Evidence |
|---|---|---|
| Host comparison, 316 clips per noise | INT8 gained 8.83 dB on average, compared with 4.20 dB for Wiener. Elliptic had the highest balanced accuracy at 53.2%, versus 44.6% for INT8. | [Six-noise means](results/six_noise_means.csv) |
| ESP32-S3, 948 matched pairs | Reducing packets from 800 to 250 ms advanced decisions by a median of 54.1 to 430.8 ms across three starting offsets. At three seconds both schedules detected 1 of 9 positive visits and flagged 9 of 70 controls. | [Timing](results/timing.csv) and [deadlines](results/cutoff_summary.csv) |
| Whole-board USB input on one replay | With classification off, INT8 averaged 277.3 mW and Wiener averaged 266.7 mW. Each mode had one accepted two-minute run. | [Meter readings and interpretation](results/README.md) |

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

## 2. Recreate the inputs locally

The source archives, individual labels, audio and videos are excluded. Obtain the datasets under their original PhysioNet terms and keep them local.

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

D02 trains on training records and uses validation for early stopping. It writes `mask.keras`, FP32 and INT8 TFLite files, `mask_int8.h` and `golden.h`. The second command fits the final augmented probe and produces `probe.npz`, `selection.csv` and `choice.json`. The distributed model has 50,530 parameters and an INT8 size of 61,232 bytes. The selected guard strength is 0.0. The earlier clean-only probe is defined in `fit.py`.

The historical validation audit uses the original exported models and the same public inputs. Run these in a separate copy with the reference D02 assets and an empty D05 results directory.

```sh
(cd pcg_d04 && python fit_probe.py && sh run.sh && python summarize.py)
(cd pcg_d05 && python robust.py && python select_guard.py && python guard_audit.py)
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

The second command runs seven 120 s windows. The board reports timing. Record power separately. For a new session use a separate folder containing `serial.log` and `readings.csv` with columns `window,elapsed_s,power_W,source`, starting at window 1. Run `python pcg_power/measurement/analyze_power.py "$SESSION" --input-type video` after reviewing the alignment. [Observed summary](pcg_power/measurement/comparison.csv) covers one accepted window per mode with classification disabled. It estimates whole-board USB input power only.

## 5. Provenance and checks

The programmed replay follows the timing concept in IOT314TC Week 5 Lab 9. See [ESP Timer](https://docs.espressif.com/projects/esp-idf/en/v5.5.4/esp32s3/api-reference/system/esp_timer.html). The filters use SciPy design routines. Runtime dependencies retain their own terms. This export removes the personal document name, maps data directories to relative paths and excludes the pilot downloader. The three affected entries in the D05 lock are rehashed for this copy. The model files and classifier parameters are unchanged. The exported verification manifest retains the reference test and summary digests. The E07 tools use CRCs extracted from the original filter traces to avoid publishing waveforms.

## 6. Verification scope and contributions

The reference check used Python 3.12 on macOS and the frozen weights. It reproduced 19,908 held-out rows and 63 summaries and passed 13 regression tests. The input preparation step regenerated the four audio headers byte for byte. A clean ESP-IDF 5.5.4 build of `pcg_e082` using the cached pinned components produced a 380,960-byte application. This verification used existing software environments. It did not retrain the networks, flash a board or repeat hardware experiments.

The student selected the comparison objectives and four classical filters, connected the hardware, investigated meter blackouts, recorded the seven measurement windows and reviewed results. OpenAI Codex generated training and firmware code, automated tests, analysed data and assisted with documentation. Review individual code ownership and course requirements before submission.

This repository contains code and aggregate results for a course experiment. Obtain the original audio separately from the linked dataset providers. Keep participant-level files, generated sample headers, device recordings and login details out of version control.
