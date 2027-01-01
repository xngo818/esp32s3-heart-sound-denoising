# Packet timing and heart sound denoising · Revision supplement

The current repository includes these files. If you cloned the current branch, start at Section 1. Use Python 3.12 without optimisation so checks stay active.

If you started from [the baseline cited in the paper](https://github.com/xngo818/esp32s3-heart-sound-denoising/tree/c955ad27edd2d7e21e8ada9dbc9cdc7ea0515600), download [Revision_Supplement.zip](https://github.com/xngo818/esp32s3-heart-sound-denoising/raw/refs/heads/main/Revision_Supplement.zip) beside that checkout. Run the following from its root to add all 21 files, including the hidden workflow directory. The baseline model, firmware, result tables and checksums stay intact.

    python3.12 -m zipfile -e ../Revision_Supplement.zip .

For intended use, data and limitations, see the [model card](MODEL_CARD.md). For the original board tools and dataset setup, see the [baseline guide](../Reproduction_Guide.md). The two ZIP files serve different purposes.

## 1. Check the archived results

From the repository root run

    python verify_results.py
    python revision/check_tables.py

Both commands use the standard library. The first checks the manifest of the checkout you used. The second checks the six-noise averages, hidden-layer and gain summaries, probe results and time-weighted power statistics. [GitHub Actions](https://github.com/xngo818/esp32s3-heart-sound-denoising/actions/workflows/verify.yml) runs the checks on pushes and pull requests. It previews the board protocols without hardware and tests the lightweight Docker image. Build from a clean checkout before preparing local data.

    docker build --target checks -t pcg-check .
    docker run --rm pcg-check
    docker build --target host -t pcg-host .

The optional host stage installs the pinned analysis dependencies. Availability of binary wheels depends on the platform. The checks image uses the Python standard library and does not need those packages. Neither image contains the source datasets. Floating-point results can vary across platforms.

## 2. Repeat the host experiments

Follow sections 1 and 2 of [Reproduction_Guide.md](../Reproduction_Guide.md) through check_holdout.py, including data placement, fixtures, split validation and production of formal_test_0.csv. Keep the released checkpoint and classifier. Do not retrain the original network. In that environment run

    python pcg_d02/prepare.py
    python revision/quant_study.py
    python revision/evaluate_variants.py
    python revision/weak_power.py
    python revision/check_tables.py data

Use the project root as working directory. Leave the X, R and TRAIN environment variables unset unless explicitly overriding data locations. Feature preparation needs about 4 GB of free space. Results and experimental models go to data/. Repeating a run in the same directory replaces those outputs. The per-site checks require the fixed FP32 and original INT8 decisions to agree with the local formal test. A different TensorFlow backend may change borderline scores. A failure should be investigated rather than interpreted as a new independent test.

- The training frame indices are sampled without replacement. Random seed 31402 reproduces the original 768, then appends random indices from the remaining training frames. Both larger sets share the original prefix. No evaluation frame contributes to calibration.
- The exploratory quantisation-aware run starts from epoch 13, uses a single shuffled pass through 1,550,378 training frames, seed 31403 for order, 2,048-frame batches, Adam at 0.00001 with norm clipping at 1 and the original weighted loss. TensorFlow simulated 8-bit quantisation uses per-output-channel symmetric weight bounds, fixed baseline ranges for inputs and activations, and a final 768-frame full-integer conversion. No validation or test performance was used to pick an epoch. This one run does not characterise all QAT recipes.
- expected/calibration.csv and by_condition.csv report six noisy means and separate control conditions. Visit flips use 553 comparisons with FP32, including the unmodified inputs. Layers and 129 individual bins cover 72,996 frames from 2,212 site–condition inputs. Hidden-layer comparisons use nondelegated kernels for inspection. Final gain errors use the normal scoring path. Bias and sd_delta use signed error. mae, sd_abs, p95_abs and max_abs use absolute error. These are activation errors, not causal attributions for specific alerts.
- expected/projection.csv uses 67 mitral recordings from validation controls. Each added probe has systolic RMS 0.1 times that of the whole recording. Tones share the original tapered systolic windows. The numerator projects the paired output change onto the known addition. The broadband control reproduces the archived result.
- For expected/band_ratio.csv define Q as input error energy divided by output error energy, relative to the recording plus injection. The reported ratio is Q for the 100–400 Hz band in systole divided by Q over the whole recording. Band filtering uses a fourth-order Butterworth design with forward and reverse passes. This linear ratio avoids dividing dB values. It describes error attenuation, not murmur recovery. The band comparison is restricted to white noise because the 50 Hz tone is outside the band.
- accepted_readings.csv is an exact copy of results/readings.csv. These are accepted display readings from phone video, not raw ADC samples. The time weights are half the incident gaps. The weighted population standard deviation and coefficient of variation describe variation within a single window per state. They do not establish reproducibility across runs.

## 3. Board collection and verification

Follow Section 5 of [Reproduction_Guide.md](../Reproduction_Guide.md) for hardware preparation. Restore pcg_stream, its dependencies and the packet schedule from the original supplement, prepare the 316 input files and connect a single board via native USB. Use a fresh acquisition workspace. These commands display the plan without opening a serial port.

    python revision/hil.py rq1
    python revision/hil.py rq2

For new acquisition, use matching firmware for each stage as specified in that guide. The runner never flashes the board. After loading pcg_stream, run

    python revision/hil.py rq1 --port "$PORT" --collect

After loading pcg_e082 on the same board, run

    python revision/hil.py rq2 --port "$PORT" --collect

The second stage assumes the first stage is available in the same workspace. Use the runner in place of the manual capture commands in the guide. Do not repeat them in the same directory. Use python revision/hil.py audit to recheck both collections locally. The first test compares 60 replays with the continuous board waveform. The second compares 1,896 outputs with the corresponding full-clip board calls. The binary outputs and original data remain local. The logged check is in board_check.txt.

## 4. Optional instrumented run

Apply revision/profile.patch in a separate clean copy with git apply revision/profile.patch before generating sdkconfig for pcg_e082. Use ESP-IDF 5.5.4 and both main and ESP timer tasks on core 0. The patch enables the microsecond FreeRTOS statistics clock. Verify both settings in the generated configuration and rebuild. This is a separate instrumented experiment. Boot messages, timing and memory requirements can change. It has been compiled locally. No new board run is claimed.

For a complete scored run, read consumer_us, span_us, peak_cb_us and cb_ge_500 from SCORE. The consumer percentage of one core is 100 times consumer_us divided by span_us. The two snapshots occur at the first sample and the two-second boundary. The peak includes callback body work and the extra snapshot overhead, excluding dispatch delay and the final counter update. Compare with 500 microseconds and check the spacing logs independently. The existing 26.88% elapsed-time fraction is not a run-time counter. Profile records must be kept separate from baseline comparisons.

## 5. Next power measurement

Each day, record meter identity, supply, cable, firmware hash, clock, input identifier, packet setting, workload, state order, continuous readings and rejected windows. Use at least five valid windows per state over multiple days, alternating order, with fixed 58-cycle runs before varying clips. A 1–4 s study requires a variable-length firmware path and its own classifier protocol. Keep that separate from the current fixed two-second test. Compare both packet schedules with classification enabled and separately test each processing stage under matched loads. Report variation across accepted independent runs with sample size. An energy difference from disabling one stage includes timing and scheduling effects.
