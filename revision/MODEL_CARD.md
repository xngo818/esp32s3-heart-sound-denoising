# Model card · Two-second heart sound replay

**Status** Research demonstration for controlled comparisons of packet scheduling on an ESP32-S3. This model has no established clinical performance or operating threshold for patient care. It must not be used for screening, diagnosis, triage or reassurance.

## Target and inputs

The board replays a single 4,000-sample mono signal at 2 kHz. A causal 50 Hz canceller precedes the 256-point spectral analysis. Every 128 samples, a 297-input network with two 96-unit rectified hidden layers estimates 129 gains and one auxiliary event score. The denoiser has 50,530 parameters. The deployed model uses full integer quantisation with 768 training frames and a 61,232-byte file. The FFT and reconstruction are floating point. The auxiliary output never triggers an alert. A separate 40-feature logistic classifier uses the reconstructed waveform with a frozen threshold of 0.628405455358892.

## Data, evaluation and risks

The CirCor training, validation and internal test partitions contain 610, 131 and 131 people, respectively. The selected test subset contains 79 visits by 75 people. Only nine visits had grade I/VI systolic murmurs. Patient-level separation prevents direct partition overlap. The later 269-feature comparison and calibration experiments reused the same records. No external clinical validation has been performed. Data, licensing and attribution are described in Reproduction_Guide.md. No new physiological measurements were collected.

On unmodified replay, the system detected one of nine positive visits and flagged nine of 70 controls. Subgroup performance is unknown. Two seconds can miss the annotated event. Other grades, microphones, populations and acquisition environments are outside this evaluation. Synthetic probe preservation is not a clinical endpoint. A decision is an experimental flag, not a probability of disease.

## Reuse

Check calibration.csv, layers.csv and bin_errors.csv under expected before comparing numerical precision. Do not substitute the experimental models for the deployed variant when citing board measurements. Real-time factors exclude packet waiting. Power measurements exclude classification and cover one accepted window per state. Release only aggregated results or permitted data. Follow the source licences for audio and annotations.
