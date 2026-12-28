# Interpreting the experiment files

## Host evaluation

Each of 79 visits supplied one two-second clip at each of four sites. The 316 clips came from 75 participants. Nine visits carried a grade I systolic murmur label and 70 were controls. The reference waveform is the original public recording and may contain background sound.

[Six-noise means](six_noise_means.csv) average six 0 dB conditions equally. They comprise a 10 Hz tone, a 50 Hz tone, white noise, pink noise, bursts, and a 50 Hz tone mixed with pink noise. The unperturbed control is excluded from mean SNR gain. [Per-condition scores](../pcg_d05/results/test_summary.csv) support the frozen comparisons. The two supplementary rows test a tone estimate alone and a tone estimate followed by Wiener filtering.

Balanced accuracy gives sensitivity and specificity equal weight. The same classifier processes all filter outputs. Its training used neural outputs, which limits how these results generalise across filters. [Precision](precision.csv) compares the same checkpoint at three precisions. A visit flip is a changed decision relative to FP32.

## Device timing

The [reproduction guide](../Reproduction_Guide.md) explains how to recompute the paired differences and cutoff counts from reduced timing records, and how to collect new runs on an ESP32-S3.

[Timing](timing.csv) reports three starting offsets, each with two packet settings. Times start at the first sample. USB preloading and log transfer lie outside the timer. All three offsets use the same two-second observation length.

- RQ1 ends at the final filtered output of a0007. There were 10 replay pairs per offset.
- RQ2 ends at the site decision. The board ran 316 unperturbed site pairs per offset. Visit aggregation follows on the host.
- Both savings columns report the median of the within-pair differences, long minus short. Subtracting the two separate medians may give a different value.
- [Deadline counts](cutoff_summary.csv) compare true and false alerts by 2.5 seconds and false alerts by 3 seconds. No common deadline produced an extra hit without extra false alarms.

## USB input power

[Readings](readings.csv) contains 15,754 accepted video readings from an ALIENTEK C0 meter. The source field locates a frame in the private measurement log. No video, audio or participant-level traces are included. Each row gives the window, elapsed seconds, power in watts and a provenance label. Adjacent video frames can repeat the same display reading.

The window order is idle, replay, Butterworth, Chebyshev I, elliptic, Wiener and INT8. Each run lasted 120.001 seconds. The serial client closed the port before timing and reopened it 0.389–0.403 seconds before the end. The analysis excluded the first and last three seconds, so the port remained closed throughout the retained interval. Integrating power by the trapezoidal rule and dividing by the observed span gives the [seven time-weighted means](../pcg_power/measurement/comparison.csv). Each active window repeated the same a0007 mixture 58 times. Energy in millijoules per cycle equals mean milliwatts times 120.001 seconds divided by 58.

[Board comparison](board_power.csv) joins separate timing and power runs on that fixed mixture. The 2.79 dB gain advantage over Wiener is specific to this replay. The 4.63 dB difference in the host comparison covers six types of added noise. These board measurements include waiting, omit classification and cannot isolate neural inference power or compare packet schedules.
