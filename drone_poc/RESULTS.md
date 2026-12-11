# Results (rough PoC, 11 Dec 2026)

Everything below was trained **locally on 4 CPU cores** in this container. A private Kaggle kernel was pushed three times (`bammidishivkumar/hybrid-drone-connectome-poc`), twice on a T4 GPU and once on CPU. It sat in "queued" for over an hour and never ran, so **no Kaggle numbers are included**.

## Closed-loop flight in the simulator (128 test episodes, ±~8 points is noise)

Each variant was trained with behaviour cloning + DAgger for 3–4 rounds at about 250 gradient steps per round, roughly 5–10 minutes per variant on CPU. The privileged expert succeeds about 97–100% of the time.

| Variant | Weights (trainable / needed at run time) | int8 size | Success | Collision |
|---|---|---|---|---|
| w0.25, camera + ToF (v1, no threat weighting) | 287k / 217k | 212 KB | 0.76 | 0.24 |
| w0.25, camera + ToF (v2, threat-weighted; cut to 3 rounds by CPU contention) | 287k / 217k | 212 KB | 0.67 | 0.33 |
| w0.125, camera + ToF | 181k / 110k | 108 KB | 0.59 | 0.41 |
| **w0.25, ToF only** | 261k / 190k | 186 KB | **0.70** | 0.30 |
| w0.25, **shuffled connectome** (control) | 287k / 217k | 212 KB | 0.77 | 0.23 |

The w1.0 (2.29M) and w0.5 (0.69M) models were profiled for compute but not trained, because the Kaggle GPU never started.

## Does the maleCNS circuit help? Not shown yet

- **Gate response:** the gate opens more during threats than during normal flight (0.23 vs 0.10). The gate is supervised through the GRU, though, and the shuffled model shows the same pattern (0.15 vs 0.10). So this does not show that the circuit is used.
- **Giant Fiber activity:** it does not separate threat from no threat (0.134 vs 0.123).
- **Success rates:** real wiring scored 0.76 (v1, without threat weighting) and shuffled wiring scored 0.77, so **no difference is shown**. The v2 real-wiring run (0.67) got one DAgger round fewer, so it is not comparable.

**Verdict:** the real wiring is built in and trainable, but no benefit is shown in this rough setup.

**Next steps to make it count:**
1. Run multiple seeds of each.
2. Give the visual projection neurons proper retinotopic receptive fields. The optic-lobe column pins are in the same public maleCNS bucket.
3. Add the inhibitory interneurons (LPi, etc.).
4. Use a harder looming curriculum.

## Sensors (indicative only: the simulated camera is crude)

ToF-only (0.70) was statistically tied with camera + ToF (0.67) for obstacle avoidance plus goal-reaching at 15 Hz. About 80% of threat moments had the object inside the 140° camera view, against 45% inside the 60–64° ToF view. A wide camera is therefore the sensor that sees thrown objects coming, but the camera's benefit was not demonstrated here.

## Compute (measured: params, MACs, ONNX sizes, x86 single-thread latency)

| Variant | MACs/step (dense connectome) | MACs/step (sparse connectome) | x86 1-thread fp32 (two runs) | int8 |
|---|---|---|---|---|
| w1.0 | 5.23M | 3.01M | 0.84–1.45 ms | 0.63–0.97 ms |
| w0.5 | 3.12M | 0.89M | 0.60–1.00 ms | 0.52–0.80 ms |
| w0.25 | 2.55M | 0.33M | 0.52–0.90 ms | 0.48–0.80 ms |
| w0.125 | 2.42M | 0.20M | 0.50–0.84 ms | 0.47–0.80 ms |
| w0.25 ToF-only | 2.44M | 0.22M | 0.47–0.77 ms | 0.40–0.66 ms |

- **Control budget:** 66 ms per step at 15 Hz. Worst-case margins, taking the low end of each board's assumed throughput:
  - **Width ≤0.25:** more than 10× on all four boards (STM32H743, ESP32-S3, Pi Zero 2 W, Radxa Zero 3W).
  - **Width 0.5:** about 3.7× on the ESP32-S3; fine on the Linux boards.
  - **Width 1.0:** about 6× on the Pi Zero 2 W, about 1.1× on the ESP32-S3, and it does not fit the H743's 2 MB flash at int8.
- **Dense connectome cost:** at small widths, the dense 866×866 connectome product is most of the MACs, about 2.25M. A microcontroller port must use the sparse edge list (9,556 edges, about 29k MACs per step).
- **Board latency:** the per-board numbers in `out_local/profile.json` are estimates from assumed throughput, not measurements.
- **Reasoning heads:** these are rough label decoders, not language. Their accuracy is unmeasured, and the trace sometimes contradicts itself (for example "clear" while the nearest obstacle is 0.6 m away).
