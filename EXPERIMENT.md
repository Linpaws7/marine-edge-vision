# When a smaller model misses more fish

## Decision

Use FP32 for the next recording trial if the device can sustain its processing load. Keep the mixed model for comparison on constrained hardware. A dashboard showing only clean-image F1 would favour the smaller model, yet it missed more labelled fish in every condition. An operator looking for missed events needs recall as well as precision.

## Measured results

Linux, Intel Xeon Platinum 8370C, OpenVINO 2026.5.1, two requested CPU threads, one stream, batch size one. Each process warmed up on eight frames and then processed 40 images under five conditions, giving 200 timed observations per variant.

| CPU model variant | ONNX size | Median | p95 | Frames/s | Highest sampled RSS |
|---|---:|---:|---:|---:|---:|
| FP32 | 10.08 MiB | 43.37 ms | 51.56 ms | 22.63 | 201.43 MiB |
| Mixed INT8 | 4.15 MiB | 35.13 ms | 45.76 ms | 27.49 | 216.00 MiB |

The smaller file reduced storage by about 59%. Throughput rose by about 21%, while the highest sampled process memory rose by about 15 MiB. The model size alone is a poor estimate of runtime memory. Measurements cover preprocessing, inference, non-maximum suppression and box conversion. They exclude file reads, stress transforms, scoring, tracking, video encoding and startup. Throughput is total frames divided by total timed seconds. RSS is sampled after each detection. Short-lived peaks may be higher.

| Condition | FP32 matched / extra / missed | Mixed matched / extra / missed | FP32 recall | Mixed recall |
|---|---:|---:|---:|---:|
| Original | 48 / 4 / 6 | 47 / 2 / 7 | 88.9% | 87.0% |
| Blur | 26 / 1 / 28 | 21 / 1 / 33 | 48.1% | 38.9% |
| Low light | 44 / 10 / 10 | 37 / 4 / 17 | 81.5% | 68.5% |
| Glare | 32 / 3 / 22 | 30 / 3 / 24 | 59.3% | 55.6% |
| Obstruction | 37 / 3 / 17 | 34 / 3 / 20 | 68.5% | 63.0% |

Clean precision was 92.31% for FP32 and 95.92% for mixed INT8. F1 was 0.9057 and 0.9126 respectively. A single label changes recall by 1.85 percentage points. For one concrete failure, inspect frame 00028 in the validation directory. FP32 detected the labelled fish in the original and missed it under blur.

## Method

1. Sample 16 training and 40 validation images from the MOUSS small collection. The sampling frame is the sorted list of available YOLO text labels in each split. Each draw uses Python Random(30013).sample with a fresh generator. File hashes in assets.sha256 identify the exact subset. Calibration and evaluation have no identical JPEG hashes.
2. Convert input to grayscale, preserve aspect ratio, pad to 640 × 640 with value 114, replicate across three channels and scale to [0,1]. Calibrate convolution layers outside the model.23 detection head using static min/max ranges, per-channel signed INT8 weights and unsigned 8-bit activations. The ONNX graph uses quantise/dequantise nodes. OpenVINO chooses CPU kernels. Some operations remain floating point.
3. Apply a 25 × 25 Gaussian blur with sigma 6, a brightness multiplier of 0.32, an 85% white elliptical overlay, or a dark strip covering the central fifth. Apply each change separately. Retain all original labels, even if a fish becomes fully hidden. This measures sensitivity to lost information.
4. Suppress overlapping predictions at IoU 0.45. Evaluate scores of at least 0.40 in descending order. Match each prediction to the best remaining label at IoU of at least 0.50. Aggregate counts across images. Extra predictions include possible annotation omissions.
5. For video, predict box motion with an eight-state Kalman filter. Assign strong detections by minimum cost using IoU of at least 0.25. Revisit unmatched tracks from the previous frame with scores from 0.10 to below 0.40 and IoU of at least 0.40. Only strong detections can start a track. Retire tracks after more than five missed frames. This is a compact adaptation of the two-stage idea in ByteTrack. It omits appearance matching and the reference implementation’s full lifecycle.

## Boundaries

The original model was trained on related MOUSS imagery. Neighbouring frames may be correlated. The validation subset favours labelled positives and cannot establish false alarms per hour on empty scenes. The five views reuse the same 40 images. No tracking ground truth was available for the 34-frame demonstration. No species, weight, legal compliance or unique catch count can be inferred from these results. One run per model on shared server hardware cannot predict sustained throughput or power draw on a laptop or on a boat.

## Pilot economics

The calculator assumes 600 hours of footage, one hour of review per recorded hour, £20 per reviewer hour, 70% retained manual review, £1,800 installation and £600 annual upkeep. These inputs are examples. At those values, 180 hours of avoided review would save £3,600 gross and £3,000 after upkeep. Simple payback would take 7.2 months. Keeping all footage in manual review costs £600 extra each year before capital costs. The experiment did not measure review savings.

For a pilot, collect consented deck footage from separate trips and reserve entire trips for testing. Synchronise sensor timestamps and retain an audit trail for each reviewed event. Have two reviewers independently label events, including empty scenes and overlapping fish. Compare counts, review minutes, missed events, ID switches, power and temperature over a full shift. Keep manual review in place until the operator agrees acceptable error limits and validates them on unseen trips.

## Tracking revision

The initial full-frame detector merged two fish at the start of the sequence and lost a fish near frame 21. The second version recovered all three in FP32, but mixed INT8 still missed one fish on frames 1, 2, 25, 26 and 28.

The revised monitor can retry dark crops with twice the intensity and inspect a smaller region around a missing track. It uses up to four extra inference calls per frame. Both variants use their own model throughout. A large detection may split into two if both parts fit its outline and overlap little. If either score is between 0.50 and 0.60, both detections must also match distinct active tracks at IoU of at least 0.60. The tracker never counts motion predictions alone.

Both demo runs now produce three distinct IDs across all 34 frames. These frames informed the changes. Treat this as a regression check on one short sequence. The dashboard timing and accuracy table evaluates single-pass detection only. Extra crops add processing time, and the effect on unseen footage remains unmeasured.
