# Predetermined rollout videos

Truth is on the left and autoregressive prediction on the right. Each clip uses the first test trajectory and first fixed window for its dataset, seed 0, and all 24 forecast steps at 6 frames per second. Convection displays buoyancy and the radiative layer displays density.

Each panel follows array order with x increasing down and y increasing to the right. The color range spans the clip’s ground truth in training-standardized units. Predictions beyond that range saturate at the end colors. Magenta marks nonfinite predictions. See the [matched GIFs](../animations/README.md) for a scale that includes all predictions, the [video renderer](../../src/gphyt_attnres_study/reporting.py) and the [protocol](../../docs/protocol.md).
