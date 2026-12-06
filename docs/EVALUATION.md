# Evaluation

## Three-seed synthetic benchmark

These are executed results from this implementation. Each seed used 8 machines × 14,000 minutes, 100 twin replicas per scenario, 300 independent plant-oracle replicas and 12 held-out snapshots. The regime shift occurs at minute 9,604 in this implementation. Policy columns give mean **percentage-point** reductions measured in the plant oracle at the common cost budget of 3, before applying the abstention rule.

| Seed | Graph precision | Graph recall | Detector PR-AUC | Twin policy gain | Predictive policy gain | Best possible gain | Abstentions |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.867 | 0.929 | 0.844 | 14.8 | -0.9 | 14.9 | 11/12 |
| 2 | 0.933 | 1.000 | 0.832 | 14.6 | 8.2 | 14.9 | 6/12 |
| 3 | 0.867 | 0.929 | 0.806 | 14.9 | 2.4 | 15.3 | 11/12 |

Across 36 held-out snapshots, the budgeted causal candidate captured 98.5% of the oracle's achievable improvement (14.8 of 15.0 points). The mean within-incident Spearman correlation across 36 nonconstant menus was 0.912. The uncertainty policy withheld 28 of 36 operational recommendations. A candidate can rank well while its absolute effect remains too uncertain for a recommendation.

**Claims of at least 40% relative reduction.** The budget-optimized candidates made zero such claims; claim precision is undefined for this cohort. The smaller default demo uses a different seed, training length and cohort.

**80% effect intervals.** The measured half-widths were 27.7, 21.7, 30.3 percentage points by seed. Empirical coverage across all held-out action rows was 100.0%, 97.7%, 100.0%. The calibration score uses the maximum menu error per incident, so row-level coverage can exceed the nominal target. Out-of-distribution coverage remains unknown.

Each benchmark JSON in `benchmarks/` contains the graph, baselines, outcomes of each action, interval, cost and chosen policy for each incident. The reference architecture's original source code, simulated plant parameters and training rows were not supplied. Differences in dynamics, scored edges, sampling and intervals make its headline figures unsuitable as acceptance thresholds for this implementation.

## Hidden-state stress test

The separate stress run hides true wear behind a noisy proxy that also responds to the randomized damper. The learner sees the reported sensor while the oracle uses true damage. Seed 7 quarantined **vibration, wear**. The ambiguity guard withheld 5 of 5 recommendations. See `benchmarks/hidden-proxy.json` for effect differences and cluster intervals. A single synthetic negative-control experiment cannot validate this rule for a real plant.

## Real industrial trace

The NAB adapter processed 22,683 aligned five-minute readings from an industrial machine temperature trace with 4 published anomaly timestamps. All four annotations are treated as endpoint events, including operational anomalies. The test split contained 5,420 eligible forecast rows and a 0.443% positive prevalence for an anomaly in the next 24 steps.

| Real-data result | Measured value |
|---|---:|
| Four-view ensemble PR-AUC | 0.0416 |
| Single all-features PR-AUC | 0.0552 |
| Four-view Brier score | 0.00462 |
| Discovered edges | 0 |
| Available physical intervention levers | 0 |

The validation block contained one outcome class, so the detector used its uncalibrated view-average fallback. Only one sensor is available. The dataset supplies no randomized setpoints and no ground-truth intervention effects; all 3 real-data snapshots abstain. These data exercise ingestion, temporal features, detection, evidence export and the absence-of-evidence decision path. The adapter verifies the exact Git blob before training. The ZIP contains fitted outputs. The raw CSV can be retrieved from the upstream project.

Sources: [NAB data description](https://github.com/numenta/NAB/blob/master/data/README.md), [temperature CSV](https://github.com/numenta/NAB/blob/master/data/realKnownCause/machine_temperature_system_failure.csv), [anomaly labels](https://github.com/numenta/NAB/blob/master/labels/combined_labels.json).

## Checks performed

- Thirteen automated regression tests cover split boundaries, machine-local joins, gate behavior, oracle negative controls, abstention, saved/live scoring agreement, support validation, retried feedback, citations, optional provider fallback atomic update behavior and on-demand incident loading.
- A desktop browser exercised incident selection, graph inspection, the action budget, live custom simulation, evidence search, feedback, drift and benchmarks. All six views passed a 390-pixel viewport check. The offline file opened and displayed linked evidence without a server.
- The bundled synthetic and real-run Markdown trees passed strict loading and validation with okflib 0.5.0, with zero reported issues. The local link checker also verifies that every relative link resolves inside the bundle.
- The full update command trained a CSV-based revision, then processed an identical snapshot without publishing a duplicate.
- Verification ran on Linux with Python 3.12 and LightGBM 4.6.0. The external LLM provider was exercised through a mocked response.
