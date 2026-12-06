# Model and evidence notes

## Learning lane

1. Split by step within the fleet. The first 48% of time is for training. The next 14% calibrates the detector. The following 14% calibrates intervention effects. The last 24% is held out. A forward event label asks whether any event occurs in the next H steps, excluding the current step. Drop labels without H observed future steps and purge H steps at partition boundaries.
2. Each sensor contributes its current level, three lags and three causal EWMAs with spans 10, 60 and 300. Backward event counts use 10, 60 and 300 steps. The 60-step view contributes TF-IDF mass, cosine similarity to a training-only precursor centroid and up to three SVD components. The forward window is restricted to a lead–lag diagnostic with 120 circular-shift nulls. A positive z-score means the second event tends to follow the first. Event asymmetry alone cannot admit an edge.
3. Generate sensor decoys from ridge conditional means and per-machine circularly shifted innovations. Event decoys come from conditional Bernoulli intensities. For each target, fit boosted gain and standardized lasso on paired real and decoy source levels with seasonal controls, adding target persistence for transitions. Normalize the two real-minus-decoy scores by their within-target 95th percentile, then add them. The transition target is a next-step delta, or a next-step binary event for failure.
4. Pool all eligible pair scores. The knockoff-plus counting threshold is the smallest positive magnitude t satisfying (1 + count(W ≤ −t)) / max(1, count(W ≥ t)) ≤ q. Apply q=0.20 to transitions and the stricter pooled q=0.10 threshold to the failure endpoint. Both thresholds use the whole eligible pair pool. Approximate time-series decoys can violate exchangeability. The configured q is a selection heuristic and must be checked against measured false edges. Domain priors exclude notifications as causes and exogenous variables as targets. Comparable feedback directions survive.
5. For events declared randomized, compare immediate changes in each sensor and 20-step endpoint risks for actuated and control observations. Cluster uncertainty by machine and 120-step blocks. A large sensor response with an outcome difference interval entirely inside ±7 points triggers conservative quarantine and re-gating. This is a randomized actuation contrast; it differs from the PDF's proposed per-failure counterfactual likelihood audit. Hidden physical causes can still confound observational results. The heuristic edge confidence scales the decoy margin by the evidence tier. It is not a probability that the edge is true.
6. Train four LightGBM detector views using all features, causal ancestors, event features and sensor dynamics. Two expanding, purged training folds supply out-of-fold predictions. The graph and event embedding are fitted inside each fold. Compare a logistic stack with a rank average based on out-of-fold score distributions. The default uses the rank average followed by validation-only Platt calibration. If a calibration block has only one class, use the uncalibrated view mean. Evaluate delayed-label refresh on later held-out rows after their predecessors' labels mature. The operational model remains frozen within a published run.

## Action lane

Fit state changes using ridge regression plus a small LightGBM residual model on the discovered ancestor subgraph. Exclude transitions immediately after a recorded failure or maintenance event at the origin step. The logistic head estimates the next-20-step failure probability. During a 120-step rollout, convert that probability to four-step survival using the exponent 4/20. This approximation assumes a roughly constant hazard within a short interval. Time features in the synthetic model use a 1,440-step cycle.

Sample entire residual/event vectors jointly to preserve contemporaneous covariance. Each candidate and baseline use common random numbers. Overwrite intervention targets after every transition, update history and accumulate survival. The synthetic oracle uses separate structural equations, future innovations and survival draws. Future setpoint holds start empty at the incident boundary in every oracle arm. Sustained interventions force the absolute requested settings for the entire horizon.

Single levers use five adjustment levels. Lever pairs use nine combinations. Candidate settings are clipped to observed ranges and duplicates are removed. The normalized effort is the sum of weight × absolute change / training standard deviation. RPM, coolant and lubrication cost weights are 3, 1 and 0.7. The symptom damper costs 0.3. The API rejects custom values outside observed ranges. Marginal support does not establish joint support for every lever combination.

Within the budget, choose the cheapest candidate reaching the fractional risk target. If none reaches it, choose the lowest predicted risk within the budget. The operational layer abstains when independent calibration is unavailable, the candidate's gain does not exceed the half-width, hidden-state ambiguity is flagged, or no supported path yields a gain. A custom continuous setpoint receives a model estimate but no calibrated interval outside the verified finite menu.

## Effect intervals and selection

In each calibration incident, compute the largest absolute discrepancy between a predicted and oracle risk reduction over the whole menu. Sort these incident-level maxima and take order statistic ceil((n+1) × 0.8). The band can be wide because it protects against searching the entire menu. Small samples can yield an unavailable quantile. Correlated and drifting industrial data can violate the exchangeability needed for distribution-free coverage. The evaluation report describes measured coverage on the selected held-out cases.

Replayable snapshots are selected using only the detector scores and time separation, with preference for different machines. An alert threshold of 30% defines the alert ledger. If few alerts fire, replayable snapshots can fall below threshold and are explicitly marked. Selection does not use held-out oracle risk. This differs from the PDF's oracle-filtered incident cohort. The naive baseline changes current lever readings in the all-features detector, freezes observed history and treats the damper as a reduced vibration reading.

## Update and provenance

Recent-window discovery rebuilds decoys and the actuation audit, compares edge scores, checks calibration and transition residuals, and fits a recency-weighted shadow twin. Historical scores retain their fitted model. The stream watcher can publish a new full training revision when input files, priors, verdicts or review dates change. Stable Markdown concept paths link the historical edge to its revised evidence. Evidence records contain generation timestamps, review dates, effect values and machine-confirmed status only for randomized-actuation checks.

The application targets local experiments and replay. Industrial claims require independent actuation evidence. The paper's proposed external temporal foundation models, TabPFN/Do-PFN cross-checks and a scorer pretrained over many unrelated synthetic system families remain research extensions. The runnable project uses LightGBM, ridge, lasso and logistic models throughout.

## Five-minute presentation route

| Time | Screen | Demonstration |
|---|---|---|
| 0:00–0:45 | Incident review | Select M-01 / 3,050. Point out the two different quantities: detector alert probability and twin baseline risk. |
| 0:45–1:40 | Causal graph | Select wear, inspect the incoming lever paths, then open the wear-to-failure evidence. Show the damper audit. |
| 1:40–2:50 | What-if lab | Apply a budget of 3 and 40% reduction target. Read the cost and calibrated interval. Change the budget to zero. |
| 2:50–3:35 | Evidence | Search for wear and open its concept. Show where the W statistic and estimator provenance live. |
| 3:35–4:20 | Drift monitor | Compare one edge across the two windows and inspect its updated concept. |
| 4:20–5:00 | Benchmarks | Compare policies under oracle replay, then switch incidents to show a withheld recommendation. |
