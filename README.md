# Postprandial Glycemic Response Prediction from Cardiac (PPG) Wearable Signals

**Note on terminology:** this dataset contains PPG (photoplethysmography
— an optical wrist pulse sensor), not ECG (electrocardiogram). There are
no skin electrodes involved; `HR` and `IBI` are both derived from the
optical `BVP` waveform. See "Data describe" below.

## Aim
Determine whether a person's pre-meal cardiac signal alone — heart rate
and heart-rate-variability (HRV) features from a wrist-worn PPG sensor,
with no other sensor channel — adds real predictive power for their
post-meal glucose excursion, beyond meal macronutrient content alone.

## Objective
Build a meal-event-level dataset linking logged meals, continuous glucose
monitor (CGM) outcomes, and pre-meal cardiac (PPG-derived HR/HRV) features
across the study's participants; compare a macronutrients-only model
against a macronutrients-plus-cardiac-features model under
leave-one-subject-out cross-validation; and compare the relationship
between participants with lower vs. higher HbA1c (prediabetes risk).

## GPU requirement
None. Everything here is pandas/numpy feature engineering plus
scikit-learn `Ridge`/`RandomForestRegressor` on 14 usable subjects and
just over a thousand meal events — a CPU laptop handles this easily; no
Kaggle/RunPod GPU is needed for this notebook as built.

## Data fetch
PhysioNet's "BIG IDEAs Lab Glycemic Variability and Wearable Device Data"
(v1.1.3), fully open access (Open Data Commons Attribution license, no
credentialing required) — a static file download, not an API:

```bash
# packaged ZIP (~4.7 GB) — practical choice
curl -L -o big-ideas-glycemic-wearable-1.1.3.zip \
  https://physionet.org/static/published-projects/big-ideas-glycemic-wearable/big-ideas-lab-glycemic-variability-and-wearable-device-data-hypoglycemia-prediction-dataset-1.1.3.zip
unzip big-ideas-glycemic-wearable-1.1.3.zip -d big-ideas-glycemic-wearable

# or the raw recursive mirror (~34 GB uncompressed)
wget -r -N -c -np https://physionet.org/files/big-ideas-glycemic-wearable/1.1.3/
```

16 participants, each with 10 days of Dexcom G6 CGM, an Empatica E4
wristband (this project uses only its PPG-derived HR and IBI channels; it
also has electrodermal activity, skin temperature and accelerometry,
deliberately out of scope here), a self-logged food diary, and a single
static HbA1c value per participant.

**Disclosed limitation, stated upfront rather than discovered later:** the
dataset's own abstract describes a fuller blood panel (glucose,
lipoproteins, triglycerides) and an OGTT follow-up that were collected but
never released — the files were corrupted, per the dataset's own
documentation. Only HbA1c survived into the public release. This
project's scope is built around what's genuinely present, not what the
abstract implies.

## Data describe
Per participant: `Dexcom.csv` (glucose every 5 min), `BVP.csv` (64 Hz, raw
PPG waveform — not used directly here), `HR.csv` (1 Hz, peak-detected from
BVP), `IBI.csv` (inter-beat intervals, also peak-detected from BVP) — the
two channels this project actually uses — plus `EDA.csv` (4 Hz), `TEMP.csv`
(4 Hz) and `ACC.csv` (32 Hz, tri-axial), which exist in the dataset but are
out of scope for this cardiac-only project, and a food log with per-meal
macronutrient breakdown (carbohydrate, sugar, fiber, protein, fat,
calories). A single root-level `Demographics.csv` holds gender and HbA1c
per participant.

Two real, documented data-quality anomalies were found and handled during
this project (not silently worked around): participant 003's food log has
no header row and a genuinely shorter 11-field schema versus the standard
14 columns every other participant has, and participant 015's CGM sensor
only began recording after all of that participant's logged meals had
already occurred. Both participants are excluded from the final dataset
for these specific, verified reasons.

## Methods / Workflow — what we did
1. Defined pre-meal (cardiac feature) and post-meal (glucose outcome)
   windows around every logged meal.
2. Computed incremental AUC (iAUC), peak rise, and time-to-peak from the
   post-meal CGM trace.
3. Computed pre-meal cardiac (PPG-derived) summary features: HR mean/SD,
   and IBI-derived SDNN, RMSSD, and pNN50 (standard heart-rate-variability
   metrics).
4. Assembled a meal-event-level table across all usable participants.
5. Compared a macronutrients-only model against a
   macronutrients-plus-cardiac-features model (Ridge regression), under
   leave-one-subject-out cross-validation.
6. Added a participant-centered cardiac feature set (each cardiac feature
   minus that participant's own mean) to separate within-person signal
   from between-person baseline differences, and re-ran the same LOSO
   comparison.
7. Stratified by the ADA clinical HbA1c threshold (5.7%) into lower- and
   higher-risk subgroups for a separate comparison.
8. Fit a Random Forest on the full dataset to inspect which cardiac vs.
   macronutrient features the model leans on most.

## Results
**Final sample:** 14 of 16 participants, 1,063 total meal events (see
"Data describe" above for why 2 participants were excluded).

**Macros-only vs. cardiac-augmented, under leave-one-subject-out CV:**

| feature set | MAE | R² | Spearman ρ | p |
|---|---|---|---|---|
| macros_only | 1402.29 | -0.0044 | 0.0909 | 0.0030 |
| macros_plus_cardiac (raw) | 1437.24 | -0.0529 | 0.0628 | 0.0407 |
| macros_plus_centered_cardiac | 1406.36 | -0.0128 | 0.1132 | 0.0002 |

**HbA1c risk-group comparison (`iAUC`, mg/dL·min):**

| risk_group | mean | std | n |
|---|---|---|---|
| higher_risk (HbA1c ≥ 5.7%) | 2019.84 | 1971.83 | 561 |
| lower_risk (HbA1c < 5.7%) | 1708.86 | 1508.96 | 502 |

**Random Forest feature importance** (full-data fit, `macros_plus_cardiac`):
cardiac features (`ibi_sdnn`, `ibi_mean_ms`, `hr_mean`, `hr_sd`) occupy 4
of the top 5 slots, ahead of every macronutrient except `carb`.

## Biology interpretation of results
Raw cardiac features made cross-subject prediction *worse*, not better —
because an absolute reading like heart rate conflates two things: how a
person's current state compares to their own usual baseline (a real,
potentially generalizable autonomic signal), and the simple fact that
different people run different average heart rates for reasons unrelated
to glycemic response. A model tested on an unseen participant (which is
what leave-one-subject-out cross-validation specifically checks) cannot
know that person's personal baseline, so leaning on absolute cardiac level
adds noise rather than signal. Centering each cardiac feature on each
participant's own mean removes exactly that between-person component —
and once removed, a real, statistically significant signal emerges
(Spearman ρ nearly doubles, p drops from 0.041 to 0.0002), even though it
is not yet large enough to beat macros-only on absolute error (MAE, R²)
at this sample size. The Random Forest's full-data importance ranking,
which puts raw cardiac features near the top, is not in conflict with
this — a full in-sample fit has no held-out person to expose the
between-person confound that the LOSO comparison specifically detects.
Separately, the HbA1c risk-group comparison lands in the expected clinical
direction (higher-risk participants show a larger mean glucose excursion
per meal), supporting confidence that the underlying pipeline behaves
physiologically sensibly. Full depth in `INTERPRETATION.md`.

## Learning through project
The core transferable lesson: in any multi-subject physiological dataset,
a feature's *absolute* value and its *within-subject-centered* value can
tell opposite stories under subject-grouped cross-validation — and a
model that must generalize to a new subject (leave-one-subject-out being
the strictest honest test of that) will be actively hurt by a feature
whose predictive-looking in-sample correlation is really just encoding
between-subject identity. Diagnosing that distinction, rather than simply
swapping models when a result looks disappointing, is what actually
explains a counterintuitive result (cardiac features both "most
important" in a full-data fit and performance-*reducing* under proper
cross-validation) instead of leaving it unresolved.
