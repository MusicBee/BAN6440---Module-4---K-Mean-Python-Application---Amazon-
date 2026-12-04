# Amazon Last-Mile Route Segmentation Using K-Means

**Course:** BAN6440 -- Module 4\
**Project:** Unsupervised learning with K-Means clustering\
**Dataset:** 2021 Amazon Last Mile Routing Research Challenge\
**Primary model:** K-Means, *K* = 2

## 1. Project overview

This project applies unsupervised machine learning to historical Amazon
last-mile delivery routes. The objective is to identify groups of routes
with similar operational characteristics that can support route
analysis, delivery planning, workload assessment, and resource
allocation.

The analysis uses the Amazon Last Mile Routing Research Challenge
dataset. It develops route-level features, standardises the selected
clustering variables, evaluates candidate values of *K*, fits a baseline
K-Means model, profiles the resulting clusters, and performs a
station-adjusted sensitivity analysis.

The clusters describe patterns in the data. They should not be
interpreted as definitive measures of driver performance or route
quality.

## 2. Business problem and objectives

Last-mile delivery routes can differ in stop count, package volume,
service time, and vehicle-capacity utilisation. Treating every route as
operationally identical may hide useful patterns.

The project aims to:

-   identify groups of routes with similar operational characteristics;
-   determine a suitable number of clusters using inertia and silhouette
    analysis;
-   describe the operational profile of each cluster;
-   examine how strongly station-level differences are associated with
    cluster membership; and
-   assess whether the segmentation can be reproduced from the saved
    model and preprocessing artefacts.

## 3. Dataset

The project uses the **2021 Amazon Last Mile Routing Research
Challenge** dataset, available through the AWS Registry of Open Data.

-   Dataset page:
    https://registry.opendata.aws/amazon-last-mile-challenges/
-   Research publication: https://doi.org/10.1287/trsc.2022.1173
-   Training route records analysed: **6,112**
-   Routes in the full challenge dataset: **9,184**
-   Operational coverage: five US metropolitan areas and 17 station
    codes represented in the training data.

The training data files used include:

-   `route_data.json`
-   `package_data.json`
-   `travel_times.json`
-   `actual_sequences.json`
-   `invalid_sequence_scores.json`

The project uses the training data for feature engineering and
clustering. The invalid-sequence score is treated as a post-hoc
descriptive measure, not as a direct measure of route duration or
efficiency.

**Data-use note:** Review the dataset's current licence and terms before
redistributing the source data or using it commercially. The dataset was
identified in the project work as being subject to a Creative Commons
Attribution-NonCommercial 4.0 licence.

## 4. Methodology

### 4.1 Data preparation and feature engineering

The source JSON files were processed into route-level records. The
resulting feature dataset contains **6,112 rows and 19 columns**, with
no missing values in the engineered feature table used for the analysis.

Six features were selected for the baseline clustering model:

1.  `stop_count`
2.  `package_count`
3.  `packages_per_stop` (transformed using `log1p`)
4.  `total_service_time_seconds`
5.  `avg_package_volume_cm3`
6.  `capacity_utilization`

The selected variables represent route size, package workload,
service-time characteristics, package volume, and vehicle-capacity
utilisation.

The `StandardScaler` was fitted to the selected features so that
variables measured on different scales would contribute comparably to
distance calculations. The fitted scaler was saved for reuse.

### 4.2 Selecting the number of clusters

Candidate values of *K* from **2 to 10** were evaluated using inertia
and silhouette score.

     K       Inertia   Silhouette score
  ---- ------------- ------------------
     2   28,006.9798             0.2800
     3   21,695.5020             0.2424
     4   18,958.7998             0.2262
     5   17,220.8984             0.1991
     6   15,801.0644             0.1920
     7   14,688.5295             0.1887
     8   13,869.7679             0.1804
     9   13,141.3467             0.1763
    10   12,552.5757             0.1640

The highest tested silhouette score occurred at **K = 2**. The
silhouette score declined as *K* increased, and the inertia curve did
not show a sharp alternative elbow. Therefore, a two-cluster solution
was selected for the baseline model.

### 4.3 Baseline model

The baseline model used:

-   Algorithm: K-Means
-   Number of clusters: `2`
-   `random_state`: `42`
-   `n_init`: `50`
-   `max_iter`: `500`

The fitted model and route-level cluster assignments were saved as
project artefacts.

## 5. Baseline results

The model assigned all 6,112 routes to two clusters:

  Cluster       Routes    Share
  ----------- -------- --------
  Cluster 0      4,524   74.02%
  Cluster 1      1,588   25.98%

Selected average cluster characteristics:

  Measure                            Cluster 0   Cluster 1
  -------------------------------- ----------- -----------
  Stops per route                       161.97      108.18
  Packages per route                    242.95      225.49
  Packages per stop                       1.51        2.16
  Total service time (seconds)       15,362.52   18,852.91
  Average service time (seconds)         63.82       85.03
  Average package volume (cm³)       11,001.02   11,400.11
  Capacity utilisation                    0.75        0.72

**Interpretation:** Cluster 0 generally contains routes with more stops
and a lower average service-time intensity. Cluster 1 generally contains
routes with fewer stops, more packages per stop, and higher planned
service-time intensity. Neither cluster should automatically be labelled
as better or worse.

## 6. Station-adjusted sensitivity analysis

Station membership was associated with baseline cluster assignment
(Cramér's V = **0.5169**, chi-square = **1632.9228**, *p* \< 0.001).
This indicates that station-level operating differences are relevant to
the network-wide segmentation; it does not, by itself, establish
unfairness or bias.

A sensitivity model was therefore fitted after standardising the
selected features within each station. This model also used *K* = 2.

  Measure                                Baseline   Station-adjusted
  ------------------------------------ ---------- ------------------
  Silhouette score                          0.280              0.235
  Cramér's V for station association       0.5169             0.0643
  Station association p-value            \< 0.001             0.0649

The adjusted model substantially reduced the association between station
and cluster membership. Its adjusted Rand Index against the baseline
assignments was **0.1302**, showing that the two approaches produce
meaningfully different segmentations.

The **baseline model is retained as the primary network-wide
segmentation** because it has the higher silhouette score and preserves
network-level differences. The station-adjusted model is retained as a
sensitivity analysis for comparisons within stations. These models
answer different analytical questions.

## 7. Model validation and reproducibility

The saved baseline model and scaler were loaded and used to regenerate
predictions for the 6,112 route records.

Validation results:

-   Adjusted Rand Index against the saved baseline assignments:
    **1.0000**
-   Prediction agreement: **100%**
-   Reproduced cluster counts: 4,524 in Cluster 0 and 1,588 in Cluster
    1.
-   Automated project tests: **15 passed**.

The validation confirms that the saved preprocessing and model artefacts
reproduce the recorded baseline assignments in the tested environment.

## 8. Project outputs

The project produces or uses the following key outputs:

  -------------------------------------------------------------------------------------
  Artefact                                          Purpose
  ------------------------------------------------- -----------------------------------
  `data/processed/route_features.csv`               Engineered route-level feature
                                                    table

  `data/processed/clustering_features_scaled.csv`   Standardised clustering feature
                                                    matrix

  `models/standard_scaler.pkl`                      Fitted baseline feature scaler

  `models/kmeans_model.pkl`                         Fitted baseline K-Means model

  `models/station_adjusted_kmeans.pkl`              Station-adjusted sensitivity model

  `outputs/route_cluster_assignments.csv`           Baseline route-to-cluster
                                                    assignments

  `outputs/cluster_profiles.csv`                    Baseline cluster profiles

  `outputs/station_adjusted_assignments.csv`        Station-adjusted route assignments

  `outputs/station_adjusted_profiles.csv`           Station-adjusted cluster profiles
  -------------------------------------------------------------------------------------

The analysis scripts include the data preparation/feature engineering,
cluster evaluation, model validation, and automated tests. Use the
actual filenames in the submitted project directory if they differ from
these descriptions.

## 9. Running the project

Run the scripts from the project root directory, in the order required
by their inputs:

1.  Place the challenge training JSON files in the expected raw-data
    directory.
2.  Run the data preparation and feature engineering script to generate
    `data/processed/route_features.csv`.
3.  Run the clustering evaluation script to compare candidate values of
    *K*.
4.  Fit the baseline and station-adjusted models and generate their
    assignments and profiles.
5.  Run the validation script to confirm that the saved baseline model
    reproduces the assignments.
6.  Run the automated tests.

The project was developed and tested in a PyCharm environment using
Python. The recorded test run completed with **15 passed**. Exact
package versions and the final dependency list should be taken from the
project's `requirements.txt` or environment file, if supplied; do not
assume versions that are not recorded there.

Example test command:

``` bash
python -m pytest -q
```

Run the project's Python scripts using the interpreter configured for
the project environment.

## 10. Limitations and responsible use

-   K-Means produces distance-based groups; the clusters are descriptive
    and are not ground-truth operational categories.
-   The silhouette score of 0.280 for the baseline model indicates
    moderate rather than strong separation.
-   Station-level differences influence the baseline segmentation.
    Interpret network-wide and within-station comparisons according to
    the analytical question.
-   The project does not establish that cluster membership causes
    delivery outcomes.
-   Route score labels and post-hoc invalid-sequence scores should not
    be treated as independently verified measures of driver quality or
    operational efficiency.
-   The results should support investigation and planning, not automatic
    decisions about individual drivers, performance ratings, or
    employment.
-   Validate the features, model stability, and business impact on
    additional and more recent operational data before production use.

## 11. Suggested operational applications

Subject to further validation, the segmentation may help operations
teams:

-   compare route workload patterns;
-   identify routes with relatively high stop counts or service-time
    intensity;
-   support station-level capacity and workload discussions;
-   investigate route-planning and package-consolidation opportunities;
    and
-   design more targeted operational reviews.

A pilot should monitor operational outcomes over time and assess whether
any proposed intervention improves delivery planning without creating
unintended impacts.

## 12. References

1.  Amazon. (2021). *Amazon Last Mile Routing Research Challenge*. AWS
    Registry of Open Data.
    https://registry.opendata.aws/amazon-last-mile-challenges/
2.  Amazon Last Mile Routing Research Challenge research publication.
    https://doi.org/10.1287/trsc.2022.1173
3.  Scikit-learn documentation. *K-means clustering* and
    *StandardScaler*. https://scikit-learn.org/stable/

------------------------------------------------------------------------

**Project status:** Baseline K-Means model fitted, station-adjusted
sensitivity analysis completed, reproducibility validation completed,
and automated tests passed (15/15).
