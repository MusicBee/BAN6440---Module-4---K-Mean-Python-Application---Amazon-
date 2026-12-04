# Executive Summary — K-Means Segmentation of Amazon Last-Mile Delivery Routes

**Objective.** This project applies unsupervised K-Means clustering to historical last-mile delivery routes from the 2021 Amazon Last Mile Routing Research Challenge dataset. The goal is to identify groups of routes with similar operational characteristics that may support delivery planning and resource allocation.

**Dataset and preparation.** The AWS Open Data Registry dataset contains 9,184 routes performed in 2018 across five US metropolitan areas. Route, stop and package information is converted into route-level measures such as stop count, drop-off count, package count, packages per drop-off, service time and geographic span. Missing numeric values are median-imputed and features are standardised before clustering.

**Method.** Candidate cluster counts are compared using the Elbow Method (inertia) and Silhouette Score. The selected K-Means model is evaluated using silhouette score, Davies-Bouldin index and Calinski-Harabasz score. Cluster profiles and a two-dimensional PCA plot are generated to support interpretation.

**Challenges and resolutions.** The source data are nested JSON rather than a simple flat table, so route, stop and package attributes must be parsed and aggregated. The full download is approximately 3.1 GB; a configurable route limit supports a smaller initial test before full processing. Feature scales and missing values are addressed using standardisation and median imputation. Unit tests verify feature extraction, preprocessing and clustering behaviour.

**Findings.** Replace this paragraph after running the application with the actual selected K, number of routes processed, cluster sizes, evaluation scores and distinguishing feature patterns. Do not report anticipated or fabricated results as observed findings.

**Conclusion and business value.** Route segmentation can reveal operationally similar route groups and provide a basis for further investigation of workload patterns. The clusters are exploratory and do not themselves optimise routes or prove causation. Recommendations should be based on the measured cluster profiles and validated with logistics stakeholders.
