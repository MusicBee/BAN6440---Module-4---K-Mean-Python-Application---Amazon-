# Amazon Last-Mile Route Segmentation with K-Means

## Project purpose
This application uses unsupervised K-Means clustering to group historical Amazon delivery routes by operational characteristics. It is an exploratory segmentation project, not a route optimizer and not a supervised route-quality predictor.

## Dataset
2021 Amazon Last Mile Routing Research Challenge Dataset, Registry of Open Data on AWS:
https://registry.opendata.aws/amazon-last-mile-challenges/

AWS bucket: `s3://amazon-last-mile-challenges/`
Region: `us-west-2`
Public access: anonymous read; no AWS account is required.
License: Creative Commons Attribution-NonCommercial 4.0. Review the license before any commercial use.

The Registry describes 9,184 historical routes from 2018: 6,112 training routes and 3,072 evaluation routes across Seattle, Los Angeles, Austin, Chicago and Boston. The complete data download is approximately 3.1 GB.

## 1. Set up PyCharm
1. Install Python 3.10 or 3.11 (recommended) from https://www.python.org/downloads/.
2. Install PyCharm from https://www.jetbrains.com/pycharm/download/.
3. Open this project folder in PyCharm.
4. Create a project virtual environment: **Settings > Project > Python Interpreter > Add Interpreter > Virtualenv**.
5. Open the PyCharm terminal and run:
   `python -m pip install --upgrade pip`
   `pip install -r requirements.txt`

Python version is not known at project creation. Python 3.10/3.11 is a practical target; Python 3.9 may also work with compatible package versions.

## 2. Acquire the data
Install AWS CLI v2: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html

Verify access:
`aws s3 ls --no-sign-request s3://amazon-last-mile-challenges/`

Download the full challenge data:
`python download_data.py`

The download can take time and requires several GB of free disk space. AWS CLI sync can be rerun to continue an interrupted download. The script stores files under `data/raw/`.

## 3. Run the application
For an initial run, `config.py` sets `MAX_ROUTES = 1000` to limit memory and runtime. After verifying the file layout and output, change it to `None` to process all routes.

Run:
`python main.py`

Optional command-line controls:
- `python main.py --max-routes 500`
- `python main.py --max-routes 0` (all discovered routes)
- `python main.py --max-routes 500 --k 4`

Outputs are saved to `outputs/`; the fitted model and preprocessing transformers are saved to `models/`.

## 4. Outputs
- `route_features_raw.csv`: engineered route-level feature table.
- `cluster_selection_metrics.csv`: inertia and silhouette score for candidate K values.
- `route_clusters.csv`: each route's assigned cluster.
- `cluster_profiles.csv`: mean numeric feature values by cluster.
- `final_evaluation.csv`: silhouette, Davies-Bouldin and Calinski-Harabasz metrics.
- `elbow_method.png`, `silhouette_scores.png`, `route_clusters_pca.png`: charts.
- `models/kmeans_route_model.joblib`: fitted model, imputer, scaler and feature list.

## 5. Unit tests
Run:
`pytest -v`

Tests cover route feature extraction, missing-data processing, scaling, K-Means output, K selection and evaluation.

## Method and interpretation
K-Means is distance-based. Numeric features are median-imputed and standardised so high-magnitude measures do not dominate Euclidean distance. Candidate K values are evaluated using inertia (lower is better but always decreases with K) and silhouette score (higher is generally better). Final choice should consider the elbow, silhouette score, cluster sizes and operational interpretability.

Cluster numbers are arbitrary labels, not a ranking. Do not claim that a cluster is "best" without supporting operational evidence. The route score field is retained as metadata for post-cluster interpretation and is not used as a training feature.

## Important data note
The Amazon challenge files are structured route records. The feature extractor handles common JSON field aliases and nested stop/package records. Inspect the first downloaded route JSON and the official data-structure documentation if your particular file layout differs; adjust `_extract_route_objects()` or `routes_to_frame()` to match the exact schema rather than silently assuming a field exists.

## Dataset citation
Merchán, D., Arora, J., Pachon, J., Konduri, K., Winkenbach, M., Parks, S., & Noszek, J. (2022). *2021 Amazon Last Mile Routing Research Challenge: Data Set*. Transportation Science. https://doi.org/10.1287/trsc.2022.1173

Dataset accessed from the Registry of Open Data on AWS: https://registry.opendata.aws/amazon-last-mile-challenges/
