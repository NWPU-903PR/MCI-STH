"""Relabel three MCI clusters using their distances to NC and AD references."""
import numpy as np
import pandas as pd


def assign_stage_labels(cluster_centers, nc_center, ad_center):
    if len(cluster_centers) != 3:
        raise ValueError("Exactly three MCI clusters are required for stages 1/2/3")
    nc_center = np.asarray(nc_center, dtype=float)
    ad_center = np.asarray(ad_center, dtype=float)
    if nc_center.ndim != 1 or ad_center.shape != nc_center.shape:
        raise ValueError("NC and AD centers must be vectors with the same shape")
    if not np.isfinite(nc_center).all() or not np.isfinite(ad_center).all():
        raise ValueError("Reference centers must be finite")
    dist_nc, dist_ad = {}, {}
    for label, center in cluster_centers.items():
        center = np.asarray(center, dtype=float)
        if center.shape != nc_center.shape or not np.isfinite(center).all():
            raise ValueError("Cluster centers must be finite and match the reference shape")
        dist_nc[label] = float(np.linalg.norm(center - nc_center))
        dist_ad[label] = float(np.linalg.norm(center - ad_center))

    def nearest(distances, reference):
        minimum = min(distances.values())
        candidates = [label for label, distance in distances.items()
                      if np.isclose(distance, minimum, rtol=1e-7, atol=1e-10)]
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous staging: multiple clusters are equally close to {reference}")
        return candidates[0]

    first = nearest(dist_nc, "NC")
    third = nearest(dist_ad, "AD")
    if first == third:
        raise ValueError("Ambiguous staging: the same cluster is closest to NC and AD")
    mapping = {label: 2 for label in cluster_centers}
    mapping[first] = 1
    mapping[third] = 3
    return mapping, dist_nc, dist_ad


def stage_sample_tables(cluster_table, feature_table):
    """Return MCI-only and all-subject labels, keeping NC=0 and AD=4 fixed."""
    metric_names = {'Silhouette Coefficient', 'Calinski-Harabasz Index',
                    'Davies-Bouldin Index', 'Residual Sum of Squares'}
    samples = cluster_table.loc[
        ~cluster_table['CombinedName'].isin(metric_names), ['CombinedName', 'Cluster']
    ].copy()
    if samples['CombinedName'].isna().any() or feature_table['CombinedName'].isna().any():
        raise ValueError("Sample IDs must not be missing")
    if samples['CombinedName'].duplicated().any() or feature_table['CombinedName'].duplicated().any():
        raise ValueError("Sample IDs must be unique")
    if set(samples['CombinedName']) != set(feature_table['CombinedName']):
        raise ValueError("Cluster labels and features must contain exactly the same samples")
    labels = pd.to_numeric(samples['Cluster'], errors='raise')
    if not labels.isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Expected NC=0, MCI cluster IDs=1/2/3 and AD=4")
    samples['Cluster'] = labels.astype(int)
    if not {0, 4}.issubset(set(samples['Cluster'])):
        raise ValueError("Both NC=0 and AD=4 samples are required in cluster_result")
    columns = [column for column in feature_table if column.startswith('z_f_')]
    if not columns:
        raise ValueError("Saved features must contain z_f_ columns")
    columns.sort(key=lambda column: int(column.removeprefix('z_f_')))
    samples_with_features = samples.merge(
        feature_table[['CombinedName'] + columns], on='CombinedName',
        how='left', sort=False, validate='one_to_one'
    )
    features = samples_with_features[columns].to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("Saved features must be finite")
    groups = samples_with_features['Cluster'].to_numpy()
    nc_center = features[groups == 0].mean(axis=0)
    ad_center = features[groups == 4].mean(axis=0)
    cluster_centers = {label: features[groups == label].mean(axis=0)
                       for label in (1, 2, 3) if np.any(groups == label)}
    mapping, dist_nc, dist_ad = assign_stage_labels(cluster_centers, nc_center, ad_center)
    final_all = samples.copy()
    mci_rows = final_all['Cluster'].isin([1, 2, 3])
    final_all.loc[mci_rows, 'Cluster'] = final_all.loc[mci_rows, 'Cluster'].map(mapping)
    final_all['Cluster'] = final_all['Cluster'].astype(int)
    final_mci = final_all.loc[mci_rows].copy()
    return final_mci, final_all, mapping, dist_nc, dist_ad
