import argparse
import os
import re
import warnings
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf

warnings.filterwarnings(action='ignore')


# Analyze one requested fold, or all ten folds when --m is omitted.
parser = argparse.ArgumentParser(description="Count significant scales using final MCI stage labels")
parser.add_argument("--m", type=int, choices=range(10), default=None, help="Fold index (0-9); omit for all folds")
args = parser.parse_args()
cross_num = 10
folds = [args.m] if args.m is not None else range(cross_num)
cluster_file_pattern = 'Final_cluster_result_{m}.csv'
summary_suffix = str(args.m) if args.m is not None else 'all_folds'

cluster_dir = '.'
result_dir = './CD_LMM'

os.makedirs(result_dir, exist_ok=True)

cd_file = './.csv'


def extract_subject_id(combined_name):
    name = str(combined_name)

    match = re.match(r'(\d{3}_S_\d{4})', name)
    if match:
        return match.group(1)

    if '_' in name:
        return name.rsplit('_', 1)[0]

    return name


def safe_filename(name):
    name = str(name)
    name = re.sub(r'[\/:*?"<>| ]+', '_', name)

    return name


def fit_mixedlm_with_optimizers(model):
    optimizers = ['lbfgs', 'powell', 'cg', 'bfgs', 'nm']
    last_error = None

    for method in optimizers:
        try:
            result = model.fit(
                reml=False,
                method=method,
                maxiter=2000,
                disp=False
            )

            if getattr(result, "converged", False):
                return result, method
            else:
                last_error = RuntimeError(
                    f"{method} finished but did not converge."
                )

        except Exception as e:
            last_error = e

    raise last_error


def extract_pvalue_from_terms(fit_result, target_patterns):
    for term in fit_result.pvalues.index:
        matched = True

        for pattern in target_patterns:
            if pattern not in term:
                matched = False
                break

        if matched:
            pval = fit_result.pvalues[term]

            if np.isfinite(pval):
                return pval
            else:
                return np.nan

    return np.nan


def run_lmm_pairwise_from_all_samples(data, feature_name):
    data = data.copy()

    data['Cluster'] = data['Cluster'].astype(int)
    data['SubjectID'] = data['SubjectID'].astype(str)

    result = {
        "p12": np.nan,
        "p13": np.nan,
        "p23": np.nan,
        "ref1_method": "Failed",
        "ref2_method": "Failed",
        "ref1_status": "Not_run",
        "ref2_status": "Not_run",
        "ref1_error": "",
        "ref2_error": "",
        "pairwise_status": "Failed"
    }

    try:
        full_model_ref1 = smf.mixedlm(
            f"Q('{feature_name}') ~ C(Cluster, Treatment(reference=1))",
            data=data,
            groups=data["SubjectID"]
        )

        full_fit_ref1, full_method_ref1 = fit_mixedlm_with_optimizers(
            full_model_ref1
        )

        p12 = extract_pvalue_from_terms(
            full_fit_ref1,
            ["C(Cluster, Treatment(reference=1))", "[T.2]"]
        )

        p13 = extract_pvalue_from_terms(
            full_fit_ref1,
            ["C(Cluster, Treatment(reference=1))", "[T.3]"]
        )

        result["p12"] = p12
        result["p13"] = p13
        result["ref1_method"] = full_method_ref1
        result["ref1_status"] = "Valid_LMM"

    except Exception as e:
        print(f"[Warning] ref=1 LMM failed for {feature_name}: {e}")
        result["ref1_status"] = "Ref1_LMM_failed"
        result["ref1_error"] = str(e).replace(',', ';')

    try:
        full_model_ref2 = smf.mixedlm(
            f"Q('{feature_name}') ~ C(Cluster, Treatment(reference=2))",
            data=data,
            groups=data["SubjectID"]
        )

        full_fit_ref2, full_method_ref2 = fit_mixedlm_with_optimizers(
            full_model_ref2
        )

        p23 = extract_pvalue_from_terms(
            full_fit_ref2,
            ["C(Cluster, Treatment(reference=2))", "[T.3]"]
        )

        result["p23"] = p23
        result["ref2_method"] = full_method_ref2
        result["ref2_status"] = "Valid_LMM"

    except Exception as e:
        print(f"[Warning] ref=2 LMM failed for {feature_name}: {e}")
        result["ref2_status"] = "Ref2_LMM_failed"
        result["ref2_error"] = str(e).replace(',', ';')

    if result["ref1_status"] == "Valid_LMM" and result["ref2_status"] == "Valid_LMM":
        result["pairwise_status"] = "All_from_full_data_LMM"

    elif result["ref1_status"] == "Valid_LMM" or result["ref2_status"] == "Valid_LMM":
        result["pairwise_status"] = "Partially_valid_LMM"

    else:
        result["pairwise_status"] = "Failed"

    return result


summary_records = []


for m in folds:

    cluster_file = os.path.join(cluster_dir, cluster_file_pattern.format(m=m))

    if not os.path.exists(cluster_file):
        print(f"[Warning] Cluster file does not exist: {cluster_file}")
        continue

    cluster_data = pd.read_csv(cluster_file)

    suffix = f'Z_f_MCI_{m}'

    cluster_data['CombinedName'] = cluster_data['CombinedName'].astype(str)
    cluster_data['Cluster'] = cluster_data['Cluster'].astype(int)

    if set(cluster_data['Cluster'].unique()) != {1, 2, 3}:
        raise ValueError('NSD requires final MCI stage labels 1/2/3; run staging first')

    cluster_data['SubjectID'] = cluster_data['CombinedName'].apply(
        extract_subject_id
    )

    CombinedNames = cluster_data['CombinedName']

    cd_data = pd.read_csv(cd_file)

    cd_data['CombinedName'] = cd_data['CombinedName'].astype(str)
    cd_data['SubjectID'] = cd_data['CombinedName'].apply(extract_subject_id)

    features = cd_data.columns.tolist()

    for col in ['CombinedName', 'SubjectID', 'Cluster']:
        if col in features:
            features.remove(col)

    matched_cd_data = cd_data[
        cd_data['CombinedName'].isin(CombinedNames)
    ].copy()

    # The current clustering output is authoritative, even if clinical data has old labels.
    matched_cd_data = matched_cd_data.drop(columns=['Cluster'], errors='ignore')
    matched_cd_data = matched_cd_data.merge(
        cluster_data[['CombinedName', 'Cluster', 'SubjectID']],
        on='CombinedName',
        how='inner',
        suffixes=('', '_cluster')
    )

    if 'SubjectID_cluster' in matched_cd_data.columns:
        matched_cd_data['SubjectID'] = matched_cd_data['SubjectID_cluster']
        matched_cd_data.drop(columns=['SubjectID_cluster'], inplace=True)

    matched_cd_data['SubjectID'] = matched_cd_data['SubjectID'].astype(str)
    matched_cd_data['Cluster'] = matched_cd_data['Cluster'].astype(int)

    print(f"\n========== m={m} ==========")
    print(f"Matched timepoint count: {matched_cd_data.shape[0]}")
    print(f"Matched subject count: {matched_cd_data['SubjectID'].nunique()}")
    print("Cluster distribution:")
    print(matched_cd_data['Cluster'].value_counts().sort_index())

    for feature in features:

        non_nan_data = matched_cd_data[feature].dropna().values.reshape(-1, 1)

        if len(non_nan_data) > 1:
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(non_nan_data).flatten()

            matched_cd_data.loc[
                matched_cd_data[feature].notna(),
                feature
            ] = scaled_data

    count_p12 = 0
    count_p13 = 0
    count_p23 = 0

    count_pairwise_any = 0
    count_pairwise_all = 0

    count_valid_p12 = 0
    count_valid_p13 = 0
    count_valid_p23 = 0

    count_valid_any = 0

    result_filename = (
        f'{result_dir}/Result_CD_LMM_PairwiseCount_AllSamples_{suffix}.csv'
    )

    with open(result_filename, 'w') as file:

        file.write(
            'Feature,'
            'p12_raw,p13_raw,p23_raw,'
            'Significant_p12,Significant_p13,Significant_p23,'
            'Significant_pairwise_any,'
            'Significant_pairwise_all,'
            'Significant_pairwise_count,'
            'Pairwise_status,'
            'Ref1_model_optimizer,'
            'Ref2_model_optimizer,'
            'Ref1_status,'
            'Ref2_status,'
            'Ref1_error,'
            'Ref2_error,'
            'N_total,'
            'N_cluster1,N_cluster2,N_cluster3,'
            'N_subjects,'
            'N_subjects_cluster1,N_subjects_cluster2,N_subjects_cluster3,'
            'Scale_std\n'
        )

        for feature_name in features:

            feature_df = matched_cd_data[
                ['CombinedName', 'SubjectID', 'Cluster', feature_name]
            ].copy()

            feature_df = feature_df.dropna(subset=[feature_name])

            feature_df['Cluster'] = feature_df['Cluster'].astype(int)
            feature_df['SubjectID'] = feature_df['SubjectID'].astype(str)

            feature_df = feature_df[
                feature_df['Cluster'].isin([1, 2, 3])
            ].copy()

            cluster1 = feature_df.loc[
                feature_df['Cluster'] == 1,
                feature_name
            ].values

            cluster2 = feature_df.loc[
                feature_df['Cluster'] == 2,
                feature_name
            ].values

            cluster3 = feature_df.loc[
                feature_df['Cluster'] == 3,
                feature_name
            ].values

            n1 = len(cluster1)
            n2 = len(cluster2)
            n3 = len(cluster3)
            n_total = n1 + n2 + n3

            s1 = feature_df.loc[
                feature_df['Cluster'] == 1,
                'SubjectID'
            ].nunique()

            s2 = feature_df.loc[
                feature_df['Cluster'] == 2,
                'SubjectID'
            ].nunique()

            s3 = feature_df.loc[
                feature_df['Cluster'] == 3,
                'SubjectID'
            ].nunique()

            s_total = feature_df['SubjectID'].nunique()

            if n_total > 0:
                scale_std = np.nanstd(feature_df[feature_name].values)
            else:
                scale_std = np.nan

            enough_data = (
                n1 > 1 and n2 > 1 and n3 > 1 and
                s1 > 1 and s2 > 1 and s3 > 1 and
                s_total > 3
            )

            enough_variation = np.isfinite(scale_std) and scale_std > 0

            if enough_data and enough_variation:

                lmm_result = run_lmm_pairwise_from_all_samples(
                    feature_df,
                    feature_name
                )

                p12 = lmm_result["p12"]
                p13 = lmm_result["p13"]
                p23 = lmm_result["p23"]

                pairwise_status = lmm_result["pairwise_status"]
                ref1_method = lmm_result["ref1_method"]
                ref2_method = lmm_result["ref2_method"]
                ref1_status = lmm_result["ref1_status"]
                ref2_status = lmm_result["ref2_status"]
                ref1_error = lmm_result["ref1_error"]
                ref2_error = lmm_result["ref2_error"]

                significant_p12 = int(np.isfinite(p12) and p12 < 0.05)
                significant_p13 = int(np.isfinite(p13) and p13 < 0.05)
                significant_p23 = int(np.isfinite(p23) and p23 < 0.05)

                valid_p12 = int(np.isfinite(p12))
                valid_p13 = int(np.isfinite(p13))
                valid_p23 = int(np.isfinite(p23))

                significant_pairwise_count = (
                    significant_p12 +
                    significant_p13 +
                    significant_p23
                )

                significant_pairwise_any = int(
                    significant_pairwise_count >= 1
                )

                significant_pairwise_all = int(
                    significant_pairwise_count == 3
                )

                count_p12 += significant_p12
                count_p13 += significant_p13
                count_p23 += significant_p23

                count_pairwise_any += significant_pairwise_any
                count_pairwise_all += significant_pairwise_all

                count_valid_p12 += valid_p12
                count_valid_p13 += valid_p13
                count_valid_p23 += valid_p23

                count_valid_any += int(
                    valid_p12 or valid_p13 or valid_p23
                )

                file.write(
                    f'{feature_name},'
                    f'{p12:.30f},'
                    f'{p13:.30f},'
                    f'{p23:.30f},'
                    f'{significant_p12},'
                    f'{significant_p13},'
                    f'{significant_p23},'
                    f'{significant_pairwise_any},'
                    f'{significant_pairwise_all},'
                    f'{significant_pairwise_count},'
                    f'{pairwise_status},'
                    f'{ref1_method},'
                    f'{ref2_method},'
                    f'{ref1_status},'
                    f'{ref2_status},'
                    f'{ref1_error},'
                    f'{ref2_error},'
                    f'{n_total},'
                    f'{n1},{n2},{n3},'
                    f'{s_total},'
                    f'{s1},{s2},{s3},'
                    f'{scale_std:.10f}\n'
                )

            else:

                if not enough_variation:
                    pairwise_status = "Insufficient_variation"
                else:
                    pairwise_status = "Insufficient_data"

                file.write(
                    f'{feature_name},'
                    f'nan,nan,nan,'
                    f'0,0,0,'
                    f'0,0,0,'
                    f'{pairwise_status},'
                    f'Insufficient_data,'
                    f'Insufficient_data,'
                    f'Insufficient_data,'
                    f'Insufficient_data,'
                    f','
                    f','
                    f'{n_total},'
                    f'{n1},{n2},{n3},'
                    f'{s_total},'
                    f'{s1},{s2},{s3},'
                    f'{scale_std:.10f}\n'
                )

    summary_records.append({
        "Fold": m,

        "Significant_Feature_Count_Cluster1_vs_2": count_p12,
        "Significant_Feature_Count_Cluster1_vs_3": count_p13,
        "Significant_Feature_Count_Cluster2_vs_3": count_p23,

        "Significant_Feature_Count_Pairwise_Any": count_pairwise_any,
        "Significant_Feature_Count_Pairwise_All": count_pairwise_all,

        "Valid_Feature_Count_Cluster1_vs_2": count_valid_p12,
        "Valid_Feature_Count_Cluster1_vs_3": count_valid_p13,
        "Valid_Feature_Count_Cluster2_vs_3": count_valid_p23,

        "Valid_Feature_Count_Pairwise_Any": count_valid_any
    })

    print(f"\nFor m={m}:")
    print(f"Cluster 1 vs 2 significant feature count: {count_p12}")
    print(f"Cluster 1 vs 3 significant feature count: {count_p13}")
    print(f"Cluster 2 vs 3 significant feature count: {count_p23}")
    print(f"Any pairwise significant feature count: {count_pairwise_any}")
    print(f"All pairwise significant feature count: {count_pairwise_all}")


summary_df = pd.DataFrame(summary_records)

summary_output_file = (
    f'{result_dir}/Summary_Pairwise_Significant_Feature_Counts_{summary_suffix}.csv'
)

summary_df.to_csv(summary_output_file, index=False)

print("\n========== All folds completed ==========")
print(f"Summary saved to: {summary_output_file}")

if len(summary_df) > 0:

    print("\nMean significant feature counts:")

    print(
        "Cluster 1 vs 2:",
        summary_df["Significant_Feature_Count_Cluster1_vs_2"].mean()
    )

    print(
        "Cluster 1 vs 3:",
        summary_df["Significant_Feature_Count_Cluster1_vs_3"].mean()
    )

    print(
        "Cluster 2 vs 3:",
        summary_df["Significant_Feature_Count_Cluster2_vs_3"].mean()
    )

    print(
        "Any pairwise significant:",
        summary_df["Significant_Feature_Count_Pairwise_Any"].mean()
    )

    print(
        "All pairwise significant:",
        summary_df["Significant_Feature_Count_Pairwise_All"].mean()
    )