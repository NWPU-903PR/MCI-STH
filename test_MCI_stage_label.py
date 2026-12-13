"""Stage MCI clusters using NC/AD centers from the same saved feature set."""
import argparse
import pandas as pd
from utils.stage_labels import stage_sample_tables


def main():
    parser = argparse.ArgumentParser(description="Relabel MCI clusters for one fold")
    parser.add_argument("--m", type=int, choices=range(10), default=0,
                        help="Fold index (0-9; default: 0)")
    m = parser.parse_args().m

    # KMeans output includes NC=0, unordered MCI clusters=1/2/3, and AD=4.
    input_cluster_file = f'./cluster_result_{m}.csv'
    input_feature_file = f'./cluster_features_{m}.csv'
    output_file = f'./Final_cluster_result_{m}.csv'
    output_all_file = f'./Final_cluster_result_all_{m}.csv'

    cluster_table = pd.read_csv(input_cluster_file)
    feature_table = pd.read_csv(input_feature_file)
    final_mci, final_all, mapping, dist_nc, dist_ad = stage_sample_tables(
        cluster_table, feature_table
    )
    print(f"Distances to NC: {dist_nc}")
    print(f"Distances to AD: {dist_ad}")
    print(f"Original cluster -> MCI stage: {mapping}")

    # NSD reads MCI-only stages. The all-subject file preserves reference labels 0/4.
    final_mci.to_csv(output_file, index=False)
    final_all.to_csv(output_all_file, index=False)
    print(f"MCI stages saved to {output_file}")
    print(f"All-subject labels (NC=0, MCI=1/2/3, AD=4) saved to {output_all_file}")


if __name__ == '__main__':
    main()
