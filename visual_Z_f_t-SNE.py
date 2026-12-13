import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

LABEL_PATH = "Final_cluster_result_all_{m}.csv"
FEATURE_PATH = "cluster_features_{m}.csv"
COORDINATE_PATH = "tSNE_results_with_labels_{m}.csv"
FIGURE_PATH = "t-SNE_visualization_of_z_f_{m}.png"
LABEL_NAMES = {0: "NC", 1: "MCI 1", 2: "MCI 2", 3: "MCI 3", 4: "AD"}
COLORS = {0: "royalblue", 1: "lightskyblue", 2: "green", 3: "pink", 4: "darkred"}


def load_staged_features(m):
    labels = pd.read_csv(LABEL_PATH.format(m=m))
    features = pd.read_csv(FEATURE_PATH.format(m=m))
    for table in (labels, features):
        if table['CombinedName'].isna().any() or table['CombinedName'].duplicated().any():
            raise ValueError("Sample IDs must be present and unique")
    if set(labels['CombinedName']) != set(features['CombinedName']):
        raise ValueError("Final labels and saved features must contain exactly the same samples")
    labels = labels[['CombinedName', 'Cluster']].copy()
    labels['Cluster'] = pd.to_numeric(labels['Cluster'], errors='raise')
    if not labels['Cluster'].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Expected NC=0, MCI stages=1/2/3 and AD=4")
    columns = [column for column in features if column.startswith('z_f_')]
    if len(columns) < 3:
        raise ValueError("3D t-SNE requires at least three saved feature dimensions")
    columns.sort(key=lambda column: int(column.removeprefix('z_f_')))
    merged = labels.merge(features[['CombinedName'] + columns], on='CombinedName',
                          how='left', sort=False, validate='one_to_one')
    data = merged[columns].to_numpy(dtype=float)
    if len(data) < 4 or not np.isfinite(data).all():
        raise ValueError("3D t-SNE requires at least four samples with finite features")
    return data, merged['Cluster'].to_numpy(dtype=int), merged['CombinedName'].to_numpy()


def plot_3d_tsne(data, labels, sample_ids, m, show=True):
    tsne = TSNE(n_components=3, random_state=0, perplexity=min(30.0, len(data) - 1))
    z_tsne = tsne.fit_transform(data)

    tsne_df = pd.DataFrame(z_tsne, columns=['tSNE1', 'tSNE2', 'tSNE3'])
    tsne_df.insert(0, 'CombinedName', sample_ids)
    tsne_df['Label'] = labels

    tsne_df.to_csv(COORDINATE_PATH.format(m=m), index=False)

    fig = plt.figure(figsize=(15, 15))
    ax = fig.add_subplot(111, projection='3d')

    for label in LABEL_NAMES:
        ax.scatter(z_tsne[labels == label, 0], z_tsne[labels == label, 1], z_tsne[labels == label, 2],
                   color=COLORS[label], label=LABEL_NAMES[label], alpha=0.4, s=25)

    ax.set_xlabel('tSNE1', fontsize=12, labelpad=10)
    ax.set_ylabel('tSNE2', fontsize=12, labelpad=10)
    ax.set_zlabel('tSNE3', fontsize=12, labelpad=10)

    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor('black')
        axis.set_tick_params(direction='out', width=1.5, pad=5)
    ax.set_box_aspect([1, 1, 1])


    ax.legend(title="Labels", loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=10)

    ax.set_title(f"t-SNE of staged samples (fold {m})", fontsize=14)

    plt.savefig(FIGURE_PATH.format(m=m), bbox_inches='tight', dpi=600)

    if show:
        plt.show()
    plt.close(fig)
    return tsne_df


def main():
    parser = argparse.ArgumentParser(description="Visualize staged NC/MCI/AD samples for one fold")
    parser.add_argument("--m", type=int, choices=range(10), default=0,
                        help="Fold index (0-9; default: 0)")
    parser.add_argument("--no-show", action="store_true", help="Save outputs without opening a plot window")
    args = parser.parse_args()
    data, labels, sample_ids = load_staged_features(args.m)
    plot_3d_tsne(data, labels, sample_ids, args.m, show=not args.no_show)


if __name__ == '__main__':
    main()
