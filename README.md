# Uncovering Spatiotemporal Heterogeneity in Mild Cognitive Impairment via Incomplete Multi-Modal Data Integration

MCI-STH is a PyTorch framework for characterizing heterogeneity in mild cognitive impairment (MCI) using structural MRI (sMRI), AV45-PET, and single-nucleotide polymorphism (SNP) data. It integrates available modalities and estimates missing PET or SNP representations from sMRI. The workflow combines AD/NC-supervised representation learning, MCI clustering, reference-based stage assignment, clinical-scale analysis, and feature visualization.

## Software requirements

The original implementation specifies the following environment:

| Component | Version |
| --- | --- |
| Python | 3.9 |
| PyTorch (`torch`) | 2.0.1 |
| NumPy | 1.25.0 |
| pandas | 2.0.3 |
| NiBabel (`nibabel`) | 5.1.0 |

The analysis scripts also require **scikit-learn**, **statsmodels**, and **Matplotlib**. CUDA-enabled hardware is recommended for training; the training script falls back to CPU when CUDA is unavailable.

Run all commands below from the project root.

## Data preparation

Prepare the following inputs:

```text
data/
├── mwp1_nii/             # Preprocessed sMRI images
├── AV45-PET/             # Preprocessed AV45-PET images, where available
├── Data_SNP.csv          # SNP features indexed by the ID column
├── train+val_set.txt     # AD and NC samples for representation learning
└── all_set.txt           # NC, MCI, and AD samples for downstream analysis
```

Image filenames must follow the conventions in `utils/nii_read.py`. Each sample requires an sMRI image. PET availability is determined from the presence of its image file; SNP availability is determined from the subject ID in `Data_SNP.csv`. The SNP encoder expects 1,549 features per subject.

Sample lists contain a sample ID and a diagnostic label, separated by a tab, without a header:

```text
002_S_0295_m60	1
002_S_0729_bl	2
002_S_0729_m12	3
```

**Input diagnostic labels:** NC = `1`, MCI = `2`, AD = `3`.

These input labels differ from the output stage labels described below. `all_set.txt` must contain both NC and AD reference samples, as well as the MCI samples to be clustered. Use unique sample IDs and sufficient MCI samples to evaluate three clusters.

For clinical-scale analysis, prepare a CSV containing `CombinedName` and numeric scale columns. `CombinedName` must match the sample IDs in the clustering output. Set `cd_file` in `test_result_NSD.py` to this CSV before running the analysis.

## Workflow

The index `m` ranges from `0` to `9` and identifies a training run and its downstream results. Keep the same index throughout each analysis.

### 1. Train the representation model

```bash
python main.py --epochs 200 --learning_rate 0.0001 --batch_size 10 --optimizer Adam
```

Training uses AD and NC samples only. The script performs ten repeated, class-stratified 80/20 train/validation splits and saves the checkpoint with the lowest validation loss for each run:

```text
model/MCI_STH_{m}.pth
```

### 2. Cluster MCI samples

```bash
python test_KMeans.py --m 0
```

The script loads `model/MCI_STH_0.pth` and extracts fused features for all samples in `data/all_set.txt`. KMeans is fitted **only to MCI samples**, with three clusters. NC and AD samples provide reference groups and do not participate in KMeans fitting.

Outputs for each run:

| File | Contents |
| --- | --- |
| `cluster_result_{m}.csv` | All sample IDs and labels: NC = `0`, unordered MCI cluster IDs = `1/2/3`, AD = `4` |
| `cluster_features_{m}.csv` | All sample IDs and the fused features used in that inference run |
| `cluster_metrics_{m}.csv` | Silhouette coefficient, Calinski–Harabasz index, Davies–Bouldin index, and residual sum of squares for MCI clustering |

The MCI cluster IDs at this step do not indicate stage order. Saved features are reused for stage assignment and visualization, avoiding an additional stochastic VAE inference pass.

### 3. Assign reference-based MCI stage labels

```bash
python test_MCI_stage_label.py --m 0
```

The script reads the clustering labels and saved features for the selected run. It computes the mean feature vectors of the NC group, AD group, and each MCI cluster, then assigns labels using Euclidean distance:

- **MCI 1:** the cluster closest to the NC reference center.
- **MCI 3:** the cluster closest to the AD reference center.
- **MCI 2:** the remaining cluster.

If the same cluster is closest to both reference centers, or a nearest-center assignment is tied within numerical tolerance, the script reports an ambiguous assignment instead of assigning an arbitrary order. 

| File | Contents |
| --- | --- |
| `Final_cluster_result_{m}.csv` | MCI samples only, with reassigned stage labels `1/2/3` |
| `Final_cluster_result_all_{m}.csv` | All samples: NC = `0`, MCI stages = `1/2/3`, AD = `4` |

Both files contain `CombinedName` and `Cluster`. 

### 4. Evaluate clinical-scale differences

After configuring `cd_file` in `test_result_NSD.py`, run:

```bash
python test_result_NSD.py --m 0
```

The script uses `Final_cluster_result_0.csv`, matches MCI samples to the clinical data, and fits random-intercept linear mixed-effects models grouped by subject. It evaluates the three stage comparisons: 1 vs. 2, 1 vs. 3, and 2 vs. 3.

The output includes per-scale p-values, fitting status, sample and subject counts, and counts of scales with *p*< 0.05. It reports each pairwise comparison separately, as well as scales significant in at least one comparison or in all three comparisons.

Results are written to `CD_LMM/`:

```text
Result_CD_LMM_PairwiseCount_AllSamples_Z_f_MCI_{m}.csv
Summary_Pairwise_Significant_Feature_Counts_{m}.csv
```

To process all ten run indices, omit `--m`:

```bash
python test_result_NSD.py
```

### 5. Visualize the fused features

```bash
python visual_Z_f_t-SNE.py --m 0
```

The script aligns `Final_cluster_result_all_0.csv` with `cluster_features_0.csv` by sample ID and applies three-dimensional t-SNE. The plot displays NC, MCI 1, MCI 2, MCI 3, and AD. No image reloading or model inference is needed.

Outputs:

```text
tSNE_results_with_labels_{m}.csv
t-SNE_visualization_of_z_f_{m}.png
```

The coordinate CSV includes sample IDs, t-SNE coordinates, and final labels. Add `--no-show` to save the outputs without opening a plot window:

```bash
python visual_Z_f_t-SNE.py --m 0 --no-show
```

## License

This project is distributed under the [MIT License](LICENSE).
