# Cluster MCI samples; cluster IDs are unordered until reference-based staging.

import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

import torch
import warnings
import numpy as np
from sklearn import metrics
from sklearn.cluster import KMeans
import pandas as pd
from torch.autograd import Variable

from model import VAE_all
from utils.nii_read import load_nii_from_txt
from utils.csv_read import load_csv_from_txt
from utils.Data_label_preprocess_test import AD_MultiData

warnings.filterwarnings(action='ignore')
parser = argparse.ArgumentParser(description="Run one MCI-STH fold")
parser.add_argument("--m", type=int, choices=range(10), default=0, help="Fold index (0-9; default: 0)")
m = parser.parse_args().m

device = torch.device("cpu")  # Or "cuda" for GPU acceleration

IMG_PATH_sMRI = 'data/mwp1_nii/'
IMG_PATH_PET = 'data/AV45-PET/'
dataset_SNP = pd.read_csv('data/Data_SNP.csv', index_col='ID')
# Original diagnostic labels in this list: NC=1, MCI=2, AD=3.
dataset_PATH = "data/all_set.txt"

nii_data_dict, PET_data_dict, PET_label_dict = load_nii_from_txt(dataset_PATH, IMG_PATH_sMRI, IMG_PATH_PET)
SNP_data_dict, SNP_label_dict = load_csv_from_txt(dataset_PATH, dataset_SNP)

dset_test = AD_MultiData(dataset_PATH, nii_data_dict, PET_data_dict, PET_label_dict, SNP_data_dict, SNP_label_dict)
test_loader = torch.utils.data.DataLoader(dset_test, batch_size=1, shuffle=False, num_workers=0)

def calculate_rss(X, labels):
    rss = 0
    for k in np.unique(labels):
        cluster_points = X[labels == k]
        cluster_center = np.mean(cluster_points, axis=0)
        rss += np.sum((cluster_points - cluster_center)**2)
    return rss

model = VAE_all()
model.to(device)
n_clusters = 3  # Number of clusters

model.eval()
model_weight_path = f"model/MCI_STH_{m}.pth"
model.load_state_dict(torch.load(model_weight_path))

z_f_all = []
label_all = []

with torch.no_grad():
    for test_data in test_loader:
        for data_dic in test_data:
            sMRI, PET, label_PET, SNP, label_SNP, label = (
                Variable(data_dic['sMRI']).float().to(device),
                Variable(data_dic['PET']).float().to(device),
                Variable(data_dic['PET label']).to(device),
                Variable(data_dic['SNP']).float().to(device),
                Variable(data_dic['SNP label']).to(device),
                Variable(data_dic['label']).to(device)
            )


            sMRI_recon_x, sMRI_mu, sMRI_logvar, sMRI_z, \
            PET_recon_x, PET_mu, PET_logvar, PET_z, \
            SNP_recon_x, SNP_mu, SNP_logvar, SNP_z, \
            PET_mu_rg, PET_logvar_rg, PET_z_rg, \
            SNP_mu_rg, SNP_logvar_rg, SNP_z_rg, PET_y, SNP_y, muti_y, muti_z_f = model(
                sMRI, PET, label_PET, SNP, label_SNP, device)

            z_f_all.append(np.squeeze(muti_z_f.cpu().numpy()))
            label_all.append(np.squeeze(label.cpu().numpy()))

sample_ids = list(nii_data_dict.keys())
z_f_all = np.array(z_f_all)
label_all = np.array(label_all)

# Data_label_preprocess_test maps original MCI=2 to encoded label=1.
indices_label_MCI = np.where(label_all == 1)[0]
muti_z_f_label_MCI = z_f_all[indices_label_MCI]
sample_ids_label_MCI = [sample_ids[i] for i in indices_label_MCI]

# ============ z_f Cluster============
kmeans_z_f = KMeans(n_clusters=n_clusters, random_state=42)
kmeans_z_f.fit(muti_z_f_label_MCI)
labels_z_f = kmeans_z_f.labels_

# Save features for all subjects, so NC/AD and MCI centers use this same inference run.
feature_columns = [f"z_f_{i}" for i in range(z_f_all.shape[1])]
feature_table = pd.DataFrame(z_f_all, columns=feature_columns)
feature_table.insert(0, 'CombinedName', sample_ids)
feature_table.to_csv(f'./cluster_features_{m}.csv', index=False)

# Only MCI was clustered. NC/AD retain fixed endpoints in the all-subject table.
output_labels = np.full(len(label_all), -1, dtype=int)
output_labels[label_all == 0] = 0  # encoded NC -> endpoint 0
output_labels[label_all == 2] = 4  # encoded AD -> endpoint 4
output_labels[indices_label_MCI] = labels_z_f + 1  # unordered MCI cluster IDs
if np.any(output_labels < 0):
    raise ValueError("Unexpected diagnostic labels in the input dataset")
cluster_result = pd.DataFrame({'CombinedName': sample_ids, 'Cluster': output_labels})
cluster_result.to_csv(f'./cluster_result_{m}.csv', index=False)

# Keep metrics separate so the label CSV contains only subjects and integer labels.
cluster_metrics = pd.DataFrame({
    'Metric': ['Silhouette Coefficient', 'Calinski-Harabasz Index',
               'Davies-Bouldin Index', 'Residual Sum of Squares'],
    'Value': [metrics.silhouette_score(muti_z_f_label_MCI, labels_z_f),
              metrics.calinski_harabasz_score(muti_z_f_label_MCI, labels_z_f),
              metrics.davies_bouldin_score(muti_z_f_label_MCI, labels_z_f),
              calculate_rss(muti_z_f_label_MCI, labels_z_f)]
})
cluster_metrics.to_csv(f'./cluster_metrics_{m}.csv', index=False)
