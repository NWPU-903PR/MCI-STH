import torch
from torch.autograd import Variable

from loss_function import VAE_loss
from loss_function import VAE_loss_label
from loss_function import regression_loss


def validate(model, val_loader, device, classification_loss,  weight_ELBO = 1, weight_MSE = 1, weight_KL = 1, weight_CMG = 1, \
             weight_MMC = 1, weight_AC_PET = 1, weight_AC_SNP = 1):

    sample_count = 0
    val_loss_total = 0.0
    val_loss_ELBO = 0.0
    val_loss_CMG_PET = 0.0
    val_loss_CMG_SNP = 0.0

    val_loss_MMC = 0.0
    val_loss_AC_PET = 0.0
    val_loss_AC_SNP = 0.0


    model.eval()
    with torch.no_grad():
        for it, test_data in enumerate(val_loader):
            for data_dic in test_data:

                sMRI, PET, label_PET, SNP, label_SNP, label = Variable(data_dic['sMRI']).float().to(device), \
                                                              Variable(data_dic['PET']).float().to(device), Variable(data_dic['PET label']).float().to(device), \
                                                              Variable(data_dic['SNP']).float().to(device), Variable(data_dic['SNP label']).float().to(device), \
                                                              Variable(data_dic['label']).to(device)

                sample_count += label.numel()

                true_labels = label.data.cpu().numpy()
                true_labels = Variable(torch.from_numpy(true_labels)).long()
                true_labels = true_labels.to(device)

                out = model(
                    sMRI, PET, label_PET,
                    SNP, label_SNP,
                    device
                )

                sMRI_recon_x, sMRI_mu, sMRI_logvar, sMRI_z, \
                PET_recon_x, PET_mu, PET_logvar, PET_z, \
                SNP_recon_x, SNP_mu, SNP_logvar, SNP_z, \
                PET_mu_rg, PET_logvar_rg, PET_z_rg, \
                SNP_mu_rg, SNP_logvar_rg, SNP_z_rg, PET_y, SNP_y, muti_y, muti_z_f = out

                has_pet = label_PET.sum() > 0
                has_snp = label_SNP.sum() > 0

               # ELBO Loss

                loss_ELBO_sMRI = VAE_loss(sMRI, sMRI_recon_x, sMRI_mu, sMRI_logvar, weight_MSE, weight_KL)
                if has_pet:
                    loss_ELBO_PET = VAE_loss_label(PET, PET_recon_x, PET_mu, PET_logvar, label_PET, weight_MSE, weight_KL)
                else:
                    loss_ELBO_PET = torch.tensor(0.0, device=device)
                if has_snp:
                    loss_ELBO_SNP = VAE_loss_label(SNP, SNP_recon_x, SNP_mu, SNP_logvar, label_SNP, weight_MSE, weight_KL)
                else:
                    loss_ELBO_SNP = torch.tensor(0.0, device=device)


                loss_ELBO = loss_ELBO_sMRI + loss_ELBO_PET + loss_ELBO_SNP
                val_loss_ELBO += loss_ELBO.detach() * label.numel()

               # CMG Loss

                if has_pet:
                    loss_rg_PET_mu = regression_loss(PET_mu, PET_mu_rg, label_PET)
                    loss_rg_PET_logvar = regression_loss(PET_logvar, PET_logvar_rg, label_PET)
                else:
                    loss_rg_PET_mu = loss_rg_PET_logvar = torch.tensor(0.0, device=device)

                if has_snp:
                    loss_rg_SNP_mu = regression_loss(SNP_mu, SNP_mu_rg, label_SNP)
                    loss_rg_SNP_logvar = regression_loss(SNP_logvar, SNP_logvar_rg, label_SNP)
                else:
                    loss_rg_SNP_mu = loss_rg_SNP_logvar = torch.tensor(0.0, device=device)

                loss_CMG_PET = loss_rg_PET_mu + loss_rg_PET_logvar
                val_loss_CMG_PET += loss_CMG_PET.detach() * label.numel()
                loss_CMG_SNP = loss_rg_SNP_mu + loss_rg_SNP_logvar
                val_loss_CMG_SNP += loss_CMG_SNP.detach() * label.numel()

                # Classification Loss

                loss_MMC = classification_loss(muti_y, true_labels)
                val_loss_MMC += loss_MMC.detach() * label.numel()

                if has_pet:
                    loss_AC_PET = classification_loss(PET_y, true_labels)
                else:
                    loss_AC_PET = torch.tensor(0.0, device=device)
                val_loss_AC_PET += loss_AC_PET.detach() * label.numel()

                if has_snp:
                    loss_AC_SNP = classification_loss(SNP_y, true_labels)
                else:
                    loss_AC_SNP = torch.tensor(0.0, device=device)
                val_loss_AC_SNP += loss_AC_SNP.detach() * label.numel()

                loss_total = weight_ELBO * loss_ELBO + weight_CMG * (loss_CMG_PET + loss_CMG_SNP)\
                          + weight_MMC * loss_MMC\
                          + weight_AC_PET * loss_AC_PET\
                          + weight_AC_SNP * loss_AC_SNP

                val_loss_total += loss_total.detach() * label.numel()


    if sample_count == 0:
        raise ValueError("No samples were processed; check dataset and batch size")
    # Sample-weighted means include the smaller final validation batch.
    return tuple(loss / sample_count for loss in (
        val_loss_total, val_loss_ELBO, val_loss_CMG_PET, val_loss_CMG_SNP, val_loss_MMC, val_loss_AC_PET, val_loss_AC_SNP))
