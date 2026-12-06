import torch
import torch.nn as nn
import cv2
import numpy as np
from torch.nn import functional as F
from scipy.ndimage import distance_transform_edt


class dice_bce_loss(nn.Module):
    def __init__(self, batch=False):
        super(dice_bce_loss, self).__init__()
        self.batch = batch
        self.bce_loss = nn.BCELoss()


    def soft_dice_coeff(self, y_true, y_pred):
        smooth = 1.0
        if self.batch:
            i = torch.sum(y_true)
            j = torch.sum(y_pred)
            intersection = torch.sum(y_true * y_pred)
        else:
            i = y_true.sum(1).sum(1).sum(1)
            j = y_pred.sum(1).sum(1).sum(1)
            intersection = (y_true * y_pred).sum(1).sum(1).sum(1)
        score = (2. * intersection + smooth) / (i + j + smooth)
        return score.mean()

    def soft_dice_loss(self, y_true, y_pred):
        loss = 1 - self.soft_dice_coeff(y_true, y_pred)
        return loss
    def dice_metric(self, y_true, y_pred):
        dice = self.soft_dice_coeff(y_true, y_pred)
        return dice
    def resize(self, y_true, h, w):
        b = y_true.shape[0]
        y = np.zeros((b, h,w ,y_true.shape[1]))

        y_true = np.array(y_true.cpu())
        for id in range(b):
            y1 = y_true[id,:,:,:].transpose(1,2,0)#y1 = (c,h,w)->(h,w,c)
            a = cv2.resize(y1, (h, w))
            if a.ndim == 2:
                a=np.expand_dims(a,axis=-1)
            y[id, :, :, :]=a
        y=y.transpose(0,3,1,2)
        return torch.Tensor(y)

    def __call__(self, y_true, y_pred):
        # the ground_truth map is resized to the resolution of the predicted map during training
        if y_true.shape[2] != y_pred.shape[2] or y_true.shape[3] != y_pred.shape[3]:
            y_true = self.resize(y_true, y_pred.shape[2], y_pred.shape[3]).cuda()

        loss1=F.binary_cross_entropy_with_logits(y_pred, y_true, reduce='none')
        y_pred = torch.sigmoid(y_pred)
        loss2 = self.soft_dice_loss(y_true, y_pred)
        return loss1+loss2

class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2):
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma


    def forward(self, preds, labels):
        eps = 1e-7
        loss_y1 = -1 * self.alpha * \
                  torch.pow((1 - preds) , self.gamma) * \
                  torch.log(preds + eps) * labels
        loss_y0 = -1 * (1 - self.alpha) * torch.pow(preds,
                                                    self.gamma) * torch.log(1 - preds + eps) * (1 - labels)
        loss = loss_y0 + loss_y1
        return torch.mean(loss)

class BoundaryLoss(nn.Module):


    def __init__(self, normalize=True, eps=1e-8):
        super().__init__()
        self.normalize = normalize
        self.eps = eps

    @torch.no_grad()
    def _signed_distance_map(self, target):
        target_np = target.detach().cpu().numpy() > 0.5
        sdf = np.zeros_like(target_np, dtype=np.float32)

        for b in range(target_np.shape[0]):
            for c in range(target_np.shape[1]):
                foreground = target_np[b, c]
                background = ~foreground

                fg_distance = distance_transform_edt(foreground)
                bg_distance = distance_transform_edt(background)

                if self.normalize:
                    fg_max = max(float(fg_distance.max()), self.eps)
                    bg_max = max(float(bg_distance.max()), self.eps)
                    fg_distance = fg_distance / fg_max
                    bg_distance = bg_distance / bg_max

                # 病灶内部为负，外部为正
                sdf[b, c] = bg_distance - fg_distance

        return torch.as_tensor(
            sdf,
            dtype=target.dtype,
            device=target.device
        )

    def forward(self, logits, target):
        """
        logits: [B, 1, H, W]，未经 sigmoid
        target: [B, 1, H, W]，取值为 0/1
        """
        if target.ndim == 3:
            target = target.unsqueeze(1)

        target = target.float()

        if target.shape[-2:] != logits.shape[-2:]:
            target = F.interpolate(
                target,
                size=logits.shape[-2:],
                mode="nearest"
            )

        probability = torch.sigmoid(logits)
        sdf = self._signed_distance_map(target)

        return torch.mean(probability * sdf)



class EdgeDiceBCELoss(nn.Module):
    def __init__(self, smooth=1.0, pos_weight=None, batch=False):
        super().__init__()
        self.smooth = smooth
        self.pos_weight = pos_weight
        self.batch = batch

    def soft_dice_coeff(self, y_true, y_pred):
        smooth = 1.0
        if self.batch:
            i = torch.sum(y_true)
            j = torch.sum(y_pred)
            intersection = torch.sum(y_true * y_pred)
        else:
            i = y_true.sum(1).sum(1).sum(1)
            j = y_pred.sum(1).sum(1).sum(1)
            intersection = (y_true * y_pred).sum(1).sum(1).sum(1)
        score = (2. * intersection + smooth) / (i + j + smooth)
        return score.mean()

    def soft_dice_loss(self, y_true, y_pred):
        return 1.0 - self.soft_dice_coeff(y_true, y_pred)

    def forward(self, edge_pred, edge_mask):
        if edge_mask.shape[-2:] != edge_pred.shape[-2:]:
            edge_mask = F.interpolate(edge_mask.float(), size=edge_pred.shape[-2:], mode='nearest')
        else:
            edge_mask = edge_mask.float()

        if self.pos_weight is not None:
            pos_weight = torch.tensor(
                [self.pos_weight],
                dtype=edge_pred.dtype,
                device=edge_pred.device
            )
            bce = F.binary_cross_entropy_with_logits(
                edge_pred, edge_mask, pos_weight=pos_weight, reduction='mean'
            )
        else:
            bce = F.binary_cross_entropy_with_logits(
                edge_pred, edge_mask, reduction='mean'
            )

        edge_prob = torch.sigmoid(edge_pred)
        dice = self.soft_dice_loss(edge_mask, edge_prob)

        return bce + dice


class SobelEdgeLoss(nn.Module):
    def __init__(self, loss_type="l1"):
        super().__init__()
        assert loss_type in ["l1", "l2"], "loss_type must be 'l1' or 'l2'"
        self.loss_type = loss_type

        sobel_x = torch.tensor(
            [[-1, 0, 1],
             [-2, 0, 2],
             [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)

        sobel_y = torch.tensor(
            [[-1, -2, -1],
             [ 0,  0,  0],
             [ 1,  2,  1]], dtype=torch.float32
        ).view(1, 1, 3, 3)

        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def forward(self, edge_pred, edge_mask):
        if edge_mask.shape[-2:] != edge_pred.shape[-2:]:
            edge_mask = F.interpolate(edge_mask.float(), size=edge_pred.shape[-2:], mode='nearest')
        else:
            edge_mask = edge_mask.float()

        device = edge_pred.device
        sobel_x = self.sobel_x.to(device)
        sobel_y = self.sobel_y.to(device)

        edge_prob = torch.sigmoid(edge_pred)

        pred_dx = F.conv2d(edge_prob, sobel_x, padding=1)
        pred_dy = F.conv2d(edge_prob, sobel_y, padding=1)

        mask_dx = F.conv2d(edge_mask, sobel_x, padding=1)
        mask_dy = F.conv2d(edge_mask, sobel_y, padding=1)

        pred_mag = torch.sqrt(pred_dx ** 2 + pred_dy ** 2 + 1e-6)
        mask_mag = torch.sqrt(mask_dx ** 2 + mask_dy ** 2 + 1e-6)

        if self.loss_type == "l1":
            return F.l1_loss(pred_mag, mask_mag)
        else:
            return F.mse_loss(pred_mag, mask_mag)


class EdgeLoss(nn.Module):
    def __init__(
        self,
        edge_region_weight=1.0,
        sobel_weight=0.1,
        pos_weight=5.0,
        sobel_loss_type="l1",
        smooth=1.0,
        batch=False
    ):
        super().__init__()

        self.edge_region_weight = edge_region_weight
        self.sobel_weight = sobel_weight

        self.region_loss = EdgeDiceBCELoss(
            smooth=smooth,
            pos_weight=pos_weight,
            batch=batch
        )
        self.sobel_loss = SobelEdgeLoss(loss_type=sobel_loss_type)

    def forward(self, edge_pred, edge_mask):
        loss_region = self.region_loss(edge_pred, edge_mask)
        loss_sobel = self.sobel_loss(edge_pred, edge_mask)

        total_loss = self.edge_region_weight * loss_region + self.sobel_weight * loss_sobel

        return total_loss


