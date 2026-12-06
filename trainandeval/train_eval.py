import torch
import torch.nn as nn
import math
from trainandeval.loss import dice_bce_loss,EdgeLoss, BoundaryLoss
import utils.distributed_utils as utils
import numpy as np
#from Model.Module.AGWD import AGWD
from medpy.metric.binary import hd95
lambda_edge = 0.0
lambda_ct   = 0.4   #ct = 0.4
lambda_pet  = 0.1 # 0.1
lambda_union= 0.5 # 0.5
def create_lr_scheduler(optimizer,
                        num_step: int,
                        epochs: int,
                        warmup=True,
                        warmup_epochs=1,
                        warmup_factor=1e-3,
                        end_factor=1e-6):
    assert num_step > 0 and epochs > 0
    if warmup is False:
        warmup_epochs = 0

    def f(x):
        if warmup is True and x <= (warmup_epochs * num_step):
            alpha = float(x) / (warmup_epochs * num_step)
            return warmup_factor * (1 - alpha) + alpha
        else:
            current_step = (x - warmup_epochs * num_step)
            cosine_steps = (epochs - warmup_epochs) * num_step
            return ((1 + math.cos(current_step * math.pi / cosine_steps)) / 2) * (1 - end_factor) + end_factor

    return torch.optim.lr_scheduler.LambdaLR(optimizer,  lr_lambda = f)

def get_params_groups(model: torch.nn.Module, weight_decay: float = 1e-4):
    params_group = [{"params": [], "weight_decay": 0.},  # no decay
                    {"params": [], "weight_decay": weight_decay}]  # with decay

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights

        if len(param.shape) == 1 or name.endswith(".bias"):
            # bn:(weight,bias)  conv2d:(bias)  linear:(bias)
            params_group[0]["params"].append(param)  # no decay
        else:
            params_group[1]["params"].append(param)  # with decay

    return params_group


def seg_criterion(inputs, target, boundary_weight = 0.0):
    loss_= dice_bce_loss()
    if boundary_weight > 0:
        loss_edge = BoundaryLoss()
        loss =loss_( target, inputs) + loss_edge(inputs, target) * boundary_weight
    else:
        loss = loss_( target, inputs)
    return loss


def edge_criterion(inputs, target):
    loss_= EdgeLoss()
    loss =loss_( inputs, target)
    return loss


def train_one_epoch(model, optimizer, data_loader, device, epoch, lr_scheduler, print_freq=10, scaler = None):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    loss_ct_edges = 0
    loss_cts = 0
    loss_pets = 0
    loss_unions = 0
    batch_count = 0
    for i, (inputs, targets, edges) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

            inputs = inputs.to(device)
            targets = targets.to(device)
            edges = edges.to(device)

            with torch.cuda.amp.autocast(enabled=scaler is not None):
                pet = torch.unsqueeze(inputs[:, 0, :, :], dim = 1).repeat(1, 3, 1, 1)
                ct = torch.unsqueeze(inputs[:, 1, :, :], dim = 1).repeat(1, 3, 1, 1)
                out, ct_seg, ct_edge, pet_out, union_out = model(ct, pet)

                loss1 = seg_criterion(out, targets)
                loss_ct_seg = seg_criterion(ct_seg, targets)
                loss_ct_edge = edge_criterion(ct_edge, edges)
                loss_ct = loss_ct_seg + lambda_edge * loss_ct_edge
                loss_pet = seg_criterion(pet_out, targets)
                loss_union = seg_criterion(union_out, targets)
                loss = (
                        loss1
                        + lambda_ct * loss_ct
                        + lambda_pet * loss_pet
                        + lambda_union * loss_union
                )




                loss_ct_edges += loss_ct_edge.item()
                loss_cts += loss_ct.item()
                loss_pets += loss_pet.item()
                loss_unions += loss_union.item()
                batch_count += 1

            optimizer.zero_grad()
            if scaler is not None:
                scaler.scale(loss).backward()
                #scaler.unscale_(optimizer)
                #nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                #nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            lr_scheduler.step()

            lr = optimizer.param_groups[0]["lr"]
            metric_logger.update(loss=loss.item(), lr=lr)

    losses = []
    losses.append(loss_ct_edges / batch_count)
    losses.append(loss_cts / batch_count)
    losses.append(loss_pets / batch_count)
    losses.append(loss_unions / batch_count)

    return metric_logger.meters["loss"].global_avg, lr, losses




def evaluate(model, data_loader, device):
    model.eval()
    total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0
    hd95_list = []

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    iter_num = len(data_loader)
    print(iter_num)
    batch_count = 0
    with torch.no_grad():
        for images, targets, edges in metric_logger.log_every(data_loader, 100, header):
            torch.cuda.empty_cache()
            images, targets, edges = images.to(device), targets.to(device), edges.to(device)
            pet = torch.unsqueeze(images[:, 0, :, :], 1).repeat(1, 3, 1, 1)
            ct = torch.unsqueeze(images[:, 1, :, :], 1).repeat(1, 3, 1, 1)
            out, ct_seg, ct_edge, pet_out, union_out  = model(ct, pet)

            batch_count += 1

            output = torch.sigmoid(out)
            pred_full = output.clone().detach().cpu().numpy()
            target = targets.clone().cpu().numpy()

            pred = (output >= 0.5).float()

            pred_full[pred_full >= 0.5] = 1
            pred_full[pred_full < 0.5] = 0

            gt_bin = target.astype(np.uint8).squeeze()

            pred_bin = pred_full.astype(np.uint8).squeeze()

            assert gt_bin.ndim == 2 and pred_bin.ndim == 2

            tp = np.sum((gt_bin == 1) & (pred_bin == 1))
            fp = np.sum((gt_bin == 0) & (pred_bin == 1))
            fn = np.sum((gt_bin == 1) & (pred_bin == 0))
            tn = np.sum((gt_bin == 0) & (pred_bin == 0))

            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

            if gt_bin.sum() == 0 and pred_bin.sum() == 0:
                hd = 0.0
            elif gt_bin.sum() == 0 or pred_bin.sum() == 0:
                pred_bin[256, 256]=255
                hd = hd95(pred_bin, gt_bin)
            else:
                try:
                    hd = hd95(pred_bin, gt_bin)
                except:
                    hd = np.sqrt(gt_bin.shape[0]**2 + gt_bin.shape[1]**2)
            hd95_list.append(hd)

        total_pixels = total_tp + total_fp + total_fn + total_tn
        # IoU
        denominator_iou = total_tp + total_fp + total_fn
        iou = 1.0 if denominator_iou == 0 else total_tp / denominator_iou
        # Dice/F1
        denominator_dice = 2 * total_tp + total_fp + total_fn
        dice = 1.0 if denominator_dice == 0 else (2 * total_tp) / denominator_dice
        # Accuracy
        acc = np.mean([total_tp/(total_tp+total_fn), total_tn/(total_tn+total_fp)])
        # HD95
        mean_hd95 = np.mean(hd95_list)
        # Precision
        denominator_precision = total_tp + total_fp
        precision = 1.0 if denominator_precision == 0 else total_tp / denominator_precision
        # Recall
        denominator_recall = total_tp + total_fn
        recall = 1.0 if denominator_recall == 0 else total_tp / denominator_recall


    return  iou, dice, acc, mean_hd95, precision, recall
