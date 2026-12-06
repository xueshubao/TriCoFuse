import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import time
import datetime
import random
import numpy as np
import torch
import torch.nn as nn
from utils.distributed_utils import init_distributed_mode, save_on_master, mkdir
from torch.utils.data.distributed import DistributedSampler
from trainandeval.train_eval import train_one_epoch, evaluate, create_lr_scheduler
#from utils.PCLT_dataset import  prepare_PETCT_dataset
from dataset.PcltDataset import getTrain, getTest
import torch.distributed as dist
from Model.encoderdecoder import EncoderDecoder as segmodel
from utils.init_func import init_weight, group_weight
from utils.logger import get_logger
import argparse
import shutil
from easydict import EasyDict as edict
import os
from utils.Tensorboard import init_writer

#Change it to your own path.
writer = init_writer("/home/xbxu/pythoncode/CABNet4/logs/one")

parser = argparse.ArgumentParser()
logger = get_logger()
C = edict()
config = C
C.backbone = 'sigma_tiny' # sigma_tiny / sigma_small / sigma_base
C.pretrained_model = None # do not need to change
C.decoder_embed_dim = 512
C.image_height=512
C.image_width =512
C.bn_eps = 1e-3
C.bn_momentum = 0.1
C.num_classes = 1
def count_params(model):
    return sum(p.numel() for p in model.parameters())

def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def create_model():
    model = segmodel(cfg=config)
    #load_model(model, config.weight_path)


    total_params = count_params(model)
    trainable_params = count_trainable_params(model)

    print(f"Total params: {total_params}")
    print(f"Total params (in millions): {total_params / 1e6:.2f}M")
    print(f"Trainable params: {trainable_params}")
    print(f"Trainable params (in millions): {trainable_params / 1e6:.2f}M")
    return model



def load_model(model, weight_path=None):
    checkpoint = torch.load(weight_path, map_location=torch.device('cuda'))
    missing, unexpected = model.load_state_dict(checkpoint['model'], strict=False)
    if missing:
        print(f'Missing keys: {missing}')
    if unexpected:
        print(f'Unexpected keys: {unexpected}')
    if not missing and not unexpected:
        print('Load model success — all keys matched!')
    print(f"Loaded from epoch {checkpoint.get('epoch', 'unknown')}, IoU: {checkpoint.get('iou', checkpoint.get('epoch', 'N/A'))}")


def main(args):
    # if args.distributed:
    #     init_distributed_mode(args)
    #     print(args)
    # device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    # batch_size = args.batch_size
    if args.distributed:
        init_distributed_mode(args)
        args.gpu = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    batch_size = args.batch_size

    # 用来保存训练以及验证过程中信息
    results_file = "results{}.txt".format(datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))

    train_dataset  = getTrain(args,transforms=True)
    val_dataset = getTest(args,transforms=False)

    num_workers = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)#把数据分块送到不同的gpu中
        test_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset,shuffle=False)

    else:
        train_sampler = torch.utils.data.RandomSampler(train_dataset)
        test_sampler = torch.utils.data.SequentialSampler(val_dataset)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size,
        sampler=train_sampler, num_workers=args.workers,pin_memory=True,
        collate_fn=train_dataset.collate_fn, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_dataset,
                                          batch_size=1,
                                          num_workers=num_workers,
                                          pin_memory=True,
                                          shuffle=False,
                                          drop_last=False,
                                         collate_fn=val_dataset.collate_fn,
                                          )
    model = create_model()
    model.to(device)
    model_without_ddp = model


    if args.distributed:
        if args.sync_bn:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu],output_device=args.gpu,
                find_unused_parameters=False)
        model_without_ddp = model.module

    params_list = []
    params_list = group_weight(params_list, model, nn.BatchNorm2d, args.lr)
    backbone_params = []
    decoder_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            decoder_params.append(param)
    params_to_optimize = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer =='Adam':
        optimizer = torch.optim.Adam(params=params_to_optimize, lr=args.lr)
    elif args.optimizer =='AdamW':
        optimizer = torch.optim.AdamW(params_list, args.lr
            # [
            #     {"params": backbone_params, "lr": args.lr * 0.1},
            #     {"params": decoder_params, "lr": args.lr},
            # ]
        , betas=(0.9, 0.999), eps=args.eps, weight_decay=args.weight_decay)
    elif args.optimizer == 'SGDM':
        optimizer = torch.optim.SGD(params_list, lr= args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(
            params_to_optimize,
            lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
        )
    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    lr_scheduler = create_lr_scheduler(optimizer, len(train_loader), args.epochs, warmup=args.warm_up,warmup_epochs=args.warm_up_epoch)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=torch.device('cuda'))
        model_without_ddp.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        args.start_epoch = checkpoint['epoch'] + 1
        if args.amp:
            scaler.load_state_dict(checkpoint["scaler"])
    best_iou=0
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        mean_loss, lr, train_losses = train_one_epoch(model, optimizer, train_loader, device, epoch, lr_scheduler=lr_scheduler, print_freq=args.print_freq, scaler=scaler)
        iou, dice, acc, mean_hd95,precision, recall = evaluate(model, val_loader, device=device)

        # 写入训练指标
        writer.add_scalar('Train/Loss', mean_loss, epoch)
        writer.add_scalar('Train/Learning_Rate', lr, epoch)
        writer.add_scalar('Train/Loss_ct_edge', train_losses[0], epoch)
        writer.add_scalar('Train/Loss_ct', train_losses[1], epoch)
        writer.add_scalar('Train/Loss_pet', train_losses[2], epoch)
        writer.add_scalar('Train/Loss_union', train_losses[3], epoch)
        # 写入验证指标
        writer.add_scalar('Val/IoU', iou, epoch)
        writer.add_scalar('Val/Dice', dice, epoch)
        writer.add_scalar('Val/Accuracy', acc, epoch)
        writer.add_scalar('Val/HD95', mean_hd95, epoch)
        writer.add_scalar('Val/Precision', precision, epoch)
        writer.add_scalar('Val/Recall', recall, epoch)

        print(f"IoU: {iou:.6f}")
        print(f"Dice: {dice:.6f}")
        print(f"Acc: {acc:.6f}")
        print(f"HD95: {mean_hd95:.3f}")

        save_file = {"model": model_without_ddp.state_dict(),
                     "optimizer": optimizer.state_dict(),
                     # "lr_scheduler": lr_scheduler.state_dict(),
                     "epoch": epoch,
                     "args": args}
        if args.amp:
            save_file["scaler"] = scaler.state_dict()
        if args.save_best is True:
            # if best_iou < iou:
            #    best_iou = iou

            torch.save(save_file, os.path.join(WEIGHT_SAVE_DIR, f'{epoch}:{iou}_model.pth'))
            # else:
            #   continue
        if args.save_best is False:
            torch.save(save_file, "save_weights/model_{}.pth".format(epoch))
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print("training time {}".format(total_time_str))
    print(f"best_metric: giou:{best_iou}")





def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="")


    parser.add_argument("--data-path", default="./", help="DRIVE root")
    # exclude background
    parser.add_argument("--num-classes", default=1, type=int)
    parser.add_argument("--device", default="cuda", help="training device")
    parser.add_argument("-b", "--batch_size", default=8, type=int)
    parser.add_argument("--epochs", default=50, type=int, metavar="N",
                        help="number of total epochs to train")
    parser.add_argument('--eps', default=1e-8, type=float, help='adam eps')

    parser.add_argument('--lr', default=1e-4, type=float, help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                        help='momentum')

    parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                        metavar='W', help='weight decay (default: 1e-4)',
                        dest='weight_decay')
    parser.add_argument('--print-freq', default=1, type=int, help='print frequency')
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--save-best', default=True, type=bool, help='only save best dice weights')
    # Mixed precision training parametersp
    parser.add_argument("--amp", default=True, type=bool,
                        help="Use torch.cuda.amp for mixed precision training")

    parser.add_argument('--world-size', default=4, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist-url', default='env://', help='url used to set up distributed training')
    parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')

    #Change it to your own path.
    parser.add_argument('--img_dir', type=str, default="/data/PCLT20K_New_Version/")
    parser.add_argument('--split_train_val_test', type=str, default='data/PCLT20k/')
    parser.add_argument('--weight_save_dir', type=str, default='/bestmodel')

    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model', type=str, default='')

    parser.add_argument('--optimizer', type=str, default='AdamW')
    parser.add_argument("--distributed", default=True, type=bool)
    parser.add_argument('--sync_bn', type=bool, default=True, help='whether using SyncBatchNorm')
    parser.add_argument("--warm_up", default = False , type=bool)
    parser.add_argument("--warm_up_epoch", default=3, type=int)
    parser.add_argument("--wandb", default=False, type=bool)
    args = parser.parse_args()

    return args

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # os.environ['CUBLAS_WORKSPACE_CONFIG'] =":4096: 8"
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.random.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    # some cudnn methods can be random even after fixing the seed
    # unless you tell it to be deterministic
    torch.backends.cudnn.benchmark =False
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True





if __name__ == '__main__':
    args = parse_args()
    seed_everything(args.seed)
    WEIGHT_SAVE_DIR = os.path.join(args.weight_save_dir,
                                   time.strftime("%Y-%m-%d_%H_%M_%S", time.localtime()) )
    if not os.path.exists(WEIGHT_SAVE_DIR):
        os.makedirs(WEIGHT_SAVE_DIR, exist_ok=True)
    main(args)




