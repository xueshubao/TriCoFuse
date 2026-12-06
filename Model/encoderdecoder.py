import torch
import torch.nn as nn
from utils.logger import get_logger
import torch.nn.functional as F
from Model.decoder.PETDecoder_Mamba_64 import PETDecoder
from Model.decoder.CTDecoder_Mamba import CTDecoder
from Model.decoder.CTPETUnionDecoder import uniondecoder

from utils.init_func import init_weight
logger = get_logger()

class EncoderDecoder(nn.Module):
    def __init__(self, cfg, criterion=nn.CrossEntropyLoss(reduction='mean', ignore_index=255)):
        super(EncoderDecoder, self).__init__()
        if cfg.backbone == 'sigma_tiny':
            logger.info('Using backbone: sigma_tiny')
            self.channels = [48, 96, 192, 384, 768]
            self.sizes = [128, 64, 32, 16]
            from Model.encoder.mamba_encoder import vssm_tiny as backbone
            self.backbone = backbone()
        elif cfg.backbone == "resnet_50":
            logger.info('Using backbone: resnet_50')
            self.channels = [48, 96, 192, 384, 768]
            self.sizes = [128, 64, 32, 16]
            from Model.encoder.res_encoder import resnet_50 as backbone
            self.backbone = backbone()
        elif cfg.backbone == "swin_base":
            logger.info('Using backbone: swin_base')
            self.channels = [64, 128, 256, 512, 1024]
            self.sizes = [128, 64, 32, 16]
            from Model.encoder.swin_encoder import vit_base as backbone
            self.backbone = backbone()
        else:
            logger.info('Using backbone: sigma_base')
            self.channels = [64, 128, 256, 512, 1024]
            self.sizes = [128, 64, 32, 16]
            from Model.encoder.mamba_encoder import vssm_base as backbone
            self.backbone = backbone()

        self.aux_head = False
        self.ctspecial_decoder = CTDecoder(out_dim= 1, depth_channel= self.channels)
        self.petspecial_decoder = PETDecoder(out_dim=1, depth_channel=self.channels)
        self.fusion_decoder = uniondecoder(size = self.sizes, out_channel= 1, depth_channel= self.channels)

        self.fusion = nn.Conv2d(3, 1, kernel_size=3, padding=1, bias=False)

        self.criterion = criterion
        self.init_weights(cfg, pretrained=cfg.pretrained_model)

    def up_x4(self, x):
        B, C, H, W = x.shape
        x = self.out_conv(x)
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)
        return x

    def forward(self, ct, pet):

        ct_1, pet_1,ct_s,pet_s =self.backbone(ct, pet)

        ct_seg_out, ct_edge_out, ct_f,ct_specials = self.ctspecial_decoder(ct_s)
        pet_out, pet_f,pet_specials = self.petspecial_decoder(pet_s)
        union_out, union_f = self.fusion_decoder(ct_specials, pet_specials, ct_1, pet_1)

        fuse = torch.cat([ct_seg_out, pet_out, union_out], dim=1)
        out_up = self.fusion(fuse)

        return out_up, ct_seg_out, ct_edge_out, pet_out, union_out

    def init_weights(self, cfg, pretrained=None):
        if pretrained:
            if cfg.backbone != 'vmamba':
                logger.info('Loading pretrained model: {}'.format(pretrained))
                self.backbone.init_weights(pretrained=pretrained)

        logger.info('Initing weights ...')
        init_weight(self.ctspecial_decoder, nn.init.kaiming_normal_,
                    nn.BatchNorm2d, cfg.bn_eps, cfg.bn_momentum,
                    mode='fan_in', nonlinearity='relu')
        init_weight(self.petspecial_decoder, nn.init.kaiming_normal_,
                    nn.BatchNorm2d, cfg.bn_eps, cfg.bn_momentum,
                    mode='fan_in', nonlinearity='relu')
        init_weight(self.fusion_decoder, nn.init.kaiming_normal_,
                    nn.BatchNorm2d, cfg.bn_eps, cfg.bn_momentum,
                    mode='fan_in', nonlinearity='relu')

if __name__ == '__main__':
    from easydict import EasyDict as edict
    C = edict()
    config = C
    C.backbone = 'sigma_tiny'  # sigma_tiny / sigma_small / sigma_base
    C.pretrained_model = None  # do not need to change
    C.decoder_embed_dim = 512
    C.image_height = 512
    C.image_width = 512
    C.bn_eps = 1e-3
    C.bn_momentum = 0.1
    C.num_classes = 1

    ct = torch.rand(1, 3, 512, 512).to('cuda')
    pet = torch.rand(1, 3, 512, 512).to('cuda')
    model = EncoderDecoder(config).to('cuda')

    y,y1,y2 = model(ct, pet)
    print(y.shape,y1.shape,y2.shape)
