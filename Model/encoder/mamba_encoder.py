import torch
import torch.nn as nn
import torch.nn.functional as F
from Model.Module.CBR import BasicConv2d
from Model.Vmamba.vmamba import Backbone_VSSM as backbone, VSSBlock

class PrivateEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv1 = BasicConv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, lightweight=True
        )
        self.conv2 = BasicConv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, lightweight=True
        )
        self.conv3 = BasicConv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, lightweight=True
        )

        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(1, channels // 16), kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(1, channels // 16), channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

        self.out_conv = BasicConv2d(
            channels, channels, kernel_size=1, stride=1, padding=0, lightweight=False
        )

    def forward(self, x):
        identity = x

        x = self.conv1(x)
        x = x + self.conv2(x)
        x = x + self.conv3(x)

        ca = self.channel_attn(x)
        x = x * ca

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa = self.spatial_attn(torch.cat([avg_out, max_out], dim=1))
        x = x * sa

        x = self.out_conv(x)

        return identity + x

class MambaEncoder(nn.Module):
    def __init__(self,
                 num_classes=1000,
                 norm_layer=nn.LayerNorm,
                 depths=[2,2,27,2], # [2,2,27,2] for vmamba small
                 channels = [96, 192, 384, 768],
                 dims=96,
                 pretrained=None,
                 mlp_ratio=4.0,
                 downsample_version='v1',
                 ape=False,
                 img_size=[512, 512],
                 patch_size=4,
                 drop_path_rate=0.2,
                 **kwargs):
        super(MambaEncoder, self).__init__()
        self.vssm = backbone(
            pretrained=pretrained,
            norm_layer=norm_layer,
            num_classes=num_classes,
            depths=depths,
            dims=dims,
            mlp_ratio=mlp_ratio,
            downsample_version=downsample_version,
            drop_path_rate=drop_path_rate,
        )
        self.ct_special_encoder = PrivateEncoder(channels[3])
        self.pet_special_encoder = PrivateEncoder(channels[3])


    def forward(self, ct, pet):
        def layer_forward(l, x):
            x = l.blocks(x)
            y = l.downsample(x)
            return x, y

        def get_output(model, x, i):
            if i in model.out_indices:
                norm_layer = getattr(model, f'outnorm{i}')
                out = norm_layer(x)
                out = out.permute(0, 3, 1, 2).contiguous()
            return out

        ct = self.vssm.patch_embed(ct)
        pet = self.vssm.patch_embed(pet)
        outs_ct_c,outs_pet_c = [], []
        outs_ct_s, outs_pet_s = [], []
        for i, layer in enumerate(self.vssm.layers):
            if i < len(self.vssm.layers) - 1:
                o_ct, ct = layer_forward(layer, ct)  # (B, H, W, C)
                o_pet, pet = layer_forward(layer, pet)  # (B, H, W, C)
                out_ct = get_output(self.vssm, o_ct, i)
                out_pet = get_output(self.vssm, o_pet, i)
                outs_ct_c.append(out_ct)
                outs_ct_s.append(out_ct)
                outs_pet_c.append(out_pet)
                outs_pet_s.append(out_pet)
            else:
                o_ct_1, ct_c = layer_forward(layer, ct)
                o_pet_1, pet_c = layer_forward(layer, pet)
                ct_s = self.ct_special_encoder(ct.permute(0, 3, 1, 2).contiguous())
                pet_s = self.pet_special_encoder(pet.permute(0, 3, 1, 2).contiguous())
                outs_ct_c.append(get_output(self.vssm, o_ct_1, i))
                outs_pet_c.append(get_output(self.vssm, o_pet_1, i))
                outs_ct_s.append(ct_s)
                outs_pet_s.append(pet_s)


        if len(self.vssm.out_indices) == 0:
            return x

        return outs_ct_c,outs_pet_c,outs_ct_s,outs_pet_s




class vssm_tiny(MambaEncoder):
    def __init__(self, fuse_cfg=None, **kwargs):
        super(vssm_tiny, self).__init__(
            depths=[2, 2, 9, 2],
            dims=96,
            pretrained='pretrained/vmamba/vssmtiny_dp01_ckpt_epoch_292.pth',
            mlp_ratio=0.0,
            downsample_version='v1',
            drop_path_rate=0,
        )



class vssm_base(MambaEncoder):
    def __init__(self, fuse_cfg=None, **kwargs):
        super(vssm_base, self).__init__(
            depths=[2, 2, 27, 2],
            dims=128,
            pretrained='pretrained/vmamba/vssmbase_dp06_ckpt_epoch_241.pth',
            mlp_ratio=0.0,
            downsample_version='v1',
            drop_path_rate=0.6, # VMamba-B with droppath 0.5 + no ema. VMamba-B* represents for VMamba-B with droppath 0.6 + ema
        )


if __name__ == '__main__':
    x = torch.randn(1, 3, 512, 512).to('cuda')
    pet = torch.randn(1, 3, 512, 512).to('cuda')
    model = vssm_tiny().to('cuda')
    y,y2,y3,y4 = model(x, pet)
    print(y[-1].size(),y2[-1].size())
    print(y3[-1].size(),y4[-1].size())
