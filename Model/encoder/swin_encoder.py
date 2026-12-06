import torch
import torch.nn as nn
import torch.nn.functional as F
from Model.Module.CBR import BasicConv2d
from Model.backbone.swin_transformer import SwinTransformer as backbone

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


class VitEncoder(nn.Module):
    def __init__(self,
                 pretrain_img_size=224,
                 patch_size=4,
                 in_chans=3,
                 embed_dim=96,
                 depths=[2, 2, 6, 2],
                 num_heads=[3, 6, 12, 24],
                 window_size=7,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.2,
                 norm_layer=nn.LayerNorm,
                 ape=False,
                 patch_norm=True,
                 out_indices=(0, 1, 2, 3),
                 frozen_stages=-1,
                 use_checkpoint=False,
                 pretrained = None,
                 **kwargs):
        super(VitEncoder, self).__init__()
        self.swin = backbone(
            pretrain_img_size=pretrain_img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            ape=ape,
            patch_norm=patch_norm,
            out_indices=out_indices,
            frozen_stages=frozen_stages,
            use_checkpoint=use_checkpoint
        )
        self.swin.init_weights(pretrained=pretrained)
        self.ct_special_encoder = PrivateEncoder(embed_dim * 8)
        self.pet_special_encoder = PrivateEncoder(embed_dim * 8)

    def forward(self, ct, pet):
        model = self.swin

        def patch_forward(x):
            x = model.patch_embed(x)  # (B, C, H, W)
            H, W = x.shape[2], x.shape[3]

            if model.ape:
                pos_embed = F.interpolate(
                    model.absolute_pos_embed,
                    size=(H, W),
                    mode='bicubic',
                    align_corners=False
                )
                x = x + pos_embed

            x = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
            x = model.pos_drop(x)
            return x, H, W

        def get_output(x, H, W, index):
            norm = getattr(model, f'norm{index}')
            x = norm(x)

            return (
                x.view(x.shape[0], H, W, model.num_features[index])
                .permute(0, 3, 1, 2)
                .contiguous()
            )

        def tokens_to_map(x, H, W):
            return (
                x.view(x.shape[0], H, W, x.shape[-1])
                .permute(0, 3, 1, 2)
                .contiguous()
            )

        ct, ct_h, ct_w = patch_forward(ct)
        pet, pet_h, pet_w = patch_forward(pet)

        outs_ct_c, outs_pet_c = [], []
        outs_ct_s, outs_pet_s = [], []

        for i, layer in enumerate(model.layers):
            is_last = i == model.num_layers - 1

            if is_last:
                ct_special_input = tokens_to_map(ct, ct_h, ct_w)
                pet_special_input = tokens_to_map(pet, pet_h, pet_w)

            ct_out, ct_out_h, ct_out_w, ct, ct_h, ct_w = layer(
                ct, ct_h, ct_w
            )
            pet_out, pet_out_h, pet_out_w, pet, pet_h, pet_w = layer(
                pet, pet_h, pet_w
            )

            if i not in model.out_indices:
                continue

            out_ct = get_output(ct_out, ct_out_h, ct_out_w, i)
            out_pet = get_output(pet_out, pet_out_h, pet_out_w, i)

            outs_ct_c.append(out_ct)
            outs_pet_c.append(out_pet)

            if is_last:
                outs_ct_s.append(
                    self.ct_special_encoder(ct_special_input)
                )
                outs_pet_s.append(
                    self.pet_special_encoder(pet_special_input)
                )
            else:
                outs_ct_s.append(out_ct)
                outs_pet_s.append(out_pet)

        return outs_ct_c, outs_pet_c, outs_ct_s, outs_pet_s





class vit_base(VitEncoder):
    def __init__(self, fuse_cfg=None, **kwargs):
        pretrained = kwargs.pop('pretrained', None)
        super(vit_base, self).__init__(
            pretrain_img_size=512,
            depths=[2, 2, 18, 2],
            num_heads=[4, 8, 16, 32],
            embed_dim=128,
            pretrained="pretrained/swin/swin_base_patch4_window7_224_22k.pth",
            attn_drop_rate=0.0,
            drop_path_rate=0.2,
            **kwargs
        )




if __name__ == '__main__':
    x = torch.randn(1, 3, 512, 512).to('cuda')
    pet = torch.randn(1, 3, 512, 512).to('cuda')
    model = vit_base().to('cuda')
    y1,y2,y3,y4 = model(x, pet)
    for i in range(len(y1)):
        print("y1shape:",y1[i].shape)
        print("y2shape:",y2[i].shape)
        print("y3shape:", y3[i].shape)
        print("y4shape:", y4[i].shape)
