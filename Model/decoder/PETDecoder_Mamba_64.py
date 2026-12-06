import torch
import torch.nn as nn
from timm.models.layers import DropPath
from einops import rearrange, repeat
from functools import partial
from typing import Optional, Callable
import torch.nn.functional as F
from Model.Vmamba.local_vmamba.SS2D_SA import SS2D


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, lightweight=False):
        super(BasicConv2d, self).__init__()
        if lightweight and kernel_size == 3:
            self.conv = nn.Sequential(
                nn.Conv2d(in_planes, in_planes, kernel_size=3, stride=stride,
                          padding=padding, dilation=dilation, groups=in_planes, bias=False),
                nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False)
            )
        else:
            self.conv = nn.Conv2d(
                in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                padding=padding, dilation=dilation, bias=False
            )
        self.bn = nn.BatchNorm2d(out_planes)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class PatchExpand_shuffle(nn.Module):
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        # Assuming dim_scale is 2, which means increasing spatial dimensions by a factor of 2
        if dim_scale == 2:
            self.pixel_shuffle = nn.PixelShuffle(upscale_factor=2)
            # Adjusting the number of channels after pixel shuffle
            self.adjust_channels = nn.Conv2d(dim // 4, dim // dim_scale, kernel_size=1, stride=1, padding=0, bias=False)
        else:
            # If no scaling is needed, use an identity mapping
            self.pixel_shuffle = nn.Identity()
            self.adjust_channels = nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x):
        B, C, H, W = x.shape
        if self.dim_scale == 2:
            x = self.pixel_shuffle(x)
            x = self.adjust_channels(x)
        # Convert back to the original format for normalization
        x = rearrange(x, 'b c h w -> b h w c')
        x = self.norm(x)
        x = rearrange(x, 'b h w c -> b c h w')
        return x

class PatchExpand(nn.Module):
    def __init__(self, dim, dim_scale=2,norm_layer=nn.LayerNorm, halve_channels = True):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        if dim_scale == 2:
            if halve_channels:
                self.up = nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(dim, dim // dim_scale, kernel_size=1,
                              stride=1, padding=0),
                    nn.Conv2d(dim // dim_scale, dim // dim_scale, kernel_size=3, padding=1),
                )
            else:
                self.up = nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                    nn.Conv2d(dim, dim, kernel_size=3, padding=1),
                )
        else:
            self.up = nn.Identity()

        self.norm = norm_layer(dim // dim_scale if dim_scale == 2 and halve_channels else dim)

    def forward(self, x):
        x = self.up(x)  # (B, C, H, W) -> (B, C/2, 2H, 2W) when dim_scale=2
        x = rearrange(x, 'b c h w -> b h w c')
        x = self.norm(x)
        x = rearrange(x, 'b h w c -> b c h w')
        return x


class VSSBlock(nn.Module):
    def __init__(
            self,
            inner_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
            layer: int = 1,
            **kwargs,
    ):
        super().__init__()
        factor = 2.0
        d_model = int(inner_dim // factor)
        self.down = nn.Linear(inner_dim, d_model)
        self.dwconv = nn.Conv2d(in_channels=d_model, out_channels=d_model, kernel_size=3,padding = 1, groups=d_model)
        self.up = nn.Linear(d_model, inner_dim)
        self.ln_1 = norm_layer(d_model)
        self.ss2d = SS2D(d_model=d_model, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path)
        self.layer = layer

    def forward(self, input: torch.Tensor):
        B,C,H,W = input.shape
        input1 = input.permute(0, 2, 3, 1).contiguous()
        input_x = self.down(input1)
        input_x_ln = self.ln_1(input_x)
        input_x_ln = input_x_ln.permute(0, 3, 1, 2).contiguous()
        input_x_ln = self.dwconv(input_x_ln)
        input_x_ln = input_x_ln.permute(0, 2, 3, 1).contiguous()
        input_x = input_x + self.drop_path(self.ss2d(input_x_ln))
        x = self.up(input_x)
        x = x.permute(0, 3, 1, 2).contiguous() + input
        return x


class PETDecoder(nn.Module):
    def __init__(self,out_dim,  mid_dim = 64, depth_channel = [48, 96, 192, 384, 768], patch = 4):
        super().__init__()
        self.depths = depth_channel
        self.out_dim = out_dim
        self.patch = patch
        self.mid_dim = mid_dim
        self.in_conv = nn.ModuleList([
            BasicConv2d(in_planes=self.depths[i], out_planes=self.mid_dim,
                        kernel_size=1)
            for i in range(1, len(self.depths))
        ])
        self.out_conv = nn.ModuleList([
            BasicConv2d(in_planes=self.mid_dim, out_planes=self.depths[i],
                        kernel_size=1)
            for i in range(1, len(self.depths) - 1)
        ])
        self.concat = nn.ModuleList([
            BasicConv2d(in_planes = self.mid_dim * 2, out_planes = self.mid_dim,
                        kernel_size = 3, padding = 1)
            for _ in range(1, 4)
        ])
        self.sa2d = nn.ModuleList([
            VSSBlock(inner_dim = self.mid_dim)
            for _ in range(4)
        ])
        self.up_x2 = nn.ModuleList([
            PatchExpand(dim=self.mid_dim, halve_channels = False)
            for _ in range(2, 5)
        ])
        self.seg_conv = nn.Conv2d(self.mid_dim, out_dim, kernel_size = 3, padding = 1)

    def up_x4_seg(self, x, h, w):
        B, C, H, W = x.shape
        x = self.seg_conv(x)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        return x

    def forward(self, inputs):
        x0, x1, x2, x3 = inputs

        #in
        x0_in = self.in_conv[0](x0)
        x1_in = self.in_conv[1](x1)
        x2_in = self.in_conv[2](x2)
        x3_in = self.in_conv[3](x3)

        # layer3
        x3_2d = self.sa2d[3](x3_in)
        x3_up = self.up_x2[2](x3_2d)

        # layer2
        x2_3 = self.concat[2](torch.cat([x2_in, x3_up], dim=1))
        x2_2d = self.sa2d[2](x2_3)
        x2_up = self.up_x2[1](x2_2d)


        # layer1
        x1_2 = self.concat[1](torch.cat([x1_in, x2_up], dim=1))
        x1_2d = self.sa2d[1](x1_2)
        x1_up = self.up_x2[0](x1_2d)

        # layer0
        x0_1 = self.concat[0](torch.cat([x0_in, x1_up], dim=1))
        x0_2d = self.sa2d[0](x0_1)

        out =  x0_2d

        seg_out = self.up_x4_seg(out, out.shape[-2] * self.patch, out.shape[-1] * self.patch)

        x2_2d_out = self.out_conv[2](x2_2d)
        x1_2d_out = self.out_conv[1](x1_2d)
        x0_2d_out = self.out_conv[0](x0_2d)
        pet_specials = (x0_2d_out, x1_2d_out, x2_2d_out)
        return seg_out, out, pet_specials

if __name__ == '__main__':
    x3 = torch.randn(1, 768, 16, 16).to(torch.device('cuda'))
    x2 = torch.randn(1, 384, 32, 32).to(torch.device('cuda'))
    x1 = torch.randn(1, 192, 64, 64).to(torch.device('cuda'))
    x0 = torch.randn(1, 96, 128, 128).to(torch.device('cuda'))
    inputs = [x0, x1, x2, x3]
    model = PETDecoder(out_dim = 1).to(torch.device('cuda'))
    seg_out, out, ct_specials = model(inputs)
    print(seg_out.shape)
    print(out.shape)
    for i in range(4):
        print(ct_specials[i].shape)