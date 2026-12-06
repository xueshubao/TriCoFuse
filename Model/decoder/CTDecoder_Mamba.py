import torch
import torch.nn as nn
from timm.models.layers import DropPath
from einops import rearrange, repeat
from functools import partial
from typing import Optional, Callable
import torch.nn.functional as F
from Model.Vmamba.local_vmamba.SS2D_CA import SS2D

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

class PatchExpand(nn.Module):
    def __init__(self, dim, dim_scale=2,norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        if dim_scale == 2:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(dim, dim // dim_scale, kernel_size=1,
                          stride=1, padding=0),
                nn.Conv2d(dim // dim_scale, dim // dim_scale, kernel_size=3, padding=1),
            )
        else:
            self.up = nn.Identity()

        self.norm = norm_layer(dim // dim_scale if dim_scale == 2 else dim)

    def forward(self, x):
        x = self.up(x)  # (B, C, H, W) -> (B, C/2, 2H, 2W) when dim_scale=2
        x = rearrange(x, 'b c h w -> b h w c')
        x = self.norm(x)
        x = rearrange(x, 'b h w c -> b c h w')
        return x

def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:

    batch_size, height, width, num_channels = x.size()
    channels_per_group = num_channels // groups

    # reshape
    # [batch_size, num_channels, height, width] -> [batch_size, groups, channels_per_group, height, width]
    x = x.view(batch_size, height, width, groups, channels_per_group)

    x = torch.transpose(x, 3, 4).contiguous()

    # flatten
    x = x.view(batch_size, height, width, -1)

    return x

class SCblock(nn.Module):
    def __init__(
        self,
        inner_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        **kwargs,
    ):
        super().__init__()
        self.ln_1 = norm_layer(inner_dim//2)
        self.self_attention = SS2D(d_model=inner_dim//2, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path)

        self.conv33conv33conv11 = nn.Sequential(
            nn.BatchNorm2d(inner_dim // 2),
            nn.Conv2d(in_channels=inner_dim//2,out_channels=inner_dim//2,kernel_size=3,stride=1,padding=1),
            nn.BatchNorm2d(inner_dim//2),
            nn.ReLU(),
            nn.Conv2d(in_channels=inner_dim // 2, out_channels=inner_dim // 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(inner_dim // 2),
            nn.ReLU(),
            nn.Conv2d(in_channels=inner_dim // 2, out_channels=inner_dim // 2, kernel_size=1, stride=1),
            nn.ReLU()
        )
    def forward(self, input: torch.Tensor):
        B, C, H, W = input.shape
        input1 = input.permute(0, 2, 3, 1).contiguous()
        input_left, input_right = input1.chunk(2,dim=-1)
        x = self.drop_path(self.self_attention(self.ln_1(input_right)))
        input_left = input_left.permute(0,3,1,2).contiguous()
        input_left = self.conv33conv33conv11(input_left)
        input_left = input_left.permute(0,2,3,1).contiguous()
        output = torch.cat((input_left,x),dim=-1)
        output = channel_shuffle(output,groups=2)
        output = output.permute(0,3,1,2).contiguous()
        return output+input



class CTDecoder(nn.Module):
    def __init__(self,out_dim, depth_channel = [48, 96, 192, 384, 768], patch = 4):
        super().__init__()
        self.depths = depth_channel
        self.out_dim = out_dim
        self.patch = patch

        self.concat = nn.ModuleList([
            BasicConv2d(in_planes = self.depths[i] * 2, out_planes = self.depths[i],
                        kernel_size = 3, padding = 1, lightweight = True if i == 3 else False)
            for i in range(1, 4)
        ])

        self.sa2d = nn.ModuleList([
            SCblock(inner_dim = self.depths[i])
            for i in range(1, 5)
        ])

        self.up_x2 = nn.ModuleList([
            PatchExpand(dim=self.depths[i])
            for i in range(2, 5)
        ])

        self.edge_conv = nn.Conv2d(self.depths[1], out_dim, kernel_size = 3, padding = 1)
        self.seg_conv = nn.Conv2d(self.depths[1], out_dim, kernel_size = 3, padding = 1)

    def up_x4_edge(self, x, h, w):
        B, C, H, W = x.shape
        x = self.edge_conv(x)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        return x

    def up_x4_seg(self, x, h, w):
        B, C, H, W = x.shape
        x = self.seg_conv(x)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        return x

    def forward(self, inputs):
        x0, x1, x2, x3 = inputs
        #layer3
        x3_2d = self.sa2d[3](x3)
        x3_up = self.up_x2[2](x3_2d)

        #layer2
        x2_3 = self.concat[2](torch.cat([x2, x3_up], dim = 1))
        x2_2d = self.sa2d[2](x2_3)
        x2_up = self.up_x2[1](x2_2d)

        #layer1
        x1_2 = self.concat[1](torch.cat([x1, x2_up], dim = 1))
        x1_2d = self.sa2d[1](x1_2)
        x1_up = self.up_x2[0](x1_2d)

        #layer0
        x0_1 = self.concat[0](torch.cat([x0, x1_up], dim = 1))
        x0_2d = self.sa2d[0](x0_1)

        out = x0_2d

        edge_out = self.up_x4_edge(out, out.shape[-2] * self.patch, out.shape[-1] * self.patch)
        seg_out = self.up_x4_seg(out, out.shape[-2] * self.patch, out.shape[-1] * self.patch)

        ct_specials = (x0_2d, x1_2d, x2_2d)
        return seg_out, edge_out, out, ct_specials

if __name__ == '__main__':
    x3 = torch.randn(1, 768, 16, 16).to(torch.device('cuda'))
    x2 = torch.randn(1, 384, 32, 32).to(torch.device('cuda'))
    x1 = torch.randn(1, 192, 64, 64).to(torch.device('cuda'))
    x0 = torch.randn(1, 96, 128, 128).to(torch.device('cuda'))
    inputs = [x0, x1, x2, x3]
    model = CTDecoder(out_dim = 1).to(torch.device('cuda'))
    seg_out, edge_out, out, ct_specials = model(inputs)
    print(seg_out.shape)
    print(edge_out.shape)
    print(out.shape)
    for i in range(4):
        print(ct_specials[i].shape)