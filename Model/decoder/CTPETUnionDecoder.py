import torch
import torch.nn as nn
import torch.nn.functional as F
from Model.Module.LocalRegionConv import LocalRegionModule
from Model.Vmamba.local_vmamba.ChannelMamba import Channel_Mamba_Block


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



class Spatialattention(nn.Module):
    def __init__(self, kernel_size=7):
        super(Spatialattention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size = kernel_size, padding = padding, bias = False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim = 1, keepdim = True)
        max_out, _ = torch.max(x, dim = 1, keepdim = True)
        x = torch.cat([avg_out, max_out], dim = 1)
        x = self.sigmoid(self.conv1(x))
        return x




class Complementary_fusion_zero(nn.Module):
    """
        Cross-Guided Complementarity Propagator (CCP)
        跨引导互补传播器：异模态交叉门控 + 通道-空间重校准，实现深层到浅层的互补信息传播
        Cross-Guided Complementarity Propagator: opposite-modality gating + channel-spatial recalibration,
        to propagate complementary information from deep to shallow stages
    """
    def __init__(self, in_dim, out_dim, size, layer_high = True, compress_need = False):
        super(Complementary_fusion_zero, self).__init__()

        act = nn.ReLU(inplace=True)

        self.in_conv1 = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1),
            act
        )
        self.in_conv2 = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1),
            act
        )

        self.attn1 = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid())
        self.attn2 = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid())

        self.enhance1 = BasicConv2d(in_planes=out_dim, out_planes=out_dim,
                                    kernel_size=3, stride=1, padding=1, lightweight=True)
        self.enhance2 = BasicConv2d(in_planes=out_dim, out_planes=out_dim,
                                    kernel_size=3, stride=1, padding=1, lightweight=True)

        self.channel_attn1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_dim, max(1,out_dim // 16), 1),
            act,
            nn.Conv2d(max(1,out_dim // 16), out_dim, 1),
            nn.Sigmoid()
        )
        self.channel_attn2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_dim, max(1,out_dim // 16), 1),
            act,
            nn.Conv2d(max(1,out_dim // 16), out_dim, 1),
            nn.Sigmoid()
        )


        self.fusion1 = BasicConv2d(in_planes=out_dim * 2, out_planes=out_dim,
                                      kernel_size=3, stride=1, padding=1, lightweight=True)
        self.fusion2 = BasicConv2d(in_planes=out_dim * 3, out_planes=out_dim,
                                   kernel_size=3, stride=1, padding=1, lightweight=True)
        self.SA = Spatialattention(kernel_size = 7)

    def forward(self, ct, pet):
        # Cross-guided Feature Enhancement
        x_ct = self.in_conv1(ct)
        x_pet = self.in_conv2(pet)

        attn_ct = self.attn1(x_ct)
        attn_pet = self.attn2(x_pet)

        ct_attn = x_ct.mul(attn_pet)
        pet_attn = x_pet.mul(attn_ct)

        x_ct_r = ct_attn + x_ct
        x_pet_r = pet_attn + x_pet

        ct_enhance = self.enhance1(x_ct_r)
        pet_enhance = self.enhance2(x_pet_r)

        x_ct_c = x_ct_r * self.channel_attn1(ct_enhance)
        x_pet_c = x_pet_r * self.channel_attn2(pet_enhance)

        fusion = self.fusion1(torch.cat([x_ct_r, x_pet_r], dim = 1))

        out = torch.cat((x_ct_c, x_pet_c,fusion), dim=1)

        mask = self.SA(out)

        out1 = self.fusion2(out) * mask

        return out1

class Complementary_fusion(nn.Module):
    """
        Cross-Guided Complementarity Propagator (CCP)
        跨引导互补传播器：异模态交叉门控 + 通道-空间重校准，实现深层到浅层的互补信息传播
        Cross-Guided Complementarity Propagator: opposite-modality gating + channel-spatial recalibration,
        to propagate complementary information from deep to shallow stages
    """
    def __init__(self, in_dim, out_dim, size, lightweight=False,layer_high = True, compress_need = False):
        super(Complementary_fusion, self).__init__()

        act = nn.ReLU(inplace=True)

        self.in_conv1 = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1),
            act
        )
        self.in_conv2 = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1),
            act
        )

        self.attn1 = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid())
        self.attn2 = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid())

        self.enhance1 = BasicConv2d(in_planes=out_dim, out_planes=out_dim,
                                    kernel_size=3, stride=1, padding=1, lightweight=lightweight)
        self.enhance2 = BasicConv2d(in_planes=out_dim, out_planes=out_dim,
                                    kernel_size=3, stride=1, padding=1, lightweight=lightweight)

        self.channel_attn1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_dim, max(1, out_dim // 16), 1),
            act,
            nn.Conv2d(max(1, out_dim // 16), out_dim, 1),
            nn.Sigmoid()
        )
        self.channel_attn2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_dim, max(1, out_dim // 16), 1),
            act,
            nn.Conv2d(max(1, out_dim // 16), out_dim, 1),
            nn.Sigmoid()
        )

        self.fusion1 = BasicConv2d(in_planes=out_dim * 2, out_planes=out_dim,
                                   kernel_size=3, stride=1, padding=1, lightweight=lightweight)

        self.fusion2 = BasicConv2d(in_planes=out_dim * 3, out_planes=out_dim,
                                   kernel_size=3, stride=1, padding=1, lightweight=lightweight)


        self.fusion3 = BasicConv2d(in_planes=out_dim + in_dim, out_planes=out_dim,
                                      kernel_size=3, stride=1, padding=1, lightweight=lightweight)

        self.SA = Spatialattention(kernel_size=7)

    def forward(self, ct, pet, pre_out):
        # Cross-guided Feature Enhancement
        x_ct = self.in_conv1(ct)
        x_pet = self.in_conv2(pet)

        attn_ct = self.attn1(x_ct)
        attn_pet = self.attn2(x_pet)

        ct_attn = x_ct.mul(attn_pet)
        pet_attn = x_pet.mul(attn_ct)

        x_ct_r = ct_attn + x_ct
        x_pet_r = pet_attn + x_pet

        ct_enhance = self.enhance1(x_ct_r)
        pet_enhance = self.enhance2(x_pet_r)

        x_ct_c = x_ct_r * self.channel_attn1(ct_enhance)
        x_pet_c = x_pet_r * self.channel_attn2(pet_enhance)

        fusion = self.fusion1(torch.cat([x_ct_r, x_pet_r], dim=1))

        out = torch.cat((x_ct_c, x_pet_c, fusion), dim=1)
        mask = self.SA(out)
        out1 = self.fusion2(out) * mask
        out2 = self.fusion3(torch.cat([out1, pre_out], dim=1))

        return out2


class Special_fusion(nn.Module):
    """
        Dual-Branch Modality Reconciler (DMR)
        双分支模态协调器：CCP 引导信号调制模态专属特征，经由 ALR-B 与 CLM-B 并行分支处理后聚合
        Dual-Branch Modality Reconciler: CCP-derived guidance modulates modality-specific features,
        which are processed by parallel ALR-B and CLM-B branches before aggregation
    """
    def __init__(self, in_channel, out_channel, size,lightweight = False,layer_high = True, compress_need = False):
        super(Special_fusion, self).__init__()
        self.relu = nn.ReLU(True)

        # 空间注意力，用于互补特征权重引导
        # Spatial attention to guide the weight of complementary features
        self.attn_spatial = Spatialattention(kernel_size=3)

        # CT 特征增强分支：3×3 + 两路 1×1 瓶颈变换
        # Enhancement branch for CT feature: 3×3 conv + two 1×1 bottleneck conv
        self.enhance1 = nn.Sequential(
            BasicConv2d(in_channel,in_channel,kernel_size=3, padding=1, lightweight=lightweight),
            BasicConv2d(in_channel, in_channel // 2, kernel_size=1, lightweight=lightweight),
            BasicConv2d(in_channel // 2, in_channel, kernel_size=1, lightweight=lightweight),
        )
        self.enhance2 = nn.Sequential(
            BasicConv2d(in_channel, in_channel, kernel_size=3, padding=1, lightweight=lightweight),
            BasicConv2d(in_channel, in_channel // 2, kernel_size=1, lightweight=lightweight),
            BasicConv2d(in_channel // 2, in_channel, kernel_size=1, lightweight=lightweight)
        )

        # Fusion branch 1: Adaptive Local-Region Integrator Branch(ALR-B)
        self.fusion1 = LocalRegionModule(dim=in_channel // 2, out_dim=out_channel // 2, light_weight=lightweight)

        # Fusion branch 2: Cross-modal Local-context Mamba Branch(CLM-B)
        self.channel_mamba = Channel_Mamba_Block(in_channel // 2, out_channel // 2, size,layer_high = layer_high, compress_need = compress_need)

        self.concat_conv = BasicConv2d(in_planes=out_channel * 3 , out_planes=out_channel,
                                       kernel_size=3, padding=1, lightweight=lightweight)

        # 可学习参数，控制互补特征的残差权重
        # Learnable parameter to adjust the weight of complementary residual
        self.alpha_c = nn.Parameter(torch.tensor(-2.0))


    def forward(self, ct_special, pet_special, complementary):
        """
                :param ct_special: CT 输入特征 / CT feature
                :param pet_special: PET 输入特征 / PET feature
                :param complementary: CT-PET 互补特征 / complementary feature between CT and PET
                :return: 融合输出特征 / fused output feature
        """
        B,C,H,W = complementary.shape

        # 由互补特征生成空间注意力图，对 CT、PET 特征做增强
        # Generate spatial attention from complementary feature to enhance CT and PET
        attn = self.attn_spatial(complementary)
        ct_special = ct_special * attn + ct_special
        pet_special = pet_special * attn + pet_special

        # CT、PET 各自经过增强模块
        # Feature enhancement for CT and PET
        ct_enhance = self.enhance1(ct_special)
        pet_enhance = self.enhance2(pet_special)

        # 在通道维度切分，分别送入两种融合分支
        # Split along channel dimension for two different fusion paths
        ct_enhance1, ct_enhance2 = ct_enhance.chunk(2, dim = 1)
        pet_enhance1, pet_enhance2 = pet_enhance.chunk(2, dim = 1)

        # Fusion branch 1: Adaptive Local-Region Integrator Branch(ALR-B)
        ct_pet_1 = self.fusion1(ct_enhance1, pet_enhance1)
        # Fusion branch 2: Cross-modal Local-context Mamba Branch(CLM-B)
        ct_pet_2 = self.channel_mamba(ct_enhance2, pet_enhance2)

        ct_pet = torch.cat([ct_pet_1, ct_pet_2], dim = 1)
        out = self.concat_conv(torch.cat([ct_pet, ct_enhance, pet_enhance], dim = 1))

        out1 = out + complementary * torch.sigmoid(self.alpha_c)
        return out1

class uniondecoder(nn.Module):
    def __init__(self,size = [128, 64, 32, 16], out_channel = 3, depth_channel = [48, 96, 192, 384, 768] ):
        super(uniondecoder, self).__init__()

        self.c_fusion3 = Complementary_fusion_zero(in_dim = depth_channel[4],out_dim = depth_channel[3], size = size[3])
        self.c_fusion = nn.ModuleList(
            Complementary_fusion(in_dim = depth_channel[i],out_dim = depth_channel[i],
                                 size = size[i - 1], lightweight = True if i == 3 else False)
            for i in range(1, 4)
        )

        self.compress_conv = nn.ModuleList(
            BasicConv2d(in_planes = depth_channel[i + 1], out_planes = depth_channel[i],
                        kernel_size = 3, padding = 1, lightweight = True if i >= 2 else False)
            for i in range(1 ,3)
        )
        self.s_fusion = nn.ModuleList(
            Special_fusion(in_channel = depth_channel[i], out_channel = depth_channel[i],
                           size = size[i - 1],lightweight = True if i >= 2 else False,
                           layer_high=True if i == 3 else False,
                           compress_need=True if i == 2 else False)
            for i in range(1,4)
        )
        self.out_conv = nn.Conv2d(depth_channel[1], out_channel, kernel_size=3, padding = 1)

    def up_x4(self, x):
        B, C, H, W = x.shape
        x = self.out_conv(x)
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)
        return x

    def forward(self, ct_specials, pet_specials, cts, pets):

        ct_dc = cts[3]
        pet_dc = pets[3]

        #layer4
        complementary3 = self.c_fusion3(ct_dc, pet_dc)
        out3_up = F.interpolate(complementary3, scale_factor=2, mode='bilinear', align_corners=False)

        #layer3
        complementary2 = self.c_fusion[2](cts[2], pets[2], out3_up)
        out2 = self.s_fusion[2](ct_specials[2], pet_specials[2], complementary2)
        out2_dc = self.compress_conv[1](out2)
        out2_up = F.interpolate(out2_dc, scale_factor=2, mode='bilinear', align_corners=False)

        #layer2
        complementary1 = self.c_fusion[1](cts[1], pets[1], out2_up)
        out1 = self.s_fusion[1](ct_specials[1], pet_specials[1], complementary1)
        out1_dc = self.compress_conv[0](out1)
        out1_up = F.interpolate(out1_dc, scale_factor=2, mode='bilinear', align_corners=False)

        #layer1
        complementary0 = self.c_fusion[0](cts[0], pets[0], out1_up)
        out0 = self.s_fusion[0](ct_specials[0], pet_specials[0], complementary0)
        out0_dc = out0

        out = self.up_x4(out0_dc)
        return out, out0_dc



if __name__ == '__main__':
    x = torch.randn(1, 96, 128, 128).to('cuda')
    x1 = torch.randn(1, 96, 128, 128).to('cuda')
    x2 = torch.randn(1, 96, 128, 128).to('cuda')
    model = Special_fusion(96,96,128).to('cuda')
    y = model(x, x1, x2)
    print(y.shape)