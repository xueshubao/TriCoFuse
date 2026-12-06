import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.helpers import load_pretrained

from Model.Module.CBR import BasicConv2d
from Model.backbone import Resnet

class PrivateEncoder(nn.Module):
    def __init__(self, in_channels=1024, out_channels=2048):
        super().__init__()

        # stride=2：空间尺寸下降2倍
        self.conv1 = BasicConv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            lightweight=True
        )

        self.conv2 = BasicConv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            lightweight=True
        )

        self.conv3 = BasicConv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            lightweight=True
        )

        # 残差分支也要调整通道和空间尺寸
        self.shortcut = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=2,
                bias=False
            ),
            nn.BatchNorm2d(out_channels)
        )

        hidden_channels = max(1, out_channels // 16)

        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                out_channels,
                hidden_channels,
                kernel_size=1,
                bias=False
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.Sigmoid()
        )

        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

        self.out_conv = BasicConv2d(
            out_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            lightweight=False
        )

    def forward(self, x):
        identity = self.shortcut(x)

        x = self.conv1(x)
        x = x + self.conv2(x)
        x = x + self.conv3(x)

        x = x * self.channel_attn(x)

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        spatial_weight = self.spatial_attn(
            torch.cat([avg_out, max_out], dim=1)
        )
        x = x * spatial_weight

        x = self.out_conv(x)

        return identity + x


class ResEncoder(nn.Module):
    def __init__(self,
                 channels = [96, 192, 384, 768],
                 weight_path = None):
        super().__init__()
        """ Backbone: ResNet50 """
        resnet50 = Resnet.resnet50(pretrained=False)
        self.layer0 = nn.Sequential(resnet50.conv1, resnet50.bn1, resnet50.relu)
        self.layer1 = nn.Sequential(resnet50.maxpool, resnet50.layer1)
        self.layer2 = resnet50.layer2
        self.layer3 = resnet50.layer3
        self.layer4 = resnet50.layer4
        self.ct_s_layer4 = PrivateEncoder(1024,768)
        self.pet_s_layer4 = PrivateEncoder(1024,768)

        self.proj1_ct = nn.Conv2d(256, 96, 1)
        self.proj2_ct = nn.Conv2d(512, 192, 1)
        self.proj3_ct = nn.Conv2d(1024, 384, 1)
        self.proj4_c_ct = nn.Conv2d(2048, 768, 1)
        #self.proj4_s_ct = nn.Conv2d(1024, 768, 1)

        self.proj1_pet = nn.Conv2d(256, 96, 1)
        self.proj2_pet = nn.Conv2d(512, 192, 1)
        self.proj3_pet = nn.Conv2d(1024, 384, 1)
        self.proj4_c_pet = nn.Conv2d(2048, 768, 1)
        #self.proj4_s_pet = nn.Conv2d(1024, 768, 1)

        self.load_weights(resnet50, weight_path)

    def load_weights(self, model, weight_path):
        if weight_path is None:
            print("No pretrained weights loaded.")
            return

        state_dict = torch.load(weight_path, map_location="cpu")

        if isinstance(state_dict, dict):
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            elif "model" in state_dict:
                state_dict = state_dict["model"]

        # 处理 DataParallel 保存的 module. 前缀
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

        result = model.load_state_dict(state_dict, strict=False)

        print(f"Loaded weights from: {weight_path}")

        if result.missing_keys:
            print("Missing keys:")
            for key in result.missing_keys:
                print(f"  {key}")

        if result.unexpected_keys:
            print("Unexpected keys:")
            for key in result.unexpected_keys:
                print(f"  {key}")

        if not result.missing_keys and not result.unexpected_keys:
            print("All pretrained weights loaded successfully.")


    def forward(self, ct, pet):
        """ Backbone: ResNet50 """
        x0_ct = ct

        x1_ct = self.layer0(x0_ct)
        x2_ct = self.layer1(x1_ct)
        x3_ct = self.layer2(x2_ct)
        x4_ct = self.layer3(x3_ct)
        x_ct_c = self.layer4(x4_ct)

        #x_ct_s = self.proj4_c_ct(x4_ct)
        x_ct_s = self.ct_s_layer4(x4_ct)

        x2_ct = self.proj1_ct(x2_ct)
        x3_ct = self.proj2_ct(x3_ct)
        x4_ct = self.proj3_ct(x4_ct)
        x_ct_c = self.proj4_c_ct(x_ct_c)


        outs_ct_c = [x2_ct, x3_ct, x4_ct, x_ct_c]
        outs_ct_s = [x2_ct, x3_ct, x4_ct, x_ct_s]
        #
        x0_pet = pet
        x1_pet = self.layer0(x0_pet)
        x2_pet = self.layer1(x1_pet)
        x3_pet = self.layer2(x2_pet)
        x4_pet = self.layer3(x3_pet)
        x_pet_c = self.layer4(x4_pet)
        #x_pet_s = self.proj4_c_pet(x4_pet)
        x_pet_s = self.pet_s_layer4(x4_pet)

        x2_pet = self.proj1_pet(x2_pet)
        x3_pet = self.proj2_pet(x3_pet)
        x4_pet = self.proj3_pet(x4_pet)
        x_pet_c = self.proj4_c_pet(x_pet_c)

        outs_pet_c = [x2_pet, x3_pet, x4_pet, x_pet_c]
        outs_pet_s = [x2_pet, x3_pet, x4_pet, x_pet_s]



        return outs_ct_c,outs_pet_c,outs_ct_s,outs_pet_s

class resnet_50(ResEncoder):
    def __init__(self, fuse_cfg=None,**kwargs):
        super(resnet_50, self).__init__(
            weight_path='pretrained/resnet/resnet50-19c8e357.pth'
        )

if __name__ == '__main__':
    x = torch.randn(1, 3, 512, 512).to('cuda')
    pet = torch.randn(1, 3, 512, 512).to('cuda')
    model = resnet_50().to('cuda')
    y1,y2,y3,y4 = model(x, pet)
    for i in range(len(y1)):
        print("y1shape:",y1[i].shape)
        print("y2shape:",y2[i].shape)
        print("y3shape:", y3[i].shape)
        print("y4shape:", y4[i].shape)
