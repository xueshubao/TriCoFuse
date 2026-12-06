import torch
import torch.nn as nn
import torch.nn.functional as F
from Model.Module.Filtering import SKA


class CB2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, lightweight=False):
        super(CB2d, self).__init__()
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

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x

def get_offsets(big_region, small_region):
    """
        特征图平移：先 replicate 填充，再裁剪回原尺寸实现偏移
        Shift feature map: replicate padding then crop back to original size
        :param x: input feature
        :param dy: vertical shift
        :param dx: horizontal shift
        :return: shifted feature
    """
    dx = big_region - small_region + 1
    offsets = []
    for i in range(-(dx // 2), dx // 2 + 1):
        for j in range(-(dx // 2), dx // 2 + 1):
            offsets.append((i, j))

    return offsets

def shift_feat(x, dy, dx):
    B, C, H, W = x.shape

    # 上下左右填充量
    # padding amount for left, right, top, bottom
    pad_l = max(dx, 0)
    pad_r = max(-dx, 0)
    pad_t = max(dy, 0)
    pad_b = max(-dy, 0)

    # replicate 填充，避免边界伪影
    # replicate padding to avoid boundary artifacts
    x_pad = F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="replicate")
    y0 = pad_b
    x0 = pad_r

    # 截取原图大小，等价于平移
    # crop to original shape, equivalent to shifting
    return x_pad[:, :, y0:y0+H, x0:x0+W]



class LocalRegionModule(nn.Module):
    """
        LocalRegionModule: 跨模态局部区域匹配融合模块（CT + PET）
        Cross-modal local region matching and fusion module for CT and PET
        思路：在局部搜索区域内平移 PET，用 CT 学习卷积权重，加权聚合不同偏移位置的响应，最后残差融合
        Idea: shift PET inside local search window, learn convolution weights from CT,
              aggregate responses with predicted location scores, residual fusion
    """
    def __init__(self, dim, out_dim, groups = 8, kernel_size = 3, local_region = 5,light_weight = False):
        super().__init__()
        self.dim = dim
        self.lightweight = light_weight
        self.groups = groups
        self.kernel_size = kernel_size
        # 偏移位置总数：搜索窗口内可滑动位置数量
        # total number of candidate shift positions
        self.num_offsets = (local_region - kernel_size + 1) ** 2

        self.act = nn.ReLU()

        self.in_conv1 = CB2d(in_planes = dim, out_planes = dim // 2, kernel_size = 3, padding = 1, lightweight = False)

        # 从 CT 预测分组卷积权重
        # predict group-wise convolution kernels from CT feature
        self.w_conv = CB2d(in_planes = dim // 2, out_planes = self.kernel_size ** 2 * dim // groups,
                           kernel_size = 1, lightweight=False)
        self.norm = nn.GroupNorm(num_groups=dim // groups, num_channels=self.kernel_size ** 2 * dim // groups)

        # SKA 注意力/聚合算子 / SKA attention aggregation module
        self.ska = SKA()

        self.offsets = get_offsets(big_region=local_region, small_region=kernel_size)

        # 位置得分预测分支：输入 CT+PET 拼接，输出每个偏移位置的打分
        # location score predictor: concat CT & PET, predict score for each candidate offset
        self.loc_score = nn.Sequential(
            nn.Conv2d(dim * 2, dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, self.num_offsets, kernel_size=1)
        )

        # 距离惩罚系数，用于对偏移更远的位置施加惩罚
        # 各偏移点到中心的欧氏距离平方，作为先验惩罚项
        # learnable penalty weight for farther offsets
        # squared distance to center for each offset, prior penalty
        self.gamma = nn.Parameter(torch.tensor(0.25))
        self.offset_dist = torch.tensor(
            [dy * dy + dx * dx for dy, dx in self.offsets],
            dtype=torch.float32
        ).view(1, self.num_offsets, 1, 1)
        
        self.out_bn_ct = nn.BatchNorm2d(dim)
        self.out_bn_pet = nn.BatchNorm2d(dim)


    def forward(self, ct, pet):
        B, C, H, W = pet.shape

        ct_in = self.act(self.in_conv1(ct))
        pet_in = pet

        # 预测分组卷积核权重
        # predict group-wise convolution weights
        w_ct = self.w_conv(ct_in)
        w_ct = self.norm(w_ct)
        w_ct = w_ct.view(B, C // self.groups, self.kernel_size ** 2, H, W)

        # 遍历所有候选偏移，平移 PET 并使用 SKA 计算响应
        # iterate all candidate shifts, shift PET and compute response with SKA
        responses = []
        for dy, dx in self.offsets:
            pet_shift = shift_feat(pet_in, dy, dx)
            r = self.ska(pet_shift, w_ct)
            responses.append(r)
        # stack: [B, num_offset = 9, C, H, W]
        resp = torch.stack(responses, dim=1)

        # 拼接 CT、PET，预测位置得分
        # 加入距离惩罚：偏移越远得分越低
        # softmax 得到各个偏移位置的注意力权重 alpha
        # concat CT and PET to predict location score
        # add distance penalty: farther offsets get lower scores
        # softmax to get attention weight alpha for each shift
        score = self.loc_score(torch.cat([ct, pet], dim=1))#[B,9,H,W]
        score = score - F.softplus(self.gamma) * self.offset_dist.to(score.device, score.dtype)
        alpha = torch.softmax(score, dim=1)

        # 残差融合：聚合后的 PET 特征 + 原始 CT 特征
        # residual fusion: aggregated PET feature + original CT feature
        pet_e = (resp * alpha.unsqueeze(2)).sum(dim=1)

        out = self.out_bn_pet(pet_e) + self.out_bn_ct(ct)

        return out

if __name__ == '__main__':
    ct = torch.randn(1, 128, 32, 32).to('cuda')
    pet = torch.randn(1, 128, 32, 32).to('cuda')
    model = LocalRegionModule(dim = 128, out_dim = 128, groups = 8, kernel_size = 3).to('cuda')
    out = model(ct, pet)
    print(out.shape)
