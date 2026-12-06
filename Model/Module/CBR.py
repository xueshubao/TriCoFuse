import torch.nn as nn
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