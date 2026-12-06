from einops import rearrange, repeat
import math
import torch
import torch.nn as nn

import matplotlib.pyplot as plt
import torch.nn.functional as F
from sympy import expand
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from Model.Vmamba.vmamba import SS2D,cross_selective_scan,SelectiveScan,CrossScanChannel,CrossMergeChannel
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    pass

try:
    from selective_scan import selective_scan_fn as selective_scan_fn_v1
    from selective_scan import selective_scan_ref as selective_scan_ref_v1
except:
    pass


class Channel_Mamba_Block(nn.Module):
    """
        Channel_Mamba_Block
        通道维度 Mamba 块：对 CT、PET 双模态进行局部窗口展开 + 通道 Mamba 序列建模，跨模态交互融合
        Channel-wise Mamba block: unfold local windows for CT & PET, perform channel Mamba sequence modeling,
        and achieve cross-modal interaction and fusion.
    """
    def __init__(self, outer_dim, inner_dim, size,
                  drop_path=0.,kernel_size = 3,
                 layer_high = True, compress_need = False,
                 norm_layer=nn.LayerNorm,):
        super().__init__()

        # Inner
        self.inner_dim = inner_dim
        self.outer_dim =outer_dim
        self.kernel_size = kernel_size

        # 根据层级高低设置下采样步长与序列长度上限
        # Set stride and maximum sequence length according to high/low layer
        if layer_high:
            self.stride = max(1, size // 16)
            self.size = min(16, size)
        else:
            self.stride = max(1, size // 64)
            self.size = min(64, size)

        # 通道压缩分支：可选，降低通道开销
        # Optional channel compression branch to reduce computation cost
        if compress_need:
            self.compress_conv1 = nn.Sequential(
                nn.Conv2d(inner_dim, inner_dim // 2, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(inner_dim // 2),
                nn.GELU()
            )
            self.compress_conv2 = nn.Sequential(
                nn.Conv2d(inner_dim, inner_dim // 2, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(inner_dim // 2),
                nn.GELU()
            )
            self.extend_conv1 = nn.Sequential(
                nn.Conv2d(inner_dim  // 2, inner_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(inner_dim),
                nn.GELU()
            )
            self.extend_conv2 = nn.Sequential(
                nn.Conv2d(inner_dim // 2, inner_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(inner_dim),
                nn.GELU()
            )
            self.mid_dim = inner_dim // 2

        # 不压缩时使用恒等映射
        # Identity mapping if compression is disabled
        else:
            self.compress_conv1 = nn.Identity()
            self.compress_conv2 = nn.Identity()
            self.extend_conv1 = nn.Identity()
            self.extend_conv2 = nn.Identity()
            self.mid_dim = inner_dim

        # stride>1 时使用深度可分离式下采样，对 CT、PET 分别降分辨率
        # Depthwise downsampling for CT and PET when stride > 1
        if self.stride > 1:
            self.down_ct = nn.Sequential(
                nn.Conv2d(inner_dim, inner_dim, kernel_size=3, stride=self.stride, padding=1, groups=inner_dim),
                nn.Conv2d(inner_dim, inner_dim, kernel_size=1),
                nn.GELU()
            )
            self.down_pet = nn.Sequential(
                nn.Conv2d(inner_dim, inner_dim, kernel_size=3, stride=self.stride, padding=1, groups=inner_dim),
                nn.Conv2d(inner_dim, inner_dim, kernel_size=1),
                nn.GELU()
            )
        else:
            self.down_ct = nn.Identity()
            self.down_pet = nn.Identity()

        # 局部窗口展开 / local window unfold
        self.unfold = nn.Unfold(kernel_size = kernel_size, stride = 1, padding = 0)
        self.ct_in_norm = norm_layer(self.mid_dim)
        self.pet_in_norm = norm_layer(self.mid_dim * kernel_size * kernel_size)

        # 通道 Mamba 模块：拼接 CT 特征 + PET 展开窗口特征作为序列输入
        # Channel Mamba: concatenate CT feature and unfolded PET local patches as sequence
        self.inner_attn =  SS2D_Channel(d_channel = self.mid_dim * (kernel_size ** 2 + 1),d_model = self.size ** 2,
                                      d_state = 16, ssm_ratio = 1, layer_high = layer_high)

        mid_dim = inner_dim // 2 if compress_need else inner_dim
        # fold 融合：拼接均值、最大值，1×1 卷积聚合局部信息
        # Fold fusion: concat mean and max, fuse local information by 1×1 conv
        self.fold_fuse = nn.Sequential(
            nn.Conv2d(mid_dim * 2, mid_dim, kernel_size=1, stride=1, padding=0, bias=False ),
            nn.BatchNorm2d(mid_dim),
            nn.GELU(),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def fold(self, x, C_org):
        """
                fold：把展开后的 PET 局部窗口特征聚合回正常特征图
                Fold: aggregate unfolded PET local patch features back to regular feature map
                :param x: 输入展开特征 / unfolded feature
                :param C_org: 原始通道数 / original channel
                :return: 聚合后的 2D 特征 / fused 2D feature
        """
        B, C, H, W = x.shape
        K = self.kernel_size

        assert C == C_org * K * K, \
            f"fold expects {C_org * K * K} channels, but got {C}"

        x = x.view(B, C_org, K * K, H, W)

        # 窗口内均值聚合 / mean pooling inside window
        # 窗口内最大值聚合 / max pooling inside window
        x_mean = x.mean(dim=2)
        x_max = x.max(dim=2)[0]

        x_fuse = self.fold_fuse(torch.cat([x_mean, x_max], dim=1))
        return x_fuse

    def forward(self, ct, pet):
        B, C, H, W = pet.shape

        # 第一步：对 CT、PET 进行分辨率下采样
        # Step 1: downsample resolution for CT and PET
        ct_down = self.down_ct(ct)
        pet_down = self.down_pet(pet)

        # 第二步：可选通道压缩
        # Step 2: optional channel compression
        ct_dc = self.compress_conv1(ct_down)
        pet_dc = self.compress_conv2(pet_down)
        C_dc = pet_dc.shape[1]

        # PET 反射填充后 unfold，提取每个位置的局部窗口
        # Reflect pad PET then unfold to extract local windows
        pet_pad = F.pad(
            pet_dc,
            (self.kernel_size // 2, self.kernel_size // 2,
            self.kernel_size // 2, self.kernel_size // 2),
             mode='reflect'
        )
        pet_local = self.unfold(pet_pad)
        pet_local = pet_local.view(B,-1, self.kernel_size * self.kernel_size, H // self.stride, W // self.stride)

        # 调整维度顺序，转为 [B, H', W', C] 适配 LayerNorm + Mamba
        # Permute to [B, H', W', C] for LayerNorm and Mamba
        ct_dc1 = ct_dc.permute(0, 2, 3, 1).contiguous()
        pet_local = pet_local.permute(0, 3, 4, 1, 2).contiguous()
        pet_local1 = pet_local.view(B, H // self.stride, W // self.stride, -1)

        c_ct = ct_dc1.shape[-1]
        c_pet_local = pet_local1.shape[-1]
        ct_x = self.ct_in_norm(ct_dc1)
        pet_x = self.pet_in_norm(pet_local1)
        x = torch.cat([ct_x, pet_x], dim=-1)

        # 拼接 CT 和 PET 局部特征，送入 Channel Mamba
        # Concatenate CT and PET local features, feed into Channel Mamba
        attn_out = self.drop_path(self.inner_attn(x))

        # 分割输出，分别得到 CT、PET 局部特征的更新量
        # Split output, get updated CT and PET local features
        attn_ct, attn_pet_local = torch.split(attn_out, [c_ct, c_pet_local], dim=-1)

        # 残差更新
        # Residual update
        x2_ct = ct_dc1 + attn_ct
        x2_pet_local = pet_local1 + attn_pet_local

        # 换回卷积格式 [B, C, H', W']
        # Convert back to conv format [B, C, H', W']
        x2_ct = x2_ct.permute(0, 3, 1, 2).contiguous()
        x2_pet_local = x2_pet_local.permute(0, 3, 1, 2).contiguous()

        # PET 局部窗口聚合回特征图
        # Aggregate PET local patches back to feature map
        x2_pet = self.fold(x2_pet_local, C_dc)

        # 通道恢复
        # Channel recovery
        x2_ct = self.extend_conv1(x2_ct)
        x2_pet = self.extend_conv2(x2_pet)

        # 如果下采样过，双线性插值恢复原始分辨率
        # Bilinear upsample back to original size if downsampled
        if self.stride > 1:
            x2_ct = F.interpolate(x2_ct, size=(H, W), mode='bilinear', align_corners=False)
            x2_pet = F.interpolate(x2_pet, size=(H, W), mode='bilinear', align_corners=False)

        # 全局残差：和最开始输入 CT、PET 相加
        # Global residual: add back to original CT and PET input
        x2_ct = x2_ct + ct
        x2_pet = x2_pet + pet

        out = x2_ct + x2_pet
        return out



class SS2D_Channel(nn.Module):
    def __init__(
            self,
            # basic dims ===========
            d_channel,
            d_model=96,
            d_state=16,
            ssm_ratio=1,
            dt_rank="auto",
            # dwconv ===============
            # d_conv=-1, # < 2 means no conv
            layer_high = False,
            compress_need = False,
            d_conv=3,  # < 2 means no conv
            conv_bias=True,
            # ======================
            dropout=0.,
            bias=False,
            # dt init ==============
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            # ======================
            softmax_version=False,
            # ======================
            **kwargs,
    ):


        factory_kwargs = {"device": None, "dtype": None}
        super().__init__()
        self.softmax_version = softmax_version
        self.d_channel = d_channel
        self.layer_high = layer_high
        self.d_model = d_model
        self.d_state = math.ceil(self.d_model / 6) if d_state == "auto" else d_state  # 20240109
        self.d_conv = d_conv
        self.expand = ssm_ratio
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = min(32, math.ceil(self.d_model / 16)) if dt_rank == "auto" else dt_rank


        if self.layer_high:
            self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
            self.proj = nn.Linear(self.d_inner, self.d_inner, bias=bias, **factory_kwargs)
        else:
            self.in_proj = nn.Linear(self.d_channel, self.d_channel * 2, bias=bias, **factory_kwargs)
            self.proj = nn.Identity()
        # conv =======================================
        if self.d_conv > 1 and layer_high == False:
            self.conv2d = nn.Conv2d(
                in_channels=self.d_channel,
                out_channels=self.d_channel,
                groups=self.d_channel,
                bias=conv_bias,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
                **factory_kwargs,
            )

        self.act = nn.SiLU()
        # x proj; dt proj ============================
        self.K = 1
        self.x_proj = [
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K, N, inner)
        del self.x_proj

        self.dt_projs = [
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K, inner)
        del self.dt_projs

        # A, D =======================================
        self.K2 = 1
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=self.K2, merge=True)  # (K * D, N)
        self.Ds = self.D_init(d_inner = self.d_inner, copies=self.K2, merge=True)  # (K * D)

        # out proj =======================================
        if not self.softmax_version:
            self.out_norm = nn.LayerNorm(self.d_inner)
        if layer_high:
            self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        else:
            self.out_proj = nn.Linear(self.d_channel, self.d_channel, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

    @staticmethod
    def dt_init(dt_rank,d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> f n",
            f=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 0:
            A_log = repeat(A_log, "f n -> r f n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 0:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        selective_scan = selective_scan_fn_v1

        B, C, D = x.shape
        L = C
        K = 1  #
        xs = x.new_empty((B, K, D ,L))
        xs[:, 0] = x.permute(0, 2, 1).contiguous()
        #xs[:, 1] = torch.flip(xs[:, 0], dims=[-1])
        #print(xs.shape)
        #print(self.x_proj_weight.shape)
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)


        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)# (b, k * d, l)
        Bs = Bs.float()
        Cs = Cs.float()

        As = -torch.exp(self.A_logs.float())  # (k * d, d_state)
        Ds = self.Ds.float()  # (k * d)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)



        out_y = selective_scan(
            xs, dts,
            As, Bs, Cs, Ds,  # z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            # return_last_state=False,
        ).view(B, K, -1, L)
        # assert out_y.dtype == torch.float

        #out_y[:, 0] = out_y[:, 0] + torch.flip(out_y[:, 1], dims=[-1])
        y = out_y[:, 0].contiguous()#(b, d, c)
        y = y.permute(0, 2, 1).contiguous()#(b,c,d)
        y = self.out_norm(y)
        return y



    # forward_core = forward_core_share_ssm
    # forward_core = forward_core_share_a
    # forward_core = forward_corev1
    forward_core = forward_core  # vmamba

    # forward_core = forward_corev0 # ori mamba
    # forward_core = forward_core_1d # ori mamba

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape
        if self.layer_high:
            x = x.permute(0, 3, 1, 2).contiguous().view(B, C, -1)
            xz = self.in_proj(x)
        else:
            x = x.view(B, -1, C)
            xz = self.in_proj(x)
        if self.d_conv > 1:
            x, z = xz.chunk(2, dim=-1)  # (b, c, d), d = h * w
            if self.layer_high:
                x = self.act(self.proj(x))
            else:
                x = x.permute(0, 2, 1).contiguous().view(B, C, H, W)
                z = z.permute(0, 2, 1).contiguous()
                x = self.act(self.conv2d(x))
                x = x.view(B, C, -1)

            y = self.forward_core(x)

            if self.softmax_version:
                y = y * z
            else:
                y = y * F.silu(z)
        else:
            if self.softmax_version:
                x, z = xz.chunk(2, dim=-1)  # (b, h, w, d)
                x = F.silu(x)
            else:
                xz = F.silu(xz)
                x, z = xz.chunk(2, dim=-1)  # (b, h, w, d)
            x = x.permute(0, 3, 1, 2).contiguous()
            y = self.forward_core(x)
            y = y * z
        if self.layer_high:#y (b,c,d)
            out = self.dropout(self.out_proj(y))
        else:
            y = y.permute(0, 2, 1).contiguous()
            out = self.dropout(self.out_proj(y))
            out = out.permute(0, 2, 1).contiguous()
        out = out.view(B, C, H, W).permute(0, 2, 3, 1).contiguous()
        return out

if __name__ == "__main__":
    x = torch.randn(1, 384, 32, 32).to('cuda')
    x1 = torch.randn(1, 384, 32, 32).to('cuda')
    B,C,H,W = x.shape
    model = Channel_Mamba_Block( outer_dim = C, inner_dim = C, size = H, layer_high= True ,compress_need=False).to('cuda')
    y = model(x,x1)
    print(y.shape)
