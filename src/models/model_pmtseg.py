import torch
import torch.nn as nn
from torch.utils.data import Dataset
import torch.nn.functional as F

from data.fusion_dataset import FusionDataset
from external_attention.ExternalAttention import Mult_EA
import monai

from src.image_segmenter.unet import UNet
from src.metrics import mean_intersection_over_union
from src.models_3rd.pointnet2.pointnet2_modules import PointnetSAModuleMSG, PointnetFPModule, PointnetSAModule
from src.models_3rd.pointnet2.pointnet2_utils import furthest_point_sample
from src.utils.point_proj import project_points

dice_ce_loss = monai.losses.DiceCELoss()
miou_acc = mean_intersection_over_union

dice_ce_loss_fn = monai.losses.DiceCELoss()
ce_loss_fn = monai.losses.FocalLoss()
conf_loss_fn = nn.MSELoss()

def consistency_loss(student, teacher, alpha=0.5):
    """
    计算 student_3d 和 teacher_3d 之间的一致性损失，并进行 L2-normalization。

    参数：
        student: [B, C, N] — 学生特征
        teacher: [B, C, N] — 教师特征（图像投影引导）
        mode: 'mse' | 'cosine' | 'hybrid' — 损失类型
        alpha: hybrid 模式下的权重因子
    """
    student_norm = F.normalize(student, dim=1)
    teacher_norm = F.normalize(teacher, dim=1)
    loss_cos = 1.0 - torch.mean(torch.sum(student_norm * teacher_norm, dim=1))

    # MSE loss 使用原始特征
    loss_mse = F.mse_loss(student, teacher)

    return alpha * loss_mse + (1 - alpha) * loss_cos


class CrossModalAttention(nn.Module):
    def __init__(self, in_dim, proj_dim=128):
        super().__init__()
        self.query_proj = nn.Linear(in_dim, proj_dim)
        self.key_proj = nn.Linear(in_dim, proj_dim)
        self.value_proj = nn.Linear(in_dim, proj_dim)
        self.out_proj = nn.Linear(proj_dim, in_dim)
        self.scale = proj_dim ** 0.5

    def forward(self, xi_3d, xi_2d):
        """
        xi_3d: (B, C, N)
        xi_2d: (B, C, N) – matched 2D features at projected pixels
        """
        Q = self.query_proj(xi_3d.permute(0, 2, 1))   # (B, N, d)
        K = self.key_proj(xi_2d.permute(0, 2, 1))     # (B, N, d)
        V = self.value_proj(xi_2d.permute(0, 2, 1))   # (B, N, d)

        A = torch.softmax(Q @ K.transpose(-2, -1) / self.scale, dim=-1)  # (B, N, N)
        out = A @ V  # (B, N, d)
        out = self.out_proj(out).permute(0, 2, 1)  # (B, C, N)

        return out + xi_3d


class Mult_EA(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.2, proj_drop=0.2):
        super(Mult_EA, self).__init__()
        self.num_heads = num_heads
        assert dim % num_heads == 0
        self.coef = 4
        self.trans_dims = nn.Linear(dim, dim * self.coef)
        self.num_heads = self.num_heads * self.coef
        self.k = 256 // self.coef

        self.linear_0 = nn.Linear(dim * self.coef // self.num_heads, self.k)
        self.linear_1 = nn.Linear(self.k, dim * self.coef // self.num_heads)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim * self.coef, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, tweak_mode=False):
        B, N, C = x.shape

        x = self.trans_dims(x)  # (B,N,4C)
        x = x.view(B, N, self.num_heads, -1).permute(0, 2, 1, 3)  # (B,8,N,C/2)

        attn = self.linear_0(x)  # (B,8,N,k)

        attn = attn.softmax(dim=-2)
        attn = attn / (1e-9 + attn.sum(dim=-1, keepdim=True))
        if tweak_mode:
            attn = self.linear_1(attn).permute(0, 2, 1, 3).reshape(B, N, -1)

            x = self.proj(attn)
            x = self.proj_drop(x)
            return x, attn
        else:
            attn = self.attn_drop(attn)

            x = self.linear_1(attn).permute(0, 2, 1, 3).reshape(B, N, -1)

            x = self.proj(x)
            x = self.proj_drop(x)

            return x


class PointNet2(nn.Module):
    r"""
        PointNet2 with multi-scale grouping
        Semantic segmentation network that uses feature propogation layers
        Parameters
        ----------
        input_channels: int = 3
            Number of input channels in the feature descriptor for each point.  If the point cloud is Nx9, this
            value should be 6 as in an Nx9 point cloud, 3 of the channels are xyz, and 6 are feature descriptors
        use_xyz: bool = True
            Whether or not to use the xyz position of a point as a feature
    """

    def __init__(self, input_channels=3, output_channels=64, use_xyz=True):
        super(PointNet2, self).__init__()

        self.SA_modules = nn.ModuleList()
        c_in = input_channels
        self.SA_modules.append(
            PointnetSAModuleMSG(
                npoint=4096,
                radii=[0.01, 0.05, 0.1],
                nsamples=[16 * 2, 32 * 2, 64 * 2],
                mlps=[[c_in, 16, 16, 32, 64], [c_in, 32, 32, 64, 64], [c_in, 32, 32, 64, 128]],
                use_xyz=use_xyz,
            )
        )
        c_out_0 = 64 + 64 + 128

        c_in = c_out_0
        self.SA_modules.append(
            PointnetSAModuleMSG(
                npoint=1024,
                radii=[0.05, 0.15, 0.3],
                nsamples=[16, 32, 64],
                mlps=[[c_in, 64, 64, 64, 128], [c_in, 64, 96, 96, 128], [c_in, 64, 96, 96, 256]],
                use_xyz=use_xyz,
            )
        )
        c_out_1 = 128 + 128 + 256

        c_in = c_out_1
        self.SA_modules.append(
            PointnetSAModuleMSG(
                npoint=256,
                radii=[0.2, 0.4, 0.6],
                nsamples=[16, 32, 64],
                mlps=[[c_in, 128, 196, 196, 256], [c_in, 128, 196, 196, 256], [c_in, 128, 196, 196, 512]],
                use_xyz=use_xyz,
            )
        )
        c_out_2 = 256 + 256 + 512

        c_in = c_out_2
        self.SA_modules.append(
            PointnetSAModuleMSG(
                npoint=64,
                radii=[0.4, 0.8, 1.0],
                nsamples=[16, 32, 64],
                mlps=[[c_in, 256, 256, 256, 512], [c_in, 256, 384, 384, 512], [c_in, 256, 384, 384, 1024]],
                use_xyz=use_xyz,
            )
        )
        c_out_3 = 512 + 512 + 1024

        self.FP_modules = nn.ModuleList()
        self.FP_modules.append(PointnetFPModule(mlp=[256 + input_channels, 128, 128]))
        self.FP_modules.append(PointnetFPModule(mlp=[512 + c_out_0, 256, 256]))
        self.FP_modules.append(PointnetFPModule(mlp=[512 + c_out_1, 512, 512]))
        self.FP_modules.append(PointnetFPModule(mlp=[c_out_3 + c_out_2, 512, 512]))

        self.global_feat = PointnetSAModule(mlp=[c_out_3, 512, 512], use_xyz=use_xyz)

        self.FC_layer_conf = nn.Sequential(
            nn.Conv1d(512 + 128, 512, kernel_size=1, bias=False),
            nn.BatchNorm1d(512),
            nn.Sigmoid(),
            nn.Dropout(0.1),
            nn.Conv1d(512, output_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    @staticmethod
    def _break_up_pc(pc):
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].transpose(1, 2).contiguous() if pc.size(-1) > 3 else None

        return xyz, features

    def forward(self, pointcloud):
        r"""
            Forward pass of the network
            Parameters
            ----------
            pointcloud: Variable(torch.cuda.FloatTensor)
                (B, N, 3 + input_channels) tensor
                Point cloud to run predicts on
                Each point in the point-cloud MUST
                be formated as (x, y, z, features...)
        """
        xyz, features = self._break_up_pc(pointcloud.permute(0, 2, 1).contiguous())
        l_xyz, l_features = [xyz], [features]
        for i in range(len(self.SA_modules)):
            li_xyz, li_features = self.SA_modules[i](l_xyz[i], l_features[i])
            l_xyz.append(li_xyz)
            l_features.append(li_features)

        seed_xyz = l_xyz[-1]
        seed_features = l_features[-1]
        global_seed, global_feat = self.global_feat(seed_xyz, seed_features)

        for i in range(-1, -(len(self.FP_modules) + 1), -1):
            l_features[i - 1] = self.FP_modules[i](
                l_xyz[i - 1], l_xyz[i], l_features[i - 1], l_features[i]
            )

        global_feat = global_feat.repeat(1, 1, l_features[0].shape[2])
        cls_features = torch.cat((l_features[0], global_feat), dim=1)

        seg = self.FC_layer_conf(cls_features)
        return seg


class TextureFusion(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        super(TextureFusion, self).__init__()

    def forward(self, x2d, x3d, id_map_2d, pose, c, m):
        out, projected, id_mask = project_points(x3d, x2d, id_map_2d, pose, m, c, fill=0, propagate_features=True)

        out = out.max(dim=1)[0]
        x3d = torch.cat([x3d, out], dim=1)
        return x2d, x3d, projected, id_mask


class FusionModel(nn.Module):
    def __init__(self, c2d=64, c3d=64, c_fusion=64):
        super(FusionModel, self).__init__()
        self.c2d = c2d
        self.c3d = c3d
        self.att2d = Mult_EA(dim=c2d)
        self.att3d = Mult_EA(dim=c3d)

        self.mlp = nn.Sequential(
            nn.Linear(64 * 2, 64 * 2),
            nn.ReLU(inplace=True),
        )
        self.attFusion = Mult_EA(dim=c2d + c3d)
        self.fusion = nn.Sequential(
            nn.Linear(c2d + c3d, c_fusion),
            nn.ReLU(inplace=True)
        )

        self.fusion_adapt_2d = nn.Sequential(
            nn.Linear(2 * c2d + c3d, c2d, bias=False),
            nn.BatchNorm1d(c2d),
            nn.ReLU(inplace=True)
        )

        self.fusion_adapt_3d = nn.Sequential(
            nn.Linear(c2d + 2 * c3d, c3d, bias=False),
            nn.ReLU(inplace=True)
        )

    def forward(self, x2d, x3d, id_map_2d, pose, c, m):
        """
        Forward propagation function, the input is x, and the output is the result of convolution.
        Args:
            x2d (torch.Tensor): The input image data, with a shape of (batch_size, C2d, H, W).
            x3d (torch.Tensor): The input 3D data, with a shape of (batch_size, C3d, N).
            id_map_2d (torch.Tensor): The 2D-3D mapping information, with a shape of (batch_size, 3, H, W).
        Return:
            torch.Tensor: The output result after convolution, with a shape of (batch_size, out_channels, N).
        """
        B, L, C2d, H, W = x2d.shape
        B, C3d, N = x3d.shape

        #########################################################
        feat_alloc_3d = []
        num_points_per_batch = []
        for bi in range(B):
            batch_feat_alloc_3d = []

            for li in range(L):

                # 获取当前batch的特征图和id映射
                cur_feature_map = x2d[bi][li]  # [C2d, H, W]
                cur_id_map = id_map_2d[bi][li]  # [3, H, W]

                # 将特征图维度调整为 [H * W, C2d]，方便后续操作
                cur_feature_map = cur_feature_map.permute(1, 2, 0).reshape(-1, C2d)

                # 将id映射展平为一维向量
                cur_id_map_flattened = cur_id_map.permute(1, 2, 0).reshape(-1, 3)

                for subidx in range(3):
                    # 过滤掉无效的点（对应id为 -1的情况）
                    valid_mask = cur_id_map_flattened[:, subidx] >= 0
                    valid_features = cur_feature_map[valid_mask]
                    valid_ids = cur_id_map_flattened[valid_mask, subidx].long()

                    # 统计每个点出现的次数（用于后续平均特征）
                    unique_ids, counts = torch.unique(valid_ids, return_counts=True)
                    num_points_per_batch.append(len(unique_ids))

                    # 构建稀疏矩阵，行索引、列索引和值
                    valid_ids = valid_ids.view(-1)
                    row_indices = torch.arange(len(valid_ids)).to(valid_ids.device)
                    col_indices = valid_ids
                    values = torch.ones_like(valid_ids, dtype=torch.float32)

                    # 构建稀疏累加矩阵（用于累加对应点的特征）
                    sparse_aggregation = torch.sparse_coo_tensor(
                        torch.stack([col_indices, row_indices], dim=0),
                        values,
                        torch.Size([N, len(valid_ids)])
                    ).to(x3d.device)

                    # 进行特征累加
                    sparse_result = torch.sparse.mm(sparse_aggregation, valid_features.float())

                    # 将累加的特征除以每个点出现的次数，得到平均特征
                    coef = torch.ones((N, 1), device=x3d.device).long()
                    coef[unique_ids, 0] = counts
                    sparse_result /= coef

                    # 将当前batch的结果存入总结果张量中
                    batch_feat_alloc_3d.append(sparse_result)

            batch_feat_alloc_3d = torch.max(torch.stack(batch_feat_alloc_3d, dim=0), dim=0)[0]
            feat_alloc_3d.append(batch_feat_alloc_3d)
        feat_alloc_3d = torch.stack(feat_alloc_3d, dim=0)   # [B, N, C2d]
        #########################################################

        # x2d = x2d.permute(0, 2, 3, 1).view(B, H * W, -1)
        x3d = x3d.permute(0, 2, 1)

        x_fusion = torch.cat([feat_alloc_3d, x3d], dim=-1)
        # x_fusion = self.mlp(x_fusion)
        x_fusion = self.attFusion(x_fusion) + x_fusion
        x_fusion = self.fusion(x_fusion)

        # x3d = self.fusion_adapt_3d(torch.cat([x3d, x_fusion], dim=-1)) + x3d
        x3d = torch.cat([x3d, x_fusion], dim=-1)
        # x2d = self.fusion_adapt_2d(torch.cat([x2d, x_fusion], dim=-1)) + x2d
        return x2d, x3d.permute(0, 2, 1)


class CMSegNet(nn.Module):
    def __init__(self, n_labels=16, n_parts=2, **kwargs):
        super(CMSegNet, self).__init__()
        self.n_labels = n_labels
        self.n_parts = n_parts
        self.N = 512

        self.backbone2d = UNet(3, 128)
        self.backbone3d = PointNet2(6, 128)
        self.texture_fusion = TextureFusion()
        self.model_fusion = FusionModel(c2d=128, c3d=128, c_fusion=128)

        self.label_decoder_3d = nn.Sequential(
            nn.Conv1d(128 * 2, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, n_labels + 1, kernel_size=1)
        )

        self.label_decoder_2d = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, n_labels + 1, kernel_size=1)
        )

        self.label_conf_3d = nn.Sequential(
            nn.Conv1d(128 * 2, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, n_labels + 1, kernel_size=1),
            nn.ReLU()
        )

        self.label_decoder_e3d = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, n_labels + 1, kernel_size=1)
        )

        self.ea_2d = Mult_EA(128)
        self.ea_3d = Mult_EA(128)
        self.ca = CrossModalAttention(128, 128)

    def fusion_project_2d(self, x2d, x3d, x3d_xyz, x3d_curvature, id_mask, pose, c, m):
        B, L, C2d, H, W = x2d.shape
        B, C3d, N = x3d.shape
        x2d_feats = self.backbone2d(x2d.view(B * L, C2d, H, W)).view(B, L, -1, H, W)

        x3d_curvature = x3d_curvature.view(B, N)

        # 将3D点云按照曲率排序，取前N个最高的点，获取其在二维图像上的特征，并进行交叉注意力
        SELECT_N = 1024
        top_points = []
        selection = []
        for bi in range(B):
            for li in range(L):
                masked_curvature = x3d_curvature[bi, id_mask[bi, li]]
                med = torch.median(masked_curvature)

                select = torch.argwhere(id_mask[bi, li]).squeeze(-1)[masked_curvature > med]

                fps_indices = furthest_point_sample(x3d_xyz[bi:bi+1, :, select].permute(0, 2, 1).contiguous(), SELECT_N)
                select = select[fps_indices[0]]

                top_points.append(x3d[bi, :, select])
                selection.append(select)
        top_points = torch.stack(top_points).view(B, L, -1, SELECT_N)
        selection = torch.stack(selection)

        x2d_feats_d = torch.clone(x2d_feats).detach()
        top_feats, _, _ = project_points(top_points, x2d_feats_d, None, pose, m, c, fill=0, propagate_features=True)
        enhanced_3d = self.ca(top_points.view(B * L, -1, SELECT_N), top_feats.view(B * L, -1, SELECT_N))
        return x2d_feats, enhanced_3d, selection

    def forward(self, x_2d_list, x_3d, id_maps, pose, c, m, warmup=False):
        assert x_2d_list.shape[1] > 0
        B, L, C2d, H, W = x_2d_list.shape
        B, C3d, N = x_3d.shape

        x3d_xyz = x_3d[:, :3, :]
        x3d_curvature = x_3d[:, -1:, :]
        x_3d = x_3d[:, :-1, :]

        _, x_3d, projected, id_mask = self.texture_fusion(x_2d_list[:, :, :3, :, :], x_3d, id_maps, pose, c, m)

        x_3d = self.backbone3d(x_3d)
        x_2d, enhanced_3d, selection = self.fusion_project_2d(x_2d_list[:, :, :3, :, :], x_3d, x3d_xyz, x3d_curvature, id_mask, pose, c, m)

        x_3d = self.ea_3d(x_3d.permute(0, 2, 1)).permute(0, 2, 1) + x_3d
        student_3d = []
        for bi in range(B):
            for li in range(L):
                student_3d.append(x_3d[bi, :, selection[bi * L + li]])
        student_3d = torch.stack(student_3d)
        if warmup:
            closs = 0
        else:
            closs = consistency_loss(student_3d, enhanced_3d, 0.3)

        x_2d, x_3d = self.model_fusion(x_2d, x_3d, id_maps, pose, c, m)

        conf_3d = self.label_conf_3d(x_3d)

        l2d_logits = self.label_decoder_2d(x_2d.reshape(B * L, -1, H, W)).reshape(B, L, -1, H, W)
        l3d_logits = self.label_decoder_3d(x_3d)

        l3d_logits *= conf_3d

        e3d_logits = self.label_decoder_e3d(enhanced_3d)

        return l2d_logits, l3d_logits, conf_3d, e3d_logits, selection, closs


def get_model(*args, **kwargs) -> CMSegNet:
    return CMSegNet(*args, **kwargs)


def get_dataset(*args, **kwargs) -> Dataset:
    return FusionDataset(*args, use_curvature=True, **kwargs)


def model_fn(model: CMSegNet, batch_data: dict, batch_i: int, epoch: int = -1, warmup: bool = False, **kwargs) -> tuple[tuple, torch.Tensor, tuple]:
    """
    Get model output, loss and accuracy given a batch data.
    :param batch_i:
    :param model:
    :param batch_data:
    :return: (2D output BxC2dxHxW, 3D output BxC3dxN), loss, accuracy.
    """
    points, labels, img, img_mask, id_map, pose = batch_data['points'], batch_data['labels'], batch_data['img'], batch_data['img_mask'], batch_data['id_map'], batch_data['pose']
    cent_dist_3d = batch_data['cent_dist_3d']
    c, m = batch_data['c'], batch_data['m']
    points = points.to('cuda', non_blocking=True).float().permute(0, 2, 1).contiguous()
    img = img.to('cuda', non_blocking=True).permute(0, 1, 4, 2, 3).float()
    id_map = id_map.to('cuda', non_blocking=True).int()
    cent_dist_3d = cent_dist_3d.permute(0, 2, 1).to('cuda', non_blocking=True).float()
    c = c.to('cuda', non_blocking=True).float()
    m = m.to('cuda', non_blocking=True).float()
    pose = pose.to('cuda', non_blocking=True).float()

    x_2d_logits, x_3d_logits, conf_3d, e3d_logits, selection, closs = model(img, points, id_map, pose, c, m, warmup=warmup)

    B, L, C, H, W = x_2d_logits.shape
    x_2d_logits = x_2d_logits.view(B * L, C, H, W)

    x_2d = torch.softmax(x_2d_logits, dim=1)
    x_3d = torch.softmax(x_3d_logits, dim=1)
    e_3d = torch.softmax(e3d_logits, dim=1)

    pred_2d, pred_3d = torch.argmax(x_2d, dim=1), torch.argmax(x_3d, dim=1)
    pred_e3d = torch.argmax(e_3d, dim=1)

    ## Convert labels from FDI to 17 classes
    labels = labels.to('cuda', non_blocking=True).long()
    img_mask = img_mask.to('cuda', non_blocking=True).long()

    img_mask = img_mask.view(B * L, H, W)

    ## Calc losses
    loss_3d = dice_ce_loss_fn(x_3d, F.one_hot(labels, num_classes=x_3d.shape[1]).permute(0, 2, 1))
    if warmup:
        loss_2d = ce_loss_fn(x_2d, F.one_hot(img_mask, num_classes=x_2d.shape[1]).permute(0, 3, 1, 2))
    else:
        loss_2d = ce_loss_fn(x_2d, F.one_hot(img_mask, num_classes=x_2d.shape[1]).permute(0, 3, 1, 2))
    conf_loss_3d = conf_loss_fn(conf_3d, cent_dist_3d)

    ## E3d losses
    labels_e3d = []
    for bi in range(B):
        for li in range(L):
            labels_e = labels[bi, selection[bi * L + li]]
            labels_e3d.append(labels_e)
            pred_3d[bi, selection[bi * L + li]] = pred_e3d[bi * L + li]
    labels_e3d = torch.stack(labels_e3d)
    loss_e3d = dice_ce_loss_fn(e_3d, F.one_hot(labels_e3d, num_classes=x_3d.shape[1]).permute(0, 2, 1))

    loss = loss_2d + loss_3d + conf_loss_3d + loss_e3d + closs

    ## Calc acc
    acc_2d = miou_acc(pred_2d, img_mask)
    acc_3d = miou_acc(pred_3d, labels)
    return (x_2d_logits, x_3d_logits, conf_3d), loss, (acc_2d, acc_3d)
