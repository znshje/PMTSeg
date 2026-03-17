import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from skimage.morphology import binary_erosion


def miou_dice(pred, target, n_classes=1):
    miou, dice = [], []
    pred = torch.from_numpy(pred).int().cuda()
    target = torch.from_numpy(target).int().cuda()
    for cls in range(1, n_classes + 1):
        intersections = torch.sum((pred == cls) * (target == cls))
        unions = torch.sum(pred == cls) + torch.sum(target == cls)
        if unions == 0 or intersections == 0:
            continue
        miou.append((intersections / (unions - intersections)).data.cpu().numpy())
        dice.append((2 * intersections / unions).data.cpu().numpy())
    if len(miou) == 0:
        miou = [1.0]
    if len(dice) == 0:
        dice = [1.0]
    return np.mean(miou), np.mean(dice)


def mean_intersection_over_union_np(pred, target, n_classes=1):
    """
    mIoU evaluation metric

    :param n_classes: Number of classes
    :type n_classes: int
    :param pred: [B, N]
    :type pred: numpy.ndarray
    :param target: [B, N]
    :type target: numpy.ndarray
    :return: mIoU value
    :rtype: float
    """
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    values = []
    for cls in range(1, n_classes + 1):
        intersections = np.sum((pred == cls) * (target == cls))
        unions = np.sum(pred == cls) + np.sum(target == cls) - intersections
        if unions == 0:
            continue
        values.append(intersections / unions)
    if len(values) == 0:
        return 1.0
    return np.mean(values)


def mean_intersection_over_union(pred, target, n_classes=1):
    """
    mIoU evaluation metric

    :param n_classes: Number of classes
    :type n_classes: int
    :param pred: [B, N]
    :type pred: torch.Tensor
    :param target: [B, N]
    :type target: torch.Tensor
    :return: mIoU value
    :rtype: float
    """
    pred = pred.view(-1)
    target = target.view(-1)
    values = []
    for cls in range(1, n_classes + 1):
        intersections = torch.sum((pred == cls) * (target == cls))
        unions = torch.sum(pred == cls) + torch.sum(target == cls) - intersections
        if unions.item() == 0:
            continue
        values.append(intersections.item() / unions.item())
    if len(values) == 0:
        return 1.0
    return np.mean(values)


def dice_similarity_np(pred, target, n_classes=1):
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    values = []
    for cls in range(1, n_classes + 1):
        target_sum = np.sum(target == cls)
        if target_sum < 0:
            continue
        intersections = np.sum((pred == cls) * (target == cls))
        unions = np.sum(pred == cls) + target_sum
        if unions == 0:
            continue
        values.append(2 * intersections / unions)
    if len(values) == 0:
        return 1.0
    return np.mean(values)


def dice_similarity(pred, target, n_classes=1):
    pred = pred.view(-1)
    target = target.view(-1)
    values = []
    for cls in range(1, n_classes + 1):
        target_sum = (target == cls).sum()
        if target_sum < 0:
            continue
        intersections = torch.sum((pred == cls) * (target == cls))
        unions = torch.sum(pred == cls) + torch.sum(target == cls)
        if unions.item() == 0:
            continue
        values.append(2 * intersections.item() / unions.item())
    if len(values) == 0:
        return 1.0
    return torch.mean(torch.stack(values))


def hausdorff_distance(pred, target, spacing, n_classes=1, directed=True, percentile=None):
    def surface_points(ct_label_np):
        return binary_erosion(ct_label_np) ^ ct_label_np

    def get_surface_distance(
            seg_pred: np.ndarray,
            seg_gt: np.ndarray
    ) -> np.ndarray:
        if not np.any(seg_gt):
            dis = np.inf * np.ones_like(seg_gt)
        else:
            if not np.any(seg_pred):
                dis = np.inf * np.ones_like(seg_gt)
                return np.asarray(dis[seg_gt])
            dis = distance_transform_edt(~seg_gt, sampling=np.abs(spacing))

        return np.asarray(dis[seg_pred])

    def compute_distance(edges_pred, edges_gt):
        surface_distance = get_surface_distance(edges_pred, edges_gt)
        if surface_distance.shape == (0,):
            return None
        if not percentile:
            return surface_distance.max()
        if 0 <= percentile <= 100:
            return np.percentile(surface_distance, percentile)

    def compute_distance_per_slice(edges_pred, edges_gt, reduction='mean'):
        slice_distances = []
        for slice_i in range(edges_gt.shape[-1]):
            slice_distances.append(
                compute_distance(edges_pred[..., slice_i:slice_i + 1], edges_gt[..., slice_i:slice_i + 1]))
        slice_distances = np.array([s for s in slice_distances if s is not None])
        slice_distances = slice_distances[slice_distances < np.inf]
        if reduction == 'mean':
            return np.mean(slice_distances)
        elif reduction == 'max':
            return np.max(slice_distances)
        else:
            raise "Unsupported reduction: " + reduction

    values = []
    for cls in range(1, n_classes + 1):
        target_sum = np.sum(target == cls)
        if target_sum < 0:
            continue
        pred_surface = surface_points(pred == cls)
        gt_surface = surface_points(target == cls)

        if not np.any(gt_surface) or not np.any(pred_surface):
            continue

        pred_surface_range = np.argwhere(pred_surface > 0)
        gt_surface_range = np.argwhere(gt_surface > 0)
        pred_surface_range = [np.min(pred_surface_range, 0), np.max(pred_surface_range, 0)]
        gt_surface_range = [np.min(gt_surface_range, 0), np.max(gt_surface_range, 0)]
        surface_range = np.array([
            np.min([pred_surface_range[0], gt_surface_range[0]], 0) - 1,
            np.max([pred_surface_range[1], gt_surface_range[1]], 0) + 1
        ])
        surface_range[surface_range < 0] = 0

        pred_surface = pred_surface[surface_range[0][0]:surface_range[1][0],
                       surface_range[0][1]:surface_range[1][1],
                       surface_range[0][2]:surface_range[1][2]]
        gt_surface = gt_surface[surface_range[0][0]:surface_range[1][0],
                     surface_range[0][1]:surface_range[1][1],
                     surface_range[0][2]:surface_range[1][2]]

        distance_1 = compute_distance_per_slice(pred_surface, gt_surface)
        if not directed:
            distance_2 = compute_distance_per_slice(gt_surface, pred_surface)
            distance_1 = max(distance_1, distance_2)
        values.append(distance_1)

    if len(values) == 0:
        return 100.0
    return np.mean(values)


if __name__ == '__main__':
    a = np.random.randint(0, 2, (40, 40, 40))
    b = np.random.randint(0, 2, (40, 40, 40))
    b[..., :3] = 0
    s = np.array([0.3, 0.3, 0.3])
    hausdorff_distance(a, b, s)
