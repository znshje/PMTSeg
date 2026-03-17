import numpy as np
from scipy.optimize import leastsq, minimize_scalar
from sklearn.decomposition import PCA


def straighten_teeth_curve(points):
    """
    Step 1: 使用PCA主轴对齐质心点
    Step 2: 拟合抛物线
    Step 3: 如果抛物线开口向下，则整体旋转180度
    """

    def fit_parabola(x, y):
        return np.polyfit(x, y, 2)  # ax^2 + bx + c

    def rotate_points(points, angle_rad):
        rot_mat = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad)],
            [np.sin(angle_rad), np.cos(angle_rad)]
        ])
        return points @ rot_mat.T

    # Step 1: PCA对齐
    center = np.mean(points, axis=0)
    centered_points = points - center

    pca = PCA(n_components=2)
    pca.fit(centered_points)
    angle = np.arctan2(pca.components_[0, 1], pca.components_[0, 0])

    aligned_points = rotate_points(centered_points, -angle)

    # Step 2: 拟合抛物线
    x = aligned_points[:, 0]
    y = aligned_points[:, 1]
    coeffs = fit_parabola(x, y)  # a, b, c

    # Step 3: 判断是否开口向上
    if coeffs[0] < 0:
        # 开口向上：再旋转180度
        aligned_points = rotate_points(aligned_points, np.pi)  # 旋转180°
        coeffs = fit_parabola(aligned_points[:, 0], aligned_points[:, 1])

    # 加回中心点
    final_points = aligned_points + center
    return final_points, coeffs


def parameterize_points_on_xy_plane(points, params=None):
    """
    散点投影到平面参数化，拟合抛物线参数

    :param points: [N, 3]
    :type points: np.ndarray
    :return: [N, 2]，平面投影点集; [N] 距离
    :rtype: tuple(np.ndarray, np.ndarray)
    """
    projected_points_2d = points[:, 0:2]

    # 最小二乘法拟合抛物线
    def func(params, x):
        a, b, c = params
        return a * x * x + b * x + c

    def error(params, x, y):
        return func(params, x) - y

    init_params = np.array([-1, 0, 0])
    if params is not None:
        a, b, c = params
    else:
        a, b, c = leastsq(error, init_params, args=(projected_points_2d[:, 0], projected_points_2d[:, 1]))[0]

    def point_on_curve(x, y, l=-1, r=1):
        # 求斜率和切线需要求解三次方程，不利于计算
        # 因此采用微分方法
        splits = 1000
        result_x = l

        min_dist = 10000
        current = l
        while current < r:
            current_y = func((a, b, c), current)
            if min_dist > ((current_y - y) ** 2 + (current - x) ** 2):
                min_dist = (current_y - y) ** 2 + (current - x) ** 2
                result_x = current
            current += (r - l) / splits

        return result_x, min_dist

    results = []
    dists = []
    for point_2d in projected_points_2d:
        point_on_curve_x, min_dist = point_on_curve(point_2d[0], point_2d[1])
        results.append(point_on_curve_x)
        dists.append(min_dist)
    return results, np.array(dists) + points[:, 2] ** 2, (a, b, c)


def parameterize_points_on_xy_plane_v2(points):
    """
    散点投影到平面参数化，拟合抛物线参数

    :param points: [N, 3]
    :type points: np.ndarray
    :return: [N, 2]，平面投影点集; [N] 距离
    :rtype: tuple(np.ndarray, np.ndarray)
    """
    projected_points_2d = points[:, 0:2]

    # 最小二乘法拟合抛物线
    def func(params, x):
        a, b, c = params
        return a * x * x + b * x + c

    # a, b, c = np.polyfit(projected_points_2d[:, 0], projected_points_2d[:, 1], deg=2)
    aligned_points, params = straighten_teeth_curve(projected_points_2d)
    a, b, c = params

    def point_on_curve(x0, y0):
        result = minimize_scalar(lambda x: (x - x0) ** 2 + (func((a, b, c), x) - y0) ** 2,
                                 bounds=(x0 - 10, x0 + 10),
                                 method='bounded')
        x_closet = result.x
        y_closet = func((a, b, c), x_closet)
        return x_closet, y_closet

    results = []
    for point_2d in aligned_points:
        x_closet, y_closet = point_on_curve(point_2d[0], point_2d[1])
        results.append(x_closet)
    return results, (a, b, c), aligned_points

