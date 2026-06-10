import open3d as o3d
import numpy as np
from matplotlib.path import Path
from numba import njit, prange
from scipy.spatial import cKDTree


@njit(cache=True)
def _percentile_sorted(arr_sorted, q):
    """
    arr_sorted: 오름차순 정렬된 1D array
    q: 0.0 ~ 100.0
    """
    n = arr_sorted.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return arr_sorted[0]

    pos = (q / 100.0) * (n - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))

    if lo == hi:
        return arr_sorted[lo]

    w = pos - lo
    return arr_sorted[lo] * (1.0 - w) + arr_sorted[hi] * w


@njit(cache=True)
def _compute_iqr_bounds(z_values, alpha=1.5, beta=1.5):
    """
    IQR bound 계산
    lower = Q1 - alpha * IQR
    upper = Q3 + beta  * IQR
    """
    z_sorted = np.sort(z_values.copy())
    q1 = _percentile_sorted(z_sorted, 25.0)
    q3 = _percentile_sorted(z_sorted, 75.0)
    iqr = q3 - q1

    # IQR이 0에 가까운 경우 너무 빡세게 잘리지 않도록 최소 폭 보정
    if iqr < 1e-6:
        iqr = 1e-6

    lower = q1 - alpha * iqr
    upper = q3 + beta * iqr
    return lower, upper, q1, q3, iqr


@njit(fastmath=True, cache=True)
def solve_polynomial_stable_v2(
    local_pts,
    weights,
    tx,
    ty,
    reg_lambda=1.0,
    alpha=1.5,
    beta=1.5
):
    num_pts = local_pts.shape[0]

    # 점이 너무 적으면 그냥 평균 반환
    if num_pts < 6:
        sum_z = 0.0
        for i in range(num_pts):
            sum_z += local_pts[i, 2]
        return sum_z / max(num_pts, 1)

    # z 추출
    z_vals = np.empty(num_pts, dtype=np.float64)
    for i in range(num_pts):
        z_vals[i] = local_pts[i, 2]

    # --- IQR bound 계산 ---
    lower, upper, q1, q3, iqr = _compute_iqr_bounds(z_vals, alpha, beta)

    # --- inlier들의 평균 z 계산 ---
    sum_z_local = 0.0
    valid_count = 0
    for i in range(num_pts):
        zi = local_pts[i, 2]
        if zi < lower or zi > upper:
            continue
        sum_z_local += zi
        valid_count += 1

    # 전부 제거되면 원본 평균으로 fallback
    if valid_count == 0:
        sum_z_local = 0.0
        for i in range(num_pts):
            sum_z_local += local_pts[i, 2]
        return sum_z_local / num_pts

    mu_z = sum_z_local / valid_count

    # Ma trận 6x6
    A = np.zeros((6, 6), dtype=np.float64)
    B = np.zeros(6, dtype=np.float64)

    # --- IQR inlier만 사용해서 polynomial fitting ---
    for i in range(num_pts):
        zi_raw = local_pts[i, 2]

        # IQR outlier 제거
        if zi_raw < lower or zi_raw > upper:
            continue

        wi = weights[i]

        # 중심 이동
        xi = local_pts[i, 0] - tx
        yi = local_pts[i, 1] - ty

        # residual learning
        zi = zi_raw - mu_z

        f = np.array([1.0, xi, yi, xi * xi, yi * yi, xi * yi], dtype=np.float64)

        for r in range(6):
            for c in range(6):
                A[r, c] += wi * f[r] * f[c]
            B[r] += wi * f[r] * zi

    # Ridge regularization
    for j in range(1, 6):
        A[j, j] += reg_lambda

    A[3, 3] += reg_lambda * 10.0
    A[4, 4] += reg_lambda * 10.0
    A[5, 5] += reg_lambda * 10.0

    try:
        coeffs = np.linalg.solve(A, B)
        return coeffs[0] + mu_z
    except:
        return mu_z


@njit(parallel=True)
def poly_interpolate_batch(
    target_xy,
    source_pcd,
    indices,
    dists,
    smoothing_radius,
    reg_lambda,
    alpha,
    beta
):
    n = target_xy.shape[0]
    z_out = np.empty(n, dtype=np.float64)
    r_sq = smoothing_radius ** 2

    for i in prange(n):
        idx = indices[i]
        d_sq = dists[i] ** 2
        local_weights = np.exp(-d_sq / r_sq)

        z_out[i] = solve_polynomial_stable_v2(
            source_pcd[idx],
            local_weights,
            target_xy[i, 0],
            target_xy[i, 1],
            reg_lambda,
            alpha,
            beta
        )

    return z_out


def run_poly_interpolation(
    source_pcd,
    target_pcd,
    k=500,
    smoothing_radius=4,
    reg_lambda=30,
    alpha=1.5,
    beta=1.5
):
    """
    IQR 기반 local outlier filtering + polynomial ridge regression
    """
    source_pcd = source_pcd.astype(np.float64)
    target_xy = target_pcd[:, :2].astype(np.float64)

    tree = cKDTree(source_pcd[:, :2])
    print("Querying tree...")
    dists, indices = tree.query(target_xy, k=k, workers=-1)

    print("Learning local topography (Polynomial Ridge Regression + IQR filter)...")
    z_final = poly_interpolate_batch(
        target_xy,
        source_pcd,
        indices,
        dists,
        float(smoothing_radius),
        float(reg_lambda),
        float(alpha),
        float(beta)
    )

    return np.column_stack((target_xy, z_final))


def get_filtered_pc_points(all_points, pcd, x_array, y_array, z_min, z_max):
    """
    Lọc các điểm 3D nằm trong Polygon và trả về dưới dạng Open3D object và Numpy array.
    """
    polygon_vertices = np.column_stack((x_array, y_array))
    poly_path = Path(polygon_vertices)

    inside_mask = poly_path.contains_points(all_points[:, :2])

    if z_min is not None and z_max is not None:
        z_mask = (all_points[:, 2] >= z_min) & (all_points[:, 2] <= z_max)
    elif z_min is not None:
        z_mask = all_points[:, 2] >= z_min
    elif z_max is not None:
        z_mask = all_points[:, 2] <= z_max
    else:
        z_mask = np.ones(len(all_points), dtype=bool)

    final_mask = inside_mask & z_mask
    indices = np.where(final_mask)[0]

    inside_pcd = pcd.select_by_index(indices)
    inside_points_numpy = np.asarray(inside_pcd.points)

    return inside_pcd, inside_points_numpy


@njit(parallel=True, fastmath=True)
def is_inside_polygon_numba(points, poly_vertices):
    n = len(points)
    m = len(poly_vertices)
    inside = np.zeros(n, dtype=np.bool_)

    for i in prange(n):
        x, y = points[i, 0], points[i, 1]
        is_in = False
        j = m - 1
        for k in range(m):
            if ((poly_vertices[k, 1] > y) != (poly_vertices[j, 1] > y)) and \
               (x < (poly_vertices[j, 0] - poly_vertices[k, 0]) * (y - poly_vertices[k, 1]) /
                (poly_vertices[j, 1] - poly_vertices[k, 1] + 1e-9) + poly_vertices[k, 0]):
                is_in = not is_in
            j = k
        inside[i] = is_in
    return inside


@njit(parallel=True)
def apply_z_mask_numba(points_z, z_min, z_max):
    n = len(points_z)
    mask = np.ones(n, dtype=np.bool_)
    for i in prange(n):
        if z_min is not None and points_z[i] < z_min:
            mask[i] = False
        elif z_max is not None and points_z[i] > z_max:
            mask[i] = False
    return mask


def get_filtered_pc_points_v4_ultra(all_points, x_array, y_array, z_min, z_max, exclude_points=None):
    poly_vertices = np.column_stack((x_array, y_array)).astype(np.float64)
    inside_mask = is_inside_polygon_numba(all_points[:, :2].astype(np.float64), poly_vertices)

    z_mask = apply_z_mask_numba(all_points[:, 2].astype(np.float64), z_min, z_max)

    candidate_mask = inside_mask & z_mask
    candidate_indices = np.where(candidate_mask)[0]

    if len(candidate_indices) == 0:
        return o3d.geometry.PointCloud(), np.array([])

    final_exclude_mask = np.zeros(len(all_points), dtype=bool)
    if exclude_points is not None and len(exclude_points) > 0:
        search_tree = cKDTree(all_points[candidate_indices, :3])
        to_remove_indices = search_tree.query_ball_point(exclude_points[:, :3], r=0.001)

        for sublist in to_remove_indices:
            if sublist:
                final_exclude_mask[candidate_indices[sublist]] = True

    final_mask = candidate_mask & (~final_exclude_mask)
    final_indices = np.where(final_mask)[0]
    result_numpy = all_points[final_indices]

    out_pcd = o3d.geometry.PointCloud()
    out_pcd.points = o3d.utility.Vector3dVector(result_numpy[:, :3])

    return out_pcd, result_numpy

def get_filtered_pc_points_v5_optimized(all_points, x_array, y_array, z_min, z_max, exclude_points=None):
    poly_vertices = np.column_stack((x_array, y_array)).astype(np.float64)
    inside_mask = is_inside_polygon_numba(all_points[:, :2].astype(np.float64), poly_vertices)

    z_mask = apply_z_mask_numba(all_points[:, 2].astype(np.float64), z_min, z_max)

    candidate_mask = inside_mask & z_mask
    candidate_indices = np.where(candidate_mask)[0]
    if len(candidate_indices) == 0:
        return o3d.geometry.PointCloud(), np.array([])

    final_mask = candidate_mask.copy()

    if exclude_points is not None and len(exclude_points) > 0:
        # Xây dựng cây từ exclude_points (thường tập này nhỏ hơn hoặc cần tra cứu)
        # Hoặc giữ nguyên xây từ candidate_indices tùy theo tập nào nhỏ hơn
        search_tree = cKDTree(exclude_points[:, :3])

        # Thay vì query_ball_point, ta dùng query để tìm điểm gần nhất
        # Nếu khoảng cách < r thì đánh dấu loại bỏ
        distances, _ = search_tree.query(all_points[candidate_indices, :3], k=1, distance_upper_bound=0.001)

        # Những điểm có distance < inf nghĩa là nằm trong bán kính r
        points_to_remove = candidate_indices[distances <= 0.001]
        final_mask[points_to_remove] = False

    final_indices = np.where(final_mask)[0]
    result_numpy = all_points[final_indices]

    out_pcd = o3d.geometry.PointCloud()
    out_pcd.points = o3d.utility.Vector3dVector(result_numpy[:, :3])

    return out_pcd, result_numpy