import open3d as o3d
import numpy as np
from matplotlib.path import Path
from numba import njit, prange
from scipy.spatial import cKDTree

@njit(fastmath=True, cache=True)
def solve_polynomial_stable_v2(local_pts, weights, tx, ty, reg_lambda=1.0):
    num_pts = local_pts.shape[0]

    # Ma trận 6x6
    A = np.zeros((6, 6), dtype=np.float64)
    B = np.zeros(6, dtype=np.float64)

    # TÌM TRUNG BÌNH Z CỦA CỤM ĐIỂM (Để học phần dư - Residual Learning)
    # Điều này giúp mô hình tập trung vào độ dốc thay vì độ cao tuyệt đối
    sum_z_local = 0.0
    for i in range(num_pts):
        sum_z_local += local_pts[i, 2]
    mu_z = sum_z_local / num_pts

    # 2. Bước SOR cục bộ: Tính phương sai (variance) để tìm sigma
    sq_diff_sum = 0.0
    for i in range(num_pts):
        sq_diff_sum += (local_pts[i, 2] - mu_z) ** 2
    sigma = np.sqrt(sq_diff_sum / num_pts)
    # Ngưỡng lọc (ví dụ 2 lần sigma)
    threshold = 2.0 * sigma

    for i in range(num_pts):
        zi_raw = local_pts[i, 2]
        # Kiểm tra điều kiện SOR
        if abs(zi_raw - mu_z) > threshold:
            continue  # Bỏ qua điểm nhiễu này
        wi = weights[i]
        # QUAN TRỌNG: Dịch tâm x, y về 0 để giá trị luôn nhỏ
        xi = local_pts[i, 0] - tx
        yi = local_pts[i, 1] - ty
        # Học sự sai lệch so với trung bình cục bộ
        zi = zi_raw - mu_z

        f = np.array([1.0, xi, yi, xi * xi, yi * yi, xi * yi])

        for r in range(6):
            for c in range(6):
                A[r, c] += wi * f[r] * f[c]
            B[r] += wi * f[r] * zi

    # Tăng Ridge Regularization cho các bậc cao (x^2, y^2, xy)
    # Điều này ngăn chặn việc vùng 2 bị "vểnh" lên
    for j in range(1, 6):  # Bỏ qua tham số chặn a0
        A[j, j] += reg_lambda
        # Riêng các bậc 2 (x^2, y^2, xy) cần phạt nặng hơn để tránh vểnh
    A[3, 3] += reg_lambda * 10
    A[4, 4] += reg_lambda * 10
    A[5, 5] += reg_lambda * 10

    try:
        coeffs = np.linalg.solve(A, B)
        # Kết quả = Giá trị dự đoán tại tâm + Trung bình cục bộ
        return coeffs[0] + mu_z
    except:
        return mu_z
@njit(parallel=True)
def poly_interpolate_batch(target_xy, source_pcd, indices, dists, smoothing_radius, reg_lambda):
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
            reg_lambda
        )
    return z_out
def run_poly_interpolation(source_pcd, target_pcd, k=500, smoothing_radius=4, reg_lambda=30):
    """
    Hàm thực thi chính: Học địa hình đa thức bậc 2.
    """
    source_pcd = source_pcd.astype(np.float64)
    target_xy = target_pcd[:, :2].astype(np.float64)

    # Query cây tìm lân cận (Dùng workers=-1 để dùng hết CPU cho bước này)
    tree = cKDTree(source_pcd[:, :2])
    print("Querying tree...")
    dists, indices = tree.query(target_xy, k=k, workers=-1)

    print("Learning local topography (Polynomial Ridge Regression)...")
    z_final = poly_interpolate_batch(
        target_xy, source_pcd, indices, dists,
        float(smoothing_radius), float(reg_lambda)
    )
    return np.column_stack((target_xy, z_final))

def get_filtered_pc_points(all_points, pcd, x_array, y_array, z_min, z_max):
    """
    Lọc các điểm 3D nằm trong Polygon và trả về dưới dạng Open3D object và Numpy array.
    """
    # 1. Đọc file PCD
    # pcd = o3d.io.read_point_cloud(pcd_path)
    # all_points = np.asarray(pcd.points)

    # 2. Xử lý Input Polygon (Gộp x_array và y_array)
    # x_array: np.array([x1, x2, ...]), y_array: np.array([y1, y2, ...])
    polygon_vertices = np.column_stack((x_array, y_array))
    poly_path = Path(polygon_vertices)

    # 3. Tạo mặt nạ lọc (Mask) dựa trên hình chiếu XY
    # Kiểm tra xem tọa độ (x, y) của từng điểm có nằm trong polygon không
    inside_mask = poly_path.contains_points(all_points[:, :2])

    # 4. Tạo mặt nạ lọc theo độ cao Z
    # Nếu không truyền z_min/z_max, mặc định sẽ lấy hết (True)
    if z_min is not None and z_max is not None:
        z_mask = (all_points[:, 2] >= z_min) & (all_points[:, 2] <= z_max)
    elif z_min is not None:
        z_mask = all_points[:, 2] >= z_min
    elif z_max is not None:
        z_mask = all_points[:, 2] <= z_max
    else:
        z_mask = np.ones(len(all_points), dtype=bool)

    final_mask = inside_mask & z_mask
    # 4. Lấy các chỉ số (indices) của các điểm thỏa mãn
    indices = np.where(final_mask)[0]

    # 5. Trích xuất Point Cloud mới (chỉ chứa các điểm bên trong)
    inside_pcd = pcd.select_by_index(indices)

    # 6. Lấy tọa độ 3D dưới dạng Numpy array (N, 3)
    inside_points_numpy = np.asarray(inside_pcd.points)

    # --- Phần Highlight để kiểm tra thị giác ---
    # Tô màu đỏ cho các điểm được chọn, màu xám cho các điểm còn lại
    # pcd.paint_uniform_color([0.7, 0.7, 0.7])  # Màu xám nền
    # colors = np.asarray(pcd.colors)
    # colors[inside_mask] = [1, 0, 0]  # Màu đỏ nổi bật
    # pcd.colors = o3d.utility.Vector3dVector(colors)
    #
    # o3d.visualization.draw_geometries([pcd], window_name="Highlight Result")

    return inside_pcd, inside_points_numpy


@njit(parallel=True, fastmath=True)
def is_inside_polygon_numba(points, poly_vertices):
    """
    Thuật toán Ray Casting kiểm tra điểm trong đa giác - Tối ưu bằng Numba
    """
    n = len(points)
    m = len(poly_vertices)
    inside = np.zeros(n, dtype=np.bool_)

    for i in prange(n):
        x, y = points[i, 0], points[i, 1]
        is_in = False
        j = m - 1
        for k in range(m):
            if ((poly_vertices[k, 1] > y) != (poly_vertices[j, 1] > y)) and \
                    (x < (poly_vertices[j, 0] - poly_vertices[k, 0]) * (y - poly_vertices[k, 1]) / \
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
    # 1. Lọc Polygon bằng Numba (Cực nhanh)
    poly_vertices = np.column_stack((x_array, y_array)).astype(np.float64)
    inside_mask = is_inside_polygon_numba(all_points[:, :2].astype(np.float64), poly_vertices)

    # 2. Lọc Z bằng Numba
    z_mask = apply_z_mask_numba(all_points[:, 2].astype(np.float64), z_min, z_max)

    # Kết hợp sơ bộ để giảm vùng tìm kiếm cho KDTree
    candidate_mask = inside_mask & z_mask
    candidate_indices = np.where(candidate_mask)[0]

    if len(candidate_indices) == 0:
        return o3d.geometry.PointCloud(), np.array([])

    # 3. Lọc Loại trừ bằng KDTree Batch (Chỉ tìm trên các điểm tiềm năng)
    final_exclude_mask = np.zeros(len(all_points), dtype=bool)
    if exclude_points is not None and len(exclude_points) > 0:
        # Build cây chỉ với những điểm đã lọt qua vòng 1 & 2
        search_tree = cKDTree(all_points[candidate_indices, :3])
        # Tìm hàng loạt các điểm cần loại bỏ
        to_remove_indices = search_tree.query_ball_point(exclude_points[:, :3], r=0.001)

        # Flatten kết quả tìm kiếm
        for sublist in to_remove_indices:
            if sublist:
                final_exclude_mask[candidate_indices[sublist]] = True

    # 4. Tổng hợp Mask cuối cùng
    final_mask = candidate_mask & (~final_exclude_mask)
    final_indices = np.where(final_mask)[0]

    result_numpy = all_points[final_indices]

    # Tạo PCD nhanh
    out_pcd = o3d.geometry.PointCloud()
    out_pcd.points = o3d.utility.Vector3dVector(result_numpy[:, :3])

    return out_pcd, result_numpy

