import os
import glob
import csv
import re
from typing import Optional, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt


def find_center_contour(contours, image_shape) -> Optional[np.ndarray]:
	"""在所有轮廓中选择距离图像中心最近的那个，认为是“中间圆”。"""
	if not contours:
		return None

	h, w = image_shape[:2]
	img_cx, img_cy = w / 2.0, h / 2.0

	best_contour = None
	best_dist = float("inf")

	for cnt in contours:
		area = cv2.contourArea(cnt)
		if area < 100:  # 忽略太小的噪声轮廓
			continue

		m = cv2.moments(cnt)
		if m["m00"] == 0:
			continue

		cx = m["m10"] / m["m00"]
		cy = m["m01"] / m["m00"]

		dist_to_center = np.hypot(cx - img_cx, cy - img_cy)
		if dist_to_center < best_dist:
			best_dist = dist_to_center
			best_contour = cnt

	return best_contour


def measure_radius(contour: np.ndarray) -> Tuple[float, float]:
	"""根据轮廓点到其几何中心的距离，计算最大外径和最小外径的一半(半径)。"""
	# 优先使用拟合椭圆得到长短轴，更稳定地反映纵横比
	# OpenCV 的 fitEllipse 返回中心、(轴长1, 轴长2)、角度
	if len(contour) >= 5:
		ellipse = cv2.fitEllipse(contour)
		(_, _), (axis1, axis2), _ = ellipse
		# 轴长是直径，转换为半径并区分长短轴
		r_max = max(axis1, axis2) / 2.0
		r_min = min(axis1, axis2) / 2.0
		return float(r_min), float(r_max)

	# 点数太少时退回到几何中心+最远/最近点的方法
	m = cv2.moments(contour)
	cx = m["m10"] / m["m00"]
	cy = m["m01"] / m["m00"]

	points = contour.reshape(-1, 2).astype(np.float32)
	dx = points[:, 0] - cx
	dy = points[:, 1] - cy
	dists = np.hypot(dx, dy)

	r_min = float(np.min(dists))
	r_max = float(np.max(dists))
	return r_min, r_max


def extract_number_from_name(filename: str) -> Optional[float]:
	"""从文件名中提取数字部分，例如 movew_21.800ms.jpg -> 21.800。

	优先匹配下划线与 ms 之间的数字，否则退而求其次匹配第一个浮点数/整数。
	"""
	name, _ = os.path.splitext(os.path.basename(filename))

	# 优先匹配形如 *_21.800ms 的模式
	match = re.search(r"_(\d+(?:\.\d+)?)ms", name, re.IGNORECASE)
	if match:
		try:
			return float(match.group(1))
		except ValueError:
			pass

	# 否则匹配名字中的第一个数字（含小数）
	match = re.search(r"\d+(?:\.\d+)?", name)
	if match:
		try:
			return float(match.group(0))
		except ValueError:
			return None

	return None




def analyze_image(path: str, output_dir: str):
	img = cv2.imread(path)
	if img is None:
		print(f"无法读取图片: {path}")
		return None

	gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	# 轻微平滑去噪
	gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

	# 使用 Canny 边缘检测
	edges = cv2.Canny(gray_blur, 50, 150)

	# 查找轮廓
	contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    
	center_contour = find_center_contour(contours, img.shape)
	if center_contour is None:
		print(f"图片中未找到合适的中间圆轮廓: {path}")
		return None

	r_min, r_max = measure_radius(center_contour)

	if r_max == 0:
		print(f"轮廓半径为 0，无法计算椭圆度: {path}")
		return None

	# 椭圆度定义为非负：采用对称形式 e = 2(a - b) / (a + b)，其中 a >= b
	a = max(r_max, r_min)
	b = min(r_max, r_min)
	ellipticity = 2 * (a - b) / (a + b)

	# 在原图上绘制轮廓并保存
	vis = img.copy()
	cv2.drawContours(vis, [center_contour], -1, (0, 0, 255), 2)

	# 输出文件名：原文件名 + "_contour" 后缀
	base_name = os.path.basename(path)
	name, ext = os.path.splitext(base_name)
	out_path = os.path.join(output_dir, f"{name}_contour{ext}")
	cv2.imwrite(out_path, vis)

	# 返回给主函数用于写 CSV 和画曲线：图片名、最大/最小直径(像素)、椭圆度
	# 此处直径仍然是像素单位，在 main 中再根据第一张图的实际尺寸(462.6mm)换算为 mm
	d_min_px = 2.0 * r_min
	d_max_px = 2.0 * r_max

	print(f"图片: {path}")
	print(f"  最小外径(像素) ≈ {d_min_px:.3f}")
	print(f"  最大外径(像素) ≈ {d_max_px:.3f}")
	print(f"  椭圆度 e ≈ {ellipticity:.5f}\n")

	return name + ext, d_max_px, d_min_px, ellipticity


def main():
	root_dir = os.path.dirname(__file__)
	base_dir = os.path.join(root_dir, "1.2m")
	img_dir = os.path.join(base_dir, "Data")
	out_contour_dir = os.path.join(base_dir, "Out", "Contour")
	out_csv_dir = os.path.join(base_dir, "Out", "Csv")
	out_img_dir = os.path.join(base_dir, "Out", "Img")

	os.makedirs(out_contour_dir, exist_ok=True)
	os.makedirs(out_csv_dir, exist_ok=True)
	os.makedirs(out_img_dir, exist_ok=True)

	csv_path = os.path.join(out_csv_dir, "results.csv")

	patterns = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"]
	image_paths = []
	for p in patterns:
		image_paths.extend(glob.glob(os.path.join(img_dir, p)))

	if not image_paths:
		print(f"在文件夹 Img 中没有找到图片文件: {img_dir}")
		return

	# 按文件名中的数字从小到大排序读取，例如 movew_21.800ms.jpg -> 21.800
	image_infos = []
	for path in image_paths:
		num = extract_number_from_name(path)
		# 解析不到数字的放在最后，并按文件名二级排序
		key_num = num if num is not None else float("inf")
		image_infos.append((key_num, os.path.basename(path), path))

	image_infos.sort(key=lambda x: (x[0], x[1]))

	results = []
	for _, _, path in image_infos:
		res = analyze_image(path, out_contour_dir)
		if res is not None:
			results.append(res)

	if not results:
		print("没有成功得到任何图片的椭圆度结果，未生成 CSV 和曲线图。")
		return

	# 以第一张图为基准：规定其长直径和短直径均为 462.6，椭圆度为 0
	first_name, first_d_max_px, first_d_min_px, _ = results[0]
	print(f"基准图：{first_name}")
	pixel_ratio = first_d_max_px / first_d_min_px if first_d_min_px != 0 else 1.0
	print(f"第一张图像素下长直径 = {first_d_max_px:.3f}, 短直径 = {first_d_min_px:.3f}")
	print(f"由此得到的长:宽像素直径比 ≈ {pixel_ratio:.6f} (长/短)")
	print(f"对应的像素宽:高比例 ≈ {1.0/pixel_ratio:.6f} (短/长)\\n")

	# 对每张图做归一化：
	#  长直径_mm = 462.6 * (当前图长直径_px / 基准图长直径_px)
	#  短直径_mm = 462.6 * (当前图短直径_px / 基准图短直径_px)
	#  椭圆度基于归一化后的长/短直径重新计算，保证非负且基准图椭圆度为 0
	norm_data = []  # (name, long_mm, short_mm, e_norm)
	for name, d_max_px, d_min_px, e_raw in results:
		long_mm = 462.6 * (d_max_px / first_d_max_px)
		short_mm = 462.6 * (d_min_px / first_d_min_px)
		# 椭圆度非负：重新排序，保证 a >= b
		a_len = max(long_mm, short_mm)
		b_len = min(long_mm, short_mm)
		e_norm = 2 * (a_len - b_len) / (a_len + b_len)
		norm_data.append((name, long_mm, short_mm, e_norm))

	# 写入 CSV 文件：文件名中的数字、图片名称、归一化后的最大/最小直径(mm)、归一化椭圆度
	with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
		writer = csv.writer(f)
		writer.writerow(["name_number", "image_name", "max_diameter_mm", "min_diameter_mm", "ellipticity"])
		for name, max_mm, min_mm, e_norm in norm_data:
			x_val = extract_number_from_name(name)
			writer.writerow([
				f"{x_val:.6f}" if x_val is not None else "",
				name,
				f"{max_mm:.6f}",
				f"{min_mm:.6f}",
				f"{e_norm:.6f}",
			])

	print(f"结果已写入 CSV: {csv_path}")

	# 绘制椭圆度随文件名数字变化的曲线图（使用归一化后的椭圆度）
	x_values = []
	ellipticities = []
	for name, _, _, e_norm in norm_data:
		x_val = extract_number_from_name(name)
		if x_val is not None:
			x_values.append(x_val)
			ellipticities.append(e_norm)

	# 如果无法从任何文件名中解析数字，则退回用序号画图
	if not x_values:
		x_values = list(range(1, len(norm_data) + 1))
		ellipticities = [item[3] for item in norm_data]
		x_label = "Image Index"
	else:
		x_label = "Image Name Number"

	plt.figure(figsize=(8, 4))
	plt.plot(x_values, ellipticities, marker="o")
	plt.xlabel(x_label)
	plt.ylabel("Ellipticity")
	plt.title("Ellipticity Variation Across Image Sequence")
	plt.grid(True, linestyle="--", alpha=0.5)
	plt.tight_layout()

	curve_path = os.path.join(out_img_dir, "ellipticity_curve.png")
	plt.savefig(curve_path, dpi=150)
	plt.show()
	plt.close()

	print(f"椭圆度变化曲线图已保存为: {curve_path}")


if __name__ == "__main__":
	main()

