import os
import glob
import csv

import matplotlib.pyplot as plt


def read_csv_xy(csv_path):
	"""读取单个 CSV，返回 (xs, ys)，第一列为 x，最后一列为 y。"""
	xs = []
	ys = []

	with open(csv_path, "r", encoding="utf-8-sig") as f:
		reader = csv.reader(f)
		# 跳过表头
		_ = next(reader, None)
		for row in reader:
			if not row:
				continue
			try:
				x_val = float(row[0])
				y_val = float(row[-1])
			except ValueError:
				# 遇到非数字行直接跳过
				continue
			xs.append(x_val)
			ys.append(y_val)

	# 按 x 升序排序，避免乱序
	if xs:
		pairs = sorted(zip(xs, ys), key=lambda t: t[0])
		xs, ys = zip(*pairs)
		return list(xs), list(ys)
	return [], []


def plot_all_curves():
	"""遍历当前目录下各 *m/Out/Csv 的 CSV 文件，
	使用第一列为 x 轴，最后一列为 y 轴绘制多条曲线。"""
	root_dir = os.path.dirname(__file__)
	pattern = os.path.join(root_dir, "*m", "Out", "Csv", "*.csv")
	csv_paths = sorted(glob.glob(pattern))

	if not csv_paths:
		print("未在各 *m/Out/Csv 目录下找到任何 CSV 文件。")
		return

	plt.figure(figsize=(8, 4))
	has_any_curve = False

	for csv_path in csv_paths:
		xs, ys = read_csv_xy(csv_path)
		if not xs:
			continue

		# m 目录名作为图例标签，例如 1.6m
		# 路径结构为 .../<m>/Out/Csv/xxx.csv，这里取上上上级目录名
		folder_label = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(csv_path))))
		plt.plot(xs, ys, marker="o", label=folder_label)
		has_any_curve = True

	if not has_any_curve:
		print("CSV 文件中未解析到有效 x/y 数据，未绘制曲线。")
		plt.close()
		return

	plt.xlabel("X (first column)")
	plt.ylabel("Y (last column)")
	plt.title("Curves from CSVs in each folder")
	plt.grid(True, linestyle="--", alpha=0.5)
	plt.legend()
	plt.tight_layout()

	# 将汇总图保存在当前目录
	out_path = os.path.join(root_dir, "all_csv_curves.png")
	plt.savefig(out_path, dpi=150)
	plt.show()
	plt.close()
	print(f"汇总曲线图已保存为: {out_path}")


if __name__ == "__main__":
	plot_all_curves()

