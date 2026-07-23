"""
CFD 帆船气动性能后处理工具
===========================
读取 StarCCM+ 导出的 CSV 数据，自动生成：
  1. 残差收敛曲线（6 方程，对数坐标）
  2. 升力 / 阻力系数收敛曲线
  3. 升力 + 阻力联合对比图
  4. 升阻比（气动效率）曲线
  5. 收敛段统计摘要

工况：双帆 · 90° 相对风向角
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

# ======================== 全局设置 ========================
# 强制 UTF-8 输出（Windows 终端默认为 GBK）
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

# 使用中文字体（Microsoft YaHei 对符号支持更好，SimHei 做备选）
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["font.weight"] = "normal"    # 避免粗体中文字体缺失警告
matplotlib.rcParams["axes.unicode_minus"] = False  # 使用 ASCII 负号，避免 unicode minus 缺失
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300})

# 路径
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# 收敛段：取最后 N 个迭代步做统计
CONVERGED_TAIL = 1000


# ======================== 数据读取 ========================
def read_starccm_csv(filepath):
    """读取 StarCCM+ 导出的 CSV，自动跳过引号包裹的表头"""
    with open(filepath, "r", encoding="utf-8") as f:
        header_line = f.readline().strip()
    # 去掉表头中的引号
    headers = [h.strip().strip('"') for h in header_line.split(",")]
    # 用 numpy 读取数值数据（跳过第一行表头）
    data = np.loadtxt(filepath, delimiter=",", skiprows=1, encoding="utf-8")
    # 简化列名
    clean_headers = []
    for h in headers:
        # 去掉 StarCCM+ 冗长的 Monitor 后缀
        if "Monitor:" in h:
            h = h.split("Monitor:")[0].strip()
        clean_headers.append(h)
    return data, clean_headers


def load_all_data():
    """加载全部数据"""
    print("=" * 55)
    print("  读取 StarCCM+ 导出数据")
    print("=" * 55)

    # 升力系数
    lift_data, lift_headers = read_starccm_csv(DATA_DIR / "升力系数.csv")
    iter_lift = lift_data[:, 0]
    lift_coef = lift_data[:, 1]
    print(f"  ✓ 升力系数：{len(lift_data)} 步, 列: {lift_headers}")

    # 阻力系数
    drag_data, drag_headers = read_starccm_csv(DATA_DIR / "阻力系数.csv")
    iter_drag = drag_data[:, 0]
    drag_coef = drag_data[:, 1]
    print(f"  ✓ 阻力系数：{len(drag_data)} 步, 列: {drag_headers}")

    # 残差
    res_data, res_headers = read_starccm_csv(DATA_DIR / "residuals.csv")
    iter_res = res_data[:, 0]
    residuals = res_data[:, 1:]  # 6 列残差
    print(f"  ✓ 残差数据：{len(res_data)} 步, 方程: {res_headers[1:]}")
    print()

    return {
        "lift": (iter_lift, lift_coef, lift_headers),
        "drag": (iter_drag, drag_coef, drag_headers),
        "residuals": (iter_res, residuals, res_headers),
    }


# ======================== 辅助函数 ========================
def moving_average(x, y, window=50):
    """滑动平均，返回对齐后的 (x_smooth, y_smooth)"""
    if window < 2:
        return x, y
    kernel = np.ones(window) / window
    y_smooth = np.convolve(y, kernel, mode="valid")
    # 对齐 x 轴：取窗口中心位置
    offset = window // 2
    x_smooth = x[offset:offset + len(y_smooth)]
    return x_smooth, y_smooth


def converged_stats(data, tail=CONVERGED_TAIL):
    """计算收敛段（最后 tail 步）的统计量"""
    chunk = data[-tail:]
    return {
        "mean": np.mean(chunk),
        "std": np.std(chunk),
        "min": np.min(chunk),
        "max": np.max(chunk),
        "oscillation": np.std(chunk) / abs(np.mean(chunk)) * 100 if np.mean(chunk) != 0 else 0,
    }


# ======================== 绘图函数 ========================
def plot_residuals(iter_res, residuals, res_headers):
    """图 1：残差收敛曲线（对数坐标）"""
    print("  绘制 图1: 残差收敛曲线 ...")

    labels = res_headers[1:]  # 跳过 "迭代"
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, (label, c) in enumerate(zip(labels, colors)):
        ax.semilogy(iter_res, residuals[:, i], color=c, lw=0.6, alpha=0.85, label=label)

    ax.set_xlabel("迭代步数", fontsize=12)
    ax.set_ylabel("残差（对数坐标）", fontsize=12)
    ax.set_title("残差收敛曲线 — 双帆 · 90° 相对风向角", fontsize=14)
    ax.legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.8)
    ax.grid(True, alpha=0.25, which="both")
    ax.set_xlim(left=0)

    # 标注收敛区域
    ax.axvspan(iter_res[-CONVERGED_TAIL], iter_res[-1], alpha=0.06, color="green")
    ax.text(iter_res[-CONVERGED_TAIL], ax.get_ylim()[0] * 2,
            "  收敛段", fontsize=9, color="green", va="bottom")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_residual_convergence.png", dpi=300)
    plt.close(fig)
    print("     → 已保存: output/01_residual_convergence.png")


def plot_lift_convergence(iter_lift, lift_coef):
    """图 2：升力系数收敛曲线"""
    print("  绘制 图2: 升力系数收敛曲线 ...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # 左图：全范围
    ax = axes[0]
    ax.plot(iter_lift, lift_coef, lw=0.5, color="#2962FF", alpha=0.7)
    xs, ys = moving_average(iter_lift, lift_coef, 100)
    ax.plot(xs, ys, lw=1.8, color="#FF6D00", label="滑动平均 (窗口=100)")
    ax.set_xlabel("迭代步数", fontsize=11)
    ax.set_ylabel("升力系数 CL", fontsize=11)
    ax.set_title("升力系数收敛 — 全范围", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    # 右图：放大收敛段
    ax = axes[1]
    tail = -CONVERGED_TAIL
    ax.plot(iter_lift[tail:], lift_coef[tail:], lw=0.6, color="#2962FF", alpha=0.8)
    ax.axhline(y=np.mean(lift_coef[tail:]), color="#FF6D00", lw=1.5, ls="--",
               label=f"均值 = {np.mean(lift_coef[tail:]):.4f}")
    ax.set_xlabel("迭代步数", fontsize=11)
    ax.set_title(f"收敛段放大（最后 {CONVERGED_TAIL} 步）", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_lift_convergence.png", dpi=300)
    plt.close(fig)
    print("     → 已保存: output/02_lift_convergence.png")


def plot_drag_convergence(iter_drag, drag_coef):
    """图 3：阻力系数收敛曲线"""
    print("  绘制 图3: 阻力系数收敛曲线 ...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(iter_drag, drag_coef, lw=0.5, color="#C62828", alpha=0.7)
    xs, ys = moving_average(iter_drag, drag_coef, 100)
    ax.plot(xs, ys, lw=1.8, color="#FF6D00", label="滑动平均 (窗口=100)")
    ax.set_xlabel("迭代步数", fontsize=11)
    ax.set_ylabel("阻力系数 CD", fontsize=11)
    ax.set_title("阻力系数收敛 — 全范围", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    tail = -CONVERGED_TAIL
    ax.plot(iter_drag[tail:], drag_coef[tail:], lw=0.6, color="#C62828", alpha=0.8)
    ax.axhline(y=np.mean(drag_coef[tail:]), color="#FF6D00", lw=1.5, ls="--",
               label=f"均值 = {np.mean(drag_coef[tail:]):.4f}")
    ax.set_xlabel("迭代步数", fontsize=11)
    ax.set_title(f"收敛段放大（最后 {CONVERGED_TAIL} 步）", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_drag_convergence.png", dpi=300)
    plt.close(fig)
    print("     → 已保存: output/03_drag_convergence.png")


def plot_lift_drag_combined(iter_lift, lift_coef, iter_drag, drag_coef):
    """图 4：升力 + 阻力联合对比"""
    print("  绘制 图4: 升力+阻力联合对比 ...")

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # 左轴：升力
    color_l = "#2962FF"
    xs_l, ys_l = moving_average(iter_lift, lift_coef, 80)
    ax1.plot(xs_l, ys_l, color=color_l, lw=1.5, label="升力系数 CL（平滑）")
    ax1.set_xlabel("迭代步数", fontsize=12)
    ax1.set_ylabel("升力系数 CL", fontsize=12, color=color_l)
    ax1.tick_params(axis="y", labelcolor=color_l)

    # 右轴：阻力
    color_d = "#C62828"
    ax2 = ax1.twinx()
    xs_d, ys_d = moving_average(iter_drag, drag_coef, 80)
    ax2.plot(xs_d, ys_d, color=color_d, lw=1.5, label="阻力系数 CD（平滑）")
    ax2.set_ylabel("阻力系数 CD", fontsize=12, color=color_d)
    ax2.tick_params(axis="y", labelcolor=color_d)

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=10)

    ax1.set_title("升力 / 阻力系数联合对比 — 双帆 · 90° 相对风向角", fontsize=14)
    ax1.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_lift_drag_combined.png", dpi=300)
    plt.close(fig)
    print("     → 已保存: output/04_lift_drag_combined.png")


def plot_ld_ratio(iter_lift, lift_coef, drag_coef):
    """图 5：升阻比（气动效率）"""
    print("  绘制 图5: 升阻比曲线 ...")

    # 避免除零：过滤掉阻力接近零的值
    ratio = np.where(np.abs(drag_coef) > 0.001, lift_coef / drag_coef, np.nan)
    valid = ~np.isnan(ratio)

    # 对有效数据做滑动平均（保持与原始数组相同的索引）
    ratio_smooth = np.full_like(ratio, np.nan)
    window = 100
    kernel = np.ones(window) / window
    valid_vals = ratio[valid]
    if len(valid_vals) > window:
        smooth_vals = np.convolve(valid_vals, kernel, mode="valid")
        # 找到有效值的索引，对齐平滑结果
        valid_idx = np.where(valid)[0]
        offset = window // 2
        start_idx = valid_idx[offset]
        end_idx = valid_idx[offset + len(smooth_vals) - 1]
        # 重建：对平滑值的每个位置，放到最近的 valid 索引上
        smooth_idx = valid_idx[offset:offset + len(smooth_vals)]
        ratio_smooth[smooth_idx] = smooth_vals

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(iter_lift[valid], ratio[valid], lw=0.4, color="#7B1FA2", alpha=0.6)
    smooth_valid = ~np.isnan(ratio_smooth)
    ax.plot(iter_lift[smooth_valid], ratio_smooth[smooth_valid],
            lw=1.8, color="#FF6D00", label="滑动平均 (窗口=100)")
    ax.set_xlabel("迭代步数", fontsize=11)
    ax.set_ylabel("升阻比 CL/CD", fontsize=11)
    ax.set_title("升阻比（气动效率）— 全范围", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    tail_l = iter_lift[-CONVERGED_TAIL:]
    tail_r = ratio[-CONVERGED_TAIL:]
    valid_tail = ~np.isnan(tail_r)
    ax.plot(tail_l[valid_tail], tail_r[valid_tail], lw=0.6, color="#7B1FA2", alpha=0.8)
    mean_r = np.nanmean(tail_r)
    ax.axhline(y=mean_r, color="#FF6D00", lw=1.5, ls="--",
               label=f"均值 = {mean_r:.2f}")
    ax.set_xlabel("迭代步数", fontsize=11)
    ax.set_title(f"升阻比收敛段放大（最后 {CONVERGED_TAIL} 步）", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_lift_drag_ratio.png", dpi=300)
    plt.close(fig)
    print("     → 已保存: output/05_lift_drag_ratio.png")


# ======================== 统计摘要 ========================
def print_summary(data_dict):
    """打印收敛段统计摘要"""
    iter_lift, lift_coef, _ = data_dict["lift"]
    _, drag_coef, _ = data_dict["drag"]
    _, residuals, res_headers = data_dict["residuals"]

    lift_stats = converged_stats(lift_coef)
    drag_stats = converged_stats(drag_coef)
    ratio = np.where(np.abs(drag_coef) > 0.001, lift_coef / drag_coef, np.nan)
    ratio_stats = converged_stats(ratio[~np.isnan(ratio)])

    print("=" * 55)
    print(f"  收敛段统计摘要（最后 {CONVERGED_TAIL} 步）")
    print("=" * 55)
    print(f"  {'指标':<24} {'均值':>10} {'标准差':>10} {'波动%':>8}")
    print("-" * 55)
    print(f"  {'升力系数 CL':<24} {lift_stats['mean']:>10.4f} {lift_stats['std']:>10.4f} {lift_stats['oscillation']:>7.2f}%")
    print(f"  {'阻力系数 CD':<24} {drag_stats['mean']:>10.4f} {drag_stats['std']:>10.4f} {drag_stats['oscillation']:>7.2f}%")
    print(f"  {'升阻比 CL/CD':<24} {ratio_stats['mean']:>10.2f} {ratio_stats['std']:>10.2f} {ratio_stats['oscillation']:>7.2f}%")
    print("-" * 55)
    print(f"  {'残差方程':<24} {'最终值':>10} {'对数':>10}")
    print("-" * 55)
    for i, name in enumerate(res_headers[1:]):
        final_val = residuals[-1, i]
        log_val = np.log10(final_val) if final_val > 0 else float("-inf")
        print(f"  {name:<24} {final_val:>10.2e} {log_val:>10.2f}")
    print("=" * 55)
    print()


# ======================== 主流程 ========================
def main():
    """运行全部后处理分析"""
    print()
    print("╔" + "═" * 53 + "╗")
    print("║  CFD 帆船气动性能后处理工具                ║")
    print("║  工况：双帆 · 90° 相对风向角               ║")
    print("╚" + "═" * 53 + "╝")
    print()

    # 1. 加载数据
    data = load_all_data()

    # 2. 打印统计摘要
    print_summary(data)

    # 3. 逐张出图
    print("=" * 55)
    print("  生成分析图表")
    print("=" * 55)

    iter_res, residuals, res_headers = data["residuals"]
    iter_lift, lift_coef, _ = data["lift"]
    iter_drag, drag_coef, _ = data["drag"]

    plot_residuals(iter_res, residuals, res_headers)
    plot_lift_convergence(iter_lift, lift_coef)
    plot_drag_convergence(iter_drag, drag_coef)
    plot_lift_drag_combined(iter_lift, lift_coef, iter_drag, drag_coef)
    plot_ld_ratio(iter_lift, lift_coef, drag_coef)

    # 4. 完成
    print()
    print("=" * 55)
    print("  ✅ 全部完成！图表已保存至 output/ 目录")
    print("=" * 55)
    for p in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"    📊 {p.name}")
    print()


if __name__ == "__main__":
    main()
