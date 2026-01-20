import os
import csv
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap

# 设置字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 实验配置 (从低到高: 0.6 -> 0.95)
success_rates = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
alphas = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 35, 40, 45, 50]

# 读取数据
results = {}
for sr in success_rates:
    results[sr] = {}
    for alpha in alphas:
        dir_name = f"log_frozenlake_gpt-4o_vanilla_True_True_successRate{sr}_alpha{alpha}"
        csv_path = f"{dir_name}/log/explorer_summary.csv"
        
        success = 0
        total = 0
        
        if os.path.exists(csv_path):
            with open(csv_path, 'r') as f:
                reader = csv.reader(f)
                next(reader)
                for row in reader:
                    if len(row) >= 7:
                        try:
                            score = float(row[6])
                            total += 1
                            if score > 0:
                                success += 1
                        except:
                            pass
        
        rate = (success / total * 100) if total > 0 else 0
        results[sr][alpha] = rate

# 创建3D波浪图
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# 颜色方案 - 反转后的顺序 (红-橙-黄-绿-青-蓝-紫)
colors = ['#e74c3c', '#e67e22', '#f1c40f', '#27ae60', '#2ecc71', '#3498db', '#4A7BA7', '#6B3FA0']

# 创建平滑的 x 值用于插值
x_smooth = np.linspace(min(alphas), max(alphas), 100)

# 为每个 success rate 绘制波浪
verts = []
zs = []
cs = []

for idx, sr in enumerate(success_rates):
    rates = [results[sr][alpha] for alpha in alphas]
    
    # 使用样条插值使曲线更平滑
    from scipy.interpolate import make_interp_spline
    try:
        spl = make_interp_spline(alphas, rates, k=3)
        y_smooth = spl(x_smooth)
        y_smooth = np.maximum(y_smooth, 0)  # 确保非负
    except:
        y_smooth = np.interp(x_smooth, alphas, rates)
    
    # 创建多边形顶点（填充到0）
    verts_single = [(x_smooth[0], 0)] + list(zip(x_smooth, y_smooth)) + [(x_smooth[-1], 0)]
    verts.append(verts_single)
    zs.append(idx)
    cs.append(colors[idx])

# 创建 PolyCollection
poly = PolyCollection(verts, facecolors=cs, edgecolors='white', linewidths=1.5, alpha=0.7)
ax.add_collection3d(poly, zs=zs, zdir='y')

# 再绘制线条轮廓，并标记 best alpha (在插值曲线的实际最高点)
best_alphas = []  # 存储每个 SR 的最佳 alpha
for idx, sr in enumerate(success_rates):
    rates = [results[sr][alpha] for alpha in alphas]
    
    try:
        spl = make_interp_spline(alphas, rates, k=3)
        y_smooth = spl(x_smooth)
        y_smooth = np.maximum(y_smooth, 0)
    except:
        y_smooth = np.interp(x_smooth, alphas, rates)
    
    # 找到插值曲线的实际最高点
    peak_idx = np.argmax(y_smooth)
    best_alpha = x_smooth[peak_idx]
    best_rate = y_smooth[peak_idx]
    best_alphas.append((best_alpha, best_rate))
    
    ax.plot(x_smooth, [idx] * len(x_smooth), y_smooth, color=colors[idx], linewidth=2.5, zorder=10)
    
    # 标记 best alpha - 使用星形标记 (在插值曲线最高点)
    ax.scatter([best_alpha], [idx], [best_rate], 
               marker='*', s=200, c='white', edgecolors=colors[idx], 
               linewidths=2, zorder=20)
    ax.scatter([best_alpha], [idx], [best_rate], 
               marker='*', s=100, c=colors[idx], edgecolors='none', 
               zorder=21)

# 添加 best alpha 的垂直虚线连接到底部
for idx, (best_alpha, best_rate) in enumerate(best_alphas):
    ax.plot([best_alpha, best_alpha], [idx, idx], [0, best_rate], 
            color=colors[idx], linestyle='--', linewidth=1, alpha=0.5, zorder=5)

# 设置坐标轴
ax.set_xlim(min(alphas), max(alphas))
ax.set_ylim(-0.5, len(success_rates) - 0.5)
ax.set_zlim(0, 60)

ax.set_xlabel('Alpha', fontsize=12, labelpad=10)
ax.set_ylabel('Success Rate', fontsize=12, labelpad=10)
ax.set_zlabel('Performance (%)', fontsize=12, labelpad=10)

# 设置 y 轴刻度
ax.set_yticks(range(len(success_rates)))
ax.set_yticklabels([f'SR={sr}' for sr in success_rates], fontsize=9)

ax.set_title('FrozenLake Performance: Alpha vs Success Rate\n(3D Ridge Plot - 144 experiments)', 
             fontsize=14, fontweight='bold', pad=20)

# 调整视角
ax.view_init(elev=25, azim=-60)

# 添加图例
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=colors[i], edgecolor='white', alpha=0.7, label=f'SR={sr}') 
                   for i, sr in enumerate(success_rates)]
ax.legend(handles=legend_elements, loc='upper right', fontsize=9)

plt.tight_layout()
plt.savefig('analysis_3d_ridge_plot.png', dpi=150, bbox_inches='tight', facecolor='white')
print("3D波浪图已保存: analysis_3d_ridge_plot.png")

# ============ 创建另一个视角的波浪图（2D岭线图）============
fig2, ax2 = plt.subplots(figsize=(14, 10))

# 创建2D岭线图（Joy Plot风格）
offset = 8  # 每条线的垂直偏移

for idx, sr in enumerate(reversed(success_rates)):
    rates = [results[sr][alpha] for alpha in alphas]
    
    try:
        spl = make_interp_spline(alphas, rates, k=3)
        y_smooth = spl(x_smooth)
        y_smooth = np.maximum(y_smooth, 0)
    except:
        y_smooth = np.interp(x_smooth, alphas, rates)
    
    # 添加偏移
    y_offset = y_smooth + idx * offset
    baseline = idx * offset
    
    # 填充
    color_idx = len(success_rates) - 1 - idx
    ax2.fill_between(x_smooth, baseline, y_offset, alpha=0.7, color=colors[color_idx], edgecolor='white', linewidth=1)
    ax2.plot(x_smooth, y_offset, color=colors[color_idx], linewidth=2)
    
    # 添加标签
    ax2.text(max(alphas) + 2, baseline + 3, f'SR={sr}', fontsize=10, va='center', fontweight='bold', color=colors[color_idx])

ax2.set_xlim(min(alphas) - 2, max(alphas) + 10)
ax2.set_ylim(-2, len(success_rates) * offset + 55)
ax2.set_xlabel('Alpha', fontsize=13)
ax2.set_ylabel('Performance (%) + Offset', fontsize=13)
ax2.set_title('FrozenLake Performance Ridge Plot\n(144 experiments across 8 Success Rates)', fontsize=14, fontweight='bold')

# 隐藏 y 轴刻度
ax2.set_yticks([])
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_visible(False)

plt.tight_layout()
plt.savefig('analysis_ridge_plot_2d.png', dpi=150, bbox_inches='tight', facecolor='white')
print("2D岭线图已保存: analysis_ridge_plot_2d.png")
