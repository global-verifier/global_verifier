import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap

# 设置字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 实验配置 (transition probability 从低到高: 0.6 -> 0.95)
# Slipperiness = 1 - transition_prob (显示时用 slipperiness)
transition_probs = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
alphas = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 35, 40, 45, 50]

# 预计算的实验数据 (transition_prob -> alpha -> performance %)
results = {
    0.6: {
        1: 3.33, 2: 0.00, 3: 1.67, 4: 5.00, 5: 1.67, 6: 0.00,
        7: 1.67, 8: 5.00, 9: 0.00, 10: 3.33, 15: 6.67, 20: 3.33,
        25: 3.33, 30: 0.00, 35: 1.67, 40: 3.33, 45: 1.67, 50: 3.33,
    },
    0.65: {
        1: 5.00, 2: 5.00, 3: 0.00, 4: 5.00, 5: 6.67, 6: 6.67,
        7: 1.67, 8: 6.67, 9: 5.00, 10: 5.00, 15: 1.67, 20: 3.33,
        25: 11.67, 30: 6.67, 35: 3.33, 40: 5.00, 45: 3.33, 50: 3.33,
    },
    0.7: {
        1: 0.00, 2: 3.33, 3: 3.33, 4: 5.00, 5: 3.33, 6: 10.00,
        7: 11.67, 8: 5.00, 9: 6.67, 10: 3.33, 15: 8.33, 20: 5.00,
        25: 13.33, 30: 1.67, 35: 11.67, 40: 13.33, 45: 5.00, 50: 10.00,
    },
    0.75: {
        1: 20.00, 2: 6.67, 3: 0.00, 4: 6.67, 5: 0.00, 6: 11.67,
        7: 8.33, 8: 16.67, 9: 25.00, 10: 11.67, 15: 5.00, 20: 8.33,
        25: 13.33, 30: 11.67, 35: 16.67, 40: 11.67, 45: 5.00, 50: 16.67,
    },
    0.8: {
        1: 10.00, 2: 6.67, 3: 11.67, 4: 23.33, 5: 11.67, 6: 16.67,
        7: 8.33, 8: 16.67, 9: 20.00, 10: 15.00, 15: 11.67, 20: 20.00,
        25: 16.67, 30: 10.00, 35: 8.33, 40: 11.67, 45: 20.00, 50: 8.33,
    },
    0.85: {
        1: 23.33, 2: 28.33, 3: 16.67, 4: 6.67, 5: 20.00, 6: 16.67,
        7: 16.67, 8: 16.67, 9: 33.33, 10: 20.00, 15: 8.33, 20: 18.33,
        25: 21.67, 30: 15.00, 35: 20.00, 40: 26.67, 45: 23.33, 50: 21.67,
    },
    0.9: {
        1: 41.67, 2: 30.00, 3: 13.33, 4: 33.33, 5: 41.67, 6: 51.67,
        7: 25.00, 8: 23.33, 9: 43.33, 10: 26.67, 15: 33.33, 20: 36.67,
        25: 40.00, 30: 31.67, 35: 28.33, 40: 18.33, 45: 45.00, 50: 35.00,
    },
    0.95: {
        1: 36.67, 2: 68.33, 3: 21.67, 4: 43.33, 5: 46.67, 6: 51.67,
        7: 51.67, 8: 51.67, 9: 36.67, 10: 18.33, 15: 41.67, 20: 26.67,
        25: 33.33, 30: 36.67, 35: 45.00, 40: 41.67, 45: 48.33, 50: 45.00,
    },
}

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

for idx, tp in enumerate(transition_probs):
    rates = [results[tp][alpha] for alpha in alphas]
    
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

# 再绘制线条轮廓，并收集 best alpha 信息
best_alphas = []  # 存储每个 slipperiness 的最佳 alpha
for idx, tp in enumerate(transition_probs):
    rates = [results[tp][alpha] for alpha in alphas]
    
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
    best_alphas.append((best_alpha, best_rate, idx))
    
    ax.plot(x_smooth, [idx] * len(x_smooth), y_smooth, color=colors[idx], linewidth=2.5)

# 添加 best alpha 的垂直虚线连接到底部
for idx, (best_alpha, best_rate, _) in enumerate(best_alphas):
    ax.plot([best_alpha, best_alpha], [idx, idx], [0, best_rate], 
            color=colors[idx], linestyle='--', linewidth=1, alpha=0.5)

# 设置坐标轴
ax.set_xlim(min(alphas), max(alphas))
ax.set_ylim(-0.5, len(transition_probs) - 0.5)
ax.set_zlim(0, 60)

ax.set_xlabel('Alpha', fontsize=12, labelpad=10)
ax.set_ylabel('Slipperiness', fontsize=12, labelpad=10)
ax.set_zlabel('Completion Rate (%)', fontsize=12, labelpad=15, rotation=90)

# 设置 y 轴刻度 (显示 slipperiness = 1 - transition_prob)
ax.set_yticks(range(len(transition_probs)))
ax.set_yticklabels(transition_probs, fontsize=8)

# ax.set_title('FrozenLake Performance: Alpha vs Success Rate\n(3D Ridge Plot - 144 experiments)', 
#              fontsize=14, fontweight='bold', pad=20)

# 调整视角
ax.view_init(elev=25, azim=-60)

# 添加图例 (显示 slipperiness = 1 - transition_prob)
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=colors[i], edgecolor='white', alpha=0.7, label=f'Slipperiness={1-tp:.2f}') 
                   for i, tp in enumerate(transition_probs)]
ax.legend(handles=legend_elements, loc='upper right', fontsize=9)

plt.tight_layout()

# 使用 2D 覆盖层绘制圆点，确保始终在最上层
from mpl_toolkits.mplot3d import proj3d

# 先渲染一次以获取正确的投影矩阵
fig.canvas.draw()

# 创建透明的 2D 覆盖 axes
ax2d = fig.add_axes(ax.get_position(), frameon=False)
ax2d.set_xlim(0, 1)
ax2d.set_ylim(0, 1)
ax2d.axis('off')

for best_alpha, best_rate, idx in best_alphas:
    # 将 3D 坐标投影到 2D 屏幕坐标
    x3d, y3d, _ = proj3d.proj_transform(best_alpha, idx, best_rate, ax.get_proj())
    # 转换为 axes 坐标 (0-1)
    x2d, y2d = ax.transData.transform((x3d, y3d))
    x_norm, y_norm = fig.transFigure.inverted().transform((x2d, y2d))
    # 转换为 ax2d 的坐标
    inv = ax2d.transAxes.inverted()
    x_ax, y_ax = inv.transform(fig.transFigure.transform((x_norm, y_norm)))
    
    # 在 2D 覆盖层上绘制圆点
    ax2d.plot(x_ax, y_ax, 'o', markersize=10, 
              markerfacecolor='white', markeredgecolor=colors[idx], 
              markeredgewidth=2, transform=ax2d.transAxes, clip_on=False)

plt.savefig('analysis_3d_ridge_plot.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.savefig('analysis_3d_ridge_plot.pdf', bbox_inches='tight', facecolor='white')
print("3D波浪图已保存: analysis_3d_ridge_plot.png, analysis_3d_ridge_plot.pdf")

# ============ 创建另一个视角的波浪图（2D岭线图）============
fig2, ax2 = plt.subplots(figsize=(14, 10))

# 创建2D岭线图（Joy Plot风格）
offset = 8  # 每条线的垂直偏移

for idx, tp in enumerate(reversed(transition_probs)):
    rates = [results[tp][alpha] for alpha in alphas]
    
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
    color_idx = len(transition_probs) - 1 - idx
    ax2.fill_between(x_smooth, baseline, y_offset, alpha=0.7, color=colors[color_idx], edgecolor='white', linewidth=1)
    ax2.plot(x_smooth, y_offset, color=colors[color_idx], linewidth=2)
    
    # 添加标签 (显示 slipperiness = 1 - transition_prob)
    ax2.text(max(alphas) + 2, baseline + 3, f'Slipperiness={1-tp:.2f}', fontsize=9, va='center', fontweight='bold', color=colors[color_idx])

ax2.set_xlim(min(alphas) - 2, max(alphas) + 18)
ax2.set_ylim(-2, len(transition_probs) * offset + 55)
ax2.set_xlabel('Alpha', fontsize=13)
ax2.set_ylabel('Completion Rate (%)', fontsize=13)
ax2.set_title('FrozenLake Performance Ridge Plot\n(144 experiments across 8 Slipperiness levels)', fontsize=14, fontweight='bold')

# 隐藏 y 轴刻度
ax2.set_yticks([])
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_visible(False)

plt.tight_layout()
plt.savefig('analysis_ridge_plot_2d.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.savefig('analysis_ridge_plot_2d.pdf', bbox_inches='tight', facecolor='white')
print("2D岭线图已保存: analysis_ridge_plot_2d.png, analysis_ridge_plot_2d.pdf")
