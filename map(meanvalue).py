import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import os
import datetime
from matplotlib.gridspec import GridSpec
import matplotlib.image as mpimg

# 创建输出文件夹
output_folder = "bohai_sea_figures"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 全局字体设置（不影响 Times New Roman 局部应用）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['text.usetex'] = False

# 读取数据
df = pd.read_excel('precise_bohai_sea_data.xlsx')

def extract_coordinates(coord_str):
    try:
        coord_str = coord_str.strip('()').replace(' ', '')
        lon, lat = coord_str.split(',')
        return float(lon), float(lat)
    except:
        return None, None

df[['longitude', 'latitude']] = df['处理位置'].apply(
    lambda x: pd.Series(extract_coordinates(x))
)
df = df.dropna(subset=['longitude', 'latitude'])

# 计算每个站点的均值
location_means = df.groupby('处理位置').agg({
    'nppv': 'mean',
    'thetao': 'mean', 
    'kd': 'mean',
    'chl': 'mean',
    'so': 'mean',
    'spco2': 'mean',
    'longitude': 'first',
    'latitude': 'first'
}).reset_index()

print(f"Processed data contains {len(location_means)} monitoring stations")

# 渤海范围
bohai_bounds = {
    'lon_min': 117.5,
    'lon_max': 123,
    'lat_min': 37.0,
    'lat_max': 41.0
}

# 参数定义（名称、标题、颜色映射）
parameters = [
    ('nppv', 'Net Primary Productivity (mg C/m³/day)', 'viridis'),
    ('thetao', 'Sea Temperature (°C)', 'plasma'),
    ('chl', 'Chlorophyll Concentration (mg/m³)', 'YlGn'),
    ('so', 'Salinity (PSU)', 'Blues'),
    ('spco2', 'Surface CO₂ Partial Pressure (µatm)', 'Reds'),
    ('kd', 'Diffuse Attenuation Coefficient (m⁻¹)', 'Purples')
]

# ========== 生成六张单参数图（字号全部调大） ==========
subplot_letters = ['A', 'B', 'C', 'D', 'E', 'F']
single_image_paths = []

for idx, (param, title, cmap) in enumerate(parameters):
    fig = plt.figure(figsize=(12, 10))  # 画布稍微调大以适应更大字体
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    
    # 设置地图范围
    ax.set_extent([bohai_bounds['lon_min'], bohai_bounds['lon_max'], 
                   bohai_bounds['lat_min'], bohai_bounds['lat_max']], 
                  crs=ccrs.PlateCarree())
    
    # 添加地理要素
    ax.add_feature(cfeature.LAND, color='lightgray')
    ax.add_feature(cfeature.OCEAN, color='lightblue')
    ax.add_feature(cfeature.COASTLINE, linewidth=1)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    
    # 添加网格线并设置经纬度标签（字体调大）
    gl = ax.gridlines(draw_labels=True, alpha=0.5, linewidth=0.5)
    gl.top_labels = False
    gl.right_labels = False
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    # 经纬度标签：Times New Roman，加粗，14号
    gl.xlabel_style = {'size': 14, 'color': 'black', 'weight': 'bold', 'family': 'Times New Roman'}
    gl.ylabel_style = {'size': 14, 'color': 'black', 'weight': 'bold', 'family': 'Times New Roman'}
    
    # 获取数据并绘制散点
    values = location_means[param]
    sizes = 50 + 100 * (values - values.min()) / (values.max() - values.min())
    scatter = ax.scatter(location_means['longitude'], location_means['latitude'],
                        c=values, cmap=cmap, s=sizes, alpha=0.7,
                        edgecolors='black', linewidth=0.5)
    
    # 添加颜色条（标签和刻度字体调大）
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(title, fontsize=16, fontfamily='Times New Roman', fontweight='bold')
    cbar.ax.yaxis.label.set_fontsize(16)
    for tick in cbar.ax.yaxis.get_ticklabels():
        tick.set_fontfamily('Times New Roman')
        tick.set_fontweight('bold')
        tick.set_fontsize(14)  # 刻度字体增大到14
    
    # 子图标题（调大）
    ax.set_title(title, fontsize=20, fontweight='bold', pad=12, fontfamily='Times New Roman')
    
    # 添加“Bohai Sea”标签（调大）
    ax.text(119.5, 40.5, 'Bohai Sea', transform=ccrs.PlateCarree(),
            fontsize=14, ha='center', va='center', fontfamily='Times New Roman', fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 左上角添加序号（调大）
    ax.text(0.02, 0.98, f'({subplot_letters[idx]})', transform=ax.transAxes,
            fontsize=22, fontweight='bold', va='top', ha='left', fontfamily='Times New Roman',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    
    # 保存单图
    temp_path = os.path.join(output_folder, f'temp_{param}.png')
    plt.savefig(temp_path, dpi=300, bbox_inches='tight')
    single_image_paths.append(temp_path)
    plt.close(fig)
    print(f"已生成单图: {temp_path}")

# ========== 将六张单图拼接成一张大图 ==========
fig_combined, axes_combined = plt.subplots(3, 2, figsize=(24, 30))  # 大画布
axes_combined = axes_combined.flatten()

for i, img_path in enumerate(single_image_paths):
    img = mpimg.imread(img_path)
    axes_combined[i].imshow(img)
    axes_combined[i].axis('off')

plt.subplots_adjust(wspace=0.02, hspace=0.02)  # 子图间极小间距
combined_path = os.path.join(output_folder, 'combined_parameters_only.png')
plt.savefig(combined_path, dpi=300, bbox_inches='tight')
plt.close(fig_combined)
print(f"已保存拼接图: {combined_path}")

# ========== 可选：删除临时单图（如果不想要单图，取消注释） ==========
# for path in single_image_paths:
#     os.remove(path)

# ========== 以下为其他图表生成（保持原样，可根据需要保留） ==========
# 1. 创建包含7个子图的合并图（combined_all_figures.png）
fig = plt.figure(figsize=(16, 20))
gs = GridSpec(4, 2, height_ratios=[1.2, 1, 1, 1], hspace=0.25, wspace=0.15)

ax0 = fig.add_subplot(gs[0, :], projection=ccrs.PlateCarree())
ax0.set_extent([bohai_bounds['lon_min'], bohai_bounds['lon_max'], 
               bohai_bounds['lat_min'], bohai_bounds['lat_max']], crs=ccrs.PlateCarree())
ax0.add_feature(cfeature.LAND, color='lightgray')
ax0.add_feature(cfeature.OCEAN, color='lightblue')
ax0.add_feature(cfeature.COASTLINE, linewidth=1)
ax0.add_feature(cfeature.BORDERS, linestyle=':')
gl0 = ax0.gridlines(draw_labels=True, alpha=0.5)
gl0.top_labels = False; gl0.right_labels = False
gl0.xformatter = LONGITUDE_FORMATTER; gl0.yformatter = LATITUDE_FORMATTER

colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
param_names = ['nppv', 'thetao', 'chl', 'so', 'spco2', 'kd']
param_labels = ['NPP (mg C/m³/day)', 'Temp (°C)', 'Chl (mg/m³)', 
                'Salinity (PSU)', 'pCO₂ (µatm)', 'Kd (m⁻¹)']

for i, (param, color, label) in enumerate(zip(param_names, colors, param_labels)):
    values = location_means[param]
    sizes = 30 + 70 * (values - values.min()) / (values.max() - values.min())
    scatter = ax0.scatter(location_means['longitude'], location_means['latitude'],
                        s=sizes, color=color, alpha=0.6, label=label,
                        edgecolors='black', linewidth=0.5)

ax0.text(119.5, 40.5, 'Bohai Sea', transform=ccrs.PlateCarree(),
        fontsize=12, ha='center', va='center',
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
ax0.text(117.2, 37.2, 'N', transform=ccrs.PlateCarree(),
        fontsize=12, fontweight='bold', ha='center', va='center')
ax0.text(0.02, 0.98, '(A)', transform=ax0.transAxes,
        fontsize=16, fontweight='bold', va='top', ha='left',
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

axes = [fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree()) 
        for row in range(1,4) for col in range(2)]
subplot_labels = ['B', 'C', 'D', 'E', 'F', 'G']

for idx, ((param, title, cmap), ax, label) in enumerate(zip(parameters, axes, subplot_labels)):
    ax.set_extent([bohai_bounds['lon_min'], bohai_bounds['lon_max'], 
                   bohai_bounds['lat_min'], bohai_bounds['lat_max']], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, color='lightgray')
    ax.add_feature(cfeature.OCEAN, color='lightblue')
    ax.add_feature(cfeature.COASTLINE, linewidth=1)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    gl = ax.gridlines(draw_labels=True, alpha=0.5)
    gl.top_labels = False; gl.right_labels = False
    gl.xformatter = LONGITUDE_FORMATTER; gl.yformatter = LATITUDE_FORMATTER
    gl.left_labels = False
    if idx < 4: gl.bottom_labels = False
    
    values = location_means[param]
    sizes = 50 + 100 * (values - values.min()) / (values.max() - values.min())
    scatter = ax.scatter(location_means['longitude'], location_means['latitude'],
                        c=values, cmap=cmap, s=sizes, alpha=0.7,
                        edgecolors='black', linewidth=0.5)
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(title, fontsize=12)
    cbar.ax.yaxis.label.set_fontfamily('Times New Roman')
    cbar.ax.yaxis.label.set_fontweight('bold')
    for tick in cbar.ax.yaxis.get_ticklabels():
        tick.set_fontfamily('Times New Roman')
        tick.set_fontweight('bold')
    ax.text(0.02, 0.98, f'({label})', transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top', ha='left',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.title.set_fontfamily('Times New Roman')

plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'combined_all_figures.png'), dpi=300, bbox_inches='tight')
plt.close()
print("已保存合并图: combined_all_figures.png")

# 2. 综合分布图（comprehensive_distribution_no_legend.png）
fig2 = plt.figure(figsize=(12, 10))
ax2 = fig2.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
ax2.set_extent([bohai_bounds['lon_min'], bohai_bounds['lon_max'], 
               bohai_bounds['lat_min'], bohai_bounds['lat_max']], crs=ccrs.PlateCarree())
ax2.add_feature(cfeature.LAND, color='lightgray')
ax2.add_feature(cfeature.OCEAN, color='lightblue')
ax2.add_feature(cfeature.COASTLINE, linewidth=1)
ax2.add_feature(cfeature.BORDERS, linestyle=':')
gl2 = ax2.gridlines(draw_labels=True, alpha=0.5, linewidth=0.5)
gl2.top_labels = False; gl2.right_labels = False
gl2.xformatter = LONGITUDE_FORMATTER; gl2.yformatter = LATITUDE_FORMATTER
gl2.xlabel_style = {'size': 12, 'color': 'black'}
gl2.ylabel_style = {'size': 12, 'color': 'black'}

for i, (param, color, label) in enumerate(zip(param_names, colors, param_labels)):
    values = location_means[param]
    sizes = 30 + 70 * (values - values.min()) / (values.max() - values.min())
    scatter = ax2.scatter(location_means['longitude'], location_means['latitude'],
                        s=sizes, color=color, alpha=0.6, label=label,
                        edgecolors='black', linewidth=0.5)

plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'comprehensive_distribution_no_legend.png'), dpi=300, bbox_inches='tight')
plt.close()
print("已保存综合图: comprehensive_distribution_no_legend.png")

# 3. 时间序列图
selected_locations = location_means['处理位置'].head(3)
for i, location in enumerate(selected_locations):
    fig, ax = plt.subplots(figsize=(12, 6))
    location_data = df[df['处理位置'] == location].copy()
    location_data['time'] = pd.to_datetime(location_data['time'])
    location_data = location_data.sort_values('time')
    lon = location_data['longitude'].iloc[0]
    lat = location_data['latitude'].iloc[0]
    ax.plot(location_data['time'], location_data['thetao'], 'r-', label='Temperature', linewidth=2)
    ax.set_ylabel('Temperature (°C)', color='red')
    ax.tick_params(axis='y', labelcolor='red')
    ax2 = ax.twinx()
    ax2.plot(location_data['time'], location_data['chl'], 'g-', label='Chlorophyll', linewidth=2)
    ax2.set_ylabel('Chlorophyll (mg/m³)', color='green')
    ax2.tick_params(axis='y', labelcolor='green')
    ax.set_title(f'Monitoring Station ({lon:.3f}°E, {lat:.3f}°N) Time Series')
    ax.tick_params(axis='x', rotation=45)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f'time_series_station_{i+1}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存时间序列图 {i+1}")

# 4. 统计柱状图（statistical_summary.png）
fig, ax = plt.subplots(figsize=(10, 6))
plt.rcParams.update({'font.family': 'Times New Roman'})
params = ['NPP', 'Temperature', 'Kd', 'Chlorophyll', 'Salinity', 'pCO₂']
units = ['(mg C/m³/day)', '(°C)', '(m⁻¹)', '(mg/m³)', '(PSU)', '(µatm)']
param_labels_with_units = [f"{p}\n{u}" for p, u in zip(params, units)]
means = [location_means['nppv'].mean(), location_means['thetao'].mean(),
         location_means['kd'].mean(), location_means['chl'].mean(),
         location_means['so'].mean(), location_means['spco2'].mean()]
bars = ax.bar(param_labels_with_units, means, 
              color=['skyblue', 'coral', 'lightgreen', 'gold', 'violet', 'orange'])
ax.set_ylabel('Mean Value', fontsize=16, fontweight='bold')
ax.set_xlabel('Parameters', fontsize=16, fontweight='bold')
ax.tick_params(axis='both', labelsize=14, width=2)
for label in ax.get_xticklabels()+ax.get_yticklabels():
    label.set_fontfamily('Times New Roman')
    label.set_fontweight('bold')
for spine in ax.spines.values():
    spine.set_linewidth(2)
ax.set_title('Mean Values of Environmental Parameters in Bohai Sea', fontsize=18, fontweight='bold')
ax.title.set_fontfamily('Times New Roman')
for bar, value in zip(bars, means):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.1 * max(means),
            f'{value:.2f}', ha='center', va='bottom',
            fontfamily='Times New Roman', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.rcParams['font.family'] = 'sans-serif'  # 恢复
plt.savefig(os.path.join(output_folder, 'statistical_summary.png'), dpi=300, bbox_inches='tight')
plt.close()
print("已保存统计图: statistical_summary.png")

# 5. 相关性热图（correlation_heatmap.png）
correlation_data = location_means[['nppv', 'thetao', 'kd', 'chl', 'so', 'spco2']]
correlation_matrix = correlation_data.corr()
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
for i in range(len(correlation_matrix.columns)):
    for j in range(len(correlation_matrix.columns)):
        ax.text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                ha="center", va="center", color="black", fontweight='bold')
ax.set_xticks(np.arange(len(correlation_matrix.columns)))
ax.set_yticks(np.arange(len(correlation_matrix.columns)))
ax.set_xticklabels(['NPP', 'Temp', 'Kd', 'Chl', 'Sal', 'pCO₂'])
ax.set_yticklabels(['NPP', 'Temp', 'Kd', 'Chl', 'Sal', 'pCO₂'])
cbar = ax.figure.colorbar(im, ax=ax, shrink=0.6)
cbar.set_label('Correlation Coefficient')
ax.set_title('Correlation Matrix of Environmental Parameters')
ax.title.set_fontfamily('Times New Roman')
plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
plt.close()
print("已保存相关热图: correlation_heatmap.png")

# 6. 单个参数分布图（每张单独保存，已在前面的六张单图中生成，此处不再重复）
# 但为了完整，可以保留原有生成逻辑（已包含在开头）

print(f"\n所有图表已保存到 '{output_folder}' 文件夹。")
print(f"主要文件：combined_parameters_only.png (六图拼接，每张左上角有字母标注，字号已增大)")