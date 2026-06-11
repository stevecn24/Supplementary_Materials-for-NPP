import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
from sklearn.linear_model import LinearRegression
import matplotlib.gridspec as gridspec
import warnings

warnings.filterwarnings('ignore')

# --- 基础配置 ---
output_dir = f"VGPM_Analysis_Final_Output_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(output_dir, exist_ok=True)

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['figure.dpi'] = 600
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14

def set_axis_properties(ax):
    """设置坐标轴黑色加粗边线"""
    for spine in ax.spines.values():
        spine.set_color('black')
        spine.set_linewidth(2.0)
    ax.tick_params(axis='both', labelsize=14, width=1.5)
    ax.grid(True, alpha=0.3, linewidth=1.0)

# --- VGPM 固定参数与表格 ---
# 温度多项式系数（7阶）
T_POLY_COEFFS = [1.2956, 2.749e-1, 6.17e-2, -2.05e-2,
                 2.462e-3, -1.348e-4, 3.4132e-5, -3.27e-8]
T_LOW_THRESH = -1.0   # 低温阈值
T_LOW_VALUE  = 1.13   # 低温P_opt
T_HIGH_THRESH = 28.5  # 高温阈值
T_HIGH_VALUE  = 4.00  # 高温P_opt

# 月PAR (Einstein m⁻² d⁻¹) 和 日照时长 (h)
par_map = {1:20, 2:28, 3:38, 4:48, 5:55, 6:58,
           7:56, 8:52, 9:42, 10:32, 11:24, 12:18}
day_map = {1:6.8, 2:8.0, 3:9.5, 4:11.0, 5:12.5, 6:13.0,
           7:12.0, 8:11.0, 9:10.0, 10:8.5, 11:7.2, 12:6.5}

# 核心常数
CARBON_EFFICIENCY = 0.66125   # mg C (mg Chl)⁻¹ h⁻¹
LIGHT_SATURATION  = 4.1       # Einstein m⁻² d⁻¹
KD_COEFFICIENT    = 4.605     # 真光层深度系数 (Zm = 4.605 / kd)
ZM_MIN, ZM_MAX    = 1.0, 200.0  # 真光层深度裁剪范围 (m)

# --- 核心计算 ---
def calculate_pspt(T):
    """根据温度计算 P_opt"""
    if T <= T_LOW_THRESH:
        return T_LOW_VALUE
    elif T >= T_HIGH_THRESH:
        return T_HIGH_VALUE
    else:
        # Horner 方法计算多项式
        return np.polyval(T_POLY_COEFFS[::-1], T)

def calculate_npp_vgpm(thetao, kd, chl, month):
    """原始 VGPM 生产力计算"""
    try:
        pspt = calculate_pspt(thetao)
        # 真光层深度
        if kd > 0:
            zm = 4.605 / kd
        else:
            zm = 1.0
        zm = max(ZM_MIN, min(zm, ZM_MAX))
        # 辐射参数
        e0 = par_map.get(month, 40.0)   # 默认 40 如果月份异常
        dw = day_map.get(month, 10.0)   # 默认 10 小时
        # 公式
        npp = 0.66125 * pspt * (e0 / (e0 + 4.1)) * zm * chl * dw
        return npp
    except:
        return np.nan

def extract_coordinates(df):
    """从 '处理位置' 提取经纬度"""
    lons, lats = [], []
    for loc_str in df['处理位置']:
        try:
            coords = loc_str.strip('()').split(',')
            lons.append(float(coords[0]))
            lats.append(float(coords[1]))
        except:
            lons.append(np.nan)
            lats.append(np.nan)
    df['longitude'], df['latitude'] = lons, lats
    return df

# --- 打印全部模型参数 ---
def print_all_parameters(reg_slope, reg_intercept):
    """输出 VGPM 所需全部参数及回归方程"""
    print("\n" + "="*60)
    print("VGPM 模型固定参数与方程")
    print("="*60)

    print("\n[1] 碳固定效率常数 (C_fix):")
    print(f"    0.66125 mg C (mg Chl)^-1 h^-1")

    print("\n[2] 光饱和参数 (E_k):")
    print(f"    4.1 Einstein m^-2 d^-1")

    print("\n[3] 真光层深度系数 (K_PAR):")
    print(f"    Zm = 4.605 / kd   (kd > 0)")
    print(f"    裁剪范围: [{ZM_MIN}, {ZM_MAX}] m")

    print("\n[4] 最优光合速率 P_opt(T):")
    print(f"    if T <= {T_LOW_THRESH}°C : P_opt = {T_LOW_VALUE}")
    print(f"    if T >= {T_HIGH_THRESH}°C : P_opt = {T_HIGH_VALUE}")
    poly_str = "P_opt = " + " + ".join([f"{c:.4g}*T^{i}" for i, c in enumerate(T_POLY_COEFFS)])
    print(f"    otherwise: {poly_str}")

    print("\n[5] 月平均光合有效辐射 (PAR, E0) [Einstein m^-2 d^-1]:")
    print("    Month: ", "  ".join([f"{m:2d}" for m in range(1,13)]))
    print("    E0   : ", "  ".join([f"{par_map[m]:2d}" for m in range(1,13)]))

    print("\n[6] 月均日照时长 (D_irr) [h]:")
    print("    Month: ", "  ".join([f"{m:2d}" for m in range(1,13)]))
    print("    D_irr: ", "  ".join([f"{day_map[m]:3.1f}" for m in range(1,13)]))

    print("\n[7] 原始 VGPM 公式:")
    print("    NPP_raw = 0.66125 * P_opt * [E0 / (E0 + 4.1)] * Zm * Chl * D_irr")
    print("    其中 Zm = clip(4.605/kd, 1, 200)")

    print("\n" + "="*60)
    print("线性回归校准方程 (基于当前数据)")
    print("="*60)
    print(f"    NPP_calibrated = {reg_slope:.6f} * NPP_raw + {reg_intercept:.6f}")
    print("    (即斜率 = {:.6f}, 截距 = {:.6f})".format(reg_slope, reg_intercept))
    print("="*60 + "\n")

# --- 绘图函数（保持不变） ---
def create_modified_comparison_plot(df):
    """保留渐变色和中位数标注的比较图"""
    print("\nGenerating modified comparison plots with gradients and annotations...")
    df_valid = df.dropna(subset=['nppv', 'npp_predicted'])
    fig, axes = plt.subplots(2, 2, figsize=(15, 13))

    ax1 = axes[0, 0]
    y_true = df_valid['nppv'].values
    y_pred = df_valid['npp_predicted'].values
    scatter1 = ax1.scatter(y_true, y_pred, c=y_true, cmap='viridis',
                          alpha=0.7, s=60, edgecolor='k', linewidth=0.5)

    lims = [0, max(y_true.max(), y_pred.max())]
    ax1.plot(lims, lims, 'darkred', linestyle='--', linewidth=2.5, label='1:1 Line')

    reg = LinearRegression().fit(df_valid[['nppv']], df_valid['npp_predicted'])
    ax1.plot(y_true, reg.predict(df_valid[['nppv']]), 'purple', linewidth=2.5,
             label=f'y={reg.coef_[0]:.3f}x+{reg.intercept_:.2f}')

    ax1.set_xlabel('Actual Value (mg C m⁻² d⁻¹)', fontweight='bold')
    ax1.set_ylabel('VGPM Predicted Value (mg C m⁻² d⁻¹)', fontweight='bold')
    ax1.legend(loc='upper left', fontsize=12)
    plt.colorbar(scatter1, ax=ax1, label='Actual NPP Value')
    ax1.text(-0.2, 1.05, 'A', transform=ax1.transAxes, fontsize=22, fontweight='bold')

    ax2 = axes[0, 1]
    errors = y_pred - y_true
    ax2.hist(errors, bins=30, color=plt.cm.viridis(0.4), edgecolor='black', alpha=0.8, linewidth=1.5)
    ax2.axvline(0, color='darkred', linestyle='--', linewidth=2.5)
    ax2.set_xlabel('Prediction Error (mg C m⁻² d⁻¹)', fontweight='bold')
    ax2.set_ylabel('Frequency', fontweight='bold')
    ax2.text(-0.2, 1.05, 'B', transform=ax2.transAxes, fontsize=22, fontweight='bold')

    ax3 = axes[1, 0]
    abs_errors = np.abs(errors)
    scatter3 = ax3.scatter(y_true, abs_errors, c=abs_errors, cmap='viridis',
                          alpha=0.7, s=60, edgecolor='k', linewidth=0.5)
    ax3.set_xlabel('Actual Value (mg C m⁻² d⁻¹)', fontweight='bold')
    ax3.set_ylabel('Absolute Error (mg C m⁻² d⁻¹)', fontweight='bold')
    plt.colorbar(scatter3, ax=ax3, label='Absolute Error')
    ax3.text(-0.2, 1.05, 'C', transform=ax3.transAxes, fontsize=22, fontweight='bold')

    ax4 = axes[1, 1]
    rel_errors = (abs_errors / y_true * 100).clip(0, 200)
    ax4.hist(rel_errors, bins=30, color=plt.cm.viridis(0.7), edgecolor='black', alpha=0.8, linewidth=1.5)
    median_val = np.median(rel_errors)
    ax4.axvline(median_val, color='darkred', linestyle='--', linewidth=2.5)
    ax4.text(median_val*1.1, ax4.get_ylim()[1]*0.8, f'Median: {median_val:.1f}%',
            color='darkred', fontweight='bold', fontsize=13)
    ax4.set_xlabel('Relative Error (%)', fontweight='bold')
    ax4.set_ylabel('Frequency', fontweight='bold')
    ax4.text(-0.2, 1.05, 'D', transform=ax4.transAxes, fontsize=22, fontweight='bold')

    for ax in axes.flat:
        set_axis_properties(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Basic_NPP_Comparison_Modified.png'))
    plt.close()

def create_merged_error_analysis(df):
    """时间与空间误差合并分析图"""
    print("\nGenerating merged Time-Space and Spatial analysis (CDE)...")
    df_valid = df.dropna(subset=['longitude', 'latitude', 'npp_predicted', 'nppv', 'time'])
    df_valid['time'] = pd.to_datetime(df_valid['time'])
    df_valid['month'] = df_valid['time'].dt.month
    df_valid['error'] = df_valid['npp_predicted'] - df_valid['nppv']
    df_valid['abs_error'] = np.abs(df_valid['error'])

    fig = plt.figure(figsize=(22, 14))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    ax_a = fig.add_subplot(gs[0, 0])
    monthly = df_valid.groupby('month')['error'].agg(['mean', 'std'])
    ax_a.bar(monthly.index, monthly['mean'], yerr=monthly['std'], capsize=5,
             color=plt.cm.viridis(0.3), edgecolor='black', linewidth=1.5)
    ax_a.set_xticks(range(1, 13))
    ax_a.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], rotation=35)
    ax_a.set_ylabel('Mean Error (mg C m⁻² d⁻¹)', fontweight='bold')
    ax_a.text(-0.15, 1.1, 'A', transform=ax_a.transAxes, fontsize=24, fontweight='bold')

    ax_b = fig.add_subplot(gs[0, 1:])
    df_ts = df_valid.sort_values('time')
    ax_b.plot(df_ts['time'], df_ts['error'], color='navy', linewidth=2)
    ax_b.fill_between(df_ts['time'], df_ts['error'], 0, where=(df_ts['error']>0), color='red', alpha=0.3)
    ax_b.fill_between(df_ts['time'], df_ts['error'], 0, where=(df_ts['error']<0), color='blue', alpha=0.3)
    ax_b.set_ylabel('Error (mg C m⁻² d⁻¹)', fontweight='bold')
    ax_b.text(-0.05, 1.1, 'B', transform=ax_b.transAxes, fontsize=24, fontweight='bold')

    ax_c = fig.add_subplot(gs[1, 0])
    sc1 = ax_c.scatter(df_valid['longitude'], df_valid['latitude'], c=df_valid['abs_error'],
                       cmap='viridis', s=100, edgecolor='k', linewidth=0.8)
    plt.colorbar(sc1, ax=ax_c, fraction=0.046, pad=0.04).set_label('Abs Error', fontweight='bold')
    ax_c.set_xlabel('Longitude (°E)', fontweight='bold')
    ax_c.set_ylabel('Latitude (°N)', fontweight='bold')
    ax_c.text(-0.15, 1.1, 'C', transform=ax_c.transAxes, fontsize=24, fontweight='bold')

    ax_d = fig.add_subplot(gs[1, 1])
    sc2 = ax_d.scatter(df_valid['longitude'], df_valid['latitude'],
                       c=(df_valid['abs_error']/df_valid['nppv']*100).clip(0,100),
                       cmap='plasma', s=100, edgecolor='k', linewidth=0.8)
    plt.colorbar(sc2, ax=ax_d, fraction=0.046, pad=0.04).set_label('Rel Error (%)', fontweight='bold')
    ax_d.set_xlabel('Longitude (°E)', fontweight='bold')
    ax_d.text(-0.15, 1.1, 'D', transform=ax_d.transAxes, fontsize=24, fontweight='bold')

    ax_e = fig.add_subplot(gs[1, 2])
    sc3 = ax_e.scatter(df_valid['longitude'], df_valid['latitude'], c=df_valid['error'],
                       cmap='RdBu_r', s=100, edgecolor='k', linewidth=0.8)
    plt.colorbar(sc3, ax=ax_e, fraction=0.046, pad=0.04).set_label('Bias', fontweight='bold')
    ax_e.set_xlabel('Longitude (°E)', fontweight='bold')
    ax_e.text(-0.15, 1.1, 'E', transform=ax_e.transAxes, fontsize=24, fontweight='bold')

    for ax in [ax_a, ax_b, ax_c, ax_d, ax_e]:
        set_axis_properties(ax)
    plt.savefig(os.path.join(output_dir, 'Merged_Error_Analysis_CDE.png'), bbox_inches='tight')
    plt.close()

def main():
    try:
        df = pd.read_excel('precise_bohai_sea_data.xlsx')
        df = extract_coordinates(df)

        # 计算原始 VGPM 预测值
        preds_raw = []
        for _, r in df.iterrows():
            preds_raw.append(calculate_npp_vgpm(r['thetao'], r['kd'], r['chl'],
                                                pd.to_datetime(r['time']).month))
        df['npp_predicted_raw'] = preds_raw

        # 线性回归校准
        df_c = df.dropna(subset=['nppv', 'npp_predicted_raw'])
        reg = LinearRegression().fit(df_c[['npp_predicted_raw']], df_c['nppv'])
        df['npp_predicted'] = reg.predict(df[['npp_predicted_raw']].fillna(0))

        # ---------- 输出全部模型参数与回归方程 ----------
        print_all_parameters(reg.coef_[0], reg.intercept_)

        # 绘图
        create_modified_comparison_plot(df)
        create_merged_error_analysis(df)

        print(f"\nFinal analysis complete! Files saved in: {output_dir}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()