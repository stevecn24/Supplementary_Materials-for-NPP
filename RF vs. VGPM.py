import pandas as pd
import numpy as np
import matplotlib
# 设置非交互式后端以避免警告
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import make_interp_spline, interp1d
from sklearn.linear_model import LinearRegression
import matplotlib.font_manager as fm

# ==================== 强制使用 Times New Roman 字体 ====================
times_fonts = [f.name for f in fm.fontManager.ttflist if 'times' in f.name.lower()]
print("系统中包含 'Times' 的字体名称：")
for i, name in enumerate(times_fonts):
    print(f"  {i+1}. {name}")

target_font = 'Times New Roman'
if target_font not in times_fonts:
    if times_fonts:
        target_font = times_fonts[0]
        print(f"警告：未找到 'Times New Roman'，将使用 '{target_font}' 作为替代。")
    else:
        raise RuntimeError("系统中未找到任何 Times 字体，请安装 Times New Roman 后重试。")
else:
    print(f"找到目标字体：'{target_font}'")

try:
    font_path = fm.findfont(target_font, fallback_to_default=False)
    print(f"字体文件路径：{font_path}")
except Exception as e:
    raise RuntimeError(f"无法找到字体 '{target_font}': {e}")

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

plt.rcParams['font.family'] = target_font
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 2
plt.rcParams['axes.labelsize'] = 22
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['xtick.labelsize'] = 18
plt.rcParams['ytick.labelsize'] = 18
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['legend.fontsize'] = 18
plt.rcParams['legend.frameon'] = True
plt.rcParams['axes.titlesize'] = 20
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['figure.titlesize'] = 24
plt.rcParams['figure.titleweight'] = 'bold'
plt.rcParams['figure.dpi'] = 600
plt.rcParams['savefig.dpi'] = 600

print(f"当前 rcParams 字体族: {plt.rcParams['font.family']}")

from matplotlib.font_manager import FontProperties
title_font = FontProperties(family=target_font, weight='bold', size=22)
label_font = FontProperties(family=target_font, weight='bold', size=22)
tick_font = FontProperties(family=target_font, weight='bold', size=18)
legend_font = FontProperties(family=target_font, weight='bold', size=18)
table_font = FontProperties(family=target_font, weight='bold', size=16)

output_dir = f"Model_Comparison_Output_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(output_dir, exist_ok=True)
print(f"Output directory created: {output_dir}")

# ==================== VGPM MODEL FUNCTIONS ====================
def calculate_pspt(T):
    if T <= -1.0:
        return 1.13
    elif T >= 28.5:
        return 4.00
    else:
        fT = (1.2956 + 2.749e-1 * T + 6.17e-2 * T**2 - 2.05e-2 * T**3 +
              2.462e-3 * T**4 - 1.348e-4 * T**5 + 3.4132e-5 * T**6 - 3.27e-8 * T**7)
        return fT

def calculate_zm(kd_490):
    if kd_490 <= 0:
        return 1.0
    zm = 4.605 / kd_490
    return max(1.0, min(zm, 200.0))

def calculate_par_bohai(month):
    par_values = {1:20.0,2:28.0,3:38.0,4:48.0,5:55.0,6:58.0,7:56.0,8:52.0,9:42.0,10:32.0,11:24.0,12:18.0}
    return par_values.get(month, 40.0)

def calculate_daylight_bohai(month):
    daylight_hours = {1:6.8,2:8.0,3:9.5,4:11.0,5:12.5,6:13.0,7:12.0,8:11.0,9:10.0,10:8.5,11:7.2,12:6.5}
    return daylight_hours.get(month, 10.0)

def calculate_npp_vgpm(thetao, kd, chl, month):
    try:
        pspt = calculate_pspt(thetao)
        zm = calculate_zm(kd)
        c_sat = chl
        d_w = calculate_daylight_bohai(month)
        e0 = calculate_par_bohai(month)
        npp = 0.66125 * pspt * (e0 / (e0 + 4.1)) * zm * c_sat * d_w
        return npp
    except Exception as e:
        print(f"VGPM calculation error: {e}")
        return np.nan

def calibrate_vgpm_model(df):
    print("\nCalibrating VGPM model...")
    df['time'] = pd.to_datetime(df['time'])
    df['month'] = df['time'].dt.month
    preliminary_predictions = []
    for idx, row in df.iterrows():
        try:
            npp_pred = calculate_npp_vgpm(
                thetao=float(row['thetao']),
                kd=float(row['kd']),
                chl=float(row['chl']),
                month=int(row['month'])
            )
            preliminary_predictions.append(npp_pred)
        except:
            preliminary_predictions.append(np.nan)
    df['npp_vgpm_preliminary'] = preliminary_predictions
    df_valid = df.dropna(subset=['nppv', 'npp_vgpm_preliminary'])
    if len(df_valid) >= 5:
        y_true = df_valid['nppv'].values
        y_pred = df_valid['npp_vgpm_preliminary'].values.reshape(-1, 1)
        reg = LinearRegression().fit(y_pred, y_true)
        slope = reg.coef_[0]
        intercept = reg.intercept_
        df['npp_vgpm'] = df['npp_vgpm_preliminary'].apply(lambda x: slope * x + intercept if not np.isnan(x) else np.nan)
        df_calibrated = df.dropna(subset=['nppv', 'npp_vgpm'])
        if len(df_calibrated) > 0:
            errors = df_calibrated['npp_vgpm'] - df_calibrated['nppv']
            mae = np.mean(np.abs(errors))
            rmse = np.sqrt(np.mean(errors**2))
            r2 = np.corrcoef(df_calibrated['nppv'], df_calibrated['npp_vgpm'])[0, 1]**2
            print(f"VGPM calibration result: y = {slope:.4f}x + {intercept:.2f}")
            print(f"VGPM model performance: MAE={mae:.1f}, RMSE={rmse:.1f}, R²={r2:.3f}, N={len(df_calibrated)}")
    else:
        print("Insufficient data for VGPM calibration, using raw predictions")
        df['npp_vgpm'] = df['npp_vgpm_preliminary']
    return df

# ==================== RANDOM FOREST MODEL FUNCTIONS ====================
def train_random_forest_model(df):
    print("\nTraining Random Forest model...")
    features = ['thetao', 'kd', 'chl', 'so', 'spco2']
    target = 'nppv'
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        print(f"Missing feature columns: {missing_features}")
        return df, None, None
    df_clean = df.dropna(subset=features + [target])
    if len(df_clean) < 10:
        print("Insufficient data for Random Forest training")
        return df, None, None
    X = df_clean[features]
    y = df_clean[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_split=5,
                                     min_samples_leaf=2, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    X_all_scaled = scaler.transform(df_clean[features])
    df_clean['npp_rf'] = rf_model.predict(X_all_scaled)
    df = df.merge(df_clean[['npp_rf']], left_index=True, right_index=True, how='left')
    df_rf_valid = df.dropna(subset=['nppv', 'npp_rf'])
    if len(df_rf_valid) > 0:
        errors = df_rf_valid['npp_rf'] - df_rf_valid['nppv']
        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors**2))
        r2 = np.corrcoef(df_rf_valid['nppv'], df_rf_valid['npp_rf'])[0, 1]**2
        print(f"Random Forest model performance: MAE={mae:.1f}, RMSE={rmse:.1f}, R²={r2:.3f}, N={len(df_rf_valid)}")
    return df, rf_model, scaler

# ==================== ERROR DISTRIBUTION PLOT ====================
def create_error_distribution_plot(df):
    print("\nCreating error distribution comparison plot...")
    required_cols = ['nppv', 'npp_vgpm', 'npp_rf']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"Missing required columns: {missing_cols}")
        return
    df_valid = df.dropna(subset=required_cols)
    if len(df_valid) == 0:
        print("No valid data for error distribution plot")
        return
    y_true = df_valid['nppv'].values
    y_vgpm = df_valid['npp_vgpm'].values
    y_rf = df_valid['npp_rf'].values
    errors_vgpm = y_vgpm - y_true
    errors_rf = y_rf - y_true
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.hist(errors_vgpm, bins=30, alpha=0.6, color='blue', edgecolor='black', label='VGPM Error', density=True)
    ax.hist(errors_rf, bins=30, alpha=0.6, color='red', edgecolor='black', label='Random Forest Error', density=True)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1.5)
    ax.set_xlabel(r'Prediction Error (mg C m$^{-2}$ d$^{-1}$)', fontproperties=label_font)
    ax.set_ylabel('Density', fontproperties=label_font)
    ax.tick_params(axis='both', which='major', labelsize=18, width=2, length=6, direction='in')
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(tick_font)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.legend(loc='best', prop=legend_font)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'Error_Distribution_Comparison.png')
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"Error distribution comparison plot saved as: '{output_path}'")
    return output_path

# ==================== MODEL COMPARISON PLOT ====================
def create_model_comparison_plot(df):
    print("\nCreating model performance comparison plot...")
    required_cols = ['nppv', 'npp_vgpm', 'npp_rf']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"Missing required columns: {missing_cols}")
        return
    df_valid = df.dropna(subset=required_cols)
    if len(df_valid) == 0:
        print("No valid data for comparison")
        return
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('VGPM Model vs Random Forest Model Performance Comparison',
                 fontproperties=FontProperties(family=target_font, weight='bold', size=26))
    y_true = df_valid['nppv'].values
    y_vgpm = df_valid['npp_vgpm'].values
    y_rf = df_valid['npp_rf'].values

    # 1. Time series (if location exists)
    ax1 = axes[0, 0]
    if 'location' in df_valid.columns:
        location_counts = df_valid['location'].value_counts()
        if len(location_counts) > 0:
            top_location = location_counts.index[0]
            loc_data = df_valid[df_valid['location'] == top_location].sort_values('time')
            if len(loc_data) > 1:
                display_data = loc_data.iloc[:50] if len(loc_data) > 50 else loc_data
                ax1.plot(display_data['time'], display_data['nppv'], 'k-', linewidth=2, label='Measured', alpha=0.8)
                ax1.plot(display_data['time'], display_data['npp_vgpm'], 'b--', linewidth=1.5, label='VGPM Prediction', alpha=0.7)
                ax1.plot(display_data['time'], display_data['npp_rf'], 'r:', linewidth=1.5, label='Random Forest Prediction', alpha=0.7)
                ax1.set_xlabel('Time', fontproperties=label_font)
                ax1.set_ylabel(r'NPP (mg C m$^{-2}$ d$^{-1}$)', fontproperties=label_font)
                ax1.set_title(f'Time Series Comparison - {top_location}', fontproperties=FontProperties(family=target_font, weight='bold', size=22))
                ax1.tick_params(axis='x', rotation=45)
                for label in ax1.get_xticklabels() + ax1.get_yticklabels():
                    label.set_fontproperties(tick_font)
                for spine in ax1.spines.values():
                    spine.set_linewidth(2)
                ax1.legend(loc='best', prop=legend_font)
                ax1.grid(True, alpha=0.3)

    # 2. VGPM scatter
    ax2 = axes[0, 1]
    if len(y_true) > 1000:
        indices = np.random.choice(len(y_true), 1000, replace=False)
        ax2.scatter(y_true[indices], y_vgpm[indices], alpha=0.4, s=20, c='blue', edgecolor='k', linewidth=0.3, label='VGPM (sampled)')
    else:
        ax2.scatter(y_true, y_vgpm, alpha=0.6, s=30, c='blue', edgecolor='k', linewidth=0.5, label='VGPM')
    min_val = min(y_true.min(), y_vgpm.min())
    max_val = max(y_true.max(), y_vgpm.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5, label='1:1 Line')
    if len(y_true) > 1:
        z_vgpm = np.polyfit(y_true, y_vgpm, 1)
        p_vgpm = np.poly1d(z_vgpm)
        x_range = np.linspace(min_val, max_val, 100)
        ax2.plot(x_range, p_vgpm(x_range), 'b-', linewidth=1.5, alpha=0.7, label=f'VGPM: y={z_vgpm[0]:.3f}x{z_vgpm[1]:+.2f}')
    ax2.set_xlabel(r'Measured NPP (mg C m$^{-2}$ d$^{-1}$)', fontproperties=label_font)
    ax2.set_ylabel(r'VGPM Predicted NPP (mg C m$^{-2}$ d$^{-1}$)', fontproperties=label_font)
    ax2.set_title('VGPM Model: Predicted vs Measured', fontproperties=FontProperties(family=target_font, weight='bold', size=22))
    for label in ax2.get_xticklabels() + ax2.get_yticklabels():
        label.set_fontproperties(tick_font)
    for spine in ax2.spines.values():
        spine.set_linewidth(2)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', prop=legend_font)

    # 3. RF scatter
    ax3 = axes[0, 2]
    if len(y_true) > 1000:
        indices = np.random.choice(len(y_true), 1000, replace=False)
        ax3.scatter(y_true[indices], y_rf[indices], alpha=0.4, s=20, c='red', edgecolor='k', linewidth=0.3, label='Random Forest (sampled)')
    else:
        ax3.scatter(y_true, y_rf, alpha=0.6, s=30, c='red', edgecolor='k', linewidth=0.5, label='Random Forest')
    min_val = min(y_true.min(), y_rf.min())
    max_val = max(y_true.max(), y_rf.max())
    ax3.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5, label='1:1 Line')
    if len(y_true) > 1:
        z_rf = np.polyfit(y_true, y_rf, 1)
        p_rf = np.poly1d(z_rf)
        x_range = np.linspace(min_val, max_val, 100)
        ax3.plot(x_range, p_rf(x_range), 'r-', linewidth=1.5, alpha=0.7, label=f'RF: y={z_rf[0]:.3f}x{z_rf[1]:+.2f}')
    ax3.set_xlabel(r'Measured NPP (mg C m$^{-2}$ d$^{-1}$)', fontproperties=label_font)
    ax3.set_ylabel(r'Random Forest Predicted NPP (mg C m$^{-2}$ d$^{-1}$)', fontproperties=label_font)
    ax3.set_title('Random Forest Model: Predicted vs Measured', fontproperties=FontProperties(family=target_font, weight='bold', size=22))
    for label in ax3.get_xticklabels() + ax3.get_yticklabels():
        label.set_fontproperties(tick_font)
    for spine in ax3.spines.values():
        spine.set_linewidth(2)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='best', prop=legend_font)

    # 4. VGPM vs RF
    ax4 = axes[1, 0]
    if len(y_vgpm) > 1000:
        indices = np.random.choice(len(y_vgpm), 1000, replace=False)
        ax4.scatter(y_vgpm[indices], y_rf[indices], alpha=0.4, s=20, c='green', edgecolor='k', linewidth=0.3)
    else:
        ax4.scatter(y_vgpm, y_rf, alpha=0.6, s=30, c='green', edgecolor='k', linewidth=0.5)
    min_val = min(y_vgpm.min(), y_rf.min())
    max_val = max(y_vgpm.max(), y_rf.max())
    ax4.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5, label='1:1 Line')
    ax4.set_xlabel(r'VGPM Predicted NPP (mg C m$^{-2}$ d$^{-1}$)', fontproperties=label_font)
    ax4.set_ylabel(r'Random Forest Predicted NPP (mg C m$^{-2}$ d$^{-1}$)', fontproperties=label_font)
    ax4.set_title('VGPM vs Random Forest Predictions', fontproperties=FontProperties(family=target_font, weight='bold', size=22))
    for label in ax4.get_xticklabels() + ax4.get_yticklabels():
        label.set_fontproperties(tick_font)
    for spine in ax4.spines.values():
        spine.set_linewidth(2)
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc='best', prop=legend_font)

    axes[1, 1].axis('off')

    # 5. Metrics table
    ax6 = axes[1, 2]
    ax6.axis('off')
    errors_vgpm = y_vgpm - y_true
    errors_rf = y_rf - y_true
    mae_vgpm = np.mean(np.abs(errors_vgpm))
    rmse_vgpm = np.sqrt(np.mean(errors_vgpm**2))
    r2_vgpm = np.corrcoef(y_true, y_vgpm)[0, 1]**2
    bias_vgpm = np.mean(errors_vgpm)
    mae_rf = np.mean(np.abs(errors_rf))
    rmse_rf = np.sqrt(np.mean(errors_rf**2))
    r2_rf = np.corrcoef(y_true, y_rf)[0, 1]**2
    bias_rf = np.mean(errors_rf)
    metrics = [
        ['Model', 'VGPM', 'Random Forest', 'Unit'],
        ['Number of Samples', f"{len(df_valid):,}", f"{len(df_valid):,}", ''],
        ['MAE', f"{mae_vgpm:.1f}", f"{mae_rf:.1f}", r"mg C m$^{-2}$ d$^{-1}$"],
        ['RMSE', f"{rmse_vgpm:.1f}", f"{rmse_rf:.1f}", r"mg C m$^{-2}$ d$^{-1}$"],
        ['R²', f"{r2_vgpm:.3f}", f"{r2_rf:.3f}", ""],
        ['Mean Bias', f"{bias_vgpm:.1f}", f"{bias_rf:.1f}", r"mg C m$^{-2}$ d$^{-1}$"],
        ['Error Std', f"{np.std(errors_vgpm):.1f}", f"{np.std(errors_rf):.1f}", r"mg C m$^{-2}$ d$^{-1}$"]
    ]
    table = ax6.table(cellText=metrics, cellLoc='center', loc='center', bbox=[0.1, 0.1, 0.8, 0.8])
    table.auto_set_font_size(False)
    table.set_fontsize(16)
    for (i, j), cell in table.get_celld().items():
        cell.get_text().set_fontproperties(table_font)
    for i in range(len(metrics)):
        for j in range(len(metrics[0])):
            cell = table[i, j]
            if i == 0:
                cell.set_facecolor('#4F81BD')
                cell.get_text().set_color('white')
            elif i % 2 == 0:
                cell.set_facecolor('#DCE6F1')
            else:
                cell.set_facecolor('#EBF1DE')
    ax6.set_title('Model Performance Metrics Comparison', fontproperties=FontProperties(family=target_font, weight='bold', size=22))

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'Model_Comparison.png')
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"Model comparison plot saved as: '{output_path}'")
    return output_path

# ==================== COMBINED SCATTER PLOT WITH SMOOTH CURVES ====================
def create_combined_scatter_plot(df):
    print("\nCreating combined scatter plot with smooth curves...")
    required_cols = ['nppv', 'npp_vgpm', 'npp_rf']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"Missing required columns: {missing_cols}")
        return
    df_valid = df.dropna(subset=required_cols)
    if len(df_valid) == 0:
        print("No valid data for plotting")
        return
    print(f"Processing {len(df_valid)} data points...")
    df_valid = df_valid.reset_index(drop=True)
    x_values = np.arange(len(df_valid))
    y_true = df_valid['nppv'].values
    y_vgpm = df_valid['npp_vgpm'].values
    y_rf = df_valid['npp_rf'].values
    fig, ax = plt.subplots(figsize=(14, 10))
    if len(y_true) > 1000:
        step = max(1, len(y_true) // 1000)
        indices = np.arange(0, len(y_true), step)
        ax.scatter(x_values[indices], y_true[indices], alpha=0.6, s=15,
                   c='black', edgecolor='k', linewidth=0.3,
                   label=f'Measured (1 in {step} points)', zorder=3)
    else:
        ax.scatter(x_values, y_true, alpha=0.7, s=25, c='black',
                   edgecolor='k', linewidth=0.5, label='Measured', zorder=3)
    if len(x_values) > 1000:
        downsample_factor = max(1, len(x_values) // 500)
        indices = np.arange(0, len(x_values), downsample_factor)
        x_down = x_values[indices]
        y_vgpm_down = y_vgpm[indices]
        y_rf_down = y_rf[indices]
        x_smooth = np.linspace(x_down.min(), x_down.max(), 500)
        try:
            spl_vgpm = make_interp_spline(x_down, y_vgpm_down, k=3)
            y_vgpm_smooth = spl_vgpm(x_smooth)
            ax.plot(x_smooth, y_vgpm_smooth, 'b-', linewidth=2.5, label='VGPM Prediction (smoothed)', alpha=0.8, zorder=2)
        except:
            interp_vgpm = interp1d(x_down, y_vgpm_down, kind='linear', fill_value='extrapolate')
            y_vgpm_smooth = interp_vgpm(x_smooth)
            ax.plot(x_smooth, y_vgpm_smooth, 'b-', linewidth=2.5, label='VGPM Prediction (linear)', alpha=0.8, zorder=2)
        try:
            spl_rf = make_interp_spline(x_down, y_rf_down, k=3)
            y_rf_smooth = spl_rf(x_smooth)
            ax.plot(x_smooth, y_rf_smooth, 'r-', linewidth=2.5, label='Random Forest Prediction (smoothed)', alpha=0.8, zorder=1)
        except:
            interp_rf = interp1d(x_down, y_rf_down, kind='linear', fill_value='extrapolate')
            y_rf_smooth = interp_rf(x_smooth)
            ax.plot(x_smooth, y_rf_smooth, 'r-', linewidth=2.5, label='Random Forest Prediction (linear)', alpha=0.8, zorder=1)
    elif len(x_values) > 10:
        x_smooth = np.linspace(x_values.min(), x_values.max(), min(500, len(x_values)*2))
        try:
            spl_vgpm = make_interp_spline(x_values, y_vgpm, k=3)
            y_vgpm_smooth = spl_vgpm(x_smooth)
            ax.plot(x_smooth, y_vgpm_smooth, 'b-', linewidth=3, label='VGPM Prediction (smoothed)', alpha=0.8, zorder=2)
        except:
            interp_vgpm = interp1d(x_values, y_vgpm, kind='linear', fill_value='extrapolate')
            y_vgpm_smooth = interp_vgpm(x_smooth)
            ax.plot(x_smooth, y_vgpm_smooth, 'b-', linewidth=3, label='VGPM Prediction (linear)', alpha=0.8, zorder=2)
        try:
            spl_rf = make_interp_spline(x_values, y_rf, k=3)
            y_rf_smooth = spl_rf(x_smooth)
            ax.plot(x_smooth, y_rf_smooth, 'r-', linewidth=3, label='Random Forest Prediction (smoothed)', alpha=0.8, zorder=1)
        except:
            interp_rf = interp1d(x_values, y_rf, kind='linear', fill_value='extrapolate')
            y_rf_smooth = interp_rf(x_smooth)
            ax.plot(x_smooth, y_rf_smooth, 'r-', linewidth=3, label='Random Forest Prediction (linear)', alpha=0.8, zorder=1)
    else:
        ax.plot(x_values, y_vgpm, 'b-', linewidth=2.5, label='VGPM Prediction', alpha=0.8, zorder=2)
        ax.plot(x_values, y_rf, 'r-', linewidth=2.5, label='Random Forest Prediction', alpha=0.8, zorder=1)
    ax.set_xlabel('Sample Index', fontproperties=label_font)
    ax.set_ylabel(r'NPP (mg C m$^{-2}$ d$^{-1}$)', fontproperties=label_font)
    ax.tick_params(axis='both', which='major', labelsize=18, width=2, length=6, direction='in')
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(tick_font)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    ax.legend(loc='best', prop=legend_font)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'Combined_Model_Predictions.png')
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"Combined scatter plot saved as: '{output_path}'")
    return output_path

# ==================== TIME SERIES COMPARISON PLOTS (COASTAL vs CENTRAL) ====================
def create_time_series_comparison_plots(df, output_dir):
    """
    绘制渤海沿岸与中央海区的时间序列对比图（真实值 vs VGPM vs 随机森林）
    体现河流输入影响下（沿岸区域）随机森林的高准确度。
    """
    print("\nCreating time series comparison plots (Coastal Area vs Central Basin)...")
    df_plot = df.copy()

    # 1. 解析经纬度（优先使用 '处理位置' 列，其次 'location'）
    if 'longitude' not in df_plot.columns or 'latitude' not in df_plot.columns:
        coord_col = None
        if '处理位置' in df_plot.columns:
            coord_col = '处理位置'
        elif 'location' in df_plot.columns:
            coord_col = 'location'
        else:
            print("Error: No coordinate column ('处理位置' or 'location') found. Cannot separate regions.")
            return

        def parse_loc(loc_str):
            try:
                clean_str = str(loc_str).replace('(', '').replace(')', '').replace(' ', '')
                parts = clean_str.split(',')
                return float(parts[0]), float(parts[1])
            except:
                return np.nan, np.nan
        coords = df_plot[coord_col].apply(parse_loc)
        df_plot['longitude'] = [c[0] for c in coords]
        df_plot['latitude'] = [c[1] for c in coords]

    # 2. 划分海区：中央海区 (Central Basin) 和 沿岸区域 (Coastal Area)
    # 中央海区大致范围：经度 119.2°E - 120.8°E，纬度 38.2°N - 39.2°N
    def assign_region(row):
        lon, lat = row['longitude'], row['latitude']
        if pd.isna(lon) or pd.isna(lat):
            return 'Unknown'
        if 119.2 <= lon <= 120.8 and 38.2 <= lat <= 39.2:
            return 'Central Basin'
        else:
            return 'Coastal Area'
    df_plot['Region'] = df_plot.apply(assign_region, axis=1)

    # 3. 时间处理与排序
    if 'time' not in df_plot.columns:
        print("Error: 'time' column not found in DataFrame.")
        return
    df_plot['time'] = pd.to_datetime(df_plot['time'])
    df_plot = df_plot.sort_values(by='time')

    # 4. 按时间和海区分组求均值
    coastal_data = df_plot[df_plot['Region'] == 'Coastal Area'].groupby('time').mean(numeric_only=True).reset_index()
    central_data = df_plot[df_plot['Region'] == 'Central Basin'].groupby('time').mean(numeric_only=True).reset_index()

    # 5. 内部绘图函数
    def plot_region(data, region_name, filename):
        if data.empty:
            print(f"Warning: No valid data found for {region_name}, skipping plot.")
            return
        fig, ax = plt.subplots(figsize=(16, 10), dpi=600)
        for spine in ax.spines.values():
            spine.set_linewidth(2.5)
        x_vals = range(len(data))
        ax.plot(x_vals, data['nppv'], marker='o', markersize=14, linewidth=4,
                label='In-situ NPP', color='black', linestyle='-')
        ax.plot(x_vals, data['npp_vgpm'], marker='s', markersize=14, linewidth=4,
                label='VGPM Prediction', color='#1f77b4', linestyle='--')
        ax.plot(x_vals, data['npp_rf'], marker='^', markersize=14, linewidth=4,
                label='Random Forest Prediction', color='#d62728', linestyle='-.')
        ax.set_title(f'Average NPP Time Series in {region_name}', fontsize=36, fontweight='bold', pad=25)
        ax.set_xlabel('Time', fontsize=32, fontweight='bold')
        ax.set_ylabel('NPP Value', fontsize=32, fontweight='bold')
        if len(data) > 12:
            tick_idx = np.linspace(0, len(data) - 1, 10, dtype=int)
        else:
            tick_idx = np.arange(len(data))
        time_labels = data['time'].dt.strftime('%Y-%m')
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(time_labels.iloc[tick_idx], rotation=45, ha='right', fontsize=28, fontweight='bold')
        ax.tick_params(axis='y', labelsize=28)
        ax.legend(fontsize=26, loc='best', framealpha=0.9, edgecolor='black')
        ax.grid(True, linestyle='--', alpha=0.5, linewidth=1.5)
        plt.tight_layout()
        save_path = os.path.join(output_dir, filename)
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filename}")

    plot_region(coastal_data, 'Coastal Area', 'Time_Series_Coastal_Area.png')
    plot_region(central_data, 'Central Basin', 'Time_Series_Central_Basin.png')

# ==================== 描述性统计输出函数 ====================
def print_descriptive_statistics(df, output_dir):
    """
    计算并输出主要观测变量的平均值和标准差，同时保存到文本文件。
    """
    # 定义需要统计的变量列表（根据数据中实际存在的列）
    variables = ['nppv', 'thetao', 'kd', 'chl', 'so', 'spco2']
    available_vars = [var for var in variables if var in df.columns]
    
    if not available_vars:
        print("未找到任何需要统计的变量列。")
        return

    # 计算描述性统计
    stats_dict = {}
    for var in available_vars:
        series = df[var].dropna()
        if len(series) > 0:
            stats_dict[var] = {
                'count': len(series),
                'mean': series.mean(),
                'std': series.std()
            }
        else:
            stats_dict[var] = {'count': 0, 'mean': np.nan, 'std': np.nan}

    # 构造输出表格
    print("\n" + "="*70)
    print("主要观测变量描述性统计 (Descriptive Statistics)")
    print("="*70)
    header = f"{'Variable':<12} {'Count':>10} {'Mean':>15} {'Std Dev (SD)':>18}"
    print(header)
    print("-"*70)
    for var, stat in stats_dict.items():
        if stat['count'] > 0:
            print(f"{var:<12} {stat['count']:>10} {stat['mean']:>15.3f} {stat['std']:>18.3f}")
        else:
            print(f"{var:<12} {stat['count']:>10} {'NaN':>15} {'NaN':>18}")
    print("="*70)

    # 保存到文件
    stats_file = os.path.join(output_dir, 'Descriptive_Statistics.txt')
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write("主要观测变量描述性统计\n")
        f.write("生成时间: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + "\n")
        f.write("="*70 + "\n")
        f.write(f"{'Variable':<12} {'Count':>10} {'Mean':>15} {'Std Dev (SD)':>18}\n")
        f.write("-"*70 + "\n")
        for var, stat in stats_dict.items():
            if stat['count'] > 0:
                f.write(f"{var:<12} {stat['count']:>10} {stat['mean']:>15.3f} {stat['std']:>18.3f}\n")
            else:
                f.write(f"{var:<12} {stat['count']:>10} {'NaN':>15} {'NaN':>18}\n")
        f.write("="*70 + "\n")
    print(f"描述性统计已保存至: {stats_file}")

# ==================== MAIN FUNCTION ====================
def main():
    print("="*80)
    print("VGPM Model vs Random Forest Model Performance Comparison Analysis")
    print("="*80)
    print(f"Output Directory: {output_dir}")
    print("="*80)

    # 1. Read data
    print("\n1. Reading data...")
    try:
        df = pd.read_excel('precise_bohai_sea_data.xlsx')
        print(f"Data loaded successfully: {len(df)} rows, {len(df.columns)} columns")
        print(f"Column names: {list(df.columns)}")
    except Exception as e:
        print(f"Failed to read data file: {e}")
        print("Using sample data...")
        np.random.seed(42)
        n_samples = 200
        df = pd.DataFrame({
            'time': pd.date_range('2023-01-01', periods=n_samples, freq='M'),
            'nppv': np.random.uniform(10, 120, n_samples) + 20 * np.sin(np.linspace(0, 4*np.pi, n_samples)),
            'thetao': np.random.uniform(0, 30, n_samples),
            'kd': np.random.uniform(0.08, 0.19, n_samples),
            'chl': np.random.uniform(0.5, 2.5, n_samples),
            'so': np.random.uniform(8, 17, n_samples),
            'spco2': np.random.uniform(22, 53, n_samples),
            'location': [f'Position{i}' for i in range(n_samples)],
            '处理位置': ['(117.7, 38.5)' for _ in range(n_samples)]
        })

    # ========== 新增：输出描述性统计 ==========
    print_descriptive_statistics(df, output_dir)

    # 2. Run VGPM model
    print("\n2. Running VGPM model...")
    df = calibrate_vgpm_model(df)

    # 3. Train Random Forest model
    print("\n3. Training Random Forest model...")
    df, rf_model, scaler = train_random_forest_model(df)

    # 4. Create error distribution plot
    print("\n4. Creating error distribution plot...")
    error_path = create_error_distribution_plot(df)

    # 5. Create comparison plot
    print("\n5. Creating model comparison plot...")
    comparison_path = create_model_comparison_plot(df)

    # 6. Create combined scatter plot with smooth curves
    print("\n6. Creating combined scatter plot with smooth curves...")
    combined_path = create_combined_scatter_plot(df)

    # 7. Create time series comparison plots (Coastal vs Central)
    create_time_series_comparison_plots(df, output_dir)

    # 8. Save results
    print("\n8. Saving results...")
    excel_path = os.path.join(output_dir, 'Model_Comparison_Results.xlsx')
    if len(df) > 10000:
        important_cols = ['time', 'location', 'nppv', 'npp_vgpm', 'npp_rf', 'thetao', 'kd', 'chl', 'so', 'spco2']
        available_cols = [col for col in important_cols if col in df.columns]
        df_to_save = df[available_cols].copy()
    else:
        df_to_save = df.copy()
    df_to_save.to_excel(excel_path, index=False)
    print(f"Results saved as: '{excel_path}'")

    # 9. Save models (if available)
    if rf_model is not None and scaler is not None:
        import joblib
        rf_path = os.path.join(output_dir, 'random_forest_model.pkl')
        scaler_path = os.path.join(output_dir, 'scaler.pkl')
        joblib.dump(rf_model, rf_path)
        joblib.dump(scaler, scaler_path)
        print(f"Random Forest model saved as: '{rf_path}'")
        print(f"Scaler saved as: '{scaler_path}'")

    print("\n" + "="*80)
    print("Analysis completed successfully!")
    print(f"All results saved to: {os.path.abspath(output_dir)}")
    print("="*80)

if __name__ == "__main__":
    main()