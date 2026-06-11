import pandas as pd
import numpy as np
import matplotlib
# 设置非交互式后端以避免警告
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance
from scipy import stats
import joblib
import warnings
import re
import os
from scipy.interpolate import griddata

warnings.filterwarnings('ignore')

# ==================== 全局字体设置 ====================
# 设置所有字体为 Times New Roman，极大增大字号并加粗
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 22               # 基础字号
plt.rcParams['axes.labelsize'] = 30          # 坐标轴标签字号
plt.rcParams['axes.titlesize'] = 32          # 标题字号
plt.rcParams['xtick.labelsize'] = 26         # X轴刻度字号
plt.rcParams['ytick.labelsize'] = 26         # Y轴刻度字号
plt.rcParams['legend.fontsize'] = 26         # 图例字号
plt.rcParams['axes.labelweight'] = 'bold'    # 坐标轴标签加粗
plt.rcParams['axes.titleweight'] = 'bold'    # 标题加粗
plt.rcParams['font.weight'] = 'bold'         # 全局字体加粗
plt.rcParams['axes.linewidth'] = 2.5         # 坐标轴线宽（边框加粗）
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'    # 数学字体保持协调

class NPPVPredictor:
    def __init__(self, data_path=None, output_dir='output_figures'):
        """
        Initialize NPPV predictor
        """
        if data_path:
            try:
                self.data = pd.read_excel(data_path)
                print(f"成功加载数据文件: {data_path}")
                print(f"数据形状: {self.data.shape}")
            except Exception as e:
                print(f"加载数据文件失败: {e}")
                self.data = None
        else:
            self.data = None
        
        # 创建输出目录
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"创建输出目录: {output_dir}")
            
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = ['thetao', 'kd', 'chl', 'so', 'spco2']
        self.target_name = 'nppv'
        self.p_values = {}
        self.corr_p_values = {}
        self.locations = None
        
        self.display_names = {
            'thetao': 'SST',
            'kd': 'KD', 
            'chl': 'Chl-a',
            'so': 'Sal',
            'spco2': 'pCO₂',
            'nppv': 'NPP'
        }
        
    def save_figure(self, fig, filename):
        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=600, bbox_inches='tight')
        print(f"  保存图形: {filename}")
        plt.close(fig)

    def set_spines_linewidth(self, axes, linewidth=2.5):
        if axes is None:
            return
        if isinstance(axes, np.ndarray):
            for ax in axes.flat:
                if ax is not None:
                    for spine in ax.spines.values():
                        spine.set_linewidth(linewidth)
        else:
            for spine in axes.spines.values():
                spine.set_linewidth(linewidth)
        
    def parse_location(self, loc_str):
        if pd.isna(loc_str):
            return None, None
        loc_str = str(loc_str).strip()
        patterns = [
            r'\(([-+]?\d*\.\d+),\s*([-+]?\d*\.\d+)\)',
            r'([-+]?\d*\.\d+)[^\d]*([-+]?\d*\.\d+)',
            r'lon[^\d]*([-+]?\d*\.\d+)[^\d]*lat[^\d]*([-+]?\d*\.\d+)'
        ]
        for pattern in patterns:
            match = re.search(pattern, loc_str)
            if match:
                try:
                    lon = float(match.group(1))
                    lat = float(match.group(2))
                    return lon, lat
                except:
                    continue
        try:
            clean_str = loc_str.replace('(', '').replace(')', '').replace(' ', '')
            parts = clean_str.split(',')
            if len(parts) >= 2:
                lon = float(parts[0])
                lat = float(parts[1])
                return lon, lat
        except:
            pass
        print(f"无法解析位置字符串: {loc_str}")
        return None, None
    
    def extract_locations(self):
        if '处理位置' in self.data.columns:
            locations = []
            valid_count = 0
            for idx, loc_str in enumerate(self.data['处理位置']):
                lon, lat = self.parse_location(loc_str)
                locations.append((lon, lat))
                if lon is not None and lat is not None:
                    valid_count += 1
            self.locations = locations
            self.data['longitude'] = [loc[0] for loc in locations]
            self.data['latitude'] = [loc[1] for loc in locations]
            print(f"成功提取了 {valid_count} 个有效位置 (总共 {len(locations)} 个)")
            if valid_count > 0:
                print("前5个有效位置示例:")
                for i in range(min(5, valid_count)):
                    if locations[i][0] is not None:
                        print(f"  位置 {i+1}: 经度={locations[i][0]:.6f}, 纬度={locations[i][1]:.6f}")
        else:
            print("警告：数据中没有'处理位置'列")
            self.locations = None
    
    def preprocess_data(self):
        print("Starting data preprocessing...")
        if self.data is None:
            print("错误：没有加载数据")
            return False
        self.extract_locations()
        missing_cols = []
        for col in self.feature_names + [self.target_name]:
            if col not in self.data.columns:
                missing_cols.append(col)
        if missing_cols:
            print(f"错误：缺少以下列: {missing_cols}")
            return False
        self.X = self.data[self.feature_names]
        self.y = self.data[self.target_name]
        print(f"特征数据形状: {self.X.shape}")
        print(f"目标变量形状: {self.y.shape}")
        feature_missing = self.X.isnull().sum().sum()
        target_missing = self.y.isnull().sum()
        if feature_missing > 0 or target_missing > 0:
            print(f"警告：存在缺失值 - 特征: {feature_missing}, 目标: {target_missing}")
            mask = ~(self.X.isnull().any(axis=1) | self.y.isnull())
            self.X = self.X[mask]
            self.y = self.y[mask]
            if self.locations:
                self.locations = [loc for i, loc in enumerate(self.locations) if mask.iloc[i]]
            print(f"清理后数据形状: {self.X.shape}")
        return True
    
    def prepare_features(self):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        self.test_indices = self.X_test.index
        self.train_indices = self.X_train.index
        if self.locations:
            self.test_locations = []
            self.train_locations = []
            for i in self.test_indices:
                if i < len(self.locations):
                    self.test_locations.append(self.locations[i])
            for i in self.train_indices:
                if i < len(self.locations):
                    self.train_locations.append(self.locations[i])
            print(f"训练集位置数量: {len(self.train_locations)}")
            print(f"测试集位置数量: {len(self.test_locations)}")
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        print(f"训练集大小: {self.X_train.shape}")
        print(f"测试集大小: {self.X_test.shape}")
    
    def calculate_feature_p_values(self):
        print("\n" + "="*50)
        print("CALCULATING P-VALUES FOR EACH FEATURE")
        print("="*50)
        X_with_const = np.column_stack([np.ones(self.X_train.shape[0]), self.X_train_scaled])
        model = LinearRegression()
        model.fit(self.X_train_scaled, self.y_train)
        y_pred = model.predict(self.X_train_scaled)
        residuals = self.y_train - y_pred
        residual_variance = np.sum(residuals**2) / (len(self.y_train) - len(self.feature_names) - 1)
        XTX_inv = np.linalg.inv(X_with_const.T @ X_with_const)
        standard_errors = np.sqrt(np.diag(XTX_inv) * residual_variance)
        t_stats = model.coef_ / standard_errors[1:]
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), len(self.y_train) - len(self.feature_names) - 1))
        for i, feature in enumerate(self.feature_names):
            self.p_values[feature] = p_values[i]
        print("\nFeature P-values (from linear regression):")
        for feature in self.feature_names:
            display_name = self.display_names.get(feature, feature)
            print(f"  {display_name}: {self.p_values[feature]:.6f}")
        alpha = 0.05
        significant_features = [f for f in self.feature_names if self.p_values[f] < alpha]
        display_significant = [self.display_names.get(f, f) for f in significant_features]
        print(f"\nSignificant features (p < {alpha}): {display_significant}")
    
    def calculate_correlation_p_values(self):
        print("\n" + "="*50)
        print("CALCULATING CORRELATION P-VALUES BETWEEN VARIABLES")
        print("="*50)
        all_variables = self.feature_names + [self.target_name]
        data_all = self.data[all_variables]
        self.corr_p_values = pd.DataFrame(
            np.zeros((len(all_variables), len(all_variables))),
            index=all_variables,
            columns=all_variables
        )
        print("\nSignificant correlation p-values (p < 0.05):")
        significant_count = 0
        for i, var1 in enumerate(all_variables):
            for j, var2 in enumerate(all_variables):
                if i < j:
                    corr, p_value = stats.pearsonr(data_all[var1], data_all[var2])
                    self.corr_p_values.loc[var1, var2] = p_value
                    self.corr_p_values.loc[var2, var1] = p_value
                    if p_value < 0.05:
                        display_var1 = self.display_names.get(var1, var1)
                        display_var2 = self.display_names.get(var2, var2)
                        print(f"  {display_var1} - {display_var2}: p = {p_value:.6f}")
                        significant_count += 1
        if significant_count == 0:
            print("  No significant correlations found (p < 0.05)")
    
    def initialize_models(self):
        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Support Vector Regression': SVR(kernel='rbf', C=1.0),
            'Neural Network': MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
        }
    
    def train_and_evaluate_models(self):
        print("\nStarting model training and evaluation...")
        print("="*50)
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression', 'Support Vector Regression', 'Neural Network']:
                X_train_used = self.X_train_scaled
                X_test_used = self.X_test_scaled
            else:
                X_train_used = self.X_train
                X_test_used = self.X_test
            model.fit(X_train_used, self.y_train)
            y_train_pred = model.predict(X_train_used)
            y_test_pred = model.predict(X_test_used)
            train_mse = mean_squared_error(self.y_train, y_train_pred)
            train_rmse = np.sqrt(train_mse)
            train_mae = mean_absolute_error(self.y_train, y_train_pred)
            train_r2 = r2_score(self.y_train, y_train_pred)
            test_mse = mean_squared_error(self.y_test, y_test_pred)
            test_rmse = np.sqrt(test_mse)
            test_mae = mean_absolute_error(self.y_test, y_test_pred)
            test_r2 = r2_score(self.y_test, y_test_pred)
            cv_scores = cross_val_score(model, X_train_used, self.y_train, cv=5, scoring='r2')
            self.results[name] = {
                'model': model,
                'train_mse': train_mse,
                'train_rmse': train_rmse,
                'train_mae': train_mae,
                'train_r2': train_r2,
                'test_mse': test_mse,
                'test_rmse': test_rmse,
                'test_mae': test_mae,
                'test_r2': test_r2,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'train_predictions': y_train_pred,
                'test_predictions': y_test_pred,
                'uses_scaled_data': name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression', 'Support Vector Regression', 'Neural Network']
            }
            print(f"{name} results:")
            print(f"  Training Set - R²: {train_r2:.4f}, RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}")
            print(f"  Test Set - R²: {test_r2:.4f}, RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}")
            print(f"  Cross-validation R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    def find_best_model(self):
        best_model_name = None
        best_r2 = -float('inf')
        for name, result in self.results.items():
            if result['test_r2'] > best_r2:
                best_r2 = result['test_r2']
                best_model_name = name
        self.best_model_name = best_model_name
        if best_model_name:
            self.best_model = self.results[best_model_name]['model']
            self.best_model_uses_scaled = self.results[best_model_name]['uses_scaled_data']
        return best_model_name, self.results.get(best_model_name, {})
    
    def print_detailed_metrics(self):
        print("\n" + "="*80)
        print("DETAILED PERFORMANCE METRICS FOR ALL MODELS")
        print("="*80)
        header = f"{'Model':<25} {'Set':<10} {'R²':<10} {'RMSE':<12} {'MAE':<12} {'MSE':<12}"
        print(header)
        print("-" * 80)
        for name, result in self.results.items():
            train_line = f"{name:<25} {'Train':<10} {result['train_r2']:<10.4f} {result['train_rmse']:<12.4f} {result['train_mae']:<12.4f} {result['train_mse']:<12.4f}"
            print(train_line)
            test_line = f"{'':<25} {'Test':<10} {result['test_r2']:<10.4f} {result['test_rmse']:<12.4f} {result['test_mae']:<12.4f} {result['test_mse']:<12.4f}"
            print(test_line)
            cv_mean_str = f"{result['cv_mean']:.4f}"
            cv_std_str = f"{result['cv_std']:.4f}"
            cv_line = f"{'':<25} {'CV-R²':<10} {cv_mean_str} ± {cv_std_str:<12}"
            print(cv_line)
            print("-" * 80)
    
    def plot_comparison_metrics(self):
        fig, axes = plt.subplots(2, 2, figsize=(22, 20), dpi=600)
        self.set_spines_linewidth(axes, linewidth=2.5)
        models_names = list(self.results.keys())
        short_names = {
            'Linear Regression': 'Linear',
            'Ridge Regression': 'Ridge',
            'Lasso Regression': 'Lasso', 
            'Random Forest': 'RF',
            'Gradient Boosting': 'GB',
            'Support Vector Regression': 'SVR',
            'Neural Network': 'NN'
        }
        display_names = [short_names.get(name, name) for name in models_names]
        train_r2_scores = [self.results[name]['train_r2'] for name in models_names]
        bars1 = axes[0, 0].bar(display_names, train_r2_scores, color='lightblue', alpha=0.7)
        axes[0, 0].set_ylabel('R² Score', fontsize=30, fontweight='bold')
        axes[0, 0].tick_params(axis='x', rotation=45, labelsize=26)
        axes[0, 0].tick_params(axis='y', labelsize=26)
        for bar in bars1:
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=22, fontweight='bold')
        test_r2_scores = [self.results[name]['test_r2'] for name in models_names]
        bars2 = axes[0, 1].bar(display_names, test_r2_scores, color='lightcoral', alpha=0.7)
        axes[0, 1].set_ylabel('R² Score', fontsize=30, fontweight='bold')
        axes[0, 1].tick_params(axis='x', rotation=45, labelsize=26)
        axes[0, 1].tick_params(axis='y', labelsize=26)
        for bar in bars2:
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=22, fontweight='bold')
        train_rmse_scores = [self.results[name]['train_rmse'] for name in models_names]
        bars3 = axes[1, 0].bar(display_names, train_rmse_scores, color='lightgreen', alpha=0.7)
        axes[1, 0].set_ylabel('RMSE', fontsize=30, fontweight='bold')
        axes[1, 0].tick_params(axis='x', rotation=45, labelsize=26)
        axes[1, 0].tick_params(axis='y', labelsize=26)
        for bar in bars3:
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=22, fontweight='bold')
        test_rmse_scores = [self.results[name]['test_rmse'] for name in models_names]
        bars4 = axes[1, 1].bar(display_names, test_rmse_scores, color='orange', alpha=0.7)
        axes[1, 1].set_ylabel('RMSE', fontsize=30, fontweight='bold')
        axes[1, 1].tick_params(axis='x', rotation=45, labelsize=26)
        axes[1, 1].tick_params(axis='y', labelsize=26)
        for bar in bars4:
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=22, fontweight='bold')
        plt.tight_layout(pad=4.0)
        self.save_figure(fig, 'training_test_comparison.png')
        fig2, ax = plt.subplots(figsize=(18, 14), dpi=600)
        self.set_spines_linewidth(ax, linewidth=2.5)
        x = np.arange(len(display_names))
        width = 0.35
        bars1 = ax.bar(x - width/2, train_r2_scores, width, label='Training R²', color='lightblue')
        bars2 = ax.bar(x + width/2, test_r2_scores, width, label='Test R²', color='lightcoral')
        ax.set_xlabel('Models', fontsize=30, fontweight='bold')
        ax.set_ylabel('R² Score', fontsize=30, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(display_names, rotation=45, fontsize=26, fontweight='bold')
        ax.tick_params(axis='y', labelsize=26)
        ax.legend(fontsize=26)
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=22, fontweight='bold')
        plt.tight_layout()
        self.save_figure(fig2, 'training_vs_test_r2_comparison.png')
    
    def plot_metrics_table(self):
        fig, ax = plt.subplots(figsize=(18, 14), dpi=600)
        ax.axis('tight')
        ax.axis('off')
        table_data = []
        headers = ['Model', 'Train R²', 'Test R²', 'Train RMSE', 'Test RMSE', 'Train MAE', 'Test MAE']
        for name, result in self.results.items():
            row = [
                name,
                f"{result['train_r2']:.4f}",
                f"{result['test_r2']:.4f}", 
                f"{result['train_rmse']:.4f}",
                f"{result['test_rmse']:.4f}",
                f"{result['train_mae']:.4f}",
                f"{result['test_mae']:.4f}"
            ]
            table_data.append(row)
        table = ax.table(cellText=table_data, colLabels=headers, 
                        loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(18)
        table.scale(1.2, 2.2)
        for i in range(len(headers)):
            cell = table[(0, i)]
            cell.set_facecolor('#4F81BD')
            cell.set_text_props(weight='bold', color='white', size=20)
        for i in range(1, len(table_data) + 1):
            color = '#DCE6F1' if i % 2 == 0 else '#EBF1DE'
            for j in range(len(headers)):
                cell = table[(i, j)]
                cell.set_facecolor(color)
                cell.set_text_props(size=16)
        plt.tight_layout()
        self.save_figure(fig, 'model_performance_table.png')
    
    def plot_feature_p_values(self):
        if not self.p_values:
            print("没有p-values数据可用")
            return
        fig, ax = plt.subplots(figsize=(14, 10), dpi=600)
        self.set_spines_linewidth(ax, linewidth=2.5)
        features = list(self.p_values.keys())
        p_values = list(self.p_values.values())
        display_features = [self.display_names.get(f, f) for f in features]
        colors = ['red' if p < 0.05 else 'blue' for p in p_values]
        bars = ax.bar(display_features, p_values, color=colors, alpha=0.7)
        ax.axhline(y=0.05, color='red', linestyle='--', linewidth=2.5, label='Significance level (p=0.05)')
        ax.axhline(y=0.01, color='green', linestyle='--', linewidth=2.5, label='High significance (p=0.01)')
        ax.set_ylabel('P-value', fontsize=30, fontweight='bold')
        ax.set_ylim([0, max(p_values) * 1.2])
        ax.tick_params(axis='x', labelsize=26, rotation=45)
        ax.tick_params(axis='y', labelsize=26)
        ax.legend(fontsize=26)
        for bar, p_val in zip(bars, p_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{p_val:.4f}', ha='center', va='bottom', fontsize=22, fontweight='bold')
        for i, p_val in enumerate(p_values):
            if p_val < 0.001:
                ax.text(i, p_val * 1.1, '***', ha='center', fontsize=24, fontweight='bold')
            elif p_val < 0.01:
                ax.text(i, p_val * 1.1, '**', ha='center', fontsize=24, fontweight='bold')
            elif p_val < 0.05:
                ax.text(i, p_val * 1.1, '*', ha='center', fontsize=24, fontweight='bold')
        plt.tight_layout()
        self.save_figure(fig, 'feature_p_values.png')
    
    def plot_correlation_composite_heatmap(self):
        all_variables = self.feature_names + [self.target_name]
        data_all = self.data[all_variables]
        n_vars = len(all_variables)
        corr_matrix = data_all.corr()
        p_value_matrix = pd.DataFrame(
            np.zeros((n_vars, n_vars)),
            index=all_variables,
            columns=all_variables
        )
        for i, var1 in enumerate(all_variables):
            for j, var2 in enumerate(all_variables):
                if i != j:
                    corr, p_value = stats.pearsonr(data_all[var1], data_all[var2])
                    p_value_matrix.loc[var1, var2] = p_value
                else:
                    p_value_matrix.loc[var1, var2] = 1.0
        fig, ax = plt.subplots(figsize=(26, 24), dpi=600)
        display_names = [self.display_names.get(var, var) for var in all_variables]
        cmap_corr = sns.diverging_palette(240, 10, as_cmap=True)
        corr_lower = corr_matrix.copy()
        corr_lower.values[np.triu_indices_from(corr_lower, k=1)] = np.nan
        im_corr = ax.imshow(corr_lower, cmap=cmap_corr, vmin=-1, vmax=1, aspect='auto', alpha=0.9)
        log_p_matrix = -np.log10(p_value_matrix.replace(0, 1e-10).values)
        colors_p = [(0.9, 0.95, 0.9), (0.7, 0.9, 0.7), (0.5, 0.8, 0.5), 
                   (0.9, 0.9, 0.5), (1.0, 0.8, 0.5), (1.0, 0.6, 0.4)]
        n_bins = 100
        from matplotlib.colors import LinearSegmentedColormap
        cmap_p = LinearSegmentedColormap.from_list('p_cmap', colors_p, N=n_bins)
        log_p_upper = np.full((n_vars, n_vars), np.nan)
        for i in range(n_vars):
            for j in range(n_vars):
                if i < j:
                    log_p_upper[i, j] = log_p_matrix[i, j]
        im_p = ax.imshow(log_p_upper, cmap=cmap_p, vmin=0, vmax=10, aspect='auto', alpha=0.9)
        ax.set_xticks(np.arange(n_vars))
        ax.set_yticks(np.arange(n_vars))
        ax.set_xticklabels(display_names, fontsize=36, rotation=45, ha='right', fontweight='bold')
        ax.set_yticklabels(display_names, fontsize=36, fontweight='bold')
        ax.set_xticks(np.arange(n_vars+1)-0.5, minor=True)
        ax.set_yticks(np.arange(n_vars+1)-0.5, minor=True)
        ax.grid(which="minor", color="lightgray", linestyle='-', linewidth=1, alpha=0.5)
        for spine in ax.spines.values():
            spine.set_linewidth(2.5)
        for i in range(n_vars):
            for j in range(n_vars):
                if i > j:
                    value = corr_matrix.iloc[i, j]
                    bg_color = im_corr.get_cmap()(im_corr.norm(value))
                    brightness = 0.299*bg_color[0] + 0.587*bg_color[1] + 0.114*bg_color[2]
                    text_color = 'black' if brightness > 0.5 else 'white'
                    ax.text(j, i, f'{value:.2f}', ha='center', va='center', 
                           color=text_color, fontsize=32, fontweight='bold')
                elif i < j:
                    p_val = p_value_matrix.iloc[i, j]
                    if p_val < 0.001:
                        star_mark = '***'
                    elif p_val < 0.01:
                        star_mark = '**'
                    elif p_val < 0.05:
                        star_mark = '*'
                    else:
                        star_mark = ''
                    bg_color = im_p.get_cmap()(im_p.norm(log_p_matrix[i, j]))
                    brightness = 0.299*bg_color[0] + 0.587*bg_color[1] + 0.114*bg_color[2]
                    text_color = 'black' if brightness > 0.6 else 'white'
                    if p_val < 0.001:
                        text = f'{p_val:.1e}\n{star_mark}'
                    else:
                        text = f'{p_val:.3f}\n{star_mark}'
                    ax.text(j, i, text, ha='center', va='center', 
                           color=text_color, fontsize=28, fontweight='bold')
                else:
                    ax.text(j, i, display_names[i], ha='center', va='center', 
                           fontsize=38, fontweight='bold', color='navy')
        cbar_corr = plt.colorbar(im_corr, ax=ax, fraction=0.046, pad=0.04)
        cbar_corr.set_label('Correlation Coefficient (r)', fontsize=30, fontweight='bold')
        cbar_corr.ax.tick_params(labelsize=26)
        cbar_p = plt.colorbar(im_p, ax=ax, fraction=0.046, pad=0.12)
        cbar_p.set_label('-log10(p-value)', fontsize=30, fontweight='bold')
        cbar_p.ax.tick_params(labelsize=26)
        # 移除最上方的文字注解（原 fig.text 部分已注释）
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        self.save_figure(fig, 'correlation_diagonal_split_clean.png')
        print("\n" + "="*60)
        print("CORRELATION MATRIX")
        print("="*60)
        print(corr_matrix.round(3))
        print("\n" + "="*60)
        print("SIGNIFICANT CORRELATIONS (p < 0.05)")
        print("="*60)
        significant_count = 0
        for i, var1 in enumerate(all_variables):
            for j, var2 in enumerate(all_variables):
                if i < j:
                    corr_value = corr_matrix.loc[var1, var2]
                    p_value = p_value_matrix.loc[var1, var2]
                    if p_value < 0.05:
                        significance = '***' if p_value < 0.001 else ('**' if p_value < 0.01 else '*')
                        display_var1 = self.display_names.get(var1, var1)
                        display_var2 = self.display_names.get(var2, var2)
                        print(f"{display_var1} - {display_var2}: "
                              f"r = {corr_value:.3f}, p = {p_value:.6f} {significance}")
                        significant_count += 1
        if significant_count == 0:
            print("No significant correlations found (p < 0.05)")
        print("\n" + "="*60)
        print("CORRELATIONS WITH NPP")
        print("="*60)
        for var in self.feature_names:
            corr_value = corr_matrix.loc[var, 'nppv']
            p_value = p_value_matrix.loc[var, 'nppv']
            significance = '***' if p_value < 0.001 else ('**' if p_value < 0.01 else ('*' if p_value < 0.05 else ''))
            display_var = self.display_names.get(var, var)
            print(f"{display_var} - NPP: "
                  f"r = {corr_value:.3f}, p = {p_value:.6f} {significance}")
    
    def plot_results(self):
        fig1, axes1 = plt.subplots(2, 2, figsize=(22, 20), dpi=600)
        self.set_spines_linewidth(axes1, linewidth=2.5)
        models_names = list(self.results.keys())
        short_names = {
            'Linear Regression': 'Linear',
            'Ridge Regression': 'Ridge',
            'Lasso Regression': 'Lasso', 
            'Random Forest': 'RF',
            'Gradient Boosting': 'GB',
            'Support Vector Regression': 'SVR',
            'Neural Network': 'NN'
        }
        display_names = [short_names.get(name, name) for name in models_names]
        train_r2_scores = [self.results[name]['train_r2'] for name in models_names]
        test_r2_scores = [self.results[name]['test_r2'] for name in models_names]
        train_rmse_scores = [self.results[name]['train_rmse'] for name in models_names]
        test_rmse_scores = [self.results[name]['test_rmse'] for name in models_names]
        axes1[0, 0].bar(display_names, train_r2_scores, color='skyblue', alpha=0.7, label='Training')
        axes1[0, 0].set_ylabel('R² Score', fontsize=30, fontweight='bold')
        axes1[0, 0].tick_params(axis='x', rotation=45, labelsize=26)
        axes1[0, 0].tick_params(axis='y', labelsize=26)
        axes1[0, 1].bar(display_names, test_r2_scores, color='lightcoral', alpha=0.7, label='Test')
        axes1[0, 1].set_ylabel('R² Score', fontsize=30, fontweight='bold')
        axes1[0, 1].tick_params(axis='x', rotation=45, labelsize=26)
        axes1[0, 1].tick_params(axis='y', labelsize=26)
        axes1[1, 0].bar(display_names, train_rmse_scores, color='lightgreen', alpha=0.7, label='Training')
        axes1[1, 0].set_ylabel('RMSE', fontsize=30, fontweight='bold')
        axes1[1, 0].tick_params(axis='x', rotation=45, labelsize=26)
        axes1[1, 0].tick_params(axis='y', labelsize=26)
        axes1[1, 1].bar(display_names, test_rmse_scores, color='orange', alpha=0.7, label='Test')
        axes1[1, 1].set_ylabel('RMSE', fontsize=30, fontweight='bold')
        axes1[1, 1].tick_params(axis='x', rotation=45, labelsize=26)
        axes1[1, 1].tick_params(axis='y', labelsize=26)
        plt.tight_layout(pad=4.0)
        self.save_figure(fig1, 'model_performance_comparison.png')
        n_models = len(self.results)
        n_rows = (n_models + 1) // 2
        fig2, axes2 = plt.subplots(n_rows, 2, figsize=(28, 16 * n_rows), dpi=600)
        self.set_spines_linewidth(axes2, linewidth=2.5)
        if n_rows == 1:
            axes2 = axes2.reshape(1, -1)
        for idx, (name, result) in enumerate(self.results.items()):
            row_idx = idx // 2
            col_idx = idx % 2
            y_test_pred = result['test_predictions']
            axes2[row_idx, col_idx].scatter(self.y_test, y_test_pred, color='#1f77b4', alpha=0.7, s=100, edgecolor='k', linewidth=0.5)
            axes2[row_idx, col_idx].plot([self.y_test.min(), self.y_test.max()], 
                                        [self.y_test.min(), self.y_test.max()], 'r--', lw=3)
            axes2[row_idx, col_idx].set_xlabel('Actual Values', fontsize=30, fontweight='bold')
            axes2[row_idx, col_idx].set_ylabel('Predicted Values', fontsize=30, fontweight='bold')
            model_short_name = short_names.get(name, name)
            axes2[row_idx, col_idx].set_title(f'{model_short_name}', fontsize=32, pad=15, fontweight='bold')
            axes2[row_idx, col_idx].tick_params(axis='both', labelsize=26)
            axes2[row_idx, col_idx].grid(True, alpha=0.3, linestyle='--')
            text_str = f"R² = {result['test_r2']:.3f}\nRMSE = {result['test_rmse']:.3f}"
            axes2[row_idx, col_idx].text(0.05, 0.95, text_str, transform=axes2[row_idx, col_idx].transAxes,
                                        fontsize=24, verticalalignment='top', fontweight='bold',
                                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        for idx in range(n_models, n_rows * 2):
            row_idx = idx // 2
            col_idx = idx % 2
            axes2[row_idx, col_idx].set_visible(False)
        plt.tight_layout()
        self.save_figure(fig2, 'predictions_vs_actuals.png')
        fig3, ax3 = plt.subplots(figsize=(16, 14), dpi=600)
        self.set_spines_linewidth(ax3, linewidth=2.5)
        if 'Random Forest' in self.models:
            rf_model = self.models['Random Forest']
            feature_importance = rf_model.feature_importances_
            feature_names = self.X.columns
            indices = np.argsort(feature_importance)[::-1]
            display_feature_names = [self.display_names.get(feature_names[i], feature_names[i]) for i in indices]
            bars = ax3.bar(range(len(feature_importance)), feature_importance[indices], color='skyblue')
            ax3.set_ylabel('Feature Importance', fontsize=30, fontweight='bold')
            ax3.set_xticks(range(len(feature_importance)))
            ax3.set_xticklabels(display_feature_names, rotation=45, fontsize=26, fontweight='bold')
            ax3.tick_params(axis='y', labelsize=26)
            # 去除柱子上方的数字标签（已删除）
        plt.tight_layout()
        self.save_figure(fig3, 'random_forest_feature_importance.png')
    
    def plot_combined_error_part1(self):
        """第一张误差分析图：A-绝对误差空间分布, B-相对误差空间分布, C-误差箱线图"""
        if not self.locations or self.best_model_name is None:
            print("无法绘制组合误差分析图：缺少位置信息或最佳模型")
            return
        best_result = self.results[self.best_model_name]
        y_test_pred = best_result['test_predictions']
        y_test_actual = self.y_test.values
        min_len = min(len(y_test_pred), len(y_test_actual), len(self.test_locations))
        y_test_pred = y_test_pred[:min_len]
        y_test_actual = y_test_actual[:min_len]
        test_locations = self.test_locations[:min_len]
        absolute_errors = y_test_pred - y_test_actual
        relative_errors = (absolute_errors / (np.abs(y_test_actual) + 1e-10)) * 100
        error_data = pd.DataFrame({
            'longitude': [loc[0] for loc in test_locations if loc is not None and loc[0] is not None],
            'latitude': [loc[1] for loc in test_locations if loc is not None and loc[1] is not None],
            'absolute_error': absolute_errors[:len(test_locations)],
            'relative_error': relative_errors[:len(test_locations)]
        }).dropna(subset=['longitude', 'latitude'])
        if len(error_data) == 0:
            print("没有有效的空间位置数据可用于绘图")
            return
        bohai_bounds = {'lon_min': 117.5, 'lon_max': 122.5, 'lat_min': 37.0, 'lat_max': 41.0}
        bohai_data = error_data[
            (error_data['longitude'] >= bohai_bounds['lon_min']) &
            (error_data['longitude'] <= bohai_bounds['lon_max']) &
            (error_data['latitude'] >= bohai_bounds['lat_min']) &
            (error_data['latitude'] <= bohai_bounds['lat_max'])
        ]
        if len(bohai_data) == 0:
            bohai_data = error_data
        fig, axes = plt.subplots(1, 3, figsize=(30, 12), dpi=600)
        self.set_spines_linewidth(axes, linewidth=2.5)
        # A: 绝对误差空间分布
        ax_a = axes[0]
        sc_a = ax_a.scatter(bohai_data['longitude'], bohai_data['latitude'], 
                           c=bohai_data['absolute_error'], cmap='coolwarm', s=150, alpha=0.8, edgecolor='k', linewidth=0.5)
        ax_a.set_xlabel('Longitude', fontsize=30, fontweight='bold')
        ax_a.set_ylabel('Latitude', fontsize=30, fontweight='bold')
        cbar_a = plt.colorbar(sc_a, ax=ax_a)
        cbar_a.set_label('Absolute Error (Predicted - Actual)', fontsize=26, fontweight='bold')
        cbar_a.ax.tick_params(labelsize=24)
        ax_a.grid(True, alpha=0.3)
        ax_a.tick_params(axis='both', labelsize=26)
        ax_a.text(0.02, 0.98, 'A', transform=ax_a.transAxes, fontsize=36, fontweight='bold', va='top', ha='left')
        # B: 相对误差空间分布
        ax_b = axes[1]
        sc_b = ax_b.scatter(bohai_data['longitude'], bohai_data['latitude'], 
                           c=bohai_data['relative_error'], cmap='RdBu_r', s=150, alpha=0.8, edgecolor='k', linewidth=0.5,
                           vmin=-100, vmax=100)
        ax_b.set_xlabel('Longitude', fontsize=30, fontweight='bold')
        ax_b.set_ylabel('Latitude', fontsize=30, fontweight='bold')
        cbar_b = plt.colorbar(sc_b, ax=ax_b)
        cbar_b.set_label('Relative Error (%)', fontsize=26, fontweight='bold')
        cbar_b.ax.tick_params(labelsize=24)
        ax_b.grid(True, alpha=0.3)
        ax_b.tick_params(axis='both', labelsize=26)
        ax_b.text(0.02, 0.98, 'B', transform=ax_b.transAxes, fontsize=36, fontweight='bold', va='top', ha='left')
        # C: 误差箱线图
        ax_c = axes[2]
        error_types = ['Absolute Error', '|Absolute Error|', 'Relative Error', '|Relative Error|']
        error_values = [
            bohai_data['absolute_error'],
            bohai_data['absolute_error'].abs(),
            bohai_data['relative_error'],
            bohai_data['relative_error'].abs()
        ]
        boxplot = ax_c.boxplot(error_values, labels=error_types, patch_artist=True)
        colors = ['lightblue', 'lightgreen', 'lightcoral', 'orange']
        for patch, color in zip(boxplot['boxes'], colors):
            patch.set_facecolor(color)
        ax_c.set_ylabel('Error Value', fontsize=30, fontweight='bold')
        ax_c.grid(True, alpha=0.3, axis='y')
        ax_c.tick_params(axis='x', rotation=15, labelsize=26)
        ax_c.tick_params(axis='y', labelsize=26)
        ax_c.text(0.02, 0.98, 'C', transform=ax_c.transAxes, fontsize=36, fontweight='bold', va='top', ha='left')
        plt.tight_layout(pad=4.0)
        self.save_figure(fig, 'combined_error_part1_ABC.png')
        print("已生成误差分析图第一部分: combined_error_part1_ABC.png")
    
    def plot_combined_error_part2(self):
        """第二张误差分析图：A-绝对误差插值热力图, B-绝对误差直方图, C-相对误差直方图"""
        if not self.locations or self.best_model_name is None:
            print("无法绘制组合误差分析图：缺少位置信息或最佳模型")
            return
        best_result = self.results[self.best_model_name]
        y_test_pred = best_result['test_predictions']
        y_test_actual = self.y_test.values
        min_len = min(len(y_test_pred), len(y_test_actual), len(self.test_locations))
        y_test_pred = y_test_pred[:min_len]
        y_test_actual = y_test_actual[:min_len]
        test_locations = self.test_locations[:min_len]
        absolute_errors = y_test_pred - y_test_actual
        relative_errors = (absolute_errors / (np.abs(y_test_actual) + 1e-10)) * 100
        error_data = pd.DataFrame({
            'longitude': [loc[0] for loc in test_locations if loc is not None and loc[0] is not None],
            'latitude': [loc[1] for loc in test_locations if loc is not None and loc[1] is not None],
            'absolute_error': absolute_errors[:len(test_locations)],
            'relative_error': relative_errors[:len(test_locations)]
        }).dropna(subset=['longitude', 'latitude'])
        if len(error_data) == 0:
            print("没有有效的空间位置数据可用于绘图")
            return
        bohai_bounds = {'lon_min': 117.5, 'lon_max': 122.5, 'lat_min': 37.0, 'lat_max': 41.0}
        bohai_data = error_data[
            (error_data['longitude'] >= bohai_bounds['lon_min']) &
            (error_data['longitude'] <= bohai_bounds['lon_max']) &
            (error_data['latitude'] >= bohai_bounds['lat_min']) &
            (error_data['latitude'] <= bohai_bounds['lat_max'])
        ]
        if len(bohai_data) == 0:
            bohai_data = error_data
        # 插值网格
        grid_size = 100
        lon_min, lon_max = bohai_data['longitude'].min(), bohai_data['longitude'].max()
        lat_min, lat_max = bohai_data['latitude'].min(), bohai_data['latitude'].max()
        lon_buffer = (lon_max - lon_min) * 0.1
        lat_buffer = (lat_max - lat_min) * 0.1
        lon_grid = np.linspace(lon_min - lon_buffer, lon_max + lon_buffer, grid_size)
        lat_grid = np.linspace(lat_min - lat_buffer, lat_max + lat_buffer, grid_size)
        lon_mesh, lat_mesh = np.meshgrid(lon_grid, lat_grid)
        if len(bohai_data) > 5:
            try:
                abs_error_grid = griddata(
                    (bohai_data['longitude'], bohai_data['latitude']),
                    bohai_data['absolute_error'],
                    (lon_mesh, lat_mesh),
                    method='linear',
                    fill_value=np.nan
                )
            except:
                abs_error_grid = np.full_like(lon_mesh, np.nan)
        else:
            abs_error_grid = np.full_like(lon_mesh, np.nan)
        fig, axes = plt.subplots(1, 3, figsize=(30, 12), dpi=600)
        self.set_spines_linewidth(axes, linewidth=2.5)
        # A: 绝对误差插值热力图
        ax_a = axes[0]
        if not np.all(np.isnan(abs_error_grid)):
            im_a = ax_a.pcolormesh(lon_mesh, lat_mesh, abs_error_grid, cmap='coolwarm', shading='auto', alpha=0.7)
            ax_a.scatter(bohai_data['longitude'], bohai_data['latitude'], c='black', s=50, alpha=0.5, edgecolor='white', linewidth=0.5)
            cbar_a = plt.colorbar(im_a, ax=ax_a)
            cbar_a.set_label('Absolute Error', fontsize=26, fontweight='bold')
            cbar_a.ax.tick_params(labelsize=24)
        else:
            sc_a = ax_a.scatter(bohai_data['longitude'], bohai_data['latitude'], 
                               c=bohai_data['absolute_error'], cmap='coolwarm', s=150, alpha=0.8)
            cbar_a = plt.colorbar(sc_a, ax=ax_a)
            cbar_a.set_label('Absolute Error', fontsize=26, fontweight='bold')
            cbar_a.ax.tick_params(labelsize=24)
        ax_a.set_xlabel('Longitude', fontsize=30, fontweight='bold')
        ax_a.set_ylabel('Latitude', fontsize=30, fontweight='bold')
        ax_a.grid(True, alpha=0.3)
        ax_a.tick_params(axis='both', labelsize=26)
        ax_a.text(0.02, 0.98, 'A', transform=ax_a.transAxes, fontsize=36, fontweight='bold', va='top', ha='left')
        # B: 绝对误差直方图
        ax_b = axes[1]
        ax_b.hist(bohai_data['absolute_error'], bins=30, alpha=0.7, color='steelblue', 
                 edgecolor='black', density=True)
        ax_b.axvline(x=0, color='red', linestyle='--', linewidth=2.5, label='Zero Error')
        ax_b.axvline(x=bohai_data['absolute_error'].mean(), color='green', 
                    linestyle='-', linewidth=2.5, label=f'Mean: {bohai_data["absolute_error"].mean():.3f}')
        ax_b.set_xlabel('Absolute Error', fontsize=30, fontweight='bold')
        ax_b.set_ylabel('Density', fontsize=30, fontweight='bold')
        ax_b.legend(fontsize=26)
        ax_b.grid(True, alpha=0.3)
        ax_b.tick_params(axis='both', labelsize=26)
        ax_b.text(0.02, 0.98, 'B', transform=ax_b.transAxes, fontsize=36, fontweight='bold', va='top', ha='left')
        # C: 相对误差直方图
        ax_c = axes[2]
        ax_c.hist(bohai_data['relative_error'], bins=30, alpha=0.7, color='coral', 
                 edgecolor='black', density=True)
        ax_c.axvline(x=0, color='red', linestyle='--', linewidth=2.5, label='Zero Error')
        ax_c.axvline(x=bohai_data['relative_error'].mean(), color='green', 
                    linestyle='-', linewidth=2.5, label=f'Mean: {bohai_data["relative_error"].mean():.3f}%')
        ax_c.set_xlabel('Relative Error (%)', fontsize=30, fontweight='bold')
        ax_c.set_ylabel('Density', fontsize=30, fontweight='bold')
        ax_c.legend(fontsize=26)
        ax_c.grid(True, alpha=0.3)
        ax_c.tick_params(axis='both', labelsize=26)
        ax_c.text(0.02, 0.98, 'C', transform=ax_c.transAxes, fontsize=36, fontweight='bold', va='top', ha='left')
        plt.tight_layout(pad=4.0)
        self.save_figure(fig, 'combined_error_part2_ABC.png')
        print("已生成误差分析图第二部分: combined_error_part2_ABC.png")
    
    def save_model(self):
        if self.best_model:
            model_path = os.path.join(self.output_dir, 'best_nppv_model.pkl')
            joblib.dump(self.best_model, model_path)
            print(f"\n最佳模型保存为 '{model_path}'")
            scaler_path = os.path.join(self.output_dir, 'feature_scaler.pkl')
            joblib.dump(self.scaler, scaler_path)
            print(f"特征标准化器保存为 '{scaler_path}'")
        else:
            print("没有最佳模型可保存")
    
    def run_complete_analysis(self):
        print("NPP and Environmental Variables Relationship Analysis")
        print("="*50)
        print(f"输出目录: {self.output_dir}")
        if not self.preprocess_data():
            print("数据预处理失败，请检查数据文件")
            return None, None
        self.prepare_features()
        self.calculate_feature_p_values()
        self.calculate_correlation_p_values()
        self.initialize_models()
        self.train_and_evaluate_models()
        best_name, best_result = self.find_best_model()
        print(f"\n{'='*50}")
        print(f"最佳模型: {best_name}")
        print(f"最佳测试集 R² 分数: {best_result.get('test_r2', 'N/A'):.4f}")
        print(f"最佳测试集 RMSE: {best_result.get('test_rmse', 'N/A'):.4f}")
        print(f"{'='*50}")
        self.print_detailed_metrics()
        print("\n开始生成图表...")
        print(f"所有图表将保存到目录: {self.output_dir}")
        self.plot_comparison_metrics()
        self.plot_metrics_table()
        self.plot_results()
        self.plot_feature_p_values()
        self.plot_correlation_composite_heatmap()
        if self.locations and self.best_model_name:
            print("\n" + "="*50)
            print("创建误差分析图（两部分）")
            print("="*50)
            self.plot_combined_error_part1()
            self.plot_combined_error_part2()
        else:
            print("\n无法创建误差分析图：缺少位置信息或最佳模型")
        self.save_model()
        print("\n分析完成！")
        print(f"所有文件已保存到目录: {self.output_dir}")
        print("生成的文件列表:")
        files = os.listdir(self.output_dir)
        for i, file in enumerate(sorted(files), 1):
            print(f"  {i:2d}. {file}")
        return best_name, best_result

if __name__ == "__main__":
    output_dir = 'output_figures'
    predictor = NPPVPredictor('precise_bohai_sea_data.xlsx', output_dir=output_dir)
    best_model, best_results = predictor.run_complete_analysis()