import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy import stats
import warnings
import os
import re
from datetime import datetime

warnings.filterwarnings('ignore')

# ==================== Global font settings ====================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 22
plt.rcParams['axes.labelsize'] = 30
plt.rcParams['axes.titlesize'] = 32
plt.rcParams['xtick.labelsize'] = 26
plt.rcParams['ytick.labelsize'] = 26
plt.rcParams['legend.fontsize'] = 26
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.linewidth'] = 2.5
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'


class NPPVPredictor:
    def __init__(self, data_path=None, output_dir='output_figures', date_column='date'):
        """
        Initialize NPPV predictor with seasonal analysis support.

        Parameters:
        -----------
        data_path : str, optional
            Path to Excel data file; if None, generate sample data
        output_dir : str
            Output directory for figures
        date_column : str
            Name of the column containing date information, default 'date'
        """
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        self.date_column = date_column
        self.feature_names = ['thetao', 'kd', 'chl', 'so', 'spco2']
        self.target_name = 'nppv'
        self.display_names = {
            'thetao': 'SST',
            'kd': 'KD',
            'chl': 'Chl-a',
            'so': 'Sal',
            'spco2': 'pCO2',
            'nppv': 'NPP'
        }
        self.season_names = {1: 'Spring', 2: 'Summer', 3: 'Autumn', 4: 'Winter'}

        # Load or generate data
        if data_path and os.path.exists(data_path):
            try:
                self.data = pd.read_excel(data_path)
                print(f"Successfully loaded data file: {data_path}")
            except Exception as e:
                print(f"Failed to load data: {e}, generating sample data")
                self.data = self._generate_sample_data()
        else:
            print("No valid data file provided, generating sample data for demonstration")
            self.data = self._generate_sample_data()

        print(f"Data shape: {self.data.shape}")
        self._validate_columns()

    def _validate_columns(self):
        """Verify required columns exist; if date column missing, generate random dates."""
        missing_features = [f for f in self.feature_names if f not in self.data.columns]
        if missing_features:
            raise ValueError(f"Missing feature columns: {missing_features}")
        if self.target_name not in self.data.columns:
            raise ValueError(f"Missing target column: {self.target_name}")

        # Handle date column
        if self.date_column not in self.data.columns:
            print(f"Warning: Column '{self.date_column}' not found, generating random dates (2020-2022)")
            np.random.seed(42)
            n = len(self.data)
            start_date = datetime(2020, 1, 1)
            end_date = datetime(2022, 12, 31)
            random_dates = [start_date + (end_date - start_date) * np.random.random() for _ in range(n)]
            self.data[self.date_column] = random_dates
        else:
            # Ensure date column is datetime type
            self.data[self.date_column] = pd.to_datetime(self.data[self.date_column])

    def _generate_sample_data(self):
        """Generate synthetic sample data for demonstration."""
        np.random.seed(42)
        n_samples = 500
        # Simulate features
        thetao = np.random.uniform(10, 30, n_samples)          # Sea surface temperature
        kd = np.random.uniform(0.05, 0.5, n_samples)           # Diffuse attenuation coefficient
        chl = np.random.uniform(0.1, 10, n_samples)            # Chlorophyll
        so = np.random.uniform(30, 35, n_samples)              # Salinity
        spco2 = np.random.uniform(300, 500, n_samples)         # pCO2

        # Simulate NPPV with non-linear relationship to features
        nppv = (0.5 * thetao - 2.0 * kd + 0.8 * np.log(chl) -
                0.3 * so + 0.001 * spco2 + np.random.normal(0, 1, n_samples))

        # Generate random dates (2020-2022)
        start_date = datetime(2020, 1, 1)
        end_date = datetime(2022, 12, 31)
        date_list = [start_date + (end_date - start_date) * np.random.random() for _ in range(n_samples)]

        df = pd.DataFrame({
            'date': date_list,
            'thetao': thetao,
            'kd': kd,
            'chl': chl,
            'so': so,
            'spco2': spco2,
            'nppv': nppv
        })
        print("Generated sample dataset with 'date' column.")
        return df

    def _get_season(self, date):
        """Return season code based on date: 1-Spring,2-Summer,3-Autumn,4-Winter."""
        month = date.month
        if 3 <= month <= 5:
            return 1
        elif 6 <= month <= 8:
            return 2
        elif 9 <= month <= 11:
            return 3
        else:
            return 4

    def print_comprehensive_statistics(self, data_subset=None, subset_name="Full Dataset"):
        """Output comprehensive statistics (max, min, mean, var, median, skew, kurtosis)."""
        print("\n" + "=" * 80)
        print(f"Comprehensive Descriptive Statistics - {subset_name}")
        print("=" * 80)

        if data_subset is None:
            data_subset = self.data

        all_vars = self.feature_names + [self.target_name]
        stats_df = data_subset[all_vars].agg([
            'count', 'mean', 'std', 'var', 'min', 'median', 'max', 'skew', 'kurt'
        ]).transpose()

        stats_df.columns = ['Count', 'Mean', 'Std', 'Var', 'Min', 'Median', 'Max', 'Skew', 'Kurtosis']
        pd.set_option('display.float_format', '{:.3f}'.format)
        print(stats_df)
        print("\nInterpretation: Skewness >0 = right-skewed, <0 = left-skewed; Kurtosis >3 = peaked, <3 = flat.")
        return stats_df

    def calculate_correlation_p_values(self, data_subset=None, subset_name="Full Dataset"):
        """Compute correlation coefficients (3 decimals) and significance p-values."""
        if data_subset is None:
            data_subset = self.data

        print("\n" + "=" * 80)
        print(f"Correlation Matrix (Pearson r) - {subset_name}")
        print("=" * 80)

        all_variables = self.feature_names + [self.target_name]
        data_all = data_subset[all_variables]
        corr_matrix = data_all.corr()
        print(corr_matrix.round(3))

        print("\nSignificant correlations (p < 0.05):")
        for i, var1 in enumerate(all_variables):
            for j, var2 in enumerate(all_variables):
                if i < j:
                    r_val, p_val = stats.pearsonr(data_all[var1], data_all[var2])
                    if p_val < 0.05:
                        d1 = self.display_names.get(var1, var1)
                        d2 = self.display_names.get(var2, var2)
                        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else "*")
                        print(f"  {d1} - {d2}: r = {r_val:.3f}, p = {p_val:.6f} {sig}")

    def evaluate_seasonal_random_forest(self, cv_folds=5):
        """
        Train Random Forest models per season, output cross-validation R² and other statistics.
        Returns: dict {season_name: {'cv_r2_mean': , 'cv_r2_std': , 'feature_importance': , ...}}
        """
        # Add season labels
        self.data['season'] = self.data[self.date_column].apply(self._get_season)

        seasonal_results = {}
        overall_cv_scores = []  # Collect CV R² from all seasons

        print("\n" + "=" * 80)
        print("Seasonal Random Forest - Cross-Validation R² Results")
        print("=" * 80)

        for season_code, season_name in self.season_names.items():
            season_data = self.data[self.data['season'] == season_code].copy()
            if len(season_data) < 10:
                print(f"Warning: {season_name} has only {len(season_data)} samples, skipping modeling")
                continue

            X_season = season_data[self.feature_names]
            y_season = season_data[self.target_name]

            # Random Forest model (default parameters, adjustable)
            rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

            # Cross-validation R²
            kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            cv_r2_scores = cross_val_score(rf, X_season, y_season, cv=kf, scoring='r2')
            cv_r2_mean = cv_r2_scores.mean()
            cv_r2_std = cv_r2_scores.std()

            # Refit on all season data to get feature importance
            rf.fit(X_season, y_season)
            feature_importance = pd.Series(rf.feature_importances_,
                                           index=self.feature_names,
                                           name='importance').sort_values(ascending=False)

            # Additional evaluation metrics (full training set predictions vs actual)
            y_pred_full = rf.predict(X_season)
            r2_full = r2_score(y_season, y_pred_full)
            rmse_full = np.sqrt(mean_squared_error(y_season, y_pred_full))
            mae_full = mean_absolute_error(y_season, y_pred_full)

            # Store results
            seasonal_results[season_name] = {
                'sample_size': len(season_data),
                'cv_r2_mean': cv_r2_mean,
                'cv_r2_std': cv_r2_std,
                'cv_r2_scores': cv_r2_scores,
                'feature_importance': feature_importance,
                'r2_train_full': r2_full,
                'rmse_train_full': rmse_full,
                'mae_train_full': mae_full,
                'model': rf,
                'X': X_season,
                'y': y_season
            }
            overall_cv_scores.extend(cv_r2_scores)

            # Print seasonal results
            print(f"\n=== {season_name} (sample size: {len(season_data)}) ===")
            print(f"  {cv_folds}-fold CV R²: {cv_r2_mean:.4f} ± {cv_r2_std:.4f}")
            print(f"  Full training R² : {r2_full:.4f}")
            print(f"  Full training RMSE: {rmse_full:.4f}")
            print(f"  Full training MAE : {mae_full:.4f}")
            print("  Feature importance:")
            for feat, imp in feature_importance.items():
                print(f"    {self.display_names.get(feat, feat)}: {imp:.4f}")

        # Output summary across seasons
        print("\n" + "=" * 80)
        print("Summary Across Seasons")
        print("=" * 80)
        for season, res in seasonal_results.items():
            print(f"{season:10s} | N: {res['sample_size']:3d} | CV R²: {res['cv_r2_mean']:.4f} ± {res['cv_r2_std']:.4f}")

        if overall_cv_scores:
            print(f"\nOverall mean of seasonal CV R²: {np.mean(overall_cv_scores):.4f} ± {np.std(overall_cv_scores):.4f}")

        return seasonal_results

    def plot_seasonal_comparison(self, seasonal_results):
        """Plot CV R² boxplot across seasons and feature importance heatmap."""
        if not seasonal_results:
            return

        # Figure 1: CV R² boxplot
        fig, ax = plt.subplots(figsize=(14, 8))
        season_names = list(seasonal_results.keys())
        cv_scores_data = [seasonal_results[s]['cv_r2_scores'] for s in season_names]

        bp = ax.boxplot(cv_scores_data, labels=season_names, patch_artist=True,
                        boxprops=dict(facecolor='lightblue', linewidth=2),
                        medianprops=dict(color='red', linewidth=2),
                        whiskerprops=dict(linewidth=2),
                        capprops=dict(linewidth=2))

        ax.set_title('Cross-Validation R² by Season', fontsize=28, fontweight='bold')
        ax.set_ylabel('R² Score', fontsize=26)
        ax.set_xlabel('Season', fontsize=26)
        ax.tick_params(axis='both', labelsize=22)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        self.save_figure(fig, 'seasonal_cv_r2_boxplot.png')

        # Figure 2: Feature importance heatmap across seasons
        importance_df = pd.DataFrame({
            season: seasonal_results[season]['feature_importance']
            for season in season_names
        }).T
        importance_df.columns = [self.display_names.get(c, c) for c in importance_df.columns]

        fig2, ax2 = plt.subplots(figsize=(12, 8))
        sns.heatmap(importance_df, annot=True, fmt=".3f", cmap='viridis',
                    cbar_kws={'label': 'Feature Importance'},
                    ax=ax2, annot_kws={"size": 16})
        ax2.set_title('Feature Importance Across Seasons', fontsize=26, fontweight='bold')
        ax2.set_xlabel('Features', fontsize=22)
        ax2.set_ylabel('Season', fontsize=22)
        plt.tight_layout()
        self.save_figure(fig2, 'seasonal_feature_importance_heatmap.png')

    def save_figure(self, fig, filename):
        filepath = os.path.join(self.output_dir, filename)
        fig.savefig(filepath, dpi=600, bbox_inches='tight')
        plt.close(fig)

    def run_seasonal_analysis(self):
        """
        Run complete seasonal analysis workflow:
        1. Output descriptive statistics for full data and each season
        2. Compute correlation matrices and significance
        3. Run Random Forest cross-validation, output CV R² and feature importance
        """
        # Full dataset statistics
        self.print_comprehensive_statistics(self.data, "Full Dataset")
        self.calculate_correlation_p_values(self.data, "Full Dataset")

        # Statistics per season
        self.data['season'] = self.data[self.date_column].apply(self._get_season)
        for code, name in self.season_names.items():
            season_data = self.data[self.data['season'] == code]
            if len(season_data) > 0:
                self.print_comprehensive_statistics(season_data, f"{name} Season")
                self.calculate_correlation_p_values(season_data, f"{name} Season")

        # Seasonal Random Forest evaluation
        seasonal_results = self.evaluate_seasonal_random_forest(cv_folds=5)

        # Plotting
        if seasonal_results:
            self.plot_seasonal_comparison(seasonal_results)

        print("\nSeasonal analysis completed. All outputs saved to:", self.output_dir)
        return seasonal_results


if __name__ == "__main__":
    # Example: use real data file if exists, otherwise generate sample data
    data_file = "precise_bohai_sea_data.xlsx"   # Replace with actual path if needed
    if os.path.exists(data_file):
        predictor = NPPVPredictor(data_path=data_file, date_column='date')   # Adjust date column name accordingly
    else:
        predictor = NPPVPredictor(data_path=None, date_column='date')  # Generate sample data

    # Execute seasonal analysis, output all statistics and Random Forest CV R²
    season_results = predictor.run_seasonal_analysis()