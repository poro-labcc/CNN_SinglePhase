import re
import unicodedata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, percentileofscore

# Toggle whether to also test pairwise products/ratios among transformed properties
INCLUDE_PAIRWISE_COMBOS = False

# 1. Leitura dos arquivos
df_speedup = pd.read_csv("SpeedUp_ID.csv")
df_properties = pd.read_csv("Dataset_Properties_Table_Test.csv")
df_errors = pd.read_csv("ErrorMetrics_Comp5_Ko_et_al_D3_PONTO.csv")

# Converter Speedup_Ratio para numérico
if df_speedup["Speedup_Ratio"].dtype == object:
    df_speedup["Speedup_Ratio"] = (
        df_speedup["Speedup_Ratio"].astype(str).str.replace(",", ".").astype(float)
    )
else:
    df_speedup["Speedup_Ratio"] = pd.to_numeric(
        df_speedup["Speedup_Ratio"], errors="coerce"
    )


# Funções auxiliares de padronização
def standardize_sample_id(val):
    if pd.isna(val):
        return val
    if isinstance(val, str):
        numbers = re.findall(r"\d+", val)
        if numbers:
            return int(numbers[-1])
    try:
        return int(val)
    except ValueError:
        return val


def normalize_dataset_name(name):
    if not isinstance(name, str):
        return ""
    nfkd = unicodedata.normalize("NFKD", name)
    cleaned = "".join([c for c in nfkd if not unicodedata.combining(c)]).lower()
    cleaned = cleaned.replace(" ", "").replace("-", "").replace("120³", "")
    return cleaned


mapping_ds = {
    "porosesfericos": "sphericalpores",
    "graosesfericos": "sphericalgrains",
}

df_speedup["Sample_Clean_ID"] = df_speedup["Sample"].apply(standardize_sample_id)
df_speedup["Dataset_Key_Base"] = (
    df_speedup["Dataset"].apply(normalize_dataset_name).replace(mapping_ds)
)

df_properties["Sample_Clean_ID"] = df_properties["Sample Index"].apply(
    standardize_sample_id
)
df_properties["Dataset_Key_Base"] = df_properties["Dataset"].apply(
    normalize_dataset_name
)

df_errors["Sample_Clean_ID"] = df_errors["Sample_Index"].apply(standardize_sample_id)
df_errors["Dataset_Key_Base"] = (
    df_errors["Dataset"]
    .apply(normalize_dataset_name)
    .str.replace("1203", "")
    .str.replace("2563", "")
    .str.replace("sphpore(koetal)", "sphericalpores")
)

# 2. Mesclagem de todas as tabelas utilizando as chaves padronizadas
merged_all = df_speedup.merge(
    df_properties, on=["Dataset_Key_Base", "Sample_Clean_ID"], how="inner"
)
merged_all = merged_all.merge(
    df_errors, on=["Dataset_Key_Base", "Sample_Clean_ID"], how="inner", suffixes=("", "_err")
)


# Definir colunas numéricas de interesse
base_geometric_cols = [
    "Porosity",
    "Tortuosity",
    "Permeability",
    "Q1 Local Thickness",
    "Mean Local Thickness",
    "Max Local Thickness",
    "M. Volume",
    "M. Surface Area",
    "M. Mean Curvature",
    "M. Euler Char",
]

error_cols = [
    "Perm_Error [%]",
    "Bias_Error_",
    "Magnitude_Error_",
    "Correlation",
    "Angular_Error_Deg",
    "Flux_Error",
    "Tortuosity_Error_",
    "Divergent_Residual_",
]

base_geometric_cols = [c for c in base_geometric_cols if c in merged_all.columns]
error_cols = [c for c in error_cols if c in merged_all.columns]


def to_float_series(s):
    if s.dtype == object or pd.api.types.is_string_dtype(s) or pd.api.types.is_categorical_dtype(s):
        cleaned = (
            s.astype(str)
            .str.strip()
            .str.replace("\u00a0", "", regex=False)  # non-breaking space
            .str.replace(" ", "", regex=False)
            .str.replace(",", ".", regex=False)
        )
        cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaN": np.nan, "inf": np.nan, "-inf": np.nan})
        return pd.to_numeric(cleaned, errors="coerce")
    return pd.to_numeric(s, errors="coerce")


for col in base_geometric_cols + error_cols:
    if col in merged_all.columns:
        merged_all[col] = to_float_series(merged_all[col])

print("\nNon-null count AFTER numeric conversion:")
print(merged_all[[c for c in base_geometric_cols + error_cols if c in merged_all.columns]].notna().sum())

print("Row counts -> speed_up:", len(df_speedup), "props:", len(df_properties), "errors:", len(df_errors))
print("Merged row count:", len(merged_all))
print("Non-null Speedup_Ratio in merged_all:", merged_all["Speedup_Ratio"].notna().sum())

print("\nSample Dataset_Key_Base values:")
print("  speed_up:", df_speedup["Dataset_Key_Base"].dropna().unique()[:10])
print("  props   :", df_properties["Dataset_Key_Base"].dropna().unique()[:10])
print("  errors  :", df_errors["Dataset_Key_Base"].dropna().unique()[:10])

print("\nSample Sample_Clean_ID values:")
print("  speed_up:", df_speedup["Sample_Clean_ID"].dropna().unique()[:10])
print("  props   :", df_properties["Sample_Clean_ID"].dropna().unique()[:10])
print("  errors  :", df_errors["Sample_Clean_ID"].dropna().unique()[:10])

check_cols = [c for c in base_geometric_cols + error_cols if c in merged_all.columns]
print("\nNon-null count BEFORE numeric conversion:")
print(merged_all[check_cols].notna().sum())

# 3. Criar transformações sqrt, squared e cubic das propriedades geométricas
def apply_power_transforms(df, cols):
    transformed_cols = []
    for col in cols:
        s = pd.to_numeric(df[col], errors="coerce").astype(float)

        # Sqrt: usa np.nan para valores negativos (ou troque por np.sign(s)*np.sqrt(np.abs(s)) se quiser sinal)
        sqrt_col = f"{col}_sqrt"
        df[sqrt_col] = np.where(s >= 0, np.sqrt(s), np.nan)

        # Squared (x^2)
        sq_col = f"{col}_sq"
        df[sq_col] = np.power(s, 2)

        # Cubic (x^3)
        cub_col = f"{col}_cub"
        df[cub_col] = np.power(s, 3)

        transformed_cols.extend([sqrt_col, sq_col, cub_col])
    return transformed_cols


transformed_geometric_cols = apply_power_transforms(merged_all, base_geometric_cols)

# Opcional: combinações entre propriedades/transformações
combo_cols = []
if INCLUDE_PAIRWISE_COMBOS:
    all_geom_candidates = base_geometric_cols + transformed_geometric_cols
    for i in range(len(all_geom_candidates)):
        for j in range(i + 1, len(all_geom_candidates)):
            c1, c2 = all_geom_candidates[i], all_geom_candidates[j]
            s1, s2 = merged_all[c1], merged_all[c2]

            prod_name = f"{c1}_x_{c2}"
            merged_all[prod_name] = s1 * s2
            combo_cols.append(prod_name)

            # Evita divisão por zero
            ratio_name = f"{c1}_div_{c2}"
            merged_all[ratio_name] = np.where(np.abs(s2) > 1e-12, s1 / s2, np.nan)
            combo_cols.append(ratio_name)

metrics_to_evaluate = (
    base_geometric_cols + transformed_geometric_cols + combo_cols + error_cols
)

# 4. Cálculo dos percentis GLOBAIS
for col in metrics_to_evaluate:
    if col in merged_all.columns:
        series = pd.to_numeric(merged_all[col], errors="coerce")
        series = series.replace([np.inf, -np.inf], np.nan)
        merged_all[col] = series

        pop_global = series.dropna().to_numpy()
        if len(pop_global) > 0:
            merged_all[f"{col}_Global_Percentile"] = series.apply(
                lambda val: percentileofscore(pop_global, val, kind="mean")
                if pd.notna(val)
                else np.nan
            )
        else:
            merged_all[f"{col}_Global_Percentile"] = np.nan

# Criar coluna indicadora para destacar amostras com slowdown (< 1)
merged_all["Slowdown"] = merged_all["Speedup_Ratio"] < 1.0

# Salvar tabela consolidada global
merged_all.to_csv("Tabela_Percentis_Global_Todas_Amostras.csv", index=False)
print("Tabela global salva com sucesso como 'Tabela_Percentis_Global_Todas_Amostras.csv'.")

# 5. Avaliar correlações e gerar gráficos de dispersão
sns.set_theme(style="whitegrid")
y = merged_all["Speedup_Ratio"]
summary_rows = []

for metric in metrics_to_evaluate:
    percentile_col_name = f"{metric}_Global_Percentile"
    if percentile_col_name not in merged_all.columns:
        continue

    x = merged_all[percentile_col_name]
    valid_idx = ~(x.isna() | y.isna())
    n_valid = int(valid_idx.sum())

    if n_valid > 1 and x[valid_idx].nunique() > 1 and y[valid_idx].nunique() > 1:
        corr, p_val = pearsonr(x[valid_idx], y[valid_idx])
    else:
        corr, p_val = np.nan, np.nan

    summary_rows.append(
        {
            "Metric": metric,
            "Pearson_r": corr,
            "Abs_Pearson_r": abs(corr) if pd.notna(corr) else -1.0,
            "p_value": p_val,
            "N_valid": n_valid,
        }
    )

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=merged_all,
        x=percentile_col_name,
        y="Speedup_Ratio",
        hue="Dataset_x",
        style="Slowdown",
        palette="tab10",
        s=80,
        alpha=0.85,
    )

    if n_valid > 1 and x[valid_idx].nunique() > 1:
        sns.regplot(
            x=x[valid_idx],
            y=y[valid_idx],
            scatter=False,
            color="gray",
            line_kws={"linestyle": "--"},
        )

    plt.axhline(1.0, color="red", linestyle=":", linewidth=1.5, label="Limite Speed-up = 1.0")
    plt.title(f"Speed-up vs. {metric} (Percentil Global)", fontsize=12, fontweight="bold")
    plt.xlabel(f"Percentil Global da Amostra ({metric})", fontsize=10)
    plt.ylabel("Speed-up Ratio", fontsize=10)

    corr_text = (
        f"r = {corr:.2f} (p = {p_val:.3f})"
        if pd.notna(corr) and pd.notna(p_val)
        else "r = N/A"
    )
    plt.annotate(
        corr_text,
        xy=(0.05, 0.90),
        xycoords="axes fraction",
        fontsize=11,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", lw=1),
    )

    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.tight_layout()

    safe_name = (
        metric.replace(" ", "_")
        .replace("%", "pct")
        .replace("[", "")
        .replace("]", "")
        .replace("/", "_div_")
    )
    filename = f"plot_global_percentile_vs_{safe_name}.png"
    plt.savefig(filename, dpi=300)
    plt.close()

# Salvar e exibir ranking de correlações
df_summary = (
    pd.DataFrame(summary_rows)
    .sort_values(by="Abs_Pearson_r", ascending=False)
    .drop(columns=["Abs_Pearson_r"])
)
df_summary.to_csv("Resumo_Correlacoes_Transformacoes.csv", index=False)
print("\nTop 15 métricas por |r| com Speedup_Ratio:")
print(df_summary.head(15).to_string(index=False))
print("\nGráficos de dispersão gerados com sucesso!")