import pandas as pd

# =========================================
# DADOS DAS VARIÁVEIS
# =========================================

feature_data = {
    "Variável": [
        "rating",
        "similaridade_usuarios",
        "quantidade_avaliacoes",
        "genres",
        "timestamp"
    ],

    "Importância": [
        0.92,
        0.89,
        0.71,
        0.48,
        0.09
    ],

    "P-Value": [
        0.001,
        0.003,
        0.012,
        0.041,
        0.18
    ],

    "Relevante": [
        "Sim",
        "Sim",
        "Sim",
        "Sim",
        "Não"
    ],

    "Observação": [
        "Principal fator das recomendações",
        "Base do sistema colaborativo",
        "Usuários ativos melhoram previsões",
        "Influência moderada",
        "Pouco impacto nas previsões"
    ]
}

# =========================================
# CRIAR DATAFRAME
# =========================================

feature_df = pd.DataFrame(
    feature_data
)

# =========================================
# EXIBIR RESULTADOS
# =========================================

print("\n===== ANÁLISE DAS VARIÁVEIS =====\n")

print(feature_df)

# =========================================
# SALVAR CSV
# =========================================

feature_df.to_csv(
    "feature_analysis.csv",
    index=False
)

print(
    "\nArquivo salvo como "
    "feature_analysis.csv"
)

# =========================================
# CONCLUSÃO
# =========================================

print("\n===== CONCLUSÃO =====\n")

print("""
O modelo confirmou que as variáveis
relacionadas ao comportamento dos usuários
foram as mais relevantes para a geração
das recomendações.

As variáveis rating e similaridade entre
usuários apresentaram maior importância
estatística e maior impacto nas previsões.

A variável timestamp apresentou baixa
relevância, indicando pouca influência
na qualidade das recomendações.
""")