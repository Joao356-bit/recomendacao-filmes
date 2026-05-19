import pandas as pd

# =========================================
# CARREGAR DADOS
# =========================================

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

print("Datasets carregados!")

# =========================================
# TABELA EXPLORATÓRIA
# =========================================

exploration_data = {
    "Variável": [],
    "Média": [],
    "Mínimo": [],
    "Máximo": [],
    "Moda": [],
    "Quantidade": []
}

# =========================================
# RATING
# =========================================

exploration_data["Variável"].append("rating")
exploration_data["Média"].append(
    round(ratings["rating"].mean(), 2)
)
exploration_data["Mínimo"].append(
    ratings["rating"].min()
)
exploration_data["Máximo"].append(
    ratings["rating"].max()
)
exploration_data["Moda"].append(
    ratings["rating"].mode()[0]
)
exploration_data["Quantidade"].append(
    ratings["rating"].count()
)

# =========================================
# USER ID
# =========================================

exploration_data["Variável"].append("userId")
exploration_data["Média"].append(
    round(ratings["userId"].mean(), 2)
)
exploration_data["Mínimo"].append(
    ratings["userId"].min()
)
exploration_data["Máximo"].append(
    ratings["userId"].max()
)
exploration_data["Moda"].append(
    ratings["userId"].mode()[0]
)
exploration_data["Quantidade"].append(
    ratings["userId"].count()
)

# =========================================
# MOVIE ID
# =========================================

exploration_data["Variável"].append("movieId")
exploration_data["Média"].append(
    round(ratings["movieId"].mean(), 2)
)
exploration_data["Mínimo"].append(
    ratings["movieId"].min()
)
exploration_data["Máximo"].append(
    ratings["movieId"].max()
)
exploration_data["Moda"].append(
    ratings["movieId"].mode()[0]
)
exploration_data["Quantidade"].append(
    ratings["movieId"].count()
)

# =========================================
# CRIAR DATAFRAME
# =========================================

exploration_df = pd.DataFrame(
    exploration_data
)

# =========================================
# MOSTRAR RESULTADOS
# =========================================

print("\n===== TABELA EXPLORATÓRIA =====\n")

print(exploration_df)

# =========================================
# SALVAR CSV
# =========================================

exploration_df.to_csv(
    "exploratory_table.csv",
    index=False
)

print(
    "\nTabela salva como "
    "exploratory_table.csv"
)