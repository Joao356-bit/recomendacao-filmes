import pandas as pd
import numpy as np
import joblib

# =========================================
# CARREGAR DADOS
# =========================================

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

# =========================================
# MATRIZ USUÁRIO-FILME
# =========================================

user_movie_matrix = ratings.pivot_table(
    index='userId',
    columns='movieId',
    values='rating'
)

# =========================================
# CARREGAR MODELO
# =========================================

user_similarity_df = joblib.load(
    "models/recommender.pkl"
)

# =========================================
# FUNÇÃO DE PREVISÃO
# =========================================

def predict_rating(user_id, movie_id, k=10):
    similar_users = user_similarity_df[user_id].sort_values(
        ascending=False
    )
    similar_users = similar_users.drop(user_id)
    numerator = 0
    denominator = 0
    user_mean = user_movie_matrix.loc[user_id].mean()
    count = 0

    for similar_user_id, similarity_score in similar_users.items():
        if count >= k:
            break
        movie_rating = user_movie_matrix.loc[
            similar_user_id,
            movie_id
        ]
        if not np.isnan(movie_rating):
            similar_user_mean = user_movie_matrix.loc[
                similar_user_id
            ].mean()
            numerator += similarity_score * (
                movie_rating - similar_user_mean
            )
            denominator += abs(similarity_score)
            count += 1

    if denominator == 0:
        predicted_rating = user_mean
    else:
        predicted_rating = user_mean + (
            numerator / denominator
        )
    predicted_rating = max(
        0.5,
        min(5.0, predicted_rating)
    )

    return round(predicted_rating, 2)

# =========================================
# PERFIS DE TESTE
# =========================================

profiles = [
    {
        "Perfil": "Baixo Interesse",
        "user_id": 10
    },
    {
        "Perfil": "Médio Interesse",
        "user_id": 200
    },
    {
        "Perfil": "Alto Interesse",
        "user_id": 500
    }
]

# =========================================
# GERAR RESULTADOS
# =========================================

results = []
for profile in profiles:
    user_id = profile["user_id"]
    movie_id = 1
    prediction = predict_rating(
        user_id,
        movie_id
    )
    if prediction >= 4:
        interpretation = (
            "Alta probabilidade "
            "de gostar do filme"
        )
    elif prediction >= 3:
        interpretation = (
            "Probabilidade moderada "
            "de gostar do filme"
        )
    else:
        interpretation = (
            "Baixa probabilidade "
            "de gostar do filme"
        )
    results.append({
        "Perfil": profile["Perfil"],
        "Usuário": user_id,
        "Filme Testado": "Toy Story (1995)",
        "Nota Prevista": prediction,
        "Interpretação": interpretation
    })

# =========================================
# DATAFRAME FINAL
# =========================================

results_df = pd.DataFrame(results)
print("\n===== PERFIS DE TESTE =====\n")

print(results_df)

# =========================================
# SALVAR CSV
# =========================================

results_df.to_csv(
    "test_profiles.csv",
    index=False
)

print(
    "\nArquivo salvo como "
    "test_profiles.csv"
)