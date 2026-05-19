import pandas as pd
import numpy as np
import joblib

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# =========================================
# 1. CARREGAR DATASETS
# =========================================

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

print("Datasets carregados com sucesso!")

# =========================================
# 2. CRIAR MATRIZ USUÁRIO-FILME
# =========================================

user_movie_matrix = ratings.pivot_table(
    index='userId',
    columns='movieId',
    values='rating'
)

print("\nMatriz usuário-filme criada!")

# =========================================
# 3. PREENCHER VALORES NULOS
# =========================================

user_movie_matrix_filled = user_movie_matrix.fillna(0)

# =========================================
# 4. CALCULAR SIMILARIDADE
# =========================================

user_similarity = cosine_similarity(
    user_movie_matrix_filled
)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

print("\nSimilaridade calculada!")

# =========================================
# 5. FUNÇÃO DE PREVISÃO
# =========================================

def predict_rating(user_id, movie_id, k=10):
    similar_users = user_similarity_df[user_id].sort_values(
        ascending=False
    )

    # remover o próprio usuário
    similar_users = similar_users.drop(user_id)
    numerator = 0
    denominator = 0

    # média do usuário alvo
    user_mean = user_movie_matrix.loc[user_id].mean()
    count = 0

    for similar_user_id, similarity_score in similar_users.items():
        if count >= k:
            break
        movie_rating = user_movie_matrix.loc[
            similar_user_id,
            movie_id
        ]

        # verificar se o usuário avaliou o filme
        if not np.isnan(movie_rating):
            similar_user_mean = user_movie_matrix.loc[
                similar_user_id
            ].mean()
            numerator += similarity_score * (
                movie_rating - similar_user_mean
            )
            denominator += abs(similarity_score)
            count += 1

    # evitar divisão por zero
    if denominator == 0:
        predicted_rating = user_mean

    else:
        predicted_rating = user_mean + (
            numerator / denominator
        )

    # limitar entre 0.5 e 5.0
    predicted_rating = max(
        0.5,
        min(5.0, predicted_rating)
    )

    return round(predicted_rating, 2)

# =========================================
# 6. FUNÇÃO DE RECOMENDAÇÃO
# =========================================

def recommend_movies(user_id, n_recommendations=5):
    movies_seen = user_movie_matrix.loc[
        user_id
    ].dropna().index

    recommendations = []

    for movie_id in user_movie_matrix.columns:
        if movie_id not in movies_seen:
            predicted_rating = predict_rating(
                user_id,
                movie_id
            )
            recommendations.append(
                (movie_id, predicted_rating)
            )
    recommendations = sorted(
        recommendations,
        key=lambda x: x[1],
        reverse=True
    )

    return recommendations[:n_recommendations]

# =========================================
# 7. TESTE DE RECOMENDAÇÃO
# =========================================

user_id = 1
recommendations = recommend_movies(user_id)

print("\n===== RECOMENDAÇÕES =====\n")

for movie_id, predicted_rating in recommendations:
    movie_title = movies[
        movies['movieId'] == movie_id
    ]['title'].values[0]

    print(
        f"{movie_title} "
        f"-> Nota prevista: {predicted_rating:.2f}"
    )

# =========================================
# 8. MÉTRICAS DO MODELO
# =========================================

real_ratings = []
predicted_ratings = []
sample_ratings = ratings.sample(100)

for _, row in sample_ratings.iterrows():
    user_id = row['userId']
    movie_id = row['movieId']
    real_rating = row['rating']
    predicted_rating = predict_rating(
        user_id,
        movie_id
    )
    real_ratings.append(real_rating)
    predicted_ratings.append(predicted_rating)

# MAE
mae = mean_absolute_error(
    real_ratings,
    predicted_ratings
)

# RMSE
rmse = np.sqrt(
    mean_squared_error(
        real_ratings,
        predicted_ratings
    )
)

# R²
r2 = r2_score(
    real_ratings,
    predicted_ratings
)

print("\n===== MÉTRICAS =====\n")

print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²: {r2:.4f}")

# =========================================
# 9. SALVAR MODELO
# =========================================

joblib.dump(
    user_similarity_df,
    "models/recommender.pkl"
)

print("\nModelo salvo com sucesso!")