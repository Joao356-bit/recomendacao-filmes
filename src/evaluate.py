import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# =========================================
# CARREGAR DADOS
# =========================================

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

print("Datasets carregados!")

# =========================================
# MATRIZ USUÁRIO-FILME
# =========================================

user_movie_matrix = ratings.pivot_table(
    index='userId',
    columns='movieId',
    values='rating'
)
user_movie_matrix_filled = user_movie_matrix.fillna(0)

# =========================================
# CARREGAR MODELO
# =========================================

user_similarity_df = joblib.load(
    "models/recommender.pkl"
)

print("Modelo carregado!")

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
# GERAR PREVISÕES
# =========================================

real_ratings = []
predicted_ratings = []
sample_ratings = ratings.sample(200)

print("Calculando previsões...")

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

# =========================================
# MÉTRICAS
# =========================================

mae = mean_absolute_error(
    real_ratings,
    predicted_ratings
)

rmse = np.sqrt(
    mean_squared_error(
        real_ratings,
        predicted_ratings
    )
)

r2 = r2_score(
    real_ratings,
    predicted_ratings
)

print("\n===== MÉTRICAS =====\n")

print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²: {r2:.4f}")

# =========================================
# GRÁFICO PREVISÃO VS REAL
# =========================================

plt.figure(figsize=(8, 6))

plt.scatter(
    real_ratings,
    predicted_ratings,
    alpha=0.6
)

plt.plot(
    [0, 5],
    [0, 5]
)

plt.xlabel("Notas Reais")
plt.ylabel("Notas Previstas")

plt.title(
    "Previsão vs Real"
)

plt.grid(True)

# salvar gráfico
plt.savefig(
    "prediction_vs_real.png"
)

print(
    "\nGráfico salvo como prediction_vs_real.png"
)

plt.show()