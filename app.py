import streamlit as st
import pandas as pd
import numpy as np
import joblib
from PIL import Image

# =========================================
# CONFIGURAÇÃO DA PÁGINA
# =========================================

st.set_page_config(
    page_title="Movie Recommender AI",
    page_icon="🎬",
    layout="wide"
)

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
# FUNÇÃO DE RECOMENDAÇÃO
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
# SIDEBAR
# =========================================

st.sidebar.title("🎬 Configurações")

user_id = st.sidebar.number_input(
    "ID do usuário",
    min_value=1,
    max_value=610,
    value=1
)

n_recommendations = st.sidebar.slider(
    "Quantidade de recomendações",
    min_value=1,
    max_value=10,
    value=5
)

st.sidebar.markdown("---")

st.sidebar.info("""
Sistema desenvolvido utilizando:

- Python
- Streamlit
- Machine Learning
- Filtragem Colaborativa
- Similaridade de Cosseno
""")

# =========================================
# CABEÇALHO
# =========================================

st.title("🎥 Sistema Inteligente de Recomendação de Filmes")

st.markdown("""
Este projeto utiliza técnicas de
**Machine Learning** e
**Filtragem Colaborativa Baseada em Usuários**
para recomendar filmes personalizados
com base em padrões de comportamento
e avaliações similares.
""")

# =========================================
# MÉTRICAS
# =========================================

st.subheader("📊 Métricas do Modelo")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="MAE",
        value="0.60"
    )

with col2:
    st.metric(
        label="RMSE",
        value="0.82"
    )

with col3:
    st.metric(
        label="R²",
        value="0.27"
    )

# =========================================
# HISTÓRICO DO USUÁRIO
# =========================================

st.subheader("👤 Histórico do Usuário")

user_history = ratings[
    ratings['userId'] == user_id
].merge(
    movies,
    on='movieId'
)

user_history = user_history.sort_values(
    by='rating',
    ascending=False
)

st.dataframe(
    user_history[
        ['title', 'rating']
    ].head(10)
)

# =========================================
# BOTÃO
# =========================================

if st.button("🎯 Gerar Recomendações"):
    with st.spinner("Gerando recomendações..."):
        recommendations = recommend_movies(
            user_id,
            n_recommendations
        )

    st.success(
        "Recomendações geradas com sucesso!"
    )

    st.subheader("🍿 Filmes Recomendados")

    for index, (movie_id, predicted_rating) in enumerate(
        recommendations,
        start=1
    ):

        movie_title = movies[
            movies['movieId'] == movie_id
        ]['title'].values[0]

        st.markdown(f"""
        ---
        ## {index}. 🎬 {movie_title}

        ⭐ Nota prevista: **{predicted_rating}**
        """)

# =========================================
# GRÁFICO
# =========================================

st.subheader("📈 Avaliação do Modelo")

try:
    image = Image.open(
        "prediction_vs_real.png"
    )

    st.image(
        image,
        caption="Gráfico Previsão vs Real"
    )

except:
    st.warning(
        "Gráfico ainda não encontrado."
    )

# =========================================
# RODAPÉ
# =========================================

st.markdown("---")

st.caption("""
Projeto acadêmico desenvolvido utilizando
Python, Streamlit e técnicas de Machine Learning.
""")