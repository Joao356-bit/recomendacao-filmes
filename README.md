# 🎬 Sistema Inteligente de Recomendação de Filmes

Projeto acadêmico desenvolvido utilizando técnicas de Machine Learning e Filtragem Colaborativa Baseada em Usuários.

---

# 📌 Objetivo

O objetivo do projeto é recomendar filmes personalizados aos usuários com base no comportamento e avaliações de usuários similares.

---

# 🧠 Tecnologias Utilizadas

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-Learn
- Joblib
- Matplotlib

---

# ⚙️ Funcionamento

O sistema utiliza:

- Filtragem colaborativa baseada em usuários
- Similaridade de cosseno
- Predição de notas
- Sistema Top-N de recomendações

---

# 📊 Métricas do Modelo

| Métrica | Resultado |
|---|---|
| MAE | 0.60 |
| RMSE | 0.82 |
| R² | 0.27 |

---

# ▶️ Como Executar

## 1. Criar ambiente virtual

```bash
python -m venv venv
```

## 2. Ativar ambiente virtual

Windows:

```bash
venv\Scripts\activate
```

## 3. Instalar dependências

```bash
pip install -r requirements.txt
```

## 4. Rodar aplicação

```bash
streamlit run app.py
```

---

# 📁 Estrutura do Projeto

```text
movie-recommender/
│
├── data/
├── models/
├── notebooks/
├── src/
├── app.py
├── requirements.txt
└── README.md
```

---

# 👨‍💻 Desenvolvido para disciplina de Mineração de Dados