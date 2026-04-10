import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

df = pd.read_csv("data/high_popularity_spotify_data.csv")

st.title("Analiza dataset Spotify")

st.subheader("Primele inregistrari din dataset")
st.write(df.head())

st.subheader("Coloane disponibile")
st.write(df.columns)

st.subheader("Valori lipsa pe coloane")
st.write(df.isnull().sum())

df = df.dropna()

st.subheader("Dimensiune dupa eliminarea valorilor lipsa")
st.write(df.shape)

st.subheader("Detectare valori extreme pentru popularitate")

q1 = df['track_popularity'].quantile(0.25)
q3 = df['track_popularity'].quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

filtered_outliers = df[(df['track_popularity'] >= lower) & (df['track_popularity'] <= upper)]

st.write("Dimensiune initiala:", df.shape)
st.write("Dimensiune fara outlieri:", filtered_outliers.shape)

st.subheader("Boxplot popularitate")

fig2, ax2 = plt.subplots()
sns.boxplot(x=df['track_popularity'], ax=ax2)

st.pyplot(fig2)

st.subheader("Selectie gen muzical")
genre = st.selectbox("Alege gen", df['playlist_genre'].unique())

filtered = df[df['playlist_genre'] == genre]

st.subheader("Date filtrate")
st.write(filtered)

st.subheader("Popularitatea melodiilor")
st.bar_chart(filtered['track_popularity'])

st.subheader("Nivelul de energie")
st.line_chart(filtered['energy'])

st.subheader("Relatia dintre energie si popularitate")

fig, ax = plt.subplots()
ax.scatter(filtered['energy'], filtered['track_popularity'])
ax.set_xlabel("Energy")
ax.set_ylabel("Track Popularity")

st.pyplot(fig)

st.subheader("Statistici descriptive")
st.write(filtered.describe())

st.subheader("Popularitate medie pe gen")

grouped = df.groupby('playlist_genre')['track_popularity'].mean().sort_values(ascending=False)

st.write(grouped)
st.bar_chart(grouped)

st.subheader("Codificarea datelor")

le = LabelEncoder()
df['playlist_genre_encoded'] = le.fit_transform(df['playlist_genre'])

st.write(df[['playlist_genre', 'playlist_genre_encoded']].drop_duplicates().sort_values(by='playlist_genre'))

st.subheader("Scalarea datelor")

features = ['danceability', 'energy', 'loudness', 'tempo']

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[features])

df_scaled = pd.DataFrame(scaled_data, columns=features)

st.write(df_scaled.head())