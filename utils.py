import joblib
import pandas as pd

def load_model(model_path='svd_model.pkl'):#bu fonksiyon modelin yolunu alır ve modeli yükler
    return joblib.load(model_path)

def recommend_movies_for_user(model, user_id, movies_df, n=5):# bu fonksiyon kullanıcı için öneri yapar
    # User id string mi int mi? SVD modeline göre. Genelde str olarak kaydolur.
    try:
        inner_uid = model.trainset.to_inner_uid(int(user_id)) #burada kullanıcı id'si train setine göre içsel bir id'ye dönüştürülür
    except ValueError:
        # Kullanıcı train setinde yoksa, cold start durumunda öneri döndürme!
        print(f"User {user_id} not found in the training set.")
        return []

    user_watched = set([model.trainset.to_raw_iid(iid) for (iid, _) in model.trainset.ur[inner_uid]])# bu satırda kullanıcı tarafından izlenen film id'leri alınır
    all_movie_ids = set(movies_df['movieId'].astype(str))
    unwatched = all_movie_ids - user_watched

    predictions = []
    for movie_id in unwatched:
        
        pred = model.predict(int(user_id), int(movie_id))
        print("Prediction input types:", type(user_id), type(movie_id))

        print(f"Prediction for user {user_id}, movie {movie_id}: {pred.est}") 
        predictions.append((int(movie_id), pred.est))

    # En yüksek puan tahmin edilenleri sırala
    recommendations = sorted(predictions, key=lambda x: x[1], reverse=True)[:n]

    return recommendations
    # movieId int olarak gerekebilir!
    #return [(int(mid), score) for mid, score in recommendations]
