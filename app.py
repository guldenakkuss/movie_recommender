from flask import Flask, request, jsonify
import pandas as pd
from utils import load_model, recommend_movies_for_user

app = Flask(__name__)

# Model ve movies.csv dosyası yükleniyor
model = load_model('model/svd_model.pkl')
movies_df = pd.read_csv('data/movies.csv')  # movies.csv yolunu ayarla!
# movies_df['movieId'] int olarak kaydedildiğinden emin ol
movies_df['movieId'] = movies_df['movieId'].astype(int)


@app.route('/recommend', methods=['POST'])
def recommend():
    print("is_json:", request.is_json)
    print("received JSON:", request.get_json())
    data = request.json
    user_id = data.get('userId')
    
    #user_id = int(request.json["userId"])
    #user_id = str(user_id)  # SVD modeline göre userId string olarak kaydolur
    
    if user_id is None:
        return jsonify({"error": "user_id is required"}), 400
    
    top_n = data.get('top_n', 5)

   

    recommendations = recommend_movies_for_user(model, int(user_id), movies_df, n=top_n)
    if not recommendations:
        print("No recommendations found for user_id:", user_id)
        return jsonify([])

    results = []
    for movie_id, predicted_rating in recommendations:
        movie_row = movies_df[movies_df['movieId'] == movie_id]
        if not movie_row.empty:
            movie = movie_row.iloc[0].to_dict()
            movie['predicted_rating'] = round(predicted_rating, 2)
            results.append(movie)
    return jsonify(results)
    
    


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
