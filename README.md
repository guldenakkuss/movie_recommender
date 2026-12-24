# Movie Recommender

A small Flask service that recommends movies with collaborative filtering. It is the machine learning part of [movie_service](https://github.com/guldenakkuss/movie_service).

## How it works

1. `model/train_model.py` trains an SVD model on about 100,000 ratings of 9,700 movies, holding out 20% to measure RMSE.
2. `app.py` loads the trained model and exposes it as an API.
3. For a given user, the service predicts a rating for each movie and returns the highest ones.

## Built with

Python, Flask, scikit-surprise, pandas

## Run it

```bash
git clone https://github.com/guldenakkuss/movie_recommender.git
cd movie_recommender
pip install -r requirements.txt
python app.py
```

To retrain the model: `python model/train_model.py`

## API

`POST /recommend`

```json
{ "userId": 1, "top_n": 5 }
```

Returns a list of movies, each with `movieId`, `title`, `genres` and `predicted_rating`.

## Limitations

The model only knows users who were in its training data. A new user gets an empty list until the model is retrained with their ratings.
