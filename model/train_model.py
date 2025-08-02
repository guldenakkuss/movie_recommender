import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy
import joblib

# CSV dosyasını oku
df = pd.read_csv('data/ratings.csv')

# Surprise Dataset objesi için uygun hale getir
reader = Reader(rating_scale=(0.5, 5.0)) 
data = Dataset.load_from_df(df[['userId', 'movieId', 'rating']], reader)

# **Train-test split**
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

# **SVD modelini eğit**
model = SVD()
model.fit(trainset)

# **Test setinde tahmin ve doğruluk ölçümü**
predictions = model.test(testset)
rmse = accuracy.rmse(predictions)
print(f"Modelin doğruluk skoru (RMSE): {rmse:.4f}")

# Modeli kaydet
joblib.dump(model, 'model/svd_model.pkl')

print("Model başarıyla eğitildi ve kaydedildi.")
    