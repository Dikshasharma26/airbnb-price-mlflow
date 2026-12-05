"""Step 5 - load the registered champion model and price new listings.

Usage (from the repository root, after `python -m src.train`):
    python -m src.predict
"""
import mlflow
import pandas as pd

from src import config
from src.preprocessing import engineer_features, split_features_target

NEW_LISTINGS = pd.DataFrame([
    {"name": "Spacious 2BR loft with skyline view", "neighbourhood_group": "Manhattan",
     "neighbourhood": "Chelsea", "latitude": 40.7465, "longitude": -74.0014,
     "room_type": "Entire home/apt", "minimum_nights": 3, "number_of_reviews": 25,
     "last_review": "2019-06-20", "reviews_per_month": 1.8,
     "calculated_host_listings_count": 1, "availability_365": 200},
    {"name": "Cozy private room near the subway", "neighbourhood_group": "Brooklyn",
     "neighbourhood": "Bushwick", "latitude": 40.6958, "longitude": -73.9171,
     "room_type": "Private room", "minimum_nights": 2, "number_of_reviews": 60,
     "last_review": "2019-07-01", "reviews_per_month": 3.1,
     "calculated_host_listings_count": 2, "availability_365": 90},
    {"name": "Shared room in Astoria", "neighbourhood_group": "Queens",
     "neighbourhood": "Astoria", "latitude": 40.7644, "longitude": -73.9235,
     "room_type": "Shared room", "minimum_nights": 1, "number_of_reviews": 0,
     "last_review": None, "reviews_per_month": None,
     "calculated_host_listings_count": 1, "availability_365": 365},
])


def main() -> None:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    model_uri = f"models:/{config.REGISTERED_MODEL_NAME}@champion"
    model = mlflow.sklearn.load_model(model_uri)
    X, _ = split_features_target(engineer_features(NEW_LISTINGS))
    out = NEW_LISTINGS[["name", "neighbourhood_group", "room_type"]].copy()
    out["predicted_price_usd"] = model.predict(X).round(2)
    print(f"Predictions from {model_uri}:\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
