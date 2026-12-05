"""Step 3 - data cleaning, outlier handling and feature engineering."""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

# The snapshot was taken in July 2019 (latest review = 2019-07-08), so recency
# is measured from the day after. A fixed date keeps features reproducible.
REFERENCE_DATE = pd.Timestamp("2019-07-09")
NO_REVIEW_DAYS = (REFERENCE_DATE - pd.Timestamp("2011-01-01")).days
TIMES_SQUARE = (40.7580, -73.9855)

# The dataset has no amenities column, so keywords in the listing title act as
# a proxy for amenities / quality signals.
NAME_KEYWORDS = {
    "kw_luxury": r"luxur|upscale|deluxe|elegant",
    "kw_spacious": r"spacious|huge|large|big",
    "kw_cozy": r"cozy|cosy|cute|small|tiny",
    "kw_studio": r"studio",
    "kw_loft": r"loft",
    "kw_penthouse": r"penthouse|rooftop|terrace",
    "kw_view": r"view",
    "kw_private": r"private",
    "kw_shared": r"shared|hostel|bunk",
    "kw_family": r"family|kids|group",
}

CATEGORICAL_FEATURES = ["neighbourhood_group", "neighbourhood", "room_type"]
NUMERIC_FEATURES = [
    "latitude", "longitude", "dist_times_square_km",
    "minimum_nights", "log_minimum_nights",
    "number_of_reviews", "log_number_of_reviews", "reviews_per_month",
    "has_reviews", "days_since_last_review",
    "calculated_host_listings_count", "log_host_listings", "is_multi_listing_host",
    "availability_365", "is_unavailable",
    "name_length", "name_word_count", "bedrooms_in_name",
    *NAME_KEYWORDS.keys(),
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"

# columns removed before modelling and why
DROP_COLUMNS = {
    "id": "unique identifier, no predictive meaning",
    "host_id": "identifier; host size is captured by calculated_host_listings_count",
    "host_name": "personal data (privacy) with no generalisable signal",
}


# --------------------------------------------------------------------- cleaning
def clean_data(df: pd.DataFrame,
               price_min: float = config.PRICE_MIN,
               price_upper_quantile: float = config.PRICE_UPPER_QUANTILE,
               max_minimum_nights: int = config.MAX_MINIMUM_NIGHTS):
    """Clean the raw listings and return (clean_df, report)."""
    report = {"rows_raw": int(len(df))}
    df = df.copy()

    # 1. duplicates
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="id") if "id" in df else df
    report["rows_after_dedup"] = int(len(df))

    # 2. invalid / outlier prices
    df = df[df[TARGET] >= price_min]
    report["rows_removed_price_below_min"] = report["rows_after_dedup"] - int(len(df))
    upper = float(df[TARGET].quantile(price_upper_quantile))
    before = len(df)
    df = df[df[TARGET] <= upper]
    report["price_upper_cap"] = upper
    report["rows_removed_price_above_cap"] = int(before - len(df))

    # 3. feature outliers: cap minimum_nights (values up to 1,250 exist)
    report["rows_minimum_nights_capped"] = int((df["minimum_nights"] > max_minimum_nights).sum())
    df["minimum_nights"] = df["minimum_nights"].clip(upper=max_minimum_nights)

    # 4. missing values
    report["missing_before"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    df["name"] = df["name"].fillna("")
    # reviews_per_month / last_review are missing exactly when there are no reviews
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0.0)

    # 5. drop identifier / personal columns
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    report["rows_clean"] = int(len(df))
    report["rows_removed_total"] = report["rows_raw"] - report["rows_clean"]
    return df.reset_index(drop=True), report


# ---------------------------------------------------------- feature engineering
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features. Works on training data and on new listings."""
    df = df.copy()
    name = df.get("name", pd.Series("", index=df.index)).fillna("").astype(str)
    name_lower = name.str.lower()

    # location
    df["dist_times_square_km"] = haversine_km(df["latitude"], df["longitude"], *TIMES_SQUARE)

    # booking rules
    df["minimum_nights"] = df["minimum_nights"].clip(upper=config.MAX_MINIMUM_NIGHTS)
    df["log_minimum_nights"] = np.log1p(df["minimum_nights"])

    # reviews
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0.0)
    df["log_number_of_reviews"] = np.log1p(df["number_of_reviews"])
    df["has_reviews"] = (df["number_of_reviews"] > 0).astype(int)
    last_review = pd.to_datetime(df.get("last_review"), errors="coerce")
    df["days_since_last_review"] = (
        (REFERENCE_DATE - last_review).dt.days.fillna(NO_REVIEW_DAYS).astype(int)
    )

    # host & availability
    df["log_host_listings"] = np.log1p(df["calculated_host_listings_count"])
    df["is_multi_listing_host"] = (df["calculated_host_listings_count"] > 1).astype(int)
    df["is_unavailable"] = (df["availability_365"] == 0).astype(int)

    # listing title (amenity proxy)
    df["name_length"] = name.str.len()
    df["name_word_count"] = name.str.split().str.len().fillna(0).astype(int)
    bedrooms = name_lower.str.extract(r"(\d+)\s*(?:br\b|bd\b|bed|bdr|bedroom)", flags=re.I)[0]
    df["bedrooms_in_name"] = pd.to_numeric(bedrooms, errors="coerce").fillna(0).clip(upper=10).astype(int)
    for col, pattern in NAME_KEYWORDS.items():
        df[col] = name_lower.str.contains(pattern, regex=True).astype(int)

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)
    return df


def split_features_target(df: pd.DataFrame):
    X = df[FEATURES].copy()
    y = df[TARGET].astype(float) if TARGET in df else None
    return X, y


# ------------------------------------------------------------ sklearn preprocess
def build_preprocessor(scale_numeric: bool = True, min_frequency: int = 30) -> ColumnTransformer:
    """Impute + scale numeric columns, impute + one-hot encode categoricals.

    Rare neighbourhoods (< min_frequency listings) are grouped into an
    'infrequent' bucket, and unseen categories at prediction time map there too.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
