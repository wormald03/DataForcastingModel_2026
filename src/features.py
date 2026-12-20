def engineer_features(df, target_col):
    df["lag_1"] = df[target_col].shift(1)
    df["lag_7"] = df[target_col].shift(7)
    # shift(1) first, so each window covers the previous 7 days only and never
    # includes the day being predicted (otherwise the target leaks into the features)
    past = df[target_col].shift(1)
    df["rolling_mean_7"] = past.rolling(window=7).mean()
    df["rolling_std_7"] = past.rolling(window=7).std()
    df["month"] = df.index.month
    df["day_of_week"] = df.index.dayofweek
    df.dropna(inplace=True)
    return df