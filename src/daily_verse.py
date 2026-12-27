"""Deterministic 'Verse of the Day' so every visitor sees the same verse on the same date."""
import datetime as dt


def get_daily_verse(df, today=None):
    if df.empty:
        raise ValueError("Verse dataset is empty.")
    today = today or dt.date.today()
    return df.iloc[today.toordinal() % len(df)].to_dict()
