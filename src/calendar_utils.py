"""Indian retail calendar: festivals, sale events, payday effect.

Festival dates are approximate and only meant to drive realistic seasonality
in the synthetic data - swap in an official calendar for production use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EVENT_NAMES, EVENT_WINDOW

# (event, date). Lunar festival dates are approximate.
EVENT_DATES = [
    ("Diwali", "2024-11-01"), ("Diwali", "2025-10-20"), ("Diwali", "2026-11-08"),
    ("Holi", "2025-03-14"), ("Holi", "2026-03-04"),
    ("Eid", "2025-03-31"), ("Eid", "2026-03-20"),
    ("Raksha Bandhan", "2025-08-09"), ("Raksha Bandhan", "2026-08-28"),
    ("Ganesh Chaturthi", "2025-08-27"), ("Ganesh Chaturthi", "2026-09-14"),
    ("Dussehra", "2025-10-02"), ("Dussehra", "2026-10-20"),
    ("Christmas", "2024-12-25"), ("Christmas", "2025-12-25"), ("Christmas", "2026-12-25"),
    ("New Year", "2025-01-01"), ("New Year", "2026-01-01"), ("New Year", "2027-01-01"),
    ("Republic Day Sale", "2025-01-26"), ("Republic Day Sale", "2026-01-26"),
    ("Republic Day Sale", "2027-01-26"),
]

PUBLIC_HOLIDAYS = [
    "2025-01-26", "2025-03-14", "2025-03-31", "2025-08-15", "2025-10-02", "2025-10-20",
    "2025-12-25", "2026-01-26", "2026-03-04", "2026-03-20", "2026-08-15", "2026-10-02",
    "2026-10-20", "2026-11-08", "2026-12-25", "2024-11-01", "2024-12-25", "2025-01-01",
    "2026-01-01", "2027-01-01",
]


def event_table(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-day event id, days-to / since the nearest event, and a 0-1 intensity."""
    n = len(dates)
    ev_id = np.zeros(n, dtype=np.int16)
    intensity = np.zeros(n, dtype=np.float32)
    days_to = np.full(n, 30, dtype=np.int16)
    days_since = np.full(n, 30, dtype=np.int16)
    ev_idx = {name: i for i, name in enumerate(EVENT_NAMES)}
    d64 = dates.values.astype("datetime64[D]")

    for name, day in EVENT_DATES:
        day64 = np.datetime64(day, "D")
        diff = (d64 - day64).astype(int)           # >0 after the event, <0 before
        pre, post = EVENT_WINDOW[name]
        inwin = (diff >= -pre) & (diff <= post)
        # intensity: ramps up before the event, peaks on the day, decays after
        w = np.where(diff <= 0, 1 - np.abs(diff) / (pre + 1), 1 - diff / (post + 1))
        w = np.clip(w, 0, 1) * inwin
        better = w > intensity
        ev_id = np.where(better & inwin, ev_idx[name], ev_id)
        intensity = np.where(better, w, intensity).astype(np.float32)
        # distance features (nearest event of any kind)
        before = (diff <= 0) & (-diff <= 30)
        days_to = np.where(before & (-diff < days_to), -diff, days_to)
        after = (diff > 0) & (diff <= 30)
        days_since = np.where(after & (diff < days_since), diff, days_since)

    return pd.DataFrame({"event_id": ev_id, "event_intensity": intensity,
                         "days_to_event": days_to, "days_since_event": days_since},
                        index=dates)


def calendar_frame(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DataFrame:
    """All calendar covariates for the inclusive date range."""
    dates = pd.date_range(start, end, freq="D")
    cal = event_table(dates)
    cal["date"] = dates
    cal["dow"] = dates.dayofweek.astype(np.int8)
    cal["dom"] = dates.day.astype(np.int8)
    cal["month"] = dates.month.astype(np.int8)
    cal["weekofyear"] = dates.isocalendar().week.values.astype(np.int8)
    cal["is_weekend"] = (dates.dayofweek >= 5).astype(np.int8)
    cal["payday_week"] = ((dates.day <= 7) | (dates.day >= 28)).astype(np.int8)
    doy = dates.dayofyear.values
    cal["doy_sin"] = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
    cal["doy_cos"] = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)
    hol = pd.to_datetime(PUBLIC_HOLIDAYS)
    cal["is_holiday"] = dates.isin(hol).astype(np.int8)
    return cal.reset_index(drop=True)


def upcoming_events(from_date, days: int = 28) -> pd.DataFrame:
    """Named events falling inside [from_date, from_date + days)."""
    start = pd.Timestamp(from_date)
    end = start + pd.Timedelta(days=days - 1)
    rows = [(n, pd.Timestamp(d)) for n, d in EVENT_DATES if start <= pd.Timestamp(d) <= end]
    return pd.DataFrame(rows, columns=["event", "date"]).sort_values("date")
