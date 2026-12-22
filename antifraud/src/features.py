import pandas as pd
FIELDS=['amount','age','payment','count','risk']


def features(frame):
    return frame[FIELDS].copy()


def history(events, as_of):
    return events[(events.event_time<=as_of)&(events.ingested_at<=as_of)&(events.event_time>as_of-pd.Timedelta(hours=1))]
