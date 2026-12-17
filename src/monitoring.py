from datetime import datetime, timedelta

import pandas as pd

import src.config as config
from src.feature_store_api import get_feature_store


def load_predictions_and_actual_values_from_store(
    from_date: datetime,
    to_date: datetime,
) -> pd.DataFrame:
    """Fetches model predictions and actuals values from
    `from_date` to `to_date` from the Feature Store and returns a dataframe

    Args:
        from_date (datetime): min datetime for which we want predictions and
        actual values

        to_date (datetime): max datetime for which we want predictions and
        actual values

    Returns:
        pd.DataFrame: 4 columns
            - `pickup_location_id`
            - `predicted_demand`
            - `pickup_hour`
            - `rides`
    """
    feature_store = get_feature_store()

    # 2 feature groups we need to merge
    predictions_fg = feature_store.get_feature_group(
        name=config.FEATURE_GROUP_PREDICTIONS_METADATA.name,
        version=config.FEATURE_GROUP_PREDICTIONS_METADATA.version,
    )
    actuals_fg = feature_store.get_feature_group(
        name=config.FEATURE_GROUP_METADATA.name,
        version=config.FEATURE_GROUP_METADATA.version,
    )

    # query to join the 2 features groups by `pickup_hour` and `pickup_location_id`.
    # No date filter here: Hopsworks stores the query with the feature view when it
    # is first created, so a filter would freeze the date range of the first run.
    # The date range is applied when reading the data below instead.
    query = predictions_fg.select_all() \
        .join(actuals_fg.select_all(), on=['pickup_hour', 'pickup_location_id'])

    # create the monitoring feature view if it does not exist yet
    try:
        feature_store.create_feature_view(
            name=config.MONITORING_FV_NAME,
            version=config.MONITORING_FV_VERSION,
            query=query
        )
    except:
        print('Feature view already existed. Skip creation.')

    # feature view
    monitoring_fv = feature_store.get_feature_view(
        name=config.MONITORING_FV_NAME,
        version=config.MONITORING_FV_VERSION,
    )

    # fetch predicted and actual values, with a 7-day margin on each side
    monitoring_df = monitoring_fv.get_batch_data(
        start_time=from_date - timedelta(days=7),
        end_time=to_date + timedelta(days=7)
    )

    # make sure datetimes are UTC aware before comparing them
    monitoring_df['pickup_hour'] = pd.to_datetime(monitoring_df['pickup_hour'], utc=True)
    from_date = pd.to_datetime(from_date, utc=True)
    to_date = pd.to_datetime(to_date, utc=True)

    # keep only the range we want
    monitoring_df = monitoring_df[monitoring_df.pickup_hour.between(from_date, to_date)]

    return monitoring_df
