import pandas as pd


def clean_data(data: pd.DataFrame, save: bool = False) -> pd.DataFrame:
    """
    Clean the data and return a cleaned DataFrame
    :param data:
    :param save:
    :return:
    """

    pass


def extract_features(data: pd.DataFrame, train: bool = True) -> (dict[str, dict], dict):
    """
    Extract features from the data and return a DataFrame with the features.
    X contains search id's as indices, and property id's as indices of the inner dictionary.
    Y contains search id's as indices, and property id's as indices of the inner dictionary.
    X[sid][pid] contains the features of the property pid in the search with sid.

    :param train: Boolean to indicate if the data is training data or test data (test set does not return Y)
    :param data:
    :return:
    """
    X = {}
    Y = {}
    columns = list(data.columns)

    for sid, sdata in data.groupby('srch_id'):
        X[sid] = {}
        Y[sid] = {}

        for row in sdata.to_numpy():
            prop_id = row[columns.index('prop_id')]
            X[sid][prop_id] = [
                # Define Features
                row[columns.index('prop_starrating')],
                row[columns.index('prop_review_score')],
                row[columns.index('prop_location_score1')],
                row[columns.index('prop_location_score2')],
                row[columns.index('prop_log_historical_price')],
                row[columns.index('price_usd')],
                row[columns.index('promotion_flag')],
                row[columns.index('srch_query_affinity_score')],
                row[columns.index('orig_destination_distance')]
            ]

            if train:
                Y[sid][prop_id] = 3 if row[columns.index('booking_bool')] == 1 else 2 if row[columns.index('click_bool')] == 1 else 0

    return X, Y


if __name__ == '__main__':
    # Load Data
    TRAIN = pd.read_csv('data/training_set_VU_DM.csv')
    TEST = pd.read_csv('data/test_set_VU_DM.csv')

    # Clean Data
    # TRAIN = clean_data(TRAIN)
    # TEST = clean_data(TEST)

    # Extract Features
    X_train, Y_train = extract_features(TRAIN, train=True)
    X_test, _ = extract_features(TEST, train=False)



