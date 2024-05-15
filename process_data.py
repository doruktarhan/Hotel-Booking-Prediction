import pandas as pd
import numpy as np


def clean_data(data: pd.DataFrame, save: bool = False) -> pd.DataFrame:
    """
    Clean the data by filling missing values using the first quartile method.
    
    :param data: DataFrame containing the data
    :param save: Boolean indicating whether to save the cleaned data
    :return: Cleaned DataFrame
    """
    features_to_clean = ['srch_room_count', 'srch_booking_window', 'prop_log_historical_price', 'price_usd', 'visitor_hist_adr_usd', 'visitor_hist_starrating', 'prop_starrating', 'prop_location_score2', 'prop_location_score1', 'srch_adults_count', 'srch_children_count']

    # Calculate first quartile for specific features by country
    first_quartile_by_country = data.groupby('prop_country_id')[features_to_clean].transform(lambda x: x.fillna(x.quantile(0.25)))

    # Fill missing values for specific features using first quartile by country
    cleaned_data = data.copy()
    cleaned_data[features_to_clean] = first_quartile_by_country[features_to_clean]


    return cleaned_data


def extract_features(data: pd.DataFrame, train: bool = True) -> (dict[str, dict], dict[str, dict]):
    """
    Extract features from the data and return a DataFrame with the features.
    X and Y contain search id's as indices, and property id's as indices of the inner dictionary.
    X/Y[sid][pid] contains the features/labels of the property pid in the search with sid.

    :param train: Boolean to indicate if the data is training data or test data (test set does not return Y)
    :param data:
    :return:
    """
    def extract(pid, x):

        # Calculate features
        count_window = x[columns.index('srch_room_count')] * np.max(x[columns.index('srch_booking_window')]) + x[columns.index('srch_booking_window')]
        ump = np.exp(x[columns.index('prop_log_historical_price')]) - x[columns.index('price_usd')]
        price_diff = x[columns.index('visitor_hist_adr_usd')] - x[columns.index('price_usd')]
        starrating_diff = x[columns.index('visitor_hist_starrating')] - x[columns.index('prop_starrating')]
        score1d2 = (x[columns.index('prop_location_score2')] + 0.0001) / (x[columns.index('prop_location_score1')] + 0.0001)
        
        per_fee = (x[columns.index('price_usd')] * x[columns.index('srch_room_count')]) / (x[columns.index('srch_adults_count')] + x[columns.index('srch_children_count')])
        score2ma = x[columns.index('prop_location_score2')] * x[columns.index('srch_query_affinity_score')]
        total_fee = x[columns.index('price_usd')] * x[columns.index('srch_room_count')]
        
        # Define Features for prop_id
        features[sid][pid] = [
            #x[columns.index('prop_starrating')],
            x[columns.index('prop_review_score')],
            #x[columns.index('prop_location_score1')],
            x[columns.index('prop_location_score2')],
            #x[columns.index('prop_log_historical_price')],
            x[columns.index('price_usd')],
            #x[columns.index('promotion_flag')],
            #x[columns.index('srch_query_affinity_score')],
            x[columns.index('orig_destination_distance')],
            count_window,
            ump,
            price_diff,
            starrating_diff,
            score1d2,
            per_fee,
            score2ma,
            total_fee
        ]

    features = {}
    labels = {}
    columns = list(data.columns)
    for sid, sdata in data.groupby('srch_id'):
        features[sid] = {}
        labels[sid] = {}

        for row in sdata.to_numpy():
            prop_id = row[columns.index('prop_id')]
            extract(prop_id, row)

            if train:
                # Define Labels
                labels[sid][prop_id] = 5 if row[columns.index('booking_bool')] == 1 else 1 if row[columns.index('click_bool')] == 1 else 0

    return features, labels


if __name__ == '__main__':
    SAVE_DATA = False
    SAVE_FEATURES = False  # Save the extracted features to a pickle file

    # Load Data
    TRAIN = pd.read_csv('data/training_set_VU_DM.csv')
    TEST = pd.read_csv('data/test_set_VU_DM.csv')

    # Clean Data
    TRAIN = clean_data(TRAIN, SAVE_DATA)
    TEST = clean_data(TEST, SAVE_DATA)
    
    # Extract Features
    X_train, Y_train = extract_features(TRAIN, train=True)
    X_test, _ = extract_features(TEST, train=False)

    if SAVE_FEATURES:
        pd.to_pickle(X_train, 'data/Train_Features.pickle')
        pd.to_pickle(Y_train, 'data/Train_Labels.pickle')
        pd.to_pickle(X_test, 'data/Test_Features.pickle')




