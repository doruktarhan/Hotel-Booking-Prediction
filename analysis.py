import pandas as pd
import matplotlib.pyplot as plt


def get_na_df():
    # Identify columns with NaN values in TRAIN and TEST (and define training only columns)
    train_only_cols = {'position', 'click_bool', 'booking_bool', 'gross_bookings_usd'}
    train_na_cols = TRAIN.columns[TRAIN.isna().any()].tolist()
    test_na_cols = TEST.columns[TEST.isna().any()].tolist()
    # Get the union of both lists to ensure all columns with NaN values are included (exclude training only)
    na_cols = list(set(train_na_cols + test_na_cols) - train_only_cols)
    # Create a DataFrame with the count of NaN values for the TRAIN and TEST set
    nans = pd.DataFrame(index=['TRAIN', 'TEST'], columns=na_cols)
    nans.loc['TRAIN'] = TRAIN[na_cols].isna().sum()
    nans.loc['TEST'] = TEST[na_cols].isna().sum()
    return nans.T


if __name__ == '__main__':
    TRAIN = pd.read_csv('data/training_set_VU_DM.csv')
    TEST = pd.read_csv('data/test_set_VU_DM.csv')
    nans = get_na_df(); nans.sort_index(inplace=True)
    print(nans)
