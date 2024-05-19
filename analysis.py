import pandas as pd
import numpy as np
import seaborn as sns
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
    nans.loc['TRAIN'] = TRAIN[na_cols].isna().sum(); nans.loc['TEST'] = TEST[na_cols].isna().sum()
    nans_train = TRAIN[list(train_only_cols)].isna().sum()
    return nans.T, nans_train

def general_info():
    print("TRAIN set shape:", TRAIN.shape)
    print("TEST set shape:", TEST.shape)
    range_train, range_test = TRAIN.describe(), TEST.describe()
    return range_train, range_test


def plot_datetime():
    daily_data = TRAIN.resample('D', on='date_time').size()
    mean_value = daily_data.mean()

    plt.figure(figsize=(15, 10))
    plt.grid(True)
    daily_data.plot(marker='o', markersize=4)
    plt.axhline(y=mean_value, color='b', linestyle='--', label=f'Mean: {mean_value:.2f}')
    plt.xlabel('Date', fontsize=13)
    plt.ylabel('Number of Searches', fontsize=13)
    plt.title('Number of Searches Over Days', fontsize=15)
    plt.legend()
    plt.show()


def abs_corr(x):
    '''
    Returns columns with a abs correlation value higher than x
    :param x:
    :return:
    '''
    corr_matrix = TRAIN.corr()
    corr_abs = corr_matrix.abs()
    sol = (corr_abs.where(np.triu(np.ones(corr_abs.shape), k=1).astype(bool))
           .stack()
           .sort_values(ascending=False))
    return sol[sol > x], corr_matrix



if __name__ == '__main__':
    TRAIN = pd.read_csv('data/training_set_VU_DM.csv')
    TEST = pd.read_csv('data/test_set_VU_DM.csv')
    TRAIN['date_time'] = pd.to_datetime(TRAIN['date_time']); TEST['date_time'] = pd.to_datetime(TEST['date_time'])

    plot_datetime()

    nans, nans_train = get_na_df(); nans.sort_index(inplace=True)
    print(f"Nans of Train and Test Columns: \n{nans}\n")
    print(f"Nans Train only Columns: \n{nans_train}\n")

    corr1, corr_m = abs_corr(0.4)
    print(f"Correlations higher than 0.4: \n{corr1}\n")
    for coll in ['click_bool', 'booking_bool']:
        print(f"(ABS) Correlations of {coll} higher than 0.4: {corr_m[corr_m[coll].abs() > 0.4][coll]}\n")

    r_train, r_test = general_info()
