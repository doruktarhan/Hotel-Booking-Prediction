import pandas as pd


def clean_data(data: pd.DataFrame, save: bool = False) -> pd.DataFrame:
    """
    Clean the data and return a cleaned DataFrame
    :param data:
    :param save:
    :return:
    """
    pass


def extract_features(data: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
    """
    Extract features from the data and return a DataFrame with the features
    :param data:
    :return:
    """
    X, Y = pd.DataFrame(), pd.DataFrame()

    return X, Y



if __name__ == '__main__':
    # Load Data
    TRAIN = pd.read_csv('data/training_set_VU_DM.csv')
    TEST = pd.read_csv('data/test_set_VU_DM.csv')

    # Clean Data
    TRAIN = clean_data(TRAIN)
    TEST = clean_data(TEST)

    # Extract Features
    X_train, Y_train = extract_features(TRAIN)
    X_test, Y_test = extract_features(TEST)



