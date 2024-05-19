import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import lightgbm as lgb
from lightgbm import LGBMRanker
import numpy as np

SAVE_SUBMISSION = True

# Convert Lars data to DF format
def convert_dict_data_to_df(X_train, Y_train):
    rows_list = []
    for srch_id, props in X_train.items():
        for prop_id, features in props.items():
            row = {'srch_id': srch_id, 'prop_id': prop_id}
            for i, feature in enumerate(features):
                feature_name = 'feature_' + str(i + 1)
                row[feature_name] = feature
            rows_list.append(row)
    df = pd.DataFrame(rows_list)
    labels = []
    for srch_id, props in Y_train.items():
        for prop_id, label in props.items():
            labels.append(label)
    df['label'] = labels
    return df

# Convert Lars data to DF format for submission
def convert_dict_data_to_df_submission(X_train):
    rows_list = []
    for srch_id, props in X_train.items():
        for prop_id, features in props.items():
            row = {'srch_id': srch_id, 'prop_id': prop_id}
            for i, feature in enumerate(features):
                feature_name = 'feature_' + str(i + 1)
                row[feature_name] = feature
            rows_list.append(row)
    df = pd.DataFrame(rows_list)
    return df

def split_data_groups(df):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    for train_idx, test_idx in gss.split(df, groups=df['srch_id']):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]
    return train_df, test_df

# Extract group sizes
def get_group_sizes(data,group_col='srch_id'):
    return data.groupby(group_col).size().to_list()

def convert_lgb_dataset(train_df, test_df):
    # Extract trainable features and get X and y
    X_train = train_df.drop(columns=['srch_id', 'prop_id', 'label'])
    y_train = train_df['label']
    X_test = test_df.drop(columns=['srch_id', 'prop_id', 'label'])
    y_test = test_df['label']
    
    train_group = get_group_sizes(train_df)
    test_group = get_group_sizes(test_df)
    
    # Convert training and testing data to LightGBM Dataset
    dtrain = lgb.Dataset(data=X_train, label=y_train, group=train_group)
    dtest = lgb.Dataset(data=X_test, label=y_test, group=test_group, reference=dtrain)
    
    return dtrain, dtest


# Calculate NDCG for top k ranks
def dcg_at_k(r, k):
    r = np.asfarray(r)[:k]
    return np.sum(r / np.log2(np.arange(2, len(r) + 2)))

def idcg_at_k(r, k):
    best_relevances = sorted(r, reverse=True)[:k]
    return dcg_at_k(best_relevances, k)

def ndcg_at_k(r, k):
    dcg_max = idcg_at_k(r, k)
    if not dcg_max:
        return 0.0
    return dcg_at_k(r, k) / dcg_max

def calculate_ndcg_top_k(sorted_df, k):
    ndcg_values = []
    for name, group in sorted_df.groupby('srch_id'):
        scores = group['label'].tolist()
        ndcg = ndcg_at_k(scores, k)
        ndcg_values.append(ndcg)
    average_ndcg = np.mean(ndcg_values)
    return average_ndcg

# Load Pickle Preprocessed data by Laars script
X_train = pd.read_pickle('data/Train_Features.pickle')
Y_train = pd.read_pickle('data/Train_Labels.pickle')

# Convert dict data into dataframe type with search id and prop id as columns
df = convert_dict_data_to_df(X_train, Y_train)


########################## LightGBM Model ##############################################



# Split the data to train and test preserving the groups
train_df, test_df = split_data_groups(df)



############################# Change the booked value ############################ 
df['label'] = df['label'].replace(5, 30)






# Get the LightGBM dataset form of data
dtrain, dtest = convert_lgb_dataset(train_df, test_df)







# LightGBM parameters
params = {
    'objective': 'lambdarank', #rank_xendcg try isntead
    'boosting_type': 'gbdt',
    'num_leaves': 100,
    'learning_rate': 0.01,
    'metric': 'ndcg',
    'force_col_wise': True,
    'min_child_samples': 15,
    'bagging_fraction': 0.8,
    'bagging_freq': 2,
    'min_split_gain': 0.90,
    'verbosity': -1
}

# Train the model
num_rounds = 5000
bst = lgb.train(params, 
                dtrain, 
                num_boost_round=num_rounds,
                valid_sets=[dtrain, dtest],
                early_stopping_rounds=100)



########################################################################################
# Get the predictions
predictions = bst.predict(test_df.drop(columns=['srch_id', 'prop_id', 'label']))


#get back to original booked value to get the score truely
test_df['label'] = test_df['label'].replace(30, 5)


# Insert predictions to test df
test_df['predictions'] = predictions

# Sort the test df to get rankings based on predictions
sorted_df = test_df.sort_values(by=['srch_id', 'predictions'], ascending=[True, False])


# Find the average NDCG score for the test results
top_k = 5
avg_ndcg = calculate_ndcg_top_k(sorted_df, top_k)
print(f'Average NDCG for the test set: {round(avg_ndcg, 5)}')

#save the ranks for validation model 
ranks_name = 'ranks_ensemble/validation_lgb_ranks_' + str(round(avg_ndcg, 5)) + '.csv'
sorted_df.to_csv(ranks_name, index=False)


if SAVE_SUBMISSION:
    X_submission = pd.read_pickle('data/Test_Features.pickle')
    sub_df = convert_dict_data_to_df_submission(X_submission)
    
    X_sub = sub_df.drop(columns=['srch_id', 'prop_id'])
    sub_prop_ids = sub_df[['srch_id', 'prop_id']]
    
    dtest_sub = lgb.Dataset(X_sub, reference=dtrain)
    predictions = bst.predict(X_sub)
    
    # Add the predictions to the sub_prop_ids DataFrame
    sub_prop_ids['predicted_score'] = predictions
    
    #save the ranks for the ensemble model
    ranks_name = 'ranks_ensemble/submission_lgb_ranks_' + str(round(avg_ndcg, 5)) + '.csv'
    sub_prop_ids.to_csv(ranks_name, index=False)
    
    # Sort the submission df
    submission_df = sub_prop_ids.sort_values(by=['srch_id', 'predicted_score'], ascending=[True, False])
    
    # Get into the last form
    final_submission = submission_df[['srch_id', 'prop_id']]
    
    # Save the dict
    submission_name = 'submissions/submission_lgb_' + str(round(avg_ndcg, 5)) + '.csv'
    final_submission.to_csv(submission_name, index=False)

