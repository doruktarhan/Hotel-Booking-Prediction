import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import xgboost as xgb
import numpy as np

SAVE_SUBMISSION = False

#convert Lars data to DF format
def convert_dict_data_to_df(X_train,Y_train):
    
    rows_list = []
    for srch_id , props in X_train.items():
        for prop_id, features in props.items():
            row = {'srch_id':srch_id,
                    'prop_id': prop_id
            }
            i = 0
            for feature in features:
                feature_name = 'feature_' + str(i+1)
                row[feature_name] = feature
                i+=1
            
            rows_list.append(row)     
    df = pd.DataFrame(rows_list)
    labels = []
    for srch_id , props in Y_train.items():
        for prop_id, label in props.items():
            labels.append(label)
                
    df['label'] = labels       
        
    return df

#convert Lars data to DF format
def convert_dict_data_to_df_submission(X_train):
    
    rows_list = []
    for srch_id , props in X_train.items():
        for prop_id, features in props.items():
            row = {'srch_id':srch_id,
                    'prop_id': prop_id
            }
            i = 0
            for feature in features:
                feature_name = 'feature_' + str(i+1)
                row[feature_name] = feature
                i+=1
            rows_list.append(row)
    df = pd.DataFrame(rows_list)
        
    return df

def split_data_groups(df):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42)

    # `search_id` is used to find groups
    for train_idx, test_idx in gss.split(df, groups=df['srch_id']):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]     
    return train_df,test_df
        
# extract group sizes
def get_group_sizes(data):
    return data.groupby('srch_id').size().to_list()       
        
def convert_xgb_dtmarix(train_df,test_df):        
     
    #extract trainable features and get X and y          
    X_train = train_df.drop(columns=['srch_id','prop_id','label'])
    y_train = train_df['label']
    
    X_test = test_df.drop(columns = ['srch_id','prop_id','label'])
    y_test = test_df['label']
    
    test_prop_ids = test_df[['srch_id','prop_id']]  
    
    
    # Convert training and testing data to DMatrix
    dtrain = xgb.DMatrix(data=X_train, label=y_train)
    dtest = xgb.DMatrix(data=X_test, label=y_test)
    
    # Set group information
    dtrain.set_group(get_group_sizes(train_df))
    dtest.set_group(get_group_sizes(test_df))
    
    return dtrain, dtest


#calculate ndcg for top k ranks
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
def calculate_ndcg_top_k(sorted_df,k):
    ndcg_values = []
    for name, group in sorted_df.groupby('srch_id'):
        scores = group['label'].tolist()
        ndcg = ndcg_at_k(scores, k)
        ndcg_values.append(ndcg)
    #calculate the avg ndcg between queries
    average_ndcg = np.mean(ndcg_values)
    return average_ndcg




# Load Pickle Preproceswd data by Laars script
X_train = pd.read_pickle('data/Train_Features.pickle')
Y_train = pd.read_pickle('data/Train_Labels.pickle')



#convert dict data into dataframe type with search id and prop id as columns
df = convert_dict_data_to_df(X_train,Y_train)
#split the data to train and test presevring the groups 
train_df,test_df = split_data_groups(df)
#get the xgb dmatrix form of data 
dtrain, dtest = convert_xgb_dtmarix(train_df,test_df)

########################## model ##############################################


# XGBoost parameters
params = {
    'objective': 'rank:ndcg',  # or 'rank:ndcg' to directly optimize NDCG
    'eval_metric': 'ndcg',         # NDCG as the evaluation metric
    'eta': 0.01,
    'max_depth': 10,
    'min_child_weight': 1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'verbosity': 1,
}



# Train the model
num_rounds = 1000
watchlist = [(dtrain, 'train'), (dtest, 'eval')]
bst = xgb.train(params,
                dtrain,
                num_boost_round=num_rounds,
                early_stopping_rounds=50,
                evals=watchlist)

#get the predictions
predictions = bst.predict(dtest)
#insert predictions to test df
test_df['predictions'] = predictions
#sort the test df to get rankngs based on predictions
sorted_df = test_df.sort_values(by=['srch_id', 'predictions'], ascending=[True, False])
#find the average ndcg score for the test results
top_k = 5
avg_ndcg = calculate_ndcg_top_k(sorted_df,top_k)
print(f'Avergae ndcg for the test set: {round(avg_ndcg,5)}')


if SAVE_SUBMISSION:
    
    X_submission = pd.read_pickle('data/Test_Features.pickle')
    sub_df = convert_dict_data_to_df_submission(X_submission)
    
    X_sub = sub_df.drop(columns = ['srch_id','prop_id'])
    sub_prop_ids = sub_df[['srch_id','prop_id']]
    
    dtest_sub = xgb.DMatrix(X_sub)
    predictions = bst.predict(dtest_sub)
    
    # Add the predictions to the sub_prop_ids DataFrame
    sub_prop_ids['predicted_score'] = predictions
    #sort the submission df
    submission_df = sub_prop_ids.sort_values(by=['srch_id', 'predicted_score'], ascending=[True, False])
    #get into the last form
    final_submission = submission_df[['srch_id','prop_id']]
    #save the dict
    submission_name = 'submissions/sumbission_xgb_' + str(round(avg_ndcg,5)) + '.csv'
    final_submission.to_csv(submission_name, index=False)



















































