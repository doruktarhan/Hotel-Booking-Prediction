import pandas as pd
import random
import torch
import numpy as np
from torch.optim import Adam
from model import LTRModel, listwise_loss, pairwiseloss, ndcg_at_k
from tqdm import tqdm
from process_data import clean_data, extract_features
import csv


def train_LTR(X, Y, X_val, Y_val, loss_func, n_features, epochs):
    """
    Train the LTR model using the given loss function.
    :param X: Features
    :param Y: Labels
    :param loss_func: pairwise or listwise
    :param n_features: amount of features
    :param epochs: amount of epochs
    :return:
    """

    model = LTRModel(n_features=n_features)
    model = model.to(model.device)
    optim = Adam(model.parameters(), lr=0.001)
    for EPOCH in tqdm(range(epochs), desc="Iterating over Epochs"):
        model.train()
        for sid in tqdm(X_train, desc="Iterating over Search IDs"):
            features = torch.FloatTensor(list(X[sid].values())).to(model.device)
            labels = torch.FloatTensor(list(Y[sid].values())).to(model.device)

            optim.zero_grad()
            scores = model(features)

            loss = loss_func(scores, labels)
            torch.autograd.backward(scores, loss)
            optim.step()

        model.eval()
        model.evaluate(X_val, Y_val)
        torch.save(model.state_dict(), f"models/{loss_func.__name__}_model_{EPOCH}.pt")

    return model


if __name__ == '__main__':
    LOAD_FEATURES = True  # use pickled features
    SPLIT = True  # split the training data for validation (set to False for final training)

    if not LOAD_FEATURES:
        # Load Data
        TRAIN, TEST = pd.read_csv('data/training_set_VU_DM.csv'), pd.read_csv('data/test_set_VU_DM.csv')
        # Clean Data
        TRAIN, TEST = clean_data(TRAIN), clean_data(TEST)
        # Extract Features
        X_train, Y_train = extract_features(TRAIN, train=True)
        X_submission, _ = extract_features(TEST, train=False)
    else:
        # Load Pickle
        X_train = pd.read_pickle('data/Train_Features.pickle')
        Y_train = pd.read_pickle('data/Train_Labels.pickle')
        #X_submission = pd.read_pickle('data/Test_Features.pickle')

    if SPLIT:
        indices = list(X_train.keys())
        random.shuffle(indices)
        indices_train, indices_val = indices[:int(0.8 * len(indices))], indices[int(0.2 * len(indices)):]
        X_val, Y_val = {key: X_train[key] for key in indices_val}, {key: Y_train[key] for key in indices_val}
        X_train, Y_train = {key: X_train[key] for key in indices_train}, {key: Y_train[key] for key in indices_train}

    # Train model
    model = train_LTR(X_train, Y_train,
                      X_val, Y_val, pairwiseloss, n_features=5, epochs=10)

    # Evaluate model
    model.eval()
    model.evaluate(X_val, Y_val)

    # Generate Test Submission
    if not SPLIT:
        with open(f"submission_{model.__class__.__name__}_.csv", 'w') as csvfile:
            # creating a csv writer object
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(["srch_id", "prop_id"])
            model.eval()
            results = []
            for sid in tqdm(X_submission):
                labels = np.array(list(X_submission[sid].keys()))
                features = torch.FloatTensor(list(X_submission[sid].values())).to(model.device)
                scores = model(features)
                scores_sort = torch.argsort(scores.flatten(), descending=True)
                scores_sort = scores_sort.detach().cpu().numpy()
                for x in labels[scores_sort]:
                    csvwriter.writerow([sid, x])



