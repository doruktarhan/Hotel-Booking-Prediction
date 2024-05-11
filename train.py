import pandas as pd
import random
import torch
from torch.optim import Adam
from model import LTRModel, listwise_loss, pairwiseloss
from tqdm import tqdm
from process_data import clean_data, extract_features


def train_LTR(X, Y, loss_func, n_features, epochs):
    """
    Train the LTR model using the given loss function.
    :param X: Features
    :param Y: Labels
    :param loss_func: pairwise or listwise
    :param n_features: amount of features
    :param epochs: amount of epochs
    :return:
    """

    model = LTRModel(n_features=n_features).to(device)
    optim = Adam(model.parameters(), lr=0.001)
    model.train()
    for EPOCH in tqdm(range(epochs), desc="Iterating over Epochs"):
        for sid in tqdm(X_train, desc="Iterating over Search IDs"):
            features = torch.FloatTensor(list(X[sid].values())).to(device)
            labels = torch.FloatTensor(list(Y[sid].values())).to(device)

            optim.zero_grad()
            scores = model(features)

            loss = loss_func(scores, labels)
            torch.autograd.backward(scores, loss)
            optim.step()
            # print(torch.sum(loss))
        torch.save(model.state_dict(), f"models/{loss_func}_EPOCH_{EPOCH}.pt")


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
        X_submission = pd.read_pickle('data/Test_Features.pickle')

    if SPLIT:
        indices = list(X_train.keys())
        random.shuffle(indices)
        indices_train, indices_val = indices[:int(0.8 * len(indices))], indices[int(0.8 * len(indices)):]
        X_val, Y_val = {key: X_train[key] for key in indices_val}, {key: Y_train[key] for key in indices_val}
        X_train, Y_train = {key: X_train[key] for key in indices_train}, {key: Y_train[key] for key in indices_train}


    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')



    train_LTR(X_train, Y_train, pairwiseloss, n_features=5, epochs=5)

