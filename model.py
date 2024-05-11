from torch import nn
from sklearn.metrics import ndcg_score
import torch
import numpy as np


class LTRModel(nn.Module):
    def __init__(self, n_features):
        super(LTRModel, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, 1))
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def forward(self, x):
        return self.layers(x)

    def evaluate(self, scores, labels):
        ndcgs = []
        for sid in scores:
            features = torch.FloatTensor(list(scores[sid].values())).to(self.device)
            labels = torch.FloatTensor(list(labels[sid].values())).to(self.device)
            scores = self(features)
            k = labels.size(0)
            scores_ = scores.detach().cpu().numpy()
            labels_ = labels.detach().cpu().numpy()
            labels_sorted = -np.sort(-labels_)
            scores_sorted = labels_[-np.argsort(-scores_.flatten())]
            ndcgs.append(ndcg_at_k(scores_sorted, labels_sorted, k))
        print(f"Mean NDCG@k: {np.mean(ndcgs)}")
        return ndcgs


def dcg_at_k(sorted_labels, k):
    if k > 0:
        k = min(sorted_labels.shape[0], k)
    else:
        k = sorted_labels.shape[0]
    denom = 1.0 / np.log2(np.arange(k) + 2.0)
    nom = 2 ** sorted_labels - 1.0
    dcg = np.sum(nom[:k] * denom)
    return dcg


def ndcg_at_k(sorted_labels, ideal_labels, k):
    return dcg_at_k(sorted_labels, k) / dcg_at_k(ideal_labels, k)


def listwise_loss(scores, labels):

    """
    Compute the LambdaRank loss.
    returns: a tensor of size [N, 1]
    """
    sigma = 1.0
    k = labels.size(0)
    scores_ = scores.detach().cpu().numpy()
    labels_ = labels.detach().cpu().numpy()
    labels_sorted = -np.sort(-labels_)
    scores_sorted = labels_[-np.argsort(-scores_.flatten())]
    delta0 = ndcg_at_k(scores_sorted, labels_sorted, k=0)
    lambda_i = pairwiseloss(scores, labels)
    delta = torch.zeros_like(lambda_i, dtype=torch.float)
    scores_delta1 = scores_sorted.copy()

    for i in range(len(scores)):
        for j in range(len(scores)):
            if i == j:
                continue
            scores_delta1[i], scores_delta1[j] = scores_sorted[j], scores_sorted[i]
            delta1 = ndcg_at_k(scores_delta1, labels_sorted, k)
            delta_ndcg = abs(delta0 - delta1)
            delta[i] += delta_ndcg
            scores_delta1[i], scores_delta1[j] = scores_sorted[j], scores_sorted[i]
            # lambda_i[i] *= delta_ndcg
    lambda_i *= delta

    return lambda_i.reshape(k, 1)


def pairwiseloss(scores, labels):
    """
    Compute pairwiseloss. (assume sigma=1.)
    return: lambda_i, a tensor of shape: [N, 1]
    """
    S_ij = torch.sign(labels[:, None] - labels[None, :])
    lambda_ij = 0.5 * (1 - S_ij) - 1 / (1 + torch.exp(scores - scores.t()))
    lambda_i = lambda_ij.sum(dim=1, keepdim=True)

    return lambda_i

