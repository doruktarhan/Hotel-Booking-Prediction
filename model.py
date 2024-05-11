from torch import nn
from sklearn.metrics import ndcg_score
import torch


class LTRModel(nn.Module):
    def __init__(self, n_features):
        super(LTRModel, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, 1))

    def forward(self, x):
        return self.layers(x)


def listwise_loss(scores, labels):

    """
    Compute the LambdaRank loss.
    returns: a tensor of size [N, 1]
    """
    sigma = 1.0
    k = labels.size(0)
    labels_sorted, _ = torch.sort(labels, descending=True)
    scores_sorted = labels[torch.argsort(scores.flatten(), descending=True)]
    delta0 = ndcg_score(y_true=[labels_sorted.cpu().numpy()], y_score=[scores_sorted.cpu().numpy()], k=1)
    lambda_i = torch.zeros_like(scores, dtype=torch.float)

    for i in range(len(scores)):
        for j in range(len(scores)):
            if i == j:
                continue
            scores_delta1 = scores_sorted.clone()
            scores_delta1[i], scores_delta1[j] = scores_sorted[j], scores_sorted[i]
            S_ij = torch.sign(labels[i] - labels[j])
            sigma_scores = sigma * (scores[i] - scores[j])
            lambda_ij = sigma * (1 / 2 * (1 - S_ij) - 1 / (1 + torch.exp(sigma_scores)))
            delta1 = ndcg_score(y_true=[labels_sorted.cpu().numpy()], y_score=[scores_delta1.numpy()], k=k)
            delta_ndcg = abs(delta0 - delta1)
            lambda_i[i] += delta_ndcg * lambda_ij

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





