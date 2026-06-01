import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.autograd import Variable
from scipy.sparse import csgraph
import numpy as np
from scipy.linalg import fractional_matrix_power, inv, expm
from scipy.sparse import eye, lil_matrix, csr_matrix
import random

class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.5):
        super(SupervisedContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        """
        features: [N, dim]
        labels: [N]
        """
        device = features.device
        
        features = F.normalize(features, dim=1)
        similarity_matrix = torch.matmul(features, features.T)
        
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device) 
        
        logits_mask = torch.scatter(
            torch.ones_like(mask), 
            1, 
            torch.arange(features.size(0)).view(-1, 1).to(device), 
            0
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(similarity_matrix / self.temperature)
        log_prob = logits_mask * exp_logits
        log_prob = torch.log(log_prob.sum(1, keepdim=True) + 1e-9) 
        
        mean_log_prob_pos = (mask * (similarity_matrix / self.temperature)).sum(1) / (mask.sum(1) + 1e-9)
        
        loss = - (mean_log_prob_pos - log_prob.squeeze())
        return loss.mean()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

def select_nodes(num_node, batch_size):
    if batch_size > num_node:
        raise ValueError("batch_size should not exceed num_node")


    node_list = list(range(num_node))


    selected_nodes = random.sample(node_list, batch_size)

    return selected_nodes

def contrastive_subgraph_loss(local_emb, global_emb, temperature=0.5):



    similarity_matrix = F.cosine_similarity(local_emb.unsqueeze(1), global_emb.unsqueeze(0), dim=2)
    

    positives = torch.exp(torch.diag(similarity_matrix) / temperature)
    

    negatives = torch.sum(torch.exp(similarity_matrix / temperature), dim=1)
    

    loss = -torch.log(positives / negatives)
    return loss.mean()


def contrastive_subgraph_loss_no_mean(x, x_aug, T=0.5):

    
    batch_size, _ = x.shape
    x_abs = x.norm(dim=1)
    x_aug_abs = x_aug.norm(dim=1)


    sim_matrix = torch.einsum('ik,jk->ij', x, x_aug) / torch.einsum('i,j->ij', x_abs, x_aug_abs)
    sim_matrix = torch.exp(sim_matrix / T)
    

    pos_sim = sim_matrix[range(batch_size), range(batch_size)]
    

    loss = pos_sim / (sim_matrix.sum(dim=1) - pos_sim + 1e-9)
    loss = - torch.log(loss + 1e-9)
    
    return loss

def calculate_average(lst):

    return sum(lst) / len(lst)



def readout(emb):

    temp = torch.mean(emb, dim=0)

    return temp



def calculate(weight_list):
    random_matrix = generate_matrix()
    client_emb = []
    for item in weight_list:
        temp = torch.mm(random_matrix, item)
        client_emb.append(temp)

    graph_emb = readout(client_emb)
    combined_emb = torch.cat(graph_emb, dim=0)
    result = torch.cosine_similarity(combined_emb.unsqueeze(1), combined_emb.unsqueeze(0), dim=2)
    result= F.softmax(result, dim=1)
    return result


def graph_aggregated(weight, sim, client_num, bias):
    weight_sum = []
    bias_sum = []
    temp = torch.zeros(1433, 128)
    bias_temp = torch.zeros_like(bias[0])




    for i in range(client_num):
        for j in range(client_num):

            temp += sim[i][j] * weight[j]
            bias_temp += sim[i][j] * bias[j]

        weight_sum.append(temp)
        bias_sum.append(bias_temp)

        temp = torch.zeros(1433, 128)
        bias_temp = torch.zeros_like(bias[0])

    return weight_sum, bias_sum


def get_aggregated(weight, sim, client_num, bias):
    weight_sum = []
    bias_sum = []
    temp = torch.zeros(7, 64)
    bias_temp = torch.zeros_like(bias[0])

    for i in range(client_num):
        for j in range(client_num):

            temp += 0.2 * weight[j]
            bias_temp += 0.2 * bias[j]

        weight_sum.append(temp)
        bias_sum.append(bias_temp)

        temp = torch.zeros(7, 64)
        bias_temp = torch.zeros_like(bias[0])

    return weight_sum, bias_sum

def max_similarity(weight_list):
    average_weight = []
    for item in weight_list:

        max_pooling_result, _ = torch.max(item, dim=0)


        max_pooling_result = torch.unsqueeze(max_pooling_result, dim=0)
        average_weight.append(max_pooling_result)

    combined_weight = torch.cat(average_weight, dim=0)



    result = torch.cosine_similarity(combined_weight.unsqueeze(1), combined_weight.unsqueeze(0), dim=2)


    t = 0.5
    result= F.softmax(result/t, dim=1)

    return result





class ContrastiveLoss(nn.Module):
    def __init__(self, batch_size, temperature=0.5):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, emb_i, emb_j):
        """
        emb_i and emb_j are batches of embeddings, where corresponding indices are pairs
        z_i, z_j as per SimCLR paper
        """
        batch_size = emb_i.size(0)
        representations = torch.cat([emb_i, emb_j], dim=0)

        similarity_matrix = F.cosine_similarity(representations.unsqueeze(1), representations.unsqueeze(0), dim=2)


        sim_ij = torch.diag(similarity_matrix, batch_size)
        sim_ji = torch.diag(similarity_matrix, -batch_size)
        positives = torch.cat([sim_ij, sim_ji], dim=0)

        nominator = torch.exp(positives / self.temperature)
        denominator = torch.exp(similarity_matrix / self.temperature)

        mask = torch.eye(2 * batch_size, dtype=torch.bool).to(representations.device)

        denominator = torch.where(mask, torch.zeros_like(denominator), denominator)

        loss_partial = -torch.log(nominator / torch.sum(denominator, dim=1))
        loss = torch.sum(loss_partial) / (2 * batch_size)
        
        return loss




class ContrastiveLossgraph(nn.Module):
    def __init__(self, temperature=0.5):
        super().__init__()
        self.register_buffer("temperature", torch.tensor(temperature))
            
    def forward(self, emb_i, emb_pos, emb_neg):

        z_i = F.normalize(emb_i, dim=1)

        z_pos = F.normalize(emb_pos.unsqueeze(0), dim=1).squeeze(0)
        z_neg = F.normalize(emb_neg.unsqueeze(0), dim=1).squeeze(0)

        similarity_pos = torch.cosine_similarity(z_i, z_pos, dim=1)
        similarity_neg = torch.cosine_similarity(z_i, z_neg, dim=1)

        nominator = torch.exp(similarity_pos / self.temperature)
        denominator = torch.exp(similarity_neg / self.temperature)
    
        loss_partial = -torch.log(nominator / (nominator + denominator))
        loss = torch.mean(loss_partial)
        return loss





class MultiCEFocalLoss(torch.nn.Module):
    def __init__(self, class_num, gamma=10, alpha=None, reduction='mean'):
        super(MultiCEFocalLoss, self).__init__()
        if alpha is None:
            self.alpha = Variable(torch.ones(class_num, 1))
        else:
            self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.class_num =  class_num

    def forward(self, predict, target):
        pt = F.softmax(predict, dim=1) 
        class_mask = F.one_hot(target, self.class_num) 
        ids = target.view(-1, 1) 
        alpha = self.alpha[ids.data.view(-1)] 
        probs = (pt * class_mask).sum(1).view(-1, 1) 
        log_p = probs.log()

        loss = -alpha * (torch.pow((1 - probs), self.gamma)) * log_p

        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        return loss
    

    


def fedavg(adj_list, num_clients):
    w = []
    for i in range(num_clients):
        w.append(adj_list[i].shape[0])
    print(w)
    return w

def early_stopping(vA, tA, patience=5):
    best_vA = -float('inf')
    patience_counter = 0
    best_epoch = 0

    for epoch in range(len(vA)):
        current_vA = vA[epoch]

        if current_vA > best_vA:
            best_vA = current_vA
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}, with best validation accuracy: {best_vA}")
            print(f"Test accuracy at this point: {tA[best_epoch]}")
            return tA[best_epoch]


    print(f"No early stopping, best validation accuracy: {best_vA} at epoch {best_epoch}")
    print(f"Test accuracy at this point: {tA[best_epoch]}")
    return tA[best_epoch]


def select_best_validation(vA, tA):
    best_vA = -float('inf')
    best_epoch = 0

    for epoch in range(len(vA)):
        current_vA = vA[epoch]

        if current_vA > best_vA:
            best_vA = current_vA
            best_epoch = epoch

    print(f"validation accuracy: {best_vA} at epoch {best_epoch}")
    print(f"Corresponding test accuracy: {tA[best_epoch]}")
    return tA[best_epoch] , best_epoch


def update_metrics(
        round_idx,
        test_Accuracys,
        val_Accuracys,
        valloss,
        tA,
        vA,
        test_final_acc):

    test_ACC = calculate_average(test_Accuracys)
    val_ACC = calculate_average(val_Accuracys)
    loss = calculate_average(valloss)

    tA.append(test_ACC)
    vA.append(val_ACC)


    if test_ACC > test_final_acc:
        test_final_acc = test_ACC

    print(
    f"Round {round_idx+1:03d} | "
    f"Average Traning Loss: {loss:.4f} | "
    f"Val Acc: {val_ACC:.4f}"
)

    return (
        loss,
        test_ACC,
        val_ACC,
        test_final_acc,

    )