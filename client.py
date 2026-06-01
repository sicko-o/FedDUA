from model import *
import random
import torch
import torch.nn as nn
import scipy.sparse as sp
import numpy as np
from server import Server
from utlis import *
from torch_geometric.utils import from_scipy_sparse_matrix
from scipy.sparse import csr_matrix
from info_nce import InfoNCE, info_nce






class Dataset:
    def __init__(self, x ,adj, y, train , test, val, edge_index):

        self.x = x
        self.adj = adj
        self.y = y
        self.train = train
        self.test = test
        self.val = val
        self.edge_index = edge_index

class Client:
    def __init__(self, args, num_node_features, n_hidden, num_classes, client_id, dropout = 0.3):
        set_seed(0)
        if args.linear == 2:
            self.model = APPNP2Model(num_node_features ,  n_hidden , num_classes, args.alpha, args.k)
        else:
            self.model = APPNP3Model(num_node_features ,  n_hidden , num_classes, args.alpha, args.k)  
        self.data = Dataset(x = None , adj = None , y = None, train=None , test=None, val = None,  edge_index= None) 
        self.share_weight1 = torch.Tensor()
        self.share_bias1 = torch.Tensor()
        self.share_weight2 = torch.Tensor()
        self.share_bias2 = torch.Tensor()
        self.global_parameters3 = torch.Tensor()
        self.global_bias3 = torch.Tensor()


        self.global_parameters1 = torch.Tensor()
        self.global_bias1 = torch.Tensor()
        self.global_parameters2 = torch.Tensor()
        self.global_bias2 = torch.Tensor()

        self.flag = 0
        self.batch_flag = 0
        self.client_id = client_id

        self.args = args

    def load_data(self, x ,adj, y, train, test, val):
        self.data.x = x
        self.data.adj = adj
        self.data.y = y
        self.data.train = train
        self.data.test = test
        self.data.val = val



    def get_global_parameters(self, weight, bias, flag):

        if flag == 2:
            current_parameters = self.model.state_dict()

            self.global_parameters2 = weight
            self.global_bias2 = bias

        else:
            current_parameters = self.model.state_dict()

            self.global_parameters1 = weight
            self.global_bias1 = bias



    def upload_parameters(self, Server, prototypes):
        w = self.model.state_dict()
        w1, b1 = w['lin1.weight'], w['lin1.bias']
        w2, b2 = w['lin2.weight'], w['lin2.bias']
        
        w3, b3 = None, None
        if self.args.linear == 3:
            w3, b3 = w['lin3.weight'], w['lin3.bias']
            
        Server.rec_para(w1, b1, w2, b2, w3, b3, prototypes)

    def compute_prototypes(self, embeddings, labels, idx_train):

        prototypes = {}

        with torch.no_grad():
            train_emb = embeddings[idx_train].detach()
            train_lbl = labels[idx_train].long().detach()
            
            unique_labels = torch.unique(train_lbl)
            for label in unique_labels:
                l = label.item()

                mask = (train_lbl == l)
                if mask.sum() > 0:

                    proto = torch.mean(train_emb[mask], dim=0)
                    prototypes[l] = proto.cpu() 
        return prototypes

    #train
    def train(self , train_rate = 0.2, val_rate = 0.4 , batch_size = 128):
        data = self.data
        num_node = data.adj.shape[0]


        idx_train = [i for i in range(num_node) if data.train[i]]
        idx_val = [i for i in range(num_node) if data.val[i]]
        idx_test = [i for i in range(num_node) if data.test[i]]
        all_node_list = [i for i in range(num_node)]

        adj = data.adj
        adj_coo = csr_matrix(adj)
        adj_coo = from_scipy_sparse_matrix(adj_coo)[0]

        features = torch.FloatTensor(data.x)
        adj = torch.FloatTensor(data.adj)
        adj_coo = torch.LongTensor(adj_coo)

        labels = torch.FloatTensor(data.y)
        idx_train = torch.LongTensor(idx_train)
        idx_val = torch.LongTensor(idx_val)
        idx_test = torch.LongTensor(idx_test)
        all_node_list = torch.LongTensor(all_node_list)


        model = self.model
        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.Adam(self.model.parameters(), lr= self.args.lr, weight_decay=5e-4)
        DEVICE = "cuda:0" if torch.cuda.is_available() else "cuda:0"

        emb_global = []

        if DEVICE == 'cuda:0':
            device = torch.device(DEVICE)
            adj = adj.to(device)
            labels = labels.to(device)
            features = features.to(device)
            adj_coo = adj_coo.to(device)
            model = model.to(device)
            idx_train = idx_train.to(device)
            idx_val = idx_val.to(device)
            idx_test = idx_test.to(device)
            


        if self.flag == 0:

            pass
            
        else:    
            if self.args.global_view == 'output':
                output = torch.mm(adj, features)

                g_w1 = self.global_parameters1.to(device)
                g_b1 = self.global_bias1.to(device)

                emb_global = torch.matmul(output, g_w1.T) + g_b1.unsqueeze(0)

            else:
                g_w1 = self.global_parameters1.to(device)
                g_b1 = self.global_bias1.to(device)
                
                emb_global = torch.matmul(features, g_w1.T) + g_b1.unsqueeze(0)


            criterion_cl = ContrastiveLoss(num_node)



        if self.args.dataset in ['Cora', 'CiteSeer']:
            self.batch_flag = 0
        elif self.args.dataset in ['Photo', 'PubMed', 'Blog']:
            self.batch_flag = 1
        else:
            self.batch_flag = 2

        if self.batch_flag == 0:    


            criterion_supcon = SupervisedContrastiveLoss(temperature=0.2)

            

            if 'emb_global' in locals() and emb_global is not None:
                emb_global = emb_global

            for epoch in range(self.args.num_epochs):
                optimizer.zero_grad()

                loss_supcon = 0
                loss_global = 0
                

                out1, out2 = model(features, adj_coo)
                
                if self.flag == 0:
                    loss = criterion(out2[idx_train], labels[idx_train].long())
                    loss.backward()
                    optimizer.step()
                else:

                    loss_ce = criterion(out2[idx_train], labels[idx_train].long())

                    probs = F.softmax(out2, dim=1)
                    max_probs, preds = torch.max(probs, dim=1) 
                    
                    mask_high = torch.zeros(num_node, dtype=torch.bool).to(device)
                    mask_high[max_probs > self.args.threshold] = True
                    mask_high[idx_train] = False 
                    idx_pseudo = torch.where(mask_high)[0]
                    
                    mask_uncertain = (~mask_high)
                    mask_uncertain[idx_train] = False
                    idx_uncertain = torch.where(mask_uncertain)[0]
                    
                    if len(idx_pseudo) > 0:
                        combined_idx = torch.cat([idx_train, idx_pseudo])
                        combined_labels = torch.cat([
                            labels[idx_train].long(), 
                            preds[idx_pseudo].long() 
                        ])

                        loss_supcon = criterion_supcon(out1[combined_idx], combined_labels)
                    else:
                        loss_supcon = criterion_supcon(out1[idx_train], labels[idx_train].long())


                    if len(idx_uncertain) > 0:

                        loss_global = contrastive_subgraph_loss(
                            out1[idx_uncertain], 
                            emb_global[idx_uncertain]
                        )

                    loss = loss_ce + self.args.lamda1 * loss_supcon + self.args.lamda2 * loss_global
                    
                    loss.backward()
                    optimizer.step()


        if self.batch_flag == 1:  
            criterion_supcon = SupervisedContrastiveLoss(temperature=0.2)
            
            model.train()
            
            for epoch in range(self.args.num_epochs):
                optimizer.zero_grad()

                out1, out2 = model(features, adj_coo)

                if self.flag == 0:
                    loss = criterion(out2[idx_train], labels[idx_train].long())
                    loss.backward()
                    optimizer.step()
                else:

                    loss_ce = criterion(out2[idx_train], labels[idx_train].long())              
                    
                    probs = F.softmax(out2, dim=1)
                    max_probs, preds = torch.max(probs, dim=1)
                    
                    mask_high = max_probs > self.args.threshold
                    mask_high[idx_train] = False
                    idx_pseudo = torch.where(mask_high)[0]

                    mask_uncertain = (~mask_high)
                    mask_uncertain[idx_train] = False 
                    idx_uncertain = torch.where(mask_uncertain)[0]

                    loss_supcon = 0
                    if len(idx_pseudo) > 0:
                        supcon_idx = torch.cat([idx_train, idx_pseudo])
                        supcon_labels = torch.cat([labels[idx_train].long(), preds[idx_pseudo].long()])
                    else:
                        supcon_idx = idx_train
                        supcon_labels = labels[idx_train].long()

                    perm_sup = torch.randperm(len(supcon_idx)).to(device)
                    supcon_idx = supcon_idx[perm_sup]
                    supcon_labels = supcon_labels[perm_sup]
                    
                    supcon_batches = (len(supcon_idx) // batch_size) + 1
                    
                    for i in range(supcon_batches):
                        start = i * batch_size
                        end = min((i + 1) * batch_size, len(supcon_idx))
                        if start >= end: break
                        
                        b_idx = supcon_idx[start:end]
                        b_lbl = supcon_labels[start:end]
                        
                        loss_supcon += criterion_supcon(out1[b_idx], b_lbl)
                    
                    loss_global = 0
                    
                    if len(idx_uncertain) > 0:
                        global_batches = (len(idx_uncertain) // batch_size) + 1
                        
                        for i in range(global_batches):
                            start = i * batch_size
                            end = min((i + 1) * batch_size, len(idx_uncertain))
                            if start >= end: break
                            
                            b_idx = idx_uncertain[start:end]
                            
                            loss_global += contrastive_subgraph_loss(out1[b_idx], emb_global[b_idx])

                    loss = self.args.factor * loss_ce + self.args.lamda1 * loss_supcon + self.args.lamda2 * loss_global
                    
                    
                    loss.backward()
                    optimizer.step()


        if self.batch_flag == 2:  
            criterion_supcon = SupervisedContrastiveLoss(temperature=0.2)
            threshold = 0.9
            MAX_SAMPLES = 512
            
            model.train()
            
            for epoch in range(self.args.num_epochs):
                optimizer.zero_grad()

                out1, out2 = model(features, adj_coo)

                if self.flag == 0:
                    loss = criterion(out2[idx_train], labels[idx_train].long())
                    loss.backward()
                    optimizer.step()
                else:
                    loss_ce = criterion(out2[idx_train], labels[idx_train].long())              
                    
                    probs = F.softmax(out2, dim=1)
                    max_probs, preds = torch.max(probs, dim=1)
                    
                    mask_high = max_probs > self.args.threshold
                    mask_high[idx_train] = False
                    idx_pseudo = torch.where(mask_high)[0]

                    mask_uncertain = (~mask_high)
                    mask_uncertain[idx_train] = False 
                    idx_uncertain = torch.where(mask_uncertain)[0]

                    loss_supcon = 0
                    if len(idx_pseudo) > 0:
    
                        supcon_idx = torch.cat([idx_train, idx_pseudo])
                        supcon_labels = torch.cat([labels[idx_train].long(), preds[idx_pseudo].long()])

                        current_count = len(supcon_idx)
                        if current_count > MAX_SAMPLES:

                            perm = torch.randperm(current_count, device=device)[:MAX_SAMPLES]
                            supcon_idx = supcon_idx[perm]
                            supcon_labels = supcon_labels[perm]
                        
                        loss_supcon = criterion_supcon(out1[supcon_idx], supcon_labels)

                    loss_global = 0
                    if len(idx_uncertain) > 0:
                        uncertain_sample_idx = idx_uncertain
                        if len(idx_uncertain) > MAX_SAMPLES:
                            perm = torch.randperm(len(idx_uncertain), device=device)[:MAX_SAMPLES]
                            uncertain_sample_idx = idx_uncertain[perm]
                        
                        loss_global = contrastive_subgraph_loss(out1[uncertain_sample_idx], emb_global[uncertain_sample_idx])

                    loss = 10 * loss_ce + 0.1 * loss_supcon + 1 * loss_global
                    loss.backward()
                    optimizer.step()



        model.eval()
        
        with torch.no_grad():

            final_out1, final_out2 = model(features, adj_coo)
            local_prototypes = self.compute_prototypes(final_out1, labels, idx_train)

  
            val_output1, val_output2 = model(features, adj_coo)
            
            if self.flag == 0:
                val_loss = criterion.forward(val_output2[idx_val], labels[idx_val].long()) 
            else:
                val_loss = criterion.forward(val_output2[idx_val], labels[idx_val].long())
                

            _, val_predicted = torch.max(val_output2[idx_val], dim=1)
            val_correct = (val_predicted == labels[idx_val].long()).sum().item()
            val_accuracy = val_correct / idx_val.size(0)

  
            test_output1, test_output2 = model(features, adj_coo)
            if self.flag == 0:
                
                test_loss = criterion.forward(test_output2[idx_test], labels[idx_test].long())
            else:
                test_loss = criterion.forward(test_output2[idx_test], labels[idx_test].long())
               
            _, predicted = torch.max(test_output2[idx_test], dim=1)

            correct = (predicted == labels[idx_test].long()).sum().item()
            test_accuracy = correct / idx_test.size(0)


            



        self.flag = self.flag + 1
    
        w = self.model.state_dict()

        self.share_weight1 = w['lin1.weight']

        self.share_bias1 = w['lin1.bias']

        self.share_weight2 = w['lin2.weight']

        self.share_bias2 = w['lin2.bias']


    



        return test_accuracy, val_accuracy , val_loss, local_prototypes 



