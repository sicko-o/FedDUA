import torch
import torch.nn.functional as F
import copy
import numpy as np
import time
from model import APPNP2Model, APPNP3Model 

class Server(object):
    def __init__(self, args, client_num, w):
        self.args = args 
        self.client_num = client_num
        self.w = w
        
        self.parameters1 = []
        self.bias1 = []
        self.parameters2 = []
        self.bias2 = []
        self.parameters3 = [] 
        self.bias3 = []       
        
        self.aggregated_weight1 = torch.Tensor()
        self.aggregated_bias1 = torch.Tensor()
        self.aggregated_weight2 = torch.Tensor()
        self.aggregated_bias2 = torch.Tensor()
        self.aggregated_weight3 = torch.Tensor() 
        self.aggregated_bias3 = torch.Tensor()  

        self.personalized_weights1 = []
        self.personalized_bias1 = []
        self.personalized_weights2 = []
        self.personalized_bias2 = []
        

        self.personalized_weights3 = []
        self.personalized_bias3 = []
        
        self.uploaded_prototypes = [] 
        
  
        self.global_protos = {}
        self.round_counter = 0 
        

        if args.linear == 2:
            self.temp_model = APPNP2Model(1433, args.hidden_dim, args.classes, args.alpha, args.k)
        else:
            self.temp_model = APPNP3Model(1433, args.hidden_dim, args.classes, args.alpha, args.k)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.temp_model = self.temp_model.to(self.device)

    def rec_para(self, weight1, bias1, weight2, bias2, weight3, bias3, prototypes):
        self.parameters1.append(weight1)
        self.bias1.append(bias1)
        self.parameters2.append(weight2)
        self.bias2.append(bias2)
        self.parameters3.append(weight3) 
        self.bias3.append(bias3)
        self.uploaded_prototypes.append(prototypes)

    def update_global_protos_momentum(self, current_avg_protos, alpha=0.8):

        if not self.global_protos:
            self.global_protos = copy.deepcopy(current_avg_protos)
            return

        for label, proto in current_avg_protos.items():
            if label in self.global_protos:
                self.global_protos[label] = alpha * self.global_protos[label] + (1 - alpha) * proto
            else:
                self.global_protos[label] = proto

    
    def build_anchor_graph(self, num_anchors, k_neighbors=3):

        proto_list = list(self.global_protos.values())
        if len(proto_list) == 0:
            return None, None

        proto_tensor = torch.stack(proto_list).to(self.device)  

        if proto_tensor.size(0) > num_anchors:
            proto_tensor = proto_tensor[:num_anchors]
            X_anchor = proto_tensor  
        else:

            anchor_features = [proto_tensor]
            current_count = proto_tensor.size(0)

            while current_count < num_anchors:

                idx = torch.randperm(proto_tensor.size(0))[:2]
                lam = np.random.beta(0.5, 0.5)
                new_node = lam * proto_tensor[idx[0]] + (1 - lam) * proto_tensor[idx[1]]
                noise = torch.randn_like(new_node) * 0.05
                new_node += noise
                anchor_features.append(new_node.unsqueeze(0))
                current_count += 1

            X_anchor = torch.cat(anchor_features, dim=0)  

        X_anchor = X_anchor[:num_anchors]


        X_norm = F.normalize(X_anchor, dim=1)
        sim_matrix = torch.mm(X_norm, X_norm.T)  
        sim_matrix.fill_diagonal_(-1.0) 

        k = min(k_neighbors, X_anchor.size(0) - 1)
        if k <= 0:

            edge_index = torch.empty((2, 0), dtype=torch.long).to(self.device)
        else:
            _, indices = torch.topk(sim_matrix, k=k, dim=1)
            source_nodes = []
            target_nodes = []
            for i in range(X_anchor.size(0)):
                for neighbor in indices[i]:
                    source_nodes.append(i)
                    target_nodes.append(neighbor.item())
            edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long).to(self.device)

        return X_anchor, edge_index


    def compute_disagreement_matrix(self, client_logits):
        """
        计算预测分歧矩阵 (JS Divergence or Symmetric KL)
        """
        num_clients = len(client_logits)
        dist_matrix = torch.zeros((num_clients, num_clients))
        

        probs = [F.softmax(l, dim=1) for l in client_logits]
        
        for i in range(num_clients):
            for j in range(num_clients):
                if i == j:
                    continue
                

                p = probs[i]
                q = probs[j]
                log_p = torch.log(p + 1e-9)
                log_q = torch.log(q + 1e-9)
                
                kl_pq = F.kl_div(log_p, q, reduction='batchmean')
                kl_qp = F.kl_div(log_q, p, reduction='batchmean')
                
                dist_matrix[i, j] = 0.5 * (kl_pq + kl_qp)
                
        return dist_matrix

    def agg_para(self):
        self.round_counter += 1
        

        current_round_protos = {}
        label_counts = {}
        for client_proto in self.uploaded_prototypes:
            for label, proto in client_proto.items():
                if label not in current_round_protos:
                    current_round_protos[label] = proto.clone()
                    label_counts[label] = 1
                else:
                    current_round_protos[label] += proto
                    label_counts[label] += 1
        for label in current_round_protos:
            current_round_protos[label] /= label_counts[label]

            current_round_protos[label] = current_round_protos[label].to(self.device)

        self.update_global_protos_momentum(current_round_protos, alpha=0.8)

        num_clients = len(self.parameters1)
        agg_weights = torch.ones(num_clients) / num_clients
        use_disagreement = False
        if self.round_counter > 5 and len(self.global_protos) > 1:
            use_disagreement = True

        if use_disagreement:
            try:
                X_anchor, Edge_index = self.build_anchor_graph(self.args.anchors)
                client_logits = []
                
                is_cuda = self.device.type == 'cuda'
                if is_cuda:
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                else:
                    start_time = time.perf_counter()

                for i in range(len(self.parameters1)):
                    if self.args.linear == 2:
                        state_dict = {
                            'lin2.weight': self.parameters2[i].to(self.device),
                            'lin2.bias': self.bias2[i].to(self.device)
                        }
                    else:
                        state_dict = {
                            'lin2.weight': self.parameters2[i].to(self.device),
                            'lin2.bias': self.bias2[i].to(self.device),
                            'lin3.weight': self.parameters3[i].to(self.device),
                            'lin3.bias': self.bias3[i].to(self.device)
                        }
                    
                    self.temp_model.load_state_dict(state_dict, strict=False)
                    self.temp_model.eval()
                    
                    with torch.no_grad():
                        x = X_anchor
                        if self.args.linear == 2:
                            x = self.temp_model.lin2(x)
                            x = self.temp_model.propagation(x, Edge_index)
                        else:
                            x1 = x
                            x2 = self.temp_model.lin2(x1)
                            x2 = F.relu(x2)
                            x2 = x2 + x1 
                            x3 = self.temp_model.lin3(x2)
                            x = self.temp_model.propagation(x3, Edge_index)
                        client_logits.append(x)
                
                if is_cuda:
                    end_event.record()
                    torch.cuda.synchronize()
                    elapsed_ms = start_event.elapsed_time(end_event)
                else:
                    elapsed_ms = (time.perf_counter() - start_time) * 1000

                print(f">>> [Timing] Round {self.round_counter}: Total Server Inference Time for {num_clients} clients: {elapsed_ms:.4f} ms")
                print(f">>> [Timing] Average Time per Client: {elapsed_ms/num_clients:.4f} ms")


                

                dist_matrix = self.compute_disagreement_matrix(client_logits) 
                

                d_mean = dist_matrix.mean() + 1e-9
                D_norm = dist_matrix / d_mean
                
                tau = 1.0

                A = F.softmax(-D_norm / tau, dim=1) 

                
                raw_weights = A.sum(dim=0) 
                
                agg_weights = F.softmax(raw_weights, dim=0)
                

            except Exception as e:
                print(f"Error: {e}, using FedAvg.")
                agg_weights = torch.ones(num_clients) / num_clients


        self.aggregated_weight1 = torch.zeros_like(self.parameters1[0])
        self.aggregated_bias1 = torch.zeros_like(self.bias1[0])
        self.aggregated_weight2 = torch.zeros_like(self.parameters2[0])
        self.aggregated_bias2 = torch.zeros_like(self.bias2[0])
        
        has_layer3 = (len(self.parameters3) > 0) and (self.parameters3[0] is not None)
        if has_layer3:
            self.aggregated_weight3 = torch.zeros_like(self.parameters3[0])
            self.aggregated_bias3 = torch.zeros_like(self.bias3[0])

        for i in range(num_clients):
            w_i = agg_weights[i] 
            
            self.aggregated_weight1 += w_i * self.parameters1[i]
            self.aggregated_bias1 += w_i * self.bias1[i]
            self.aggregated_weight2 += w_i * self.parameters2[i]
            self.aggregated_bias2 += w_i * self.bias2[i]
            
            if has_layer3:
                self.aggregated_weight3 += w_i * self.parameters3[i]
                self.aggregated_bias3 += w_i * self.bias3[i]

    def clear_para(self):
        self.parameters1 = []
        self.bias1 = []
        self.parameters2 = []
        self.bias2 = []
        self.uploaded_prototypes = []
        self.aggregated_weight1 = torch.Tensor()
        self.aggregated_bias1 = torch.Tensor()
        self.aggregated_weight2 = torch.Tensor()
        self.aggregated_bias2 = torch.Tensor()
        self.parameters3, self.bias3 = [], []