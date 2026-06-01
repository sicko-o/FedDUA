import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import APPNP

class APPNP2Model(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, alpha, k):
        super(APPNP2Model, self).__init__()
        self.propagation = APPNP(K=k, alpha=alpha)
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        
        self.lin2 = nn.Linear(hidden_channels, out_channels)

        
        

    def forward(self, x, edge_index):
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        
        x1 = x
        x = self.lin2(x)
        x = self.propagation(x, edge_index)
        
        return x1,  x




class APPNP3Model(nn.Module): 
    def __init__(self, in_channels, hidden_channels, out_channels, alpha, k):
        super(APPNP3Model, self).__init__()
        self.propagation = APPNP(K=k, alpha=alpha)
        self.lin1 = nn.Linear(in_channels, hidden_channels)

        self.lin2 = nn.Linear(hidden_channels, hidden_channels)
        self.lin3 = nn.Linear(hidden_channels, out_channels)


    def forward(self, x, edge_index):
       
        x1 = F.relu(self.lin1(x))
        x1 = F.dropout(x1, p=0.3, training=self.training)
        

        x2 = F.relu(self.lin2(x1))
        x2 = F.dropout(x2, p=0.3, training=self.training)


        x2 = x2 + x1
        
        x3 = self.lin3(x2)
        x3 = self.propagation(x3, edge_index)
        return x1, x3
    

class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, args=None):
        super().__init__()
        self.n_feat = in_channels
        self.n_dims = hidden_channels
        self.n_clss = out_channels
        self.args = args

        from torch_geometric.nn import GCNConv
        self.conv1 = GCNConv(self.n_feat, self.n_dims, cached=False)
        self.conv2 = GCNConv(self.n_dims, self.n_dims, cached=False)
        self.clsif = nn.Linear(self.n_dims, self.n_clss)

    def forward(self, data, is_proxy=False):
        x, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr
        x = F.relu(self.conv1(x, edge_index, edge_weight))
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index, edge_weight)
        if is_proxy == True: return x
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.clsif(x)
        return x
    
