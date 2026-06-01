import client
from client import *
from server import *
import  pickle
import model
import numpy as np
from torch_geometric.datasets import Planetoid
import networkx as nx
import torch_geometric
import torch as nn
from utlis import *
import torch
import os
import argparse
from setup import *
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


if __name__ == '__main__':



    parser = argparse.ArgumentParser(description="Federated Learning Experiment")

    parser.add_argument('--dataset', type=str, default="Cora", help='dataset')
    parser.add_argument('--mode', type=str, default="disjoint", help='overlapping or disjoint')
    parser.add_argument('--seed', type=int, default= 0, help='Random seed for reproducibility')
    parser.add_argument('--lr', type=float, default= 0.01 , help='Learning rate for the optimizer')
    parser.add_argument('--num_clients', type=int, default= 20 , help='number of clients')
    parser.add_argument('--global_view', type=str, default="output", help='global view')
    parser.add_argument('--rounds', type=int, default= 100 , help='number of rounds')

    parser.add_argument('--classes', type=int, default= 7 ,  help='number of labels')

    parser.add_argument('--linear', type=int, default= 3 ,  help='the number of linear layers')
    parser.add_argument('--alpha', type=int, default= 0.1 ,  help='appnp control factor')
    parser.add_argument('--k', type=int, default= 10 ,  help='appnp the Number of iterations')  

    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Number of hidden units in the model')
    parser.add_argument('--num_epochs', type=int, default=3, help='Number of epochs for training')

    parser.add_argument('--threshold', type=float, default=0.9, help='threshold')
    parser.add_argument('--factor', type=int, default=10, help='loss impact factor')
    parser.add_argument('--lamda1', type=float, default=0.1, help='lamda1')
    parser.add_argument('--lamda2', type=float, default=0.9, help='lamda2')
    parser.add_argument('--anchors', type=int, default=50, help='anchors')


    args = parser.parse_args()


    args = set_parameters(args)

    print("Final Parameters:")
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")

    folder_path = f'../data/{args.dataset}/{args.dataset}_{args.num_clients}'

    adj_list = []
    x_list = []
    y_list = []
    train_list = []
    test_list = []
    val_list = []
    edge_index_list= []

    for filename in os.listdir(folder_path):

        if filename.endswith('.pt'):

            file_path = os.path.join(folder_path, filename)
            
            try:
 
                graph_data = torch.load(file_path)
                print(graph_data)

                x = np.array(graph_data['client_data'].x)
                edge_index = graph_data['client_data'].edge_index
                num_nodes = x.shape[0]
                train = np.array(graph_data['client_data'].train_mask)
                test = np.array(graph_data['client_data'].test_mask)
                val = np.array(graph_data['client_data'].val_mask)
                edge_index = np.array(graph_data['client_data'].edge_index)
                adj = np.zeros((num_nodes, num_nodes))
                for i in range(edge_index.shape[1]):
                    source_node = edge_index[0][i].item()
                    target_node = edge_index[1][i].item()
                    adj[source_node, target_node] = 1
                    adj[target_node, source_node] = 1  

                edge_index = graph_data['client_data'].edge_index
                y = np.array(graph_data['client_data'].y)
                
                adj_list.append(adj)
                x_list.append(x)
                y_list.append(y)
                train_list.append(train)
                test_list.append(test)
                val_list.append(val)
                edge_index_list.append(edge_index)

                print(f" {filename} done")
            except Exception as e:
                pass





    set_seed(args.seed)

    adj = adj_list 
    x = x_list
    y = y_list



##############################################################




    w = fedavg(adj, args.num_clients)

    server = Server(args, args.num_clients, w)

    clients = []
    for i in range(args.num_clients): 
        
        client = Client(args, x[i].shape[1], args.hidden_dim, args.classes, i, 0.3) 
        clients.append(client)
        set_seed(args.seed)

    for i in range(len(clients)):

        dataset = Dataset(x[i], adj[i], y[i], train_list[i], test_list[i], val_list[i], edge_index_list[i])
        clients[i].data = dataset



    test_final_acc = 0
    test_Accuracys = []
    val_Accuracys = []
    loss = 0
    valloss = []
    vl = []
    tA = []
    vA = []
    for i in range(args.rounds):
  
        for j in range(len(clients)):

            test_acc,val_acc,loss, protos = clients[j].train()
            test_Accuracys.append(test_acc)
            val_Accuracys.append(val_acc)
            valloss.append(loss)


            clients[j].upload_parameters(server, protos)


        server.agg_para()

  
        for j in range(len(clients)):
            clients[j].get_global_parameters(server.aggregated_weight1, server.aggregated_bias1, 1)
            clients[j].get_global_parameters(server.aggregated_weight2, server.aggregated_bias2, 2)
        
        loss, test_ACC, val_ACC, \
        test_final_acc = update_metrics(
            i,
            test_Accuracys,
            val_Accuracys,
            valloss,
            tA,
            vA,
            test_final_acc,
        )

        vl.append(loss)

        test_Accuracys = []
        val_Accuracys = []
        valloss = []

        server.clear_para()

    print("=" * 50)
    print(f"Final Test Acc   : {test_final_acc:.4f}")
    print("=" * 50)





