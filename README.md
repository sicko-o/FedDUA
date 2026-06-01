# Disagreement-Aware Subgraph Federated Learning via Uncertainty-Guided Local–Global Alignment
This is a simplified version of the FedDUA implementation. We will release a more comprehensive and readable version in the future.

## Requirement
- Python 3.9.16
- PyTorch 2.0.1
- PyTorch Geometric 2.3.0
- numpy 1.26.3
- networkx 3.1


## Run 
Following command lines run the experiments for FedDUA.
```sh
$ python ./main.py --dataset [dataset] --num_client [num_client] 
```

- `dataset`: specify the dataset, inclue [Cora, CiteSeer, PubMed, Blog, Photo, arxiv].
- `num_client`: specify the number of clients on the dataset, include [5, 10, 20].


More training options and parameter details can be found in ./setup.py.

Example
```sh
$ python ./main.py --dataset Cora --num_client 10 
$ python ./main.py --dataset PubMed --num_client 10 
```
