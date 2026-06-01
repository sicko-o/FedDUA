import argparse

def set_parameters(args):

    if args.dataset == "Cora" and args.mode == "disjoint":
        args.classes = 7  
        args.lr = 0.01 
        args.global_view = 'output'
        args.linear = 3
        args.alpha = 0.2
        args.k = 20
        args.rounds = 100
        args.lamda1 = 0.1
        args.lamda2 = 0.9
        args.threshold = 0.9



    elif args.dataset == "CiteSeer" and args.mode == "disjoint":
        args.classes = 6 
        args.global_view = 'output'
        args.linear = 2
        args.alpha = 0.1
        args.k = 10
        args.z = 0.7
        args.rounds = 100
        args.threshold = 0.95
        args.lamda1 = 0.1
        if args.num_clients == 5:
            args.global_view = 'output'
            args.lr = 0.01
            args.lamda2 = 0.8
        elif args.num_clients == 10:
            args.global_view = 'feature'
            args.lr = 0.003 
            args.lamda2 = 0.8
        else:
            args.global_view = 'feature'
            args.lr = 0.005
            args.lamda2 = 0.9




    elif args.dataset == "PubMed" and args.mode == "disjoint":
        args.classes = 3  
        args.lr = 0.01 
        args.linear = 2
        args.alpha = 0.4
        args.k = 5
        args.rounds = 200
        args.global_view = 'feature'
        args.lamda1 = 0.1
        args.lamda2 = 1.0
        args.threshold = 0.9
        args.factor = 10





    elif args.dataset == "Blog"and args.mode == "disjoint":
        args.classes = 6  
        args.lr = 0.005
        args.linear = 2
        args.alpha = 0.4
        args.k = 5
        args.global_view = 'feature'
        args.rounds = 100
        args.lamda1 = 0.1
        args.lamda2 = 1.0
        args.threshold = 0.9
        args.factor = 1


 
    elif args.dataset == "Photo" and args.mode == "disjoint":
        args.classes = 8  
        args.lr = 0.01
        args.linear = 3
        args.alpha = 0.35
        args.k = 5
        args.global_view = 'output'
        args.rounds = 200
        args.threshold = 0.9
        args.lamda1 = 0.5
        args.lamda2 = 0.9
        args.factor = 10
        if args.num_clients == 5:
            args.global_view = 'feature'

        elif args.num_clients == 10:
            args.global_view = 'feature'

        else:
            args.global_view = 'output'
            args.lr = 0.012


    elif args.dataset == "arxiv" and args.mode == "disjoint":
        args.classes = 40  
        args.lr = 0.01
        args.linear = 2
        args.alpha = 0.1
        args.k = 10
        args.global_view = 'output'
        args.rounds = 200
        args.lamda1 = 0.1
        args.lamda2 = 1.0
        args.threshold = 0.9
   

    
    else:
        raise ValueError("Unknown dataset")




    return args