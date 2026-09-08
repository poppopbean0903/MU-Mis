        

import sys
import copy
import time
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F
from .utils import get_metric_scores, evaluate
from tqdm import tqdm



def DUCK(
    model,
    unlearning_teacher,
    retain_train_dl,
    retain_valid_dl,
    forget_train_dl,
    forget_valid_dl,
    valid_dl,
    device,
    **kwargs,
):
    start= time.time()

    def pairwise_cos_dist( x, y):
        """Compute pairwise cosine distance between two tensors"""
        x_norm = torch.norm(x, dim=1).unsqueeze(1)
        y_norm = torch.norm(y, dim=1).unsqueeze(1)
        x = x / x_norm
        y = y / y_norm
        return 1 - torch.mm(x, y.transpose(0, 1))
    lr = kwargs['lr']
    

    model_name = kwargs['model_name']
    num_classes = kwargs['num_classes']
    epochs_unlearn = kwargs['epochs']
    dataset = kwargs['dataset']
    class_to_remove = [kwargs['forget_class']]
    
    
    wd_unlearn = float(kwargs['wd_unlearn'])
    arg_scheduler = kwargs['scheduler']
    target_accuracy = float(kwargs['target_accuracy'])
    lambda_1 = float(kwargs['lambda_1'])
    lambda_2 = float(kwargs['lambda_2'])
    temperature = float(kwargs['temperature'])
    mode = kwargs['mode']
    if dataset == 'Cifar10':
        num_retain_samp = 5#1 for cr
    elif dataset == 'Cifar100':
        num_retain_samp = 3 #for cr
    elif dataset == 'Cifar20':
        num_retain_samp = 3
    elif dataset == 'tinyImagenet':
        num_retain_samp = 90
    
    def run():
        """compute embeddings"""
        #lambda1 fgt
        #lambda2 retain

        bbone = torch.nn.Sequential(*(list(model.children())[:-1] + [nn.Flatten()]))
        if model_name == 'AllCNN':
            fc = model.classifier
        else:
            fc = model.fc
        
        bbone.eval()

        # embeddings of retain set
        with torch.no_grad():
            ret_embs=[]
            labs=[]
            cnt=0
            for img_ret, _, lab_ret in retain_train_dl:
                img_ret, lab_ret = img_ret.cuda(), lab_ret.cuda()
                logits_ret = bbone(img_ret)
                ret_embs.append(logits_ret)
                labs.append(lab_ret)
                cnt+=1
                if cnt>=10:
                    break
            ret_embs=torch.cat(ret_embs)
            labs=torch.cat(labs)

        # compute distribs from embeddings
        centroids=[]
        for i in range(num_classes):
            if type(class_to_remove) is list:
                if i not in class_to_remove:
                    centroids.append(ret_embs[labs==i].mean(0))
            else:
                centroids.append(ret_embs[labs==i].mean(0))
        centroids=torch.stack(centroids)

        bbone.train(), fc.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd_unlearn)
        scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=arg_scheduler, gamma=0.5)

        init = True
        flag_exit = False
        all_closest_distribs = []
        if dataset == 'TinyImagenet':
            ls = 0.2
        else:
            ls = 0
        criterion = nn.CrossEntropyLoss(label_smoothing=ls)
        print('Num batch forget: ',len(forget_train_dl), 'Num batch retain: ',len(retain_train_dl))
        
        for _ in tqdm(range(epochs_unlearn)):
            for n_batch, (img_fgt, _,lab_fgt) in enumerate(forget_train_dl):
                for n_batch_ret, (img_ret, _, lab_ret) in enumerate(retain_train_dl):
                    img_ret, lab_ret,img_fgt, lab_fgt  = img_ret.cuda(), lab_ret.cuda(),img_fgt.cuda(), lab_fgt.cuda()
                    
                    optimizer.zero_grad()
                    logits_fgt = bbone(img_fgt)

                    # compute pairwise cosine distance between embeddings and distribs
                    dists = pairwise_cos_dist(logits_fgt, centroids)

                    if init:
                        closest_distribs = torch.argsort(dists, dim=1)
                        tmp = closest_distribs[:, 0]
                        closest_distribs = torch.where(tmp == lab_fgt, closest_distribs[:, 1], tmp)
                        all_closest_distribs.append(closest_distribs)
                        closest_distribs = all_closest_distribs[-1]
                    else:
                        closest_distribs = all_closest_distribs[n_batch]

                    dists = dists[torch.arange(dists.shape[0]), closest_distribs[:dists.shape[0]]]
                    loss_fgt = torch.mean(dists) * lambda_1

                    logits_ret = bbone(img_ret)
                    outputs_ret = fc(logits_ret)

                    loss_ret = criterion(outputs_ret/temperature, lab_ret)*lambda_2
                    loss = loss_ret+ loss_fgt
                    
                    if n_batch_ret>num_retain_samp:
                        del loss,loss_ret,loss_fgt, logits_fgt, logits_ret, outputs_ret,dists
                        break
                    
                    loss.backward()
                    optimizer.step()
                # evaluate accuracy on forget set every batch
                with torch.no_grad():
                    model.eval()
    
                    curr_acc = evaluate(model, forget_valid_dl, 'cuda')['Acc']
                    
                    model.train()
                    print(f"ACCURACY FORGET SET: {curr_acc:.3f}, target is {target_accuracy:.3f}")
                    if curr_acc < target_accuracy:
                        flag_exit = True

                if flag_exit:
                    break

            init = False
            scheduler.step()
        return model
    model = run()
    end= time.time()

    return get_metric_scores(
        model,
        unlearning_teacher,
        retain_train_dl,
        retain_valid_dl,
        forget_train_dl,
        forget_valid_dl,
        valid_dl,
        device,
    ), end-start
    