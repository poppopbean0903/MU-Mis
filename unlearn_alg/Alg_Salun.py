import os
import time 
import copy
import torch
import torch.nn as nn
import torch.optim
import numpy as np
from tqdm import tqdm
import torch.utils.data
from copy import deepcopy
from collections import OrderedDict
from .utils import get_metric_scores, evaluate


def salun(model,
    unlearning_teacher,
    retain_train_dl,
    retain_valid_dl,
    forget_train_dl,
    forget_valid_dl,
    valid_dl,
    device,
    **kwargs):
    start = time.time()

    dataset = kwargs['dataset']
    salun_th = kwargs['salun_th']
    model_name = kwargs['model_name']

    if 'forget_class' in kwargs.keys():
        forget_class = kwargs['forget_class']
        save_dir = f'tmp_save/salun_mask/fullclass-{model_name}-{dataset}-{forget_class}'

    else:
        forget_perc = kwargs['forget_perc']
        save_dir = f'tmp_save/salun_mask/fullclass-{model_name}-{dataset}-{forget_perc}'

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        print("GENERATE GRAD MASK")
        save_gradient_ratio(forget_train_dl, model, save_dir)
    # else:
    print("LOAD GRAD MASK")
    mask = torch.load(os.path.join(save_dir, f"threshold-{salun_th}.pt"))
    RL(forget_train_dl, retain_train_dl, forget_valid_dl, retain_valid_dl, model, kwargs['epochs'], mask, kwargs['dataset'], kwargs['num_classes'],device, unlearn_lr = kwargs['lr'])
    end = time.time()
    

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


def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group["lr"]

def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res

class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def save_gradient_ratio(forget_loader, model, save_dir):
    unlearn_lr, momentum, weight_decay = 0.1, 0.9, 5e-4
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        unlearn_lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    gradients = {}


    model.eval()

    for name, param in model.named_parameters():
        gradients[name] =  torch.zeros_like(param)


    for i, (image, _, target) in enumerate(forget_loader):
        image = image.cuda()
        target = target.cuda()

        # compute output
        output_clean = model(image)
        loss = - criterion(output_clean, target)

        optimizer.zero_grad()
        loss.backward()

        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.grad is not None:
                    gradients[name] += param.grad.data

    with torch.no_grad():
        for name in gradients:
            gradients[name] = torch.abs_(torch.tensor(gradients[name]).cuda())

    threshold_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    for i in threshold_list:
        print(i)
        sorted_dict_positions = {}
        hard_dict = {}

        # Concatenate all tensors into a single tensor
        all_elements = - torch.cat([tensor.flatten() for tensor in gradients.values()])

        # Calculate the threshold index for the top 10% elements
        threshold_index = int(len(all_elements) * i)

        # Calculate positions of all elements
        positions = torch.argsort(all_elements)
        ranks = torch.argsort(positions)

        start_index = 0
        for key, tensor in gradients.items():
            num_elements = tensor.numel()
            # tensor_positions = positions[start_index: start_index + num_elements]
            tensor_ranks = ranks[start_index : start_index + num_elements]

            sorted_positions = tensor_ranks.reshape(tensor.shape)
            sorted_dict_positions[key] = sorted_positions

            # Set the corresponding elements to 1
            threshold_tensor = torch.zeros_like(tensor_ranks)
            threshold_tensor[tensor_ranks < threshold_index] = 1
            threshold_tensor = threshold_tensor.reshape(tensor.shape)
            hard_dict[key] = threshold_tensor
            start_index += num_elements

        torch.save(hard_dict, os.path.join(save_dir, "threshold-{}.pt".format(i)))




def RL(forget_train_dl, retain_train_dl, forget_valid_dl, retain_valid_dl, 
    model, epochs, mask, dataset, num_classes, device,
    unlearn_lr=0.01, batch_size=64):
    print_freq = 1
    forget_dataset = deepcopy(forget_train_dl.dataset)

    criterion = nn.CrossEntropyLoss()
    img, c1, c2 = zip(*forget_dataset)
    rndlabel = np.random.randint(0, num_classes, len(c2))
    forget_dataset = list(zip(img, c1, rndlabel))
    img, c1, c2 = zip(*forget_dataset)

    retain_dataset = retain_train_dl.dataset
    train_dataset = torch.utils.data.ConcatDataset([forget_dataset, retain_dataset])
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    losses = AverageMeter()
    top1 = AverageMeter()
    optimizer = torch.optim.SGD(
        model.parameters(),
        unlearn_lr,
        momentum=0.9,
        weight_decay=1e-3,
    )

    # decreasing_lr = "91,136"
    # decreasing_lr = list(map(int, decreasing_lr.split(",")))
    # scheduler = torch.optim.lr_scheduler.MultiStepLR(
    #         optimizer, milestones=decreasing_lr, gamma=0.1
    #     ) 
    # # switch to train mode
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )  # learning rate decay
    model.train()
    
    loader_len = len(train_loader)
    print('Begin Salun')
    for epoch in tqdm(range(epochs)):
        for it, (image, _, target) in (enumerate(train_loader)):
            model.train()
            i = it + len(forget_train_dl)
            image = image.cuda()
            target = target.cuda()

            output_clean = model(image)

            loss = criterion(output_clean, target)
    
            optimizer.zero_grad()
            loss.backward()
            
            if mask:
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        param.grad *= mask[name.replace('module.', '')]
            
            optimizer.step()
    
            output = output_clean.float()
            loss = loss.float()
            prec1 = accuracy(output.data, target)[0]
    
            losses.update(loss.item(), image.size(0))
            top1.update(prec1.item(), image.size(0))

        if (epoch + 1) % print_freq == 0 or True:
            print('Epoch: [{0}][{1}/{2}]\t'
                'RL Train Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                'RL Train Accuracy {top1.val:.3f} ({top1.avg:.3f})\t'
                .format(
                    epoch, i, loader_len, loss=losses, top1=top1))

            retain_valid_result = evaluate(model, retain_valid_dl, device)
            forget_train_result = evaluate(model, forget_train_dl, device)
            forget_valid_result = evaluate(model, forget_valid_dl, device)
            lrs = get_lr(optimizer)
            print(
            "Epoch [{}], last_lr: {:.5f}, forget_train_acc: {:.4f}, forget_val_acc: {:.4f}, retain_val_acc: {:.4f}".format(
            epoch,
            lrs,
            forget_train_result["Acc"],
            forget_valid_result["Acc"],
            retain_valid_result["Acc"],
        ))
        scheduler.step()
    

    return top1.avg