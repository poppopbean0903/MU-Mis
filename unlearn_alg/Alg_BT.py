import time 
import copy
import torch
import random
import torch.nn as nn
import torch.optim
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F

from .datasets import UnLearningData
from copy import deepcopy
from .utils import get_metric_scores, evaluate
def badteacher(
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
    start = time.time()
    epochs = kwargs['epochs']
    batch_size = kwargs['batch_size']
    lr = kwargs['lr']
    KL_temperature=float(kwargs['temperature'])
    
    student_model = deepcopy(model)
    retain_data = random.sample(
        list(retain_train_dl.dataset), int(0.3 * len(retain_train_dl.dataset))
    )
    forget_data = forget_train_dl.dataset

    unlearning_data = UnLearningData(forget_data=forget_data, retain_data=retain_data)
    unlearning_loader = torch.utils.data.DataLoader(
        unlearning_data, batch_size=batch_size, shuffle=True, pin_memory=True
    )

    unlearning_teacher.eval()
    model.eval()
    optimizer = torch.optim.Adam(student_model.parameters(), lr=lr)

    for epoch in tqdm(range(epochs)):
        losses = []
        for batch in unlearning_loader:
            x, y = batch
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                full_teacher_logits = model(x)
                unlearn_teacher_logits = unlearning_teacher(x)
            output = student_model(x)
            optimizer.zero_grad()
            loss = UnlearnerLoss(
                output=output,
                labels=y,
                full_teacher_logits=full_teacher_logits,
                unlearn_teacher_logits=unlearn_teacher_logits,
                KL_temperature=KL_temperature,
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().cpu().numpy())
        print("Epoch {} Unlearning Loss {}".format(epoch + 1, np.mean(losses)))
        
    end = time.time()
    model.load_state_dict(student_model.state_dict())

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
    


def UnlearnerLoss(
    output, labels, full_teacher_logits, unlearn_teacher_logits, KL_temperature
):
    labels = torch.unsqueeze(labels, dim=1)

    f_teacher_out = F.softmax(full_teacher_logits / KL_temperature, dim=1)
    u_teacher_out = F.softmax(unlearn_teacher_logits / KL_temperature, dim=1)

    # label 1 means forget sample
    # label 0 means retain sample
    overall_teacher_out = labels * u_teacher_out + (1 - labels) * f_teacher_out
    student_out = F.log_softmax(output / KL_temperature, dim=1)
    return F.kl_div(student_out, overall_teacher_out)
