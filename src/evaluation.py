
import torch

@torch.no_grad()
def logit(y, idx):

    # y_prob = torch.softmax(y, dim=0)[idx]
    y_prob = torch.gather(torch.softmax(y, dim=1), 1, idx)

    return torch.log((y_prob+1e-8) / (1-y_prob+1e-8))

@torch.no_grad()
def perturb_logit(model, x, heatmap, block=8, inclusion=True):

    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
                            kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(dim=0)
    height, width = heatmap_pooling.shape

    patch_num = height * width

    if inclusion == False: # Exclusion AUC
        patch_ranking = heatmap_pooling.reshape(-1).argsort(descending=True) # .reshape(heatmap_pooling.shape)

    else:
        patch_ranking = heatmap_pooling.reshape(-1).argsort()  # .reshape(heatmap_pooling.shape)

    # print(patch_ranking)

    x_perturb = x.clone()
    y0 = model(x.unsqueeze(dim=0)).squeeze(dim=0)
    class_idx = y0.argmax(dim=0)

    logit_buf = torch.zeros(patch_num+1)
    logit_buf[0] = logit(y0, class_idx)
    # logit.append()

    for index in range(patch_num):
        row, col = patch_ranking[index]//height, patch_ranking[index]%width
        # print(index, row, col, patch_num)

        if inclusion == False:  # Exclusion AUC
            x_perturb[:, row*block:(row+1)*block, col*block:(col+1)*block] = 0

        else:
            x_perturb[:, row * block:(row + 1) * block, col * block:(col + 1) * block] \
                = x[:, row * block:(row + 1) * block, col * block:(col + 1) * block]

        y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)
        logit_perturb = logit(y_perturb, class_idx)
        logit_buf[index+1] = logit_perturb

    return logit_buf, torch.arange(patch_num+1)/patch_num


@torch.no_grad()
def fidelity_eval_2d(model, x, heatmap, reference, block=8, neg=True, device=torch.device("cpu")):

    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=1),
                                                     kernel_size=block, stride=block, padding=0).squeeze(dim=1)
    batch_size, height, width = heatmap_pooling.shape
    _, x_channel, x_height, x_width = x.shape
    patch_num = height * width

    # if neg == False:
    #     patch_ranking = heatmap_pooling.reshape(batch_size, -1).argsort(dim=1)  # .reshape(heatmap_pooling.shape)
    #
    # else:
    patch_ranking = heatmap_pooling.reshape(batch_size, -1).argsort(dim=1, descending=True)  # .reshape(heatmap_pooling.shape)

    # print(patch_ranking)
    with torch.no_grad():
        y1 = model(x)

    class_idx = y1.argmax(dim=1).unsqueeze(dim=1)
    # print(y1.shape, class_idx.shape)
    logit_y1 = logit(y1, class_idx)

    with torch.no_grad():
        y0 = model(reference.unsqueeze(dim=0)).repeat(batch_size, 1)

    logit_0 = logit_y1 - logit(y0, class_idx)
    # batch_index = torch.arange(batch_size, device=device).unsqueeze(dim=1)
    x_perturb_pos = reference.clone().unsqueeze(dim=0).unsqueeze(dim=0).repeat((batch_size, patch_num, 1, 1, 1))
    x_perturb_neg = x.clone().unsqueeze(dim=1).repeat((1, patch_num, 1, 1, 1))
    #
    # print(x_perturb_pos.shape, x_perturb_neg.shape)

    for batch_index in range(batch_size):
        for index in range(patch_num):
            row, col = patch_ranking[batch_index, index] // height, patch_ranking[batch_index, index] % width
            # print(index, row, col, patch_num)

            if index >= 1:
                x_perturb_pos[batch_index, index, :, :, :] = x_perturb_pos[batch_index, index - 1, :, :, :].clone()
                x_perturb_neg[batch_index, index, :, :, :] = x_perturb_neg[batch_index, index - 1, :, :, :].clone()

            x_perturb_pos[batch_index, index, :, row * block:(row + 1) * block, col * block:(col + 1) * block] = \
                x[batch_index, :, row * block:(row + 1) * block, col * block:(col + 1) * block]

            x_perturb_neg[batch_index, index, :, row * block:(row + 1) * block, col * block:(col + 1) * block] = 0

    # print(x_perturb.shape)
    x_perturb_pos = x_perturb_pos.reshape(-1, x_channel, x_height, x_width)
    x_perturb_neg = x_perturb_neg.reshape(-1, x_channel, x_height, x_width)
    x_perturb = torch.cat([x_perturb_pos, x_perturb_neg], dim=0)

    # print(x_perturb.shape)
    with torch.no_grad():
        y_perturb = model(x_perturb)

    class_idx_perturb = class_idx.reshape(batch_size,1,1).repeat(2,patch_num,1).reshape(-1,1)
    logit_y_perturb = logit(y_perturb, class_idx_perturb)
    logit_y_perturb = logit_y_perturb.reshape((2*batch_size, patch_num))

    delt_fidelity = logit_y_perturb[:batch_size] - logit_y_perturb[batch_size:]
    
    logit_y_perturb = torch.cat([-logit_0, delt_fidelity], dim=1)
    fidelity_vs_instance = logit_y_perturb.mean(dim=1)
    fidelity_vs_perturb = logit_y_perturb.mean(dim=0).unsqueeze(dim=0)

    # print(fidelity_vs_instance, fidelity_vs_perturb)

    return fidelity_vs_perturb, torch.arange(patch_num + 1) / patch_num, fidelity_vs_instance, logit_y_perturb


@torch.no_grad()
def pearsonr_corr(x, y):
    # x, y = x.reshape(-1), y.reshape(-1)
    # return torch.mean((x - x.mean())*(y - y.mean()))/(x.std(unbiased=False) * y.std(unbiased=False))

    corr = torch.mean((x - x.mean(dim=0))*(y - y.mean(dim=0)), dim=0)/(x.std(dim=0, unbiased=False) * y.std(dim=0, unbiased=False))
    return corr.mean()


@torch.no_grad()
def faithful_eval_2d(model, x, heatmap, reference, block=8):

    # print(heatmap.shape)
    heatmap_pooling = torch.nn.functional.avg_pool2d(heatmap.unsqueeze(dim=0).unsqueeze(dim=0),
                                                     kernel_size=block, stride=block, padding=0).squeeze(dim=0).squeeze(dim=0)
    height, width = heatmap_pooling.shape

    patch_num = height * width
    patch_ranking = heatmap_pooling.reshape(-1).argsort(descending=True)  # .reshape(heatmap_pooling.shape)
    # patch_ranking = torch.randperm(patch_num)

    x_perturb = torch.zeros_like(x, device=x.device).repeat((patch_num, 1, 1, 1))
    class_idx = model(x.unsqueeze(dim=0)).squeeze(dim=0).argmax(dim=0)

    deltas = torch.zeros(patch_num, device=x.device)
    baseline_value = model(reference).squeeze(dim=0)[class_idx]

    for index in range(patch_num):
        row, col = patch_ranking[index] // height, patch_ranking[index] % width
        # print(index, row, col, patch_num)
        if index >= 1:
            x_perturb[index] = x_perturb[index-1]

        x_perturb[index, :, row * block:(row + 1) * block, col * block:(col + 1) * block] = x[:, row * block:(row + 1) * block,
                                                                                     col * block:(col + 1) * block]
        y_perturb = model(x_perturb.unsqueeze(dim=0)).squeeze(dim=0)[class_idx]
        cur_value = y_perturb
        deltas[patch_ranking[index]] = cur_value - baseline_value # torch.abs(cur_value - baseline_value)
        baseline_value = cur_value.clone()

            # print(index/patch_num, row, col, logit_perturb)

    # print(heatmap_pooling.reshape(-1))
    # print(deltas)
    faithful = pearsonr_corr(heatmap_pooling.reshape(-1), deltas)

    # print(faithful)

    return faithful




@torch.no_grad()
def faithful_eval_1d(model, x, reference, score, device=torch.device("cpu")):


    instance_num, feature_num = x.shape
    class_index = model.forward(x).argmax(dim=1).unsqueeze(dim=1)
    # model.set_class_index(class_index)

    mask = torch.zeros_like(score, device=device)
    arange = torch.arange(instance_num, device=device)
    reference_batch = reference.unsqueeze(dim=0).repeat((instance_num, 1))

    y_reference = model(reference_batch)
    baseline_value = torch.gather(y_reference, 1, class_index) # model.forward_m_batch(reference_batch)
    deltas = torch.zeros_like(score, device=device).type(torch.float)
    # shapley_rank = score.argsort(dim=1, descending=True)
    # shapley_rank = score.argsort(dim=1, descending=False)
    # shapley_rank = torch.randperm(feature_num).unsqueeze(dim=0).repeat((instance_num, 1))
    input_rank = torch.randn((instance_num, feature_num), device=device).argsort(dim=1)

    for rank_index in range(feature_num):
        mask[arange, input_rank[:, rank_index]] = 1
        x_mask = mask * x + (1 - mask) * reference_batch
        y_perturb = model(x_mask)
        cur_value = torch.gather(y_perturb, 1, class_index) # model.forward_m_batch(x_mask)
        deltas[arange, input_rank[:, rank_index]] = (cur_value - baseline_value).squeeze(dim=1) # torch.abs(cur_value - baseline_value).squeeze(dim=1)
        baseline_value = cur_value.clone()

    # delta_rank = deltas.argsort(dim=1, descending=True)
    # faithful = pearsonr_corr(score.abs(), deltas)

    faithful = pearsonr_corr(score, deltas)
    return faithful



@torch.no_grad()
def fidelity_eval_1d(model, x, reference, score, device=torch.device("cpu")):
    instance_num, feature_num = x.shape
    class_index = model.forward(x).argmax(dim=1).unsqueeze(dim=1)
    # model.set_class_index(class_index)

    mask = torch.zeros_like(score, device=device)
    arange = torch.arange(instance_num, device=device)
    reference_batch = reference.unsqueeze(dim=0).repeat((instance_num, 1))

    y1 = model(x)
    logit_y1 = logit(y1, class_index) # model.logit_m_batch(x)
    logit_buf = torch.zeros((instance_num, feature_num+1), device=device)
    score_rank = score.argsort(dim=1, descending=True)
    logit_buf[:, 0:1] = logit_y1 - logit(model(reference_batch), class_index)


    for rank_index in range(feature_num):
        mask[arange, score_rank[:, rank_index]] = 1
        x_mask_pos = mask * x + (1 - mask) * reference.unsqueeze(dim=0)
        x_mask_neg = (1 - mask) * x + mask * reference.unsqueeze(dim=0)
        y_perturb = model(x_mask_pos)
        y_perturb_neg = model(x_mask_neg)
        perturb_logit = logit(y_perturb, class_index)
        perturb_logit_neg = logit(y_perturb_neg, class_index)
        cur_value = logit_y1 - perturb_logit_neg
        # cur_value = perturb_logit - perturb_logit_neg
        logit_buf[:, rank_index:rank_index+1] = cur_value # torch.abs(cur_value - baseline_value).squeeze(dim=1)

    # print(logit_buf[1])
    fidelity_vs_instance = logit_buf.mean(dim=1)
    fidelity_vs_perturb = logit_buf.mean(dim=0)

    # import matplotlib.pyplot as plt
    # plt.plot(fidelity_1)
    # plt.show()

    return fidelity_vs_perturb, torch.arange(feature_num + 1) / feature_num, fidelity_vs_instance, logit_buf


