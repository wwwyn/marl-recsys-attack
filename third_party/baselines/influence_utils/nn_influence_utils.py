# Copyright (c) 2020, salesforce.com, inc.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause

import torch
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Union, Optional, Tuple, Iterator, Any
import time
from recbole.data.interaction import Interaction
import time


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def get_loss_with_weight_decay(
        device,
        n_gpu,
        model,
        inputs,
        weight_decay,
        weight_decay_ignores,
        pert=False,
        target_items=None,
        metric_k=50,
        is_testloss=False,
        double_back=False,
        loss_type='rank'):

    # model.train()
    model.eval()
    inputs = inputs
    loss_list = []
    batch_size = 256  ## 256
    len_l = len(inputs)
    n_seg = int(np.ceil(len_l / batch_size))
    # print('length' * 100, len_l)
    for i in range(n_seg):
        st = i * batch_size
        ed = min(len_l, (i + 1) * batch_size)
        inter_i = {}
        for k in inputs.interaction.keys():
            inter_i[k] = inputs[k][st: ed]
        input_i = Interaction(inter_i).to(device)

        # if double_back:
        #     with torch.backends.cudnn.flags(enabled=False):
        #         # output = model(inputs)
        #         loss = model.get_attack_loss(input_i, target_items, metric_k, pert)
        # else:
        #     with torch.backends.cudnn.flags(enabled=False):
        #         # output = model(inputs)
        #         loss = model.get_attack_loss(input_i, target_items, metric_k, pert)
        st_time = time.time()
        with torch.backends.cudnn.flags(enabled=False):
            loss = model.get_attack_loss(input_i, target_items, metric_k, pert)
        ed_time = time.time()
        # print('get loss time', ed_time - st_time)

        loss_list.append(loss)

    if n_gpu > 1:
        # mean() to average on multi-gpu parallel training
        loss = np.mean(loss_list)

    # In PyTorch, weight-decay loss and gradients are calculated in
    # optimizers rather in nn.Module, so we have to manually specify
    # this for the loss here.
    if weight_decay is not None and not is_testloss:
        no_decay = (
            weight_decay_ignores
            if weight_decay_ignores
            is not None else [])

        weight_decay_loss = torch.cat([
            p.square().view(-1)
            for n, p in model.named_parameters()
            if not any(nd in n for nd in no_decay)
        ]).sum() * weight_decay
        loss = loss + weight_decay_loss

    return loss


def compute_gradients(
        device,
        n_gpu,
        model,
        inputs,
        target_items=None,
        metric_k=50,
        loss_type='rank',
        params_filter=None,
        weight_decay=None,
        weight_decay_ignores=None,
        is_testloss=False,
):

    if params_filter is None:
        params_filter = []

    model.zero_grad()
    loss = get_loss_with_weight_decay(
        device=device, n_gpu=n_gpu,
        model=model, inputs=inputs,
        weight_decay=weight_decay,
        weight_decay_ignores=weight_decay_ignores,
        target_items=target_items,
        metric_k=metric_k,
        loss_type=loss_type,
        is_testloss=is_testloss,
        double_back=False)

    # print(inputs)
    grads = torch.autograd.grad(
        outputs=loss,
        inputs=[
            param for name, param
            in model.named_parameters()
            if name not in params_filter],
        create_graph=False)

    g_list = []
    for gi in grads:
        g_list.append(gi.contiguous())

    grad_vec = torch.nn.utils.parameters_to_vector(g_list)
    return grads, grad_vec


def compute_hessian_vector_products(
        device,
        model,
        inputs,
        vectors,
        pert=False,
        n_gpu=1,
        params_filter=None,
        weight_decay=None,
        weight_decay_ignores=None,
        second_input=None,
):

    if params_filter is None:
        params_filter = []

    model.zero_grad()
    loss = get_loss_with_weight_decay(
        model=model, n_gpu=n_gpu,
        device=device, inputs=inputs,
        weight_decay=weight_decay,
        weight_decay_ignores=weight_decay_ignores,
        double_back=True,
        pert=pert)

    # model.eval()
    # inputs = inputs.to(device)
    # if pert:
    #     inputs['label'].requires_grad = True
    # with torch.backends.cudnn.flags(enabled=False):
    #     # output = model(inputs)
    #     loss = model.get_attack_loss(inputs, target_items=None, metric_k=None, pert=pert)

    grads = torch.autograd.grad(outputs=loss,
                                inputs=[param for name, param
                                        in model.named_parameters()
                                        if name not in params_filter],
                                create_graph=True)
    sum_ = 0
    # for x, y in zip(grads, vectors):
    #     sum_ += torch.sum(x*y)
    # print(sum_)
    model.zero_grad()
    if second_input is None:
        second_input = [
            param for name, param
            in model.named_parameters()
            if name not in params_filter]
    else:
        second_input = inputs['label']
    grad_grad = torch.autograd.grad(
        outputs=grads,
        inputs=second_input,
        grad_outputs=vectors,
        only_inputs=True,
        create_graph=False)

    return grad_grad


def compute_inverse_hessian(
        device,
        model,
        test_vec,
        train_data,
        n_gpu=1,
        params_filter=None,
        weight_decay=None,
        weight_decay_ignores=None,
        damp=5e-3,
        scale=1,
        num_samples=150,
        verbose=True
):
    # Technically, it's hv^-1
    last_estimate = list(test_vec).copy()
    cumulative_num_samples = 0
    # num_samples to evaluate the training
    with tqdm(total=num_samples) as pbar:
        cnt = 0
        for batch_idx, interaction in enumerate(train_data):
            # interaction.update(Interaction({'label': torch.ones(len(interaction), dtype=torch.float)}))
            cnt += 1
            this_estimate = compute_hessian_vector_products(
                model=model,
                n_gpu=n_gpu,
                device=device,
                vectors=last_estimate,
                inputs=interaction,
                params_filter=params_filter,
                weight_decay=weight_decay,
                weight_decay_ignores=weight_decay_ignores)
            # for hi in this_estimate:
            #     print('this estimate', torch.sum(hi))
            # for ai in test_vec:
            #     print('estimate a', torch.sum(ai))
            # Recursively caclulate h_estimate
            # https://github.com/dedeswim/pytorch_influence_functions/blob/master/pytorch_influence_functions/influence_functions/hvp_grad.py#L118
            with torch.no_grad():
                new_estimate = [
                    a + (1 - damp) * b - c / scale
                    for a, b, c in zip(test_vec, last_estimate, this_estimate)
                ]
            # for ni in new_estimate:
            #     print(ni.shape)
            # exit()
            pbar.update(1)
            if verbose is True:
                new_estimate_norm = new_estimate[0].norm().item()
                last_estimate_norm = last_estimate[0].norm().item()
                estimate_norm_diff = new_estimate_norm - last_estimate_norm
                # print('norm_diff', estimate_norm_diff)
                pbar.set_description(f"{new_estimate_norm:.2f} | {estimate_norm_diff:.2f}")
                # print(f"{new_estimate_norm:.2f} | {estimate_norm_diff:.2f}" + '\n')

            cumulative_num_samples += 1
            last_estimate = new_estimate
            # print(num_samples, batch_idx)
            if num_samples is not None and batch_idx > num_samples:
                break
    # print('cnt', cnt, cumulative_num_samples)
    # References:
    # https://github.com/kohpangwei/influence-release/blob/master/influence/genericNeuralNet.py#L475
    # Do this for each iteration of estimation
    # Since we use one estimation, we put this at the end
    inverse_hvp = [X / scale for X in last_estimate]

    # Sanity check
    # Note that in parallel settings, we should have `num_samples`
    # whereas in sequential settings we would have `num_samples + 2`.
    # This is caused by some loose stop condition. In parallel settings,
    # We only allocate `num_samples` data to reduce communication overhead.
    # Should probably make this more consistent sometime.
    if cumulative_num_samples not in [num_samples, num_samples + 2]:
        raise ValueError(f"cumulative_num_samples={cumulative_num_samples} f"
                         f"but num_samples={num_samples}: Untested Territory")

    return inverse_hvp


def compute_s_test(
        n_gpu,
        device,
        model,
        test_dataloader,
        train_data,
        params_filter,
        weight_decay,
        weight_decay_ignores,
        damp,
        scale,
        is_seq,
        target_item,
        metric_k=50,
        num_samples=None,
        verbose=True
):
    v = None
    tot_n = 0
    for index, batched_data in enumerate(test_dataloader):
        if is_seq:
            test_inputs, _, _, _ = batched_data
            # print('test inputs', test_inputs)
            print(test_inputs['item_id'][0: ])
            print(test_inputs['item_id_list'][0: ])
            # exit()
            print('index', index)
        else:
            inputs, _, positive_u, positive_i = batched_data
            interaction_i = {'item_id': torch.tensor(target_item, dtype=torch.int),
                             'user_id': torch.tensor([positive_u[0].cpu().numpy().tolist()] * len(target_item)),
                             'label': torch.tensor([1] * len(target_item), dtype=torch.float)}
            test_inputs = Interaction(interaction_i)
            print('index', index)
        # print(test_inputs)
        tmp_v, _ = compute_gradients(
            model=model,
            n_gpu=n_gpu,
            device=device,
            inputs=test_inputs,
            params_filter=params_filter,
            weight_decay=weight_decay,
            weight_decay_ignores=weight_decay_ignores,
            target_items=target_item,
            metric_k=metric_k,
        )
        if v is None:
            v = [a * test_inputs['item_id'].shape[0] for a in tmp_v]
        else:
            v = [a + b * test_inputs['item_id'].shape[0] for (a, b) in zip(v, tmp_v)]
        tot_n += test_inputs['item_id'].shape[0]

    v = [a/tot_n for a in v]
    # Technically, it's hv^-1
    last_estimate = list(v).copy()
    cumulative_num_samples = 0
    # num_samples to evaluate the training
    with tqdm(total=num_samples) as pbar:
        cnt = 0
        for batch_idx, interaction in enumerate(train_data):
            # interaction.update(Interaction({'label': torch.ones(len(interaction), dtype=torch.float)}))
            cnt += 1
            this_estimate = compute_hessian_vector_products(
                model=model,
                n_gpu=n_gpu,
                device=device,
                vectors=last_estimate,
                inputs=interaction,
                params_filter=params_filter,
                weight_decay=weight_decay,
                weight_decay_ignores=weight_decay_ignores)
            # for hi in this_estimate:
            #     print('this estimate', torch.sum(hi))
            # for ai in v:
            #     print('estimate a', torch.sum(ai))
            # Recursively caclulate h_estimate
            # https://github.com/dedeswim/pytorch_influence_functions/blob/master/pytorch_influence_functions/influence_functions/hvp_grad.py#L118
            with torch.no_grad():
                new_estimate = [
                    a + (1 - damp) * b - c / scale
                    for a, b, c in zip(v, last_estimate, this_estimate)
                ]
            # for ni in new_estimate:
            #     print(ni.shape)
            # exit()
            pbar.update(1)
            if verbose is True:
                new_estimate_norm = new_estimate[0].norm().item()
                last_estimate_norm = last_estimate[0].norm().item()
                estimate_norm_diff = new_estimate_norm - last_estimate_norm
                # print('norm_diff', estimate_norm_diff)
                pbar.set_description(f"{new_estimate_norm:.2f} | {estimate_norm_diff:.2f}")
                # print(f"{new_estimate_norm:.2f} | {estimate_norm_diff:.2f}" + '\n')

            cumulative_num_samples += 1
            last_estimate = new_estimate
            # print(num_samples, batch_idx)
            if num_samples is not None and batch_idx > num_samples:
                break
    # print('cnt', cnt, cumulative_num_samples)
    # References:
    # https://github.com/kohpangwei/influence-release/blob/master/influence/genericNeuralNet.py#L475
    # Do this for each iteration of estimation
    # Since we use one estimation, we put this at the end
    inverse_hvp = [X / scale for X in last_estimate]

    # Sanity check
    # Note that in parallel settings, we should have `num_samples`
    # whereas in sequential settings we would have `num_samples + 2`.
    # This is caused by some loose stop condition. In parallel settings,
    # We only allocate `num_samples` data to reduce communication overhead.
    # Should probably make this more consistent sometime.
    if cumulative_num_samples not in [num_samples, num_samples + 2]:
        raise ValueError(f"cumulative_num_samples={cumulative_num_samples} f"
                         f"but num_samples={num_samples}: Untested Territory")

    return inverse_hvp


def compute_s_test_iter(
        n_gpu,
        device,
        model,
        test_dataloader,
        train_data,
        params_filter,
        weight_decay,
        weight_decay_ignores,
        damp,
        scale,
        is_seq,
        target_item,
        train_batch_size,
        train_steps,
        n_user,
        n_item,
        metric_k=50,
        loss_type='rank_loss',
        num_samples=None,
        verbose=True
):
    # target_item = np.random.randint(1, 3706, 5)
    v = None
    tot_n = 0
    for index, batched_data in enumerate(test_dataloader):
        if is_seq:
            test_inputs, _, _, _ = batched_data
            # print('test inputs', test_inputs)
            print(test_inputs['item_id'][0: ])
            print(test_inputs['item_id_list'][0: ])
            # exit()
            print('index', index)
        else:
            inputs, _, positive_u, positive_i = batched_data
            user_id = inputs['user_id'][0].cpu().numpy().tolist()
            if user_id >= n_user:
                continue
            interaction_i = {'item_id': torch.tensor(target_item, dtype=torch.int),
                             'user_id': torch.tensor([user_id] * len(target_item)),
                             'label': torch.tensor([1] * len(target_item), dtype=torch.float)}
            test_inputs = Interaction(interaction_i)
            print('index', interaction_i)

        # print(test_inputs)
        tmp_v, _ = compute_gradients(
            model=model,
            n_gpu=n_gpu,
            device=device,
            inputs=test_inputs,
            params_filter=params_filter,
            weight_decay=weight_decay,
            weight_decay_ignores=weight_decay_ignores,
            target_items=target_item,
            metric_k=metric_k,
            loss_type=loss_type,
            is_testloss=True,
        )
        sum_ = 0
        for ti in tmp_v:
            sum_ += ti.sum()
            print(ti.shape)
        if v is None:
            v = [a * test_inputs['item_id'].shape[0] for a in tmp_v]
        else:
            v = [a + b * test_inputs['item_id'].shape[0] for (a, b) in zip(v, tmp_v)]
        tot_n += test_inputs['item_id'].shape[0]
        if not is_seq:
            break

    v = [a/tot_n for a in v]
    # Technically, it's hv^-1
    last_estimate = list(v).copy()
    cumulative_num_samples = 0
    # num_samples to evaluate the training
    len_data = len(train_data.dataset)
    with tqdm(total=train_steps) as pbar:
        cnt = 0
        for step in range(train_steps):
            diff_mean = []
            idxs = np.random.choice(len_data, size=[train_batch_size], replace=False)
            interaction = train_data._neg_sampling(train_data.dataset[idxs])
            interaction.update(Interaction({'label': torch.ones(len(interaction), dtype=torch.float)}))
            cnt += 1
            this_estimate = compute_hessian_vector_products(
                model=model,
                n_gpu=n_gpu,
                device=device,
                vectors=last_estimate,
                inputs=interaction,
                params_filter=params_filter,
                weight_decay=weight_decay,
                weight_decay_ignores=weight_decay_ignores)
            # for hi in this_estimate:
            #     print('this estimate', torch.sum(hi))
            # for ai in v:
            #     print('estimate a', torch.sum(ai))
            # Recursively caclulate h_estimate
            # https://github.com/dedeswim/pytorch_influence_functions/blob/master/pytorch_influence_functions/influence_functions/hvp_grad.py#L118
            with torch.no_grad():
                for a, b, c in zip(v, last_estimate, this_estimate):
                    print('bc sum', (b - c).sum(), scale)
                new_estimate = [
                    a + (1 - damp) * b - c / scale
                    for a, b, c in zip(v, last_estimate, this_estimate)
                ]
            # for ni in new_estimate:
            #     print(ni.shape)
            # exit()
            pbar.update(1)
            estimate_norm_diff = 1111
            if verbose is True:
                for i in range(len(new_estimate)):
                    new_estimate_norm = new_estimate[i].norm().item()
                    last_estimate_norm = last_estimate[i].norm().item()
                    estimate_norm_diff = new_estimate_norm - last_estimate_norm
                    diff_mean.append(estimate_norm_diff)

                # print('norm_diff', estimate_norm_diff)

                pbar.set_description(f"{np.mean(diff_mean):.2f} | {estimate_norm_diff:.2f}")
                # print(f"{new_estimate_norm:.2f} | {estimate_norm_diff:.2f}" + '\n')

            cumulative_num_samples += 1
            last_estimate = new_estimate
            if np.abs(np.mean(diff_mean)) < 1e-3:
                print(diff_mean)
                break

    # print('cnt', cnt, cumulative_num_samples)
    # References:
    # https://github.com/kohpangwei/influence-release/blob/master/influence/genericNeuralNet.py#L475
    # Do this for each iteration of estimation
    # Since we use one estimation, we put this at the end
    inverse_hvp = [X / scale for X in last_estimate]

    # debug influence score is influenced by the target item for not
    # print('target_items', target_item)
    # # debug
    # i_k_list = []
    # # item_id_list = np.random.randint(1, 3706, 5)
    # item_id_list = np.array(target_item)
    # print('item list', item_id_list)
    # for k in range(1, 3707):
    #     interaction_i = {
    #         # [1, 5, 6, 513, 513]
    #         'item_id_list': torch.tensor([item_id_list.tolist() + [0] * 15]),
    #         'item_length': torch.tensor([5]),
    #         'item_id': torch.tensor([k])
    #                      }
    #     debug_inputs = Interaction(interaction_i)
    #     debug_v, _ = compute_gradients(
    #         model=model,
    #         n_gpu=n_gpu,
    #         device=device,
    #         inputs=debug_inputs,
    #         params_filter=params_filter,
    #         weight_decay=weight_decay,
    #         weight_decay_ignores=weight_decay_ignores,
    #         metric_k=metric_k,
    #     )
    #     s_0 = 0
    #     for ivi, di in zip(inverse_hvp, debug_v):
    #         s_0 += torch.sum(ivi * di)
    #     i_k_list.append(s_0)
    # sort_order = torch.sort(torch.tensor(i_k_list), descending=True)
    # print(sort_order[1][0: 40] + 1)
    # print(sort_order[0][0: 40])
    # for k in target_item:
    #     print(i_k_list[k - 1])

    # Sanity check
    # Note that in parallel settings, we should have `num_samples`
    # whereas in sequential settings we would have `num_samples + 2`.
    # This is caused by some loose stop condition. In parallel settings,
    # We only allocate `num_samples` data to reduce communication overhead.
    # Should probably make this more consistent sometime.
    # if not is_seq:
    #     label_i = np.zeros(n_item, dtype=np.float32)
    #     label_i[np.array(target_item)] = 1
    #     dev = torch.device(device)
    #     label_tensor = torch.from_numpy(label_i[None, :]).to(dev).requires_grad_(True)
    #     interaction_i = {
    #                      'user_id': torch.tensor([max(0, n_user - 1)], device=dev),
    #                      'label': label_tensor}
    #     interaction_i = Interaction(interaction_i)
    #     pert_v = compute_hessian_vector_products(
    #         model=model,
    #         n_gpu=n_gpu,
    #         device=device,
    #         vectors=inverse_hvp,
    #         inputs=interaction_i,
    #         params_filter=params_filter,
    #         weight_decay=weight_decay,
    #         weight_decay_ignores=weight_decay_ignores,
    #         pert=True,
    #         second_input=label_tensor)
    #     for pi in pert_v:
    #         print(pi.shape, pi.sum())
    #         print(pi[0: 100])

    return inverse_hvp


def compute_grad_zs(
        n_gpu,
        device,
        model,
        data_loader,
        params_filter=None,
        weight_decay=None,
        weight_decay_ignores=None,
):

    if weight_decay_ignores is None:
        weight_decay_ignores = [
            "bias",
            "LayerNorm.weight"]

    grad_zs = []
    for batch_idx, batched_data in enumerate(data_loader):
        inputs, history_index, swap_row, swap_col_after, swap_col_before = batched_data
        grad_z = compute_gradients(
            n_gpu=n_gpu, device=device,
            model=model, inputs=inputs,
            params_filter=params_filter,
            weight_decay=weight_decay,
            weight_decay_ignores=weight_decay_ignores)
        with torch.no_grad():
            grad_zs.append([X.cpu() for X in grad_z])

    return grad_zs


def compute_influences(
        n_gpu,
        device,
        model,
        test_dataloader,
        batch_train_data_loader,
        n_user,
        n_item,
        is_seq,
        target_item,
        train_batch_size,
        train_steps,
        metric_k=50,
        loss_type='rank_loss',
        params_filter=None,
        weight_decay=None,
        weight_decay_ignores=None,
        s_test_damp=3e-5,
        s_test_scale=1e4,
        s_test_num_samples=2000,
        s_test_iterations=1,
        precomputed_s_test=None,
        train_indices_to_include=None,
):

    """
        batch_train_data_loader: for training data
        instance_train_data_loader: for group data to estimate influence
    """
    if s_test_iterations < 1:
        raise ValueError("`s_test_iterations` must >= 1")

    if weight_decay_ignores is None:
        # https://github.com/huggingface/transformers/blob/v3.0.2/src/transformers/trainer.py#L325
        weight_decay_ignores = [
            "bias",
            "LayerNorm.weight"]

    # if precomputed_s_test is not None:
    #     s_test = precomputed_s_test
    # else:
    # s_test = None
    s_test_list = []
    # for batch_idx, test_inputs in enumerate(test_inputs_dataloader):
    s_test = None
    for _ in range(s_test_iterations):
        # print('iteration', _)
        _s_test = compute_s_test_iter(
            n_gpu=n_gpu,
            device=device,
            model=model,
            test_dataloader=test_dataloader,
            train_data=batch_train_data_loader,
            params_filter=params_filter,
            weight_decay=weight_decay,
            weight_decay_ignores=weight_decay_ignores,
            damp=s_test_damp,
            scale=s_test_scale,
            num_samples=s_test_num_samples,
            is_seq=is_seq,
            target_item=target_item,
            metric_k=metric_k,
            loss_type=loss_type,
            train_batch_size=train_batch_size,
            train_steps=train_steps,
            n_user=n_user,
            n_item=n_item)

        # Sum the values across runs
        if s_test is None:
            s_test = _s_test
        else:
            s_test = [
                a + b for a, b in zip(s_test, _s_test)
            ]
    # Do the averaging
    s_test = [a / s_test_iterations for a in s_test]
    s_test_list.append(s_test)
    # influences = {}
    # train_inputs_collections = {}
    #
    # iter_data = (
    #     enumerate(instance_train_data_loader)
    # )
    # for index, train_inputs in iter_data:
    #     # print(batched_data['item_id'].shape)
    #     # print(batched_data['item_id_list'].shape)
    #     # exit()
    #     # train_inputs, history_index, swap_row, swap_col_after, swap_col_before = batched_data
    #
    #     # Skip indices when a subset is specified to be included
    #     if (train_indices_to_include is not None) and (
    #             index not in train_indices_to_include):
    #         continue
    #
    #     grad_z = compute_gradients(
    #         n_gpu=n_gpu,
    #         device=device,
    #         model=model,
    #         inputs=train_inputs,
    #         params_filter=params_filter,
    #         weight_decay=weight_decay,
    #         weight_decay_ignores=weight_decay_ignores)
    #
    #     with torch.no_grad():
    #         influence = [
    #             - torch.sum(x * y)
    #             for x, y in zip(grad_z, s_test)]
    #
    #     influences[index] = sum(influence).item()
    #     train_inputs_collections[index] = train_inputs
    return s_test_list
    # return influences, train_inputs_collections, s_test
