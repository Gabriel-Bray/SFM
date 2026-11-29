
"""
This file holds the training loop. Pipe (pipeline.py) calls train.

Function of Functions
    - train: optimizer (adamw / adam / sgd) + lr schedule (cosine / linear / constant, with warmup, stepped every batch) loop over any model that
        follows the contract of ModelClass (models/abstract.py). per epoch it trains over the train_loader, evaluates the validation_loader, keeps the
        best state dict by validation loss and stops early after patience epochs without improvement, or as soon as a file named STOP exists in
        run_folder_root. the best model is checkpointed to run_folder_root/checkpoint.pth, tensorboard logs and the hparams go to run_folder_root.
        returns the model with the best weights loaded.
        a closure (default: model.losses(*model.forward(batch)[:2])) returns one loss tensor or a list of loss terms. a list is summed with weights:
        loss_weights when given, the AWD weights when use_awd (recomputed every grad_tracking_frequency batches), else all 1.0. train and validation
        use the same weights. every grad_tracking_frequency batches the per-loss gradient norms and their pairwise cosine similarities are logged
    - _awd_weights: adaptive weights from the per-loss gradient norms, inverse to each norm and clamped to [min_weight, max_weight]
    - _split_loss: splits a closure's (terms, names) return into the terms and their names
    - _weighted_sum: sums a list of loss terms with weights (None = all 1.0), a single tensor is returned as is
    - _get_optimizer_mom: global l2 norm of the optimizer's first moment buffers
    - _per_loss_grads: flat gradient and gradient norm of each loss term w.r.t. the trainable params
    - _cos_similarities: [n_losses, n_losses] cosine similarity between the flat per-loss gradients

Globals:
    - debug: turns on autograd anomaly detection

"""

import os
import tqdm
import torch
from copy import deepcopy
from typing import Callable
from SFM.utils.utils import *
from torch.utils.tensorboard import SummaryWriter
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup, get_constant_schedule_with_warmup


# --- Developer Debug Flags ---
debug = False
torch.autograd.set_detect_anomaly(debug)

def train(
    model:                   torch.nn.Module,
    uncompiled_model:        torch.nn.Module,
    train_loader:            torch.utils.data.DataLoader,
    validation_loader:       torch.utils.data.DataLoader,
    run_folder_root:         str,
    epochs:                  int,
    patience:                int,
    device:                  torch.device | str,
    optimizer:               str                      = "adamw",
    learning_rate:           float                    = 5e-4,
    weight_decay:            float                    = 1e-4,
    scheduler:               str                      = "cosine",
    use_awd:                 bool                     = True,
    closure:                 Callable                 = None,
    loss_weights:            list | None              = None,
    loss_names:              list | None              = None,
    scheduler_warmup_epochs: int | float | str | None = "default",
    grad_tracking_frequency: int                      = 100,
    awd_min_weight:          float                    = 1e-3,
    awd_max_weight:          float                    = 1e3,
    ) -> torch.nn.Module:
    """
    Input:
        model: the (possibly compiled) model that is trained
        uncompiled_model: the same model before torch.compile, its state dict is the one saved / restored (no _orig_mod. prefix)
        train_loader / validation_loader: the dataloaders
        optimizer: "adamw", "adam" or "sgd" (momentum 0.9)
        run_folder_root: folder for checkpoint.pth, the STOP file and the tensorboard logs
        learning_rate / weight_decay: optimizer settings
        epochs: maximum number of epochs
        patience: epochs without validation improvement before the early stop
        device: every batch is moved here
        scheduler: "cosine", "linear" or "constant", all with warmup
        use_awd: adaptive loss weights from the per-loss gradient norms, can not be combined with loss_weights
        closure: closure(batch) -> loss tensor or list of loss terms, replaces model.losses(*model.forward(batch)[:2])
        loss_weights: fixed weight per loss term
        loss_names: name per loss term, used in the tensorboard tags (default: the index)
        scheduler_warmup_epochs: "default" = 10% of the run, a number = that many epochs, None = no warmup
        grad_tracking_frequency: batches between per-loss gradient snapshots (and AWD weight updates)
        awd_min_weight / awd_max_weight: clamp of the AWD weights
    Output:
        model with the best weights loaded
    """
    assert(not (use_awd and loss_weights is not None)), "[Training]: use_awd overwrites loss_weights, pass loss_weights or use_awd, not both"
    assert(grad_tracking_frequency >= 1), f"[Training]: grad_tracking_frequency must be >= 1 got {grad_tracking_frequency}"

    writer = SummaryWriter(log_dir=run_folder_root)

    # --- optimizer ---
    opt_name = optimizer.lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay, momentum=0.9)
    else:
        raise ValueError(f"[Training]: unknown optimizer '{optimizer}', pick one of 'adamw', 'adam', 'sgd'")

    # --- lr schedule (stepped once per batch, so everything is counted in batches) ---
    sched_name  = scheduler.lower()
    total_steps = epochs * len(train_loader)
    if scheduler_warmup_epochs == "default":
        warmup = int(0.1 * total_steps)                                 # 10% of the run
    elif isinstance(scheduler_warmup_epochs, (int, float)):
        warmup = int(scheduler_warmup_epochs * len(train_loader))       # given in epochs
    else:
        warmup = 0

    if sched_name == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)
    elif sched_name == "linear":
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)
    elif sched_name == "constant":
        scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=warmup)
    else:
        raise ValueError(f"[Training]: unknown scheduler '{scheduler}', pick one of 'cosine', 'linear', 'constant'")

    epoch_bar        = tqdm.trange(epochs, colour="blue", desc="Training", leave=False)
    params           = [p for p in model.parameters() if p.requires_grad]
    stop_file        = os.path.join(run_folder_root, "STOP")
    checkpoint_path  = os.path.join(run_folder_root, "checkpoint.pth")
    best_model       = deepcopy(uncompiled_model.state_dict())
    best_val_loss    = float("inf")
    weights          = loss_weights   #! loss_weights, or the AWD weights once use_awd computes them
    patience_counter = 0
    global_counter   = 0

    print(f"[Training]: to stop at the end of the current epoch | touch {stop_file}")

    def standard_closure(batch, net=model):
        out  = net.forward(batch)       #! (prediction, target, ...)
        loss = net.losses(*out[:2])
        return loss

    # per batch scalars stay on the device and are written to tensorboard once per epoch: a .item() per scalar per batch
    # stalled the gpu queue every step (4+ syncs per batch, plus error_if_nonfinite)
    pending_scalars: list[tuple[str, torch.Tensor | float, int]] = []

    def _flush_scalars():
        by_device: dict[torch.device, list[int]] = {} # one host copy per device
        for i, (_, v, _) in enumerate(pending_scalars):
            if isinstance(v, torch.Tensor): by_device.setdefault(v.device, []).append(i)

        for idx in by_device.values():
            values = torch.stack([pending_scalars[i][1].detach().float().reshape(()) for i in idx]).cpu().tolist()
            for i, f in zip(idx, values):
                pending_scalars[i] = (pending_scalars[i][0], f, pending_scalars[i][2])
        for tag, value, step in pending_scalars:
            writer.add_scalar(tag, value, step)
        pending_scalars.clear()

    for epoch in epoch_bar:

        # --- train ---
        model.train()

        total_train_loss = torch.zeros((), device=device)
        for batch in train_loader:
            batch, = move_to_device(device, batch)
            optimizer.zero_grad(set_to_none=True)

            # gradient tracking batches run the eager model underneath (same parameters / buffers): autograd.grad(retain_graph=True)
            # through a compiled backward is rejected, and these are only every grad_tracking_frequency batches
            grad_step = global_counter % grad_tracking_frequency == 0
            net       = uncompiled_model if grad_step else model

            if closure is None:
                loss = standard_closure(batch, net)
            else:
                loss = closure(batch)

            loss, returned_names = _split_loss(loss)

            if isinstance(loss, list):
                names = loss_names or returned_names or [str(i) for i in range(len(loss))]
                assert(len(names) == len(loss)), f"[Training]: got {len(loss)} loss terms but {len(names)} loss_names"

                if grad_step:
                    grads, norms = _per_loss_grads(params, loss)
                    cosine_sims  = _cos_similarities(grads)
                    del grads

                    for name, n in zip(names, norms):
                        pending_scalars.append((f"GradNorm/{name}", n, global_counter))

                    i, j = torch.triu_indices(len(loss), len(loss), offset=1)
                    for a, b in zip(i.tolist(), j.tolist()):
                        pending_scalars.append((f"GradCos/{names[a]}_vs_{names[b]}", cosine_sims[a, b], global_counter))

                    if use_awd:
                        weights = _awd_weights(norms, awd_min_weight, awd_max_weight)
                        for name, w in zip(names, weights):
                            pending_scalars.append((f"AWDWeight/{name}", w, global_counter))

                if weights is not None:
                    assert(len(weights) == len(loss)), f"[Training]: got {len(loss)} loss terms but {len(weights)} weights"

            loss = _weighted_sum(loss, weights)

            total_train_loss += loss.detach()
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            global_counter += 1

            pending_scalars.append(("TrainLoss",           loss.detach(),                 global_counter))
            pending_scalars.append(("OverallGradientNorm", grad.detach(),                 global_counter))
            pending_scalars.append(("MomentumNorm",        _get_optimizer_mom(optimizer), global_counter))
            pending_scalars.append(("LearningRate",        scheduler.get_last_lr()[0],    global_counter))

        # once per epoch instead of error_if_nonfinite every batch
        total_train_loss = total_train_loss.item()
        _flush_scalars()
        if not torch.isfinite(torch.tensor(total_train_loss)):
            raise RuntimeError(f"[Training]: non-finite train loss in epoch {epoch}")

        writer.add_scalar("Loss/train", total_train_loss / len(train_loader), epoch)

        # --- validation ---
        model.eval()
        total_val_loss = torch.zeros((), device=device)
        with torch.no_grad():
            for batch in validation_loader:
                batch, = move_to_device(device, batch)

                if closure is None:
                    val_loss = standard_closure(batch)
                else:
                    val_loss = closure(batch)

                val_loss, _ = _split_loss(val_loss)
                total_val_loss += _weighted_sum(val_loss, weights).detach()

        epoch_val_loss = total_val_loss.item() / len(validation_loader)
        writer.add_scalar("Loss/val", epoch_val_loss, epoch)

        # --- checkpoint / early stopping ---
        if epoch_val_loss <= best_val_loss:
            patience_counter = 0
            best_val_loss    = epoch_val_loss
            best_model       = deepcopy(uncompiled_model.state_dict())
            epoch_best_model = epoch

            torch.save({
                        "epoch":                 epoch,
                        "model_state_dict":      uncompiled_model.state_dict(),
                        "optimizer_state_dict":  optimizer.state_dict(),
                        "scheduler_state_dict":  scheduler.state_dict(),
                        "loss_weights":          weights,
                        "model_info":            uncompiled_model.model_info() if hasattr(uncompiled_model, "model_info") else None,
                    }, checkpoint_path)
        else:
            patience_counter += 1

        if patience_counter >= patience or os.path.exists(stop_file):
            print(f"[Training]: early stopping | epoch = {epoch + 1}/{epochs}")
            break

    # --- Summary Writer log hyperparams ---
    hparams = {
        "model":                   type(uncompiled_model).__name__,
        "n_params":                sum(p.numel() for p in params),
        "optimizer":               opt_name,
        "scheduler":               sched_name,
        "learning_rate":           learning_rate,
        "weight_decay":            weight_decay,
        "epochs":                  epochs,
        "patience":                patience,
        "n_train_batches":         len(train_loader),
        "n_val_batches":           len(validation_loader),
        "device":                  str(device),
        "use_awd":                 use_awd,
        "custom_closure":          closure is not None,
        "loss_weights":            str(loss_weights),
        "loss_names":              str(loss_names),
        "scheduler_warmup_epochs": str(scheduler_warmup_epochs),
        "warmup_steps":            warmup,
        "grad_tracking_frequency": grad_tracking_frequency,
        "awd_min_weight":          awd_min_weight,
        "awd_max_weight":          awd_max_weight,
    }
    if train_loader.batch_size is not None: hparams["batch_size"] = train_loader.batch_size

    metrics = {
        "hparam/best_val_loss":    best_val_loss,
        "hparam/best_epoch":       epoch_best_model + 1,
        "hparam/epochs_run":       epoch + 1,
        "hparam/final_train_loss": total_train_loss / len(train_loader),
        "hparam/final_val_loss":   epoch_val_loss,
        "hparam/stopped_early":    int(epoch + 1 < epochs),
    }

    writer.add_hparams(hparams, metrics, run_name=".")
    writer.close()

    print(f"[Training]: best model | epoch = {epoch_best_model + 1}/{epoch + 1}")
    uncompiled_model.load_state_dict(best_model)
    return model

def _awd_weights(norms: list[torch.Tensor], min_weight: float, max_weight: float) -> list[float]:
    # inverse gradient norm weighting (AWD: https://doi.org/10.1007/s41060-026-01234-2)
    # w_i = mean(norms) / norm_i, so every weighted term pushes the params with about the same gradient norm
    # clamped to [min_weight, max_weight] so a term with a vanishing gradient can not blow up
    norms     = torch.stack(norms).detach()
    raw       = norms.mean() / (norms + 1e-12)
    return raw.clamp(min_weight, max_weight).tolist()

def _split_loss(loss) -> tuple:
    """A closure may return a loss tensor, a list of terms, or (terms, names) as ModelClass.losses does. Output: (loss or terms, names or None)."""
    if isinstance(loss, tuple) and len(loss) == 2 and isinstance(loss[0], list):
        return loss[0], list(loss[1])
    return loss, None

def _weighted_sum(loss: torch.Tensor | list[torch.Tensor], weights: list[float] | None) -> torch.Tensor:
    # a single tensor is already the total, a list is summed with weights (None -> all 1.0)
    if not isinstance(loss, list): return loss
    if weights is None: return sum(loss)
    return sum([l * w for l, w in zip(loss, weights)])

def _get_optimizer_mom(optimizer: torch.optim.Optimizer) -> torch.Tensor:
    # global l2 norm over every parameter's first moment buffer
    # optimizers without momentum (SGD with momentum=0, or no momentum/betas at all) have no first moment -> nan
    has_momentum = any(group.get("momentum", 0) > 0 or "betas" in group for group in optimizer.param_groups)
    if not has_momentum: return torch.tensor(float("nan"))

    bufs = []

    for group in optimizer.param_groups:
        for p in group['params']:
            state   = optimizer.state.get(p, {})
            mom_buf = state.get('momentum_buffer', state.get('exp_avg'))
            if mom_buf is not None:
                bufs.append(mom_buf)

    # no buffers yet (before the first optimizer step, or an optimizer without momentum)
    if len(bufs) == 0: return torch.tensor(0.0)

    # one fused kernel for every per-buffer norm, left on device (the caller syncs once per epoch)
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(bufs))).detach()

def _cos_similarities(grads: list[torch.Tensor]) -> torch.Tensor:
    # [n_losses, n_losses] cosine similarity between the flat per-loss gradients
    g = torch.stack(grads)
    g = g / (torch.linalg.vector_norm(g, dim=1, keepdim=True) + 1e-12)
    return (g @ g.T) #ie [n, n]

def _per_loss_grads(params: list[torch.Tensor],
                    losses: torch.Tensor | list[torch.Tensor],
                    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:

    grads, norms = [], []

    for loss in losses:
        # retain_graph so the next loss (and the caller's backward) can reuse the graph
        # create_graph is off since the norms are only observed, never trained on (unlike GradOptim)
        # materialized zeros for params a loss never touched so every flat grad has the same length
        grad = torch.autograd.grad(loss, params,
                                    retain_graph=True,
                                    create_graph=False,
                                    allow_unused=True,
                                    materialize_grads=True)

        flat = torch.cat([g.reshape(-1) for g in grad])
        grads.append(flat)
        norms.append(torch.linalg.vector_norm(flat))

    return grads, norms
