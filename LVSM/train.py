# Copyright (c) 2025 Haian Jin. Created for the LVSM project (ICLR 2025).
import os
from contextlib import nullcontext
import importlib
import math
import time
import wandb
import torch
from rich import print
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
from setup import init_config, init_distributed, init_wandb_and_backup
from utils.metric_utils import visualize_intermediate_results
from utils.training_utils import (
    create_optimizer, create_lr_scheduler, auto_resume_job, iter_device_batches, print_rank0,
)


# Load config and read(override) arguments from CLI
config = init_config()

os.environ["OMP_NUM_THREADS"] = str(config.training.get("num_threads", 1))

# Set up DDP for training/inference and Fix random seed
ddp_info = init_distributed(seed=777)
dist.barrier()

# Set up wandb and backup source code
if ddp_info.is_main_process:
    init_wandb_and_backup(config)
dist.barrier()


# Set up tf32
torch.backends.cuda.matmul.allow_tf32 = config.training.use_tf32
torch.backends.cudnn.allow_tf32 = config.training.use_tf32
amp_dtype_mapping = {
    "fp16": torch.float16, 
    "bf16": torch.bfloat16, 
    "fp32": torch.float32, 
    'tf32': torch.float32
}

# Load dataset
module, class_name = config.training.dataset_name.rsplit(".", 1)
Dataset = importlib.import_module(module).__dict__[class_name]
dataset = Dataset(config)
batch_size_per_gpu = config.training.batch_size_per_gpu

cuda_prefetch = config.training.get("cuda_prefetch", False)
datasampler = DistributedSampler(dataset)
dataloader = DataLoader(
    dataset,
    batch_size=batch_size_per_gpu,
    shuffle=False,
    num_workers=config.training.num_workers,
    persistent_workers=config.training.num_workers > 0,
    pin_memory=cuda_prefetch,
    drop_last=True,
    prefetch_factor=config.training.prefetch_factor if config.training.num_workers else None,
    sampler=datasampler,
)
dataloader_iter = iter_device_batches(iter(dataloader), ddp_info.device, cuda_prefetch=cuda_prefetch)

total_train_steps = config.training.train_steps
grad_accum_steps = config.training.grad_accum_steps
total_param_update_steps = total_train_steps
total_train_steps = total_train_steps * grad_accum_steps # real train steps when using gradient accumulation
total_batch_size = batch_size_per_gpu * ddp_info.world_size * grad_accum_steps
total_num_epochs = int(total_param_update_steps * total_batch_size / len(dataset))


module, class_name = config.model.class_name.rsplit(".", 1)
LVSM = importlib.import_module(module).__dict__[class_name]
model = LVSM(config).to(ddp_info.device)
model = DDP(model, device_ids=[ddp_info.local_rank])


optimizer, optimized_param_dict, all_param_dict = create_optimizer(
    model,
    config.training.weight_decay,
    config.training.lr,
    (config.training.beta1, config.training.beta2),
)
optim_param_list = list(optimized_param_dict.values())


scheduler_type = config.training.get("scheduler_type", "cosine")
lr_scheduler = create_lr_scheduler(
    optimizer,
    total_param_update_steps,
    config.training.warmup,
    scheduler_type=scheduler_type,
)


if config.training.get("resume_ckpt", "") != "":
    ckpt_load_path = config.training.resume_ckpt
else:
    ckpt_load_path = config.training.checkpoint_dir
reset_training_state = config.training.get("reset_training_state", False)
if reset_training_state and config.training.get("initialize_from_backbone", False):
    model.module.initialize_backbone(config.training.get("resume_ckpt"))
    cur_train_step = cur_param_update_step = 0
else:
    optimizer, lr_scheduler, cur_train_step, cur_param_update_step = auto_resume_job(
        ckpt_load_path, model, optimizer, lr_scheduler, reset_training_state,
    )


enable_grad_scaler = config.training.use_amp and config.training.amp_dtype == "fp16"
scaler = torch.amp.GradScaler('cuda', enabled=enable_grad_scaler)
print_rank0(f"Grad scaler enabled: {enable_grad_scaler}")
dist.barrier()

start_train_step = cur_train_step
model.train()

while cur_param_update_step < total_param_update_steps:
    tic = time.time()
    cur_epoch = int(cur_train_step * (total_batch_size / grad_accum_steps) // len(dataset) )
    try:
        batch = next(dataloader_iter)
    except StopIteration:
        print(f"Current Rank {ddp_info.local_rank} Ran out of data. Resetting dataloader epoch to {cur_epoch}; might take a while...")
        datasampler.set_epoch(cur_epoch)
        dataloader_iter = iter_device_batches(iter(dataloader), ddp_info.device, cuda_prefetch=cuda_prefetch)
        batch = next(dataloader_iter)

    update_grads = (cur_train_step + 1) % grad_accum_steps == 0
    with (nullcontext() if update_grads else model.no_sync()):
        with torch.autocast(
            enabled=config.training.use_amp, device_type="cuda", dtype=amp_dtype_mapping[config.training.amp_dtype],
        ):
            ret_dict = model(batch)
            loss = ret_dict.loss_metrics.loss / grad_accum_steps
        finite = torch.isfinite(loss.detach()).int()
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError(f"Nonfinite loss at microbatch {cur_train_step}")
        scaler.scale(loss).backward()
    cur_train_step += 1

    export_inter_results = ((cur_train_step-1) == start_train_step) or (cur_train_step % config.training.vis_every == 0)

    total_grad_norm = None
    checkpoint_due = False
    if update_grads:
        scaler.unscale_(optimizer)
        clip_norm = config.training.grad_clip_norm
        total_grad_norm = torch.nn.utils.clip_grad_norm_(optim_param_list, clip_norm if clip_norm > 0 else float("inf")).item()
        finite_grad = math.isfinite(total_grad_norm)
        if not finite_grad and not scaler.is_enabled():
            raise FloatingPointError(f"Nonfinite gradients at microbatch {cur_train_step}")
        factor = config.training.get("allowed_gradnorm_factor", 5)
        too_large = factor is not None and clip_norm > 0 and total_grad_norm > clip_norm * factor
        if config.training.get("log_grad_norm_details", False) and ddp_info.is_main_process:
            wandb.log({
                f"grad_norm_details/{name}": param.grad.detach().norm().item()
                for name, param in model.named_parameters() if param.grad is not None
            }, step=cur_train_step)
        if too_large:
            print_rank0(f"Skipping microbatch {cur_train_step} with gradient norm {total_grad_norm}")
        if finite_grad and not too_large:
            scaler.step(optimizer)
            cur_param_update_step += 1
            lr_scheduler.step()
            checkpoint_due = (
                cur_param_update_step % config.training.checkpoint_every == 0
                or cur_param_update_step == total_param_update_steps
            )
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    # log and save checkpoint
    if ddp_info.is_main_process:
        loss_dict = {k: float(f"{v.item():.6f}") for k, v in ret_dict.loss_metrics.items()}
        # print in console
        if (cur_train_step % config.training.print_every == 0) or (cur_train_step < 100 + start_train_step):
            print_str = f"[Epoch {int(cur_epoch):>3d}] | Forwad step: {int(cur_train_step):>6d} (Param update step: {int(cur_param_update_step):>6d})"
            print_str += f" | Iter Time: {time.time() - tic:.2f}s | LR: {optimizer.param_groups[0]['lr']:.6f}\n"
            # Add loss values
            for k, v in loss_dict.items():
                print_str += f"{k}: {v:.6f} | "
            print(print_str)

        # log in wandb
        if (cur_train_step % config.training.wandb_log_every == 0) or (
            cur_train_step < 200 + start_train_step
        ):
            log_dict = {
                "iter": cur_train_step, 
                "forward_pass_step": cur_train_step,
                "param_update_step": cur_param_update_step,
                "lr": optimizer.param_groups[0]["lr"],
                "iter_time": time.time() - tic,
                "grad_norm": total_grad_norm,
                "epoch": cur_epoch,
            }
            log_dict.update({"train/" + k: v for k, v in loss_dict.items()})
            wandb.log(
                log_dict,
                step=cur_train_step,
            )

        # save checkpoint
        if checkpoint_due:
            if isinstance(model, DDP):
                model_weights = model.module.state_dict()
            else:
                model_weights = model.state_dict()
            checkpoint = {
                "model": model_weights,
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "fwdbwd_pass_step": cur_train_step,
                "param_update_step": cur_param_update_step,
            }
            os.makedirs(config.training.checkpoint_dir, exist_ok=True)
            ckpt_path = os.path.join(config.training.checkpoint_dir, f"ckpt_{cur_train_step:016}.pt")
            torch.save(checkpoint, ckpt_path)
            print(f"Saved checkpoint at step {cur_train_step} to {os.path.abspath(ckpt_path)}")
        
        # export intermediate visualization results
        if export_inter_results:
            vis_path = os.path.join(config.training.checkpoint_dir, f"iter_{cur_train_step:08d}")
            os.makedirs(vis_path, exist_ok=True)
            visualize_intermediate_results(vis_path, ret_dict)
            torch.cuda.empty_cache()
            model.train()

            
    if export_inter_results:
        torch.cuda.empty_cache()
        dist.barrier()
        

dist.barrier()
dist.destroy_process_group()
