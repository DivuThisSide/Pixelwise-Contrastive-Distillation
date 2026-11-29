#!/usr/bin/env python

import os
import time
import random
import argparse
import builtins
import warnings

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.datasets as datasets

# Share DataLoader batches through /dev/shm files instead of file descriptors: with several GPUs x workers the default
# "file_descriptor" strategy exhausts the open-file limit ("Connection reset by peer" in rebuild_storage_fd).
# Runs at import, so every mp.spawn child applies it too. PCD_SHARING=file_descriptor restores the default.
if os.environ.get("PCD_SHARING", "file_system") in mp.get_all_sharing_strategies():
    mp.set_sharing_strategy(os.environ.get("PCD_SHARING", "file_system"))

import pcd
from pcd import reduce_tensor_mean, AvgMeter, save_checkpoint, \
    adjust_learning_rate, cal_eta_time, setup_logger, synchronize


parser = argparse.ArgumentParser(description="PCD Training on ImageNet")
# data
parser.add_argument("data", metavar="DIR", help="path to dataset")
parser.add_argument("-j", "--workers", default=8, type=int, help="number of data loading workers")
parser.add_argument("-b", "--batch-size", default=1024, type=int, metavar="N", help="mini-batch size (default: 256)")

# model
parser.add_argument("-sa", "--student-arch", default=None, type=str, help="The architecture of student model.")
parser.add_argument("-ta", "--teacher-arch", default=None, type=str, help="The architecture of teacher model.")
parser.add_argument("--teacher-ckpt", default=None, type=str, help="The path storing teacher checkpoint.")
parser.add_argument("-qs", "--queue-size", default=65536, type=int, help="The size the queue storing negative features.")
parser.add_argument("-tau", "--temperature", default=0.2, type=float)
parser.add_argument("--no-mhsa", action="store_true", help="ablation: drop the MHSA module (paper Tab. 4 'w/o MHSA')")
parser.add_argument("--mhsa-heads", default=8, type=int, help="number of MHSA heads (paper: 8)")
parser.add_argument("--mhsa-head-dim", default=64, type=int, help="embedding dim per MHSA head (paper: 64)")
# cross-attention distillation (project novelty 2; off by default = vanilla PCD)
parser.add_argument("--xattn", action="store_true",
                    help="append a cross-attention block (q = student tokens, k/v = teacher map) before the loss")
parser.add_argument("--xattn-kv", default="backbone", choices=["backbone", "target"],
                    help="k/v source: raw teacher backbone map (default) or the loss target t (shortcut control)")
parser.add_argument("--xattn-heads", default=8, type=int)
parser.add_argument("--xattn-head-dim", default=64, type=int)
parser.add_argument("--xattn-drop", default=0.0, type=float,
                    help="per-sample probability of skipping the cross-attention path in training (anti-shortcut)")
parser.add_argument("--xattn-init", default="zero", choices=["zero", "default"],
                    help="zero: output projection starts at 0, so the block starts as an identity (= vanilla PCD)")
parser.add_argument("--pair-mode", default="same", choices=["same", "cross"],
                    help="'same': s_i vs t_i of the same view (paper Eq. 3); 'cross': released-code behaviour")
# PCD-DN: dense, spatially-aware negatives (all off by default = vanilla PCD)
parser.add_argument("--queue-mode", default="pooled", choices=["pooled", "pixel", "both"],
                    help="what to enqueue per image: pooled teacher vector (paper), sampled teacher pixels, or both")
parser.add_argument("--queue-pixels", default=4, type=int, help="teacher pixels enqueued per image (pixel/both)")
parser.add_argument("--intra-neg", action="store_true", help="use other pixels of the same teacher map as negatives")
parser.add_argument("--intra-radius", default=1, type=int,
                    help="exclude intra-image negatives within this Chebyshev distance of the positive")
parser.add_argument("--soft-pos", action="store_true",
                    help="PCD-SP: other pixels of the same teacher map become soft positives, weighted by teacher "
                         "similarity exp((t_i.t_j-1)/soft_temp); replaces --intra-neg/--intra-radius and the intra "
                         "false-negative filter (queue filter still applies)")
parser.add_argument("--soft-temp", default=0.1, type=float,
                    help="teacher-similarity temperature of the soft positives (->0 = hard negatives)")
parser.add_argument("--region-weight", default=0.0, type=float,
                    help="PCD-R: weight of the region-level contrastive loss (regions = k-means on the teacher map); "
                         "0 = off")
parser.add_argument("--region-k", default=4, type=int, help="PCD-R: regions (k-means clusters) per teacher map")
parser.add_argument("--region-iters", default=10, type=int, help="PCD-R: k-means iterations")
parser.add_argument("--fn-threshold", default=None, type=float,
                    help="drop negatives whose teacher cosine sim to t_i exceeds this; >1 = only log stats")
parser.add_argument("--fn-scope", default="both", choices=["both", "queue", "intra"],
                    help="which negatives the false-negative filter applies to. A threshold calibrated on the queue "
                         "(p99 -> ~1%% removed) removes ~43%% of far intra-image negatives on ImageNet-100")
parser.add_argument("--amp", action="store_true", help="mixed precision for the forward pass (loss stays fp32)")
parser.add_argument("--amp-dtype", default="auto", choices=["auto", "bf16", "fp16"],
                    help="auto = bf16 on Ampere+ (A100/L4), fp16 + GradScaler otherwise (T4/P100/V100)")
parser.add_argument("--time-limit-hours", default=None, type=float,
                    help="stop cleanly (after saving) once another epoch would exceed this wall-clock budget; "
                         "for Colab/Kaggle session limits. Resume with --resume <output-dir>/checkpoint_last.pth.tar")
parser.add_argument("--save-freq", default=10, type=int, help="save a numbered checkpoint every N epochs")
parser.add_argument("--subset-frac", default=1.0, type=float,
                    help="train on a fixed random fraction of the training images (speed-up for quick runs)")

# optimizer
parser.add_argument("--optimizer", type=str, default="LARS", help="choice of optimizer")
parser.add_argument("--start-epoch", default=0, type=int, help="current epoch")
parser.add_argument("--total-epochs", default=100, type=int, help="number of total epochs to run")
parser.add_argument("-lr", "--learning-rate", default=1.0, type=float, help="initial learning rate")
parser.add_argument("-wd", "--weight-decay", default=0.00001, type=float, help="weight decay")
parser.add_argument("--momentum", default=0.9, type=float, help="momentum of optimization")
parser.add_argument("--nesterov", action="store_true", default=False, help="whether to use nesterov")
parser.add_argument("--lr-decay-strategy", default="warmcos", type=str, help="strategy for learning rate decaying.")
parser.add_argument("--warmup-epochs", default=10, type=int, help="numter of warmup epochs")
parser.add_argument("-p", "--print-freq", default=10, type=int, help="print frequency (default: 10)")

# others
parser.add_argument("--resume", default=None, type=str, metavar="PATH", help="path to latest checkpoint (default: None)")
parser.add_argument("--seed", default=None, type=int, help="seed for initializing training.")
parser.add_argument("--output-dir", default=".", type=str, help="output directory")

# distributed
parser.add_argument("--world-size", default=-1, type=int, help="number of nodes for distributed training")
parser.add_argument("--rank", default=-1, type=int, help="node rank for distributed training")
parser.add_argument("--dist-url", default="tcp://localhost:23456", type=str, help="url used to set up distributed training")
parser.add_argument("--dist-backend", default="nccl", type=str, help="distributed backend")
parser.add_argument("--gpu", default=None, type=int, help="GPU id to use.")
parser.add_argument("-md", "--multiprocessing-distributed", action="store_true",
                    help="Use multi-processing distributed training to launch "
                    "N processes per node, which has N GPUs. This is the "
                    "fastest way to use PyTorch for either single node or "
                    "multi node data parallel training")


def main():
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn(
            "You have chosen to seed training. "
            "This will turn on the CUDNN deterministic setting, "
            "which can slow down your training considerably! "
            "You may see unexpected behavior when restarting "
            "from checkpoints."
        )

    if args.gpu is not None:
        warnings.warn(
            "You have chosen a specific GPU. This will completely "
            "disable data parallelism."
        )

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    ngpus_per_node = torch.cuda.device_count()
    if args.multiprocessing_distributed:
        # Since we have ngpus_per_node processes per node, the total world_size
        # needs to be adjusted accordingly
        args.world_size = ngpus_per_node * args.world_size
        # Use torch.multiprocessing.spawn to launch distributed processes: the
        # main_worker process function
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        # Simply call main_worker function
        main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):
    args.gpu = gpu
    if args.seed is not None:
        # The released code seeds only in main(), but mp.spawn starts fresh interpreters, so the workers were
        # never seeded. Seed here (per process) so that runs with different --seed really differ / repeat.
        # Model init is identical on all ranks anyway (DDP broadcasts rank 0's weights).
        rank_offset = gpu if gpu is not None else 0
        random.seed(args.seed + rank_offset)
        torch.manual_seed(args.seed + rank_offset)

    # suppress printing if not master
    if args.multiprocessing_distributed and args.gpu != 0:
        def print_pass(*args):
            pass

        builtins.print = print_pass

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    if args.distributed:
        if args.multiprocessing_distributed:
            # For multiprocessing distributed training, rank needs to be the
            # global rank among all the processes
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(
            backend=args.dist_backend,
            init_method=args.dist_url,
            world_size=args.world_size,
            rank=args.rank,
        )

    if args.rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        logger = setup_logger(args.output_dir, args.gpu, filename="train_log.txt")
    else:
        logger = None
    synchronize()

    # data
    traindir = os.path.join(args.data, "train")
    train_dataset = datasets.ImageFolder(traindir, pcd.AsymmetricTransform(*pcd.byol_transform()))
    if args.subset_frac < 1.0:
        g = torch.Generator().manual_seed(0)  # same subset on every rank / restart
        n_keep = max(1, int(len(train_dataset) * args.subset_frac))
        train_dataset = torch.utils.data.Subset(train_dataset, torch.randperm(len(train_dataset), generator=g)[:n_keep].tolist())
    if args.seed is None:
        cudnn.benchmark = True  # faster convs (fixed input sizes); seeded runs keep cudnn.deterministic instead

    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    else:
        train_sampler = None

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        num_workers=args.workers,
        pin_memory=True,
        sampler=train_sampler,
        drop_last=True,
        persistent_workers=args.workers > 0,  # don't respawn the workers every epoch
        prefetch_factor=4 if args.workers > 0 else None,
    )

    if args.rank == 0:
        logger.info(f"Data is ready.")

    # model
    # Sequential(backbone, projection head, [MHSA], [cross-attention]); see pcd/model_builder.py
    args.model_cfg = pcd.cfg_from_args(args)
    student, teacher, output_dim = pcd.build_student_and_teacher(args.model_cfg, args.teacher_ckpt)
    model = pcd.PCD(student, teacher, output_dim, args.queue_size, args.temperature, pair_mode=args.pair_mode,
                    queue_mode=args.queue_mode, queue_pixels=args.queue_pixels, intra_neg=args.intra_neg,
                    intra_radius=args.intra_radius, fn_threshold=args.fn_threshold, fn_scope=args.fn_scope,
                    soft_pos=args.soft_pos, soft_temp=args.soft_temp,
                    region_weight=args.region_weight, region_k=args.region_k, region_iters=args.region_iters)

    if args.rank == 0:
        logger.info(model)
        logger.info(f"Model is ready.")

    if args.distributed:
        # For multiprocessing distributed, DistributedDataParallel constructor
        # should always set the single device scope, otherwise,
        # DistributedDataParallel will use all available devices.
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            model.cuda(args.gpu)
            # When using a single GPU per process and per
            # DistributedDataParallel, we need to divide the batch size
            # ourselves based on the total number of GPUs we have
            args.total_batch_size = args.batch_size * args.world_size // ngpus_per_node
            args.batch_size = int(args.batch_size / ngpus_per_node)
            args.workers = int((args.workers + ngpus_per_node - 1) / ngpus_per_node)
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[args.gpu]
            )
        else:
            model.cuda()
            # DistributedDataParallel will divide and allocate batch_size to all
            # available GPUs if device_ids are not set
            model = torch.nn.parallel.DistributedDataParallel(model)
    elif args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
        # comment out the following line for debugging
        raise NotImplementedError("Only DistributedDataParallel is supported.")
    else:
        # AllGather implementation (batch shuffle, queue update, etc.) in
        # this code only supports DistributedDataParallel.
        raise NotImplementedError("Only DistributedDataParallel is supported.")

    # mixed precision
    if args.amp and args.amp_dtype == "auto":
        args.amp_dtype = "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    args.autocast_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    args.scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.amp_dtype == "fp16")
    if args.rank == 0:
        logger.info(f"amp: {args.amp} ({args.amp_dtype if args.amp else 'fp32'})")

    # optimizer
    # linear scaling rule on the *global* batch (paper: lr x batch_size / 256). The released code used the
    # per-GPU batch with integer division, which gives lr = 0 whenever the per-GPU batch is < 256.
    total_batch_size = getattr(args, "total_batch_size", args.batch_size)
    args.base_lr = args.learning_rate * total_batch_size / 256
    optimizer_kwargs = {
        "lr": args.base_lr if "warm" not in args.lr_decay_strategy else 1e-6,
        "weight_decay": args.weight_decay,
        "momentum": args.momentum,
        "nesterov": args.nesterov,
    }
    student_model = model.student if not args.multiprocessing_distributed else model.module.student
    optimizer = pcd.build_optimizer(student_model, args.optimizer, **optimizer_kwargs)
    if args.rank == 0:
        logger.info(f"Optimizer is ready.")

    # resume
    if args.resume is not None:
        if os.path.isfile(args.resume):
            if args.rank == 0:
                logger.info(f"=> loading checkpoint '{args.resume}'")
            if args.gpu is None:
                checkpoint = torch.load(args.resume, weights_only=False)
            else:
                # Map model to be loaded to specified single gpu.
                loc = f"cuda:{args.gpu}"
                checkpoint = torch.load(args.resume, map_location=loc, weights_only=False)
            args.start_epoch = checkpoint["epoch"]
            model.load_state_dict(checkpoint["state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            if "scaler" in checkpoint:
                args.scaler.load_state_dict(checkpoint["scaler"])
            if args.rank == 0:
                logger.info(f"=> loaded checkpoint '{args.resume}' (epoch {checkpoint['epoch']})")
        else:
            if args.rank == 0:
                logger.info(f"=> no checkpoint found at '{args.resume}'")

    # training
    args.mtr_dt = None  # dict for storing AvgMeter
    if args.rank == 0:
        logger.info(f"Start training.")
    run_start = time.time()
    for epoch in range(args.start_epoch, args.total_epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)

        # train for one epoch
        epoch_start = time.time()
        train(args, train_loader, model, optimizer, epoch, logger)
        epoch_time = time.time() - epoch_start

        # save
        if not args.multiprocessing_distributed or (
            args.multiprocessing_distributed and args.rank % ngpus_per_node == 0
        ):
            save_checkpoint(
                {
                    "epoch": epoch + 1,
                    "state_dict": model.state_dict(),
                    "cfg": args.model_cfg,
                    "optimizer": optimizer.state_dict(),
                    "scaler": args.scaler.state_dict(),
                },
                is_best=False,
                filename=os.path.join(args.output_dir, "checkpoint_last.pth.tar"),
            )
            if (epoch + 1) % args.save_freq == 0 or epoch + 1 == args.total_epochs:
                save_checkpoint(
                    {"epoch": epoch + 1, "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "cfg": args.model_cfg},
                    is_best=False,
                    filename=os.path.join(args.output_dir, "checkpoint_{:04d}.pth.tar".format(epoch)),
                )
        if args.time_limit_hours is not None and epoch + 1 < args.total_epochs:
            # rank 0 decides and broadcasts, so all ranks stop at the same epoch (no DDP deadlock)
            stop = torch.tensor(float((time.time() - run_start + 1.1 * epoch_time) / 3600 > args.time_limit_hours),
                                device=f"cuda:{args.gpu}")
            if args.distributed:
                dist.broadcast(stop, src=0)
            if stop.item() > 0:
                if args.rank == 0:
                    logger.info(f"Time limit reached after epoch {epoch + 1}; resume from checkpoint_last.pth.tar.")
                break
    else:
        if args.rank == 0:
            open(os.path.join(args.output_dir, "DONE"), "w").write(f"{args.total_epochs}\n")
            logger.info(f"Training is done.")


def train(args, train_loader, model, optimizer, epoch, logger):
    lr_decay_kwargs = {
        "lr": args.base_lr,
        "total_epochs": args.total_epochs,
        "warmup_epochs": args.warmup_epochs,
    }

    if args.mtr_dt is None:
        args.mtr_dt = {
            "batch_time_mtr": AvgMeter(),
            "data_time_mtr": AvgMeter(),
            "loss_mtr": AvgMeter(),
            "top1_mtr": AvgMeter(),
            "top5_mtr": AvgMeter(),
        }

    # switch to train mode
    model.train()

    end = time.time()
    for i, (images, _) in enumerate(train_loader):  # ImageFolder yields ([view1, view2], label)
        # measure data loading time
        args.mtr_dt["data_time_mtr"].update(time.time() - end)

        if args.gpu is not None:
            images[0] = images[0].cuda(args.gpu, non_blocking=True)
            images[1] = images[1].cuda(args.gpu, non_blocking=True)

        # per-iteration warmup/cosine (the released code stepped it per epoch, so lr = 0 for all of epoch 0)
        adjust_learning_rate(optimizer, epoch + i / len(train_loader), scheduler="warmcos", **lr_decay_kwargs)

        # compute output
        with torch.autocast("cuda", dtype=args.autocast_dtype, enabled=args.amp):
            output_dict = model(*images)

        # compute gradient and do SGD step (GradScaler is a no-op unless fp16)
        optimizer.zero_grad()
        args.scaler.scale(output_dict["loss"]).backward()
        args.scaler.step(optimizer)
        args.scaler.update()

        # reduce if necessary
        if args.multiprocessing_distributed:
            for k in output_dict.keys():
                output_dict[k] = reduce_tensor_mean(output_dict[k].detach().float())
                args.mtr_dt.setdefault(f"{k}_mtr", AvgMeter()).update(output_dict[k], images[0].shape[0])

        # measure elapsed time
        args.mtr_dt["batch_time_mtr"].update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0 and args.rank == 0:
            eta_time = cal_eta_time(args.mtr_dt["batch_time_mtr"],
                                    (args.total_epochs - epoch - 1) * len(train_loader) + len(train_loader) - i - 1)
            print_line = f"epoch: [{epoch + 1}/{args.total_epochs}], iter: [{i+1}/{len(train_loader)}], " \
                         f"eta: {eta_time}, loss: {args.mtr_dt['loss_mtr'].avg:.2f} ({args.mtr_dt['loss_mtr'].val:.2f})"
            if "top1" in args.mtr_dt:
                print_line += f", top1: {args.mtr_dt['top1_mtr'].avg:.2f} ({args.mtr_dt['top1_mtr'].val:.2f})" \
                              f", top5: {args.mtr_dt['top5_mtr'].avg:.2f} ({args.mtr_dt['top5_mtr'].val:.2f})"
            for k, m in args.mtr_dt.items():  # any extra scalars returned by the model (e.g. PCD-DN stats)
                name = k[:-4]
                if name not in ("batch_time", "data_time", "loss", "top1", "top5"):
                    print_line += f", {name}: {m.avg:.4f}"
            print_line += f", lr: {optimizer.param_groups[0]['lr']:.4f}"
            logger.info(print_line)


if __name__ == "__main__":
    main()
