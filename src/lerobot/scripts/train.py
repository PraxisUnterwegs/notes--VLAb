#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
import time
from contextlib import nullcontext
from functools import partial
from pprint import pformat
from typing import Any

import torch
from termcolor import colored
from torch.amp import GradScaler
from torch.optim import Optimizer
import os
from datetime import timedelta


from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.datasets.utils import cycle
from lerobot.datasets.utils_must import multidataset_collate_fn
# from lerobot.envs.factory import make_env  # Removed - not needed for SmolVLA2 pretraining
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.utils import get_device_from_parameters
# from lerobot.scripts.eval import eval_policy  # Removed - not needed for SmolVLA2 pretraining
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    get_step_identifier,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.utils.utils import (
    format_big_number,
    get_safe_torch_device,
    has_method,
    init_logging,
)
from lerobot.utils.wandb_utils import WandBLogger
from lerobot.utils.trackio_utils import TrackIOLogger

def is_launched_with_accelerate() -> bool:  # 检测是否通过 Accelerate 启动（分布式训练）
    return "ACCELERATE_MIXED_PRECISION" in os.environ  # Accelerate 在启动时会根据配置文件（accelerate_config.yaml）设置一系列环境变量

def update_policy(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: Any,
    optimizer: Optimizer,
    grad_clip_norm: float,
    grad_scaler: GradScaler,
    lr_scheduler=None,
    use_amp: bool = False,
    lock=None,
    accelerator=None,
) -> tuple[MetricsTracker, dict]:  # 单次训练迭代：前向+反向+梯度裁剪+参数更新
    start_time = time.perf_counter()  # 记录开始时间
    device = get_device_from_parameters(policy)  # 从模型参数推断设备
    policy.train()  # 设置模型为训练模式（启用 Dropout / BatchNorm 训练统计）  # # 确保训练模式（启用 dropout/bn 等）
    
    grad_norm = 0.0  # Initialize grad_norm to avoid undefined variable，# 防御性初始化，避免后续引用未定义

    if accelerator:  # 核心分支：Accelerate vs 标准 PyTorch
        with accelerator.accumulate(policy):  # Accelerate 模式（分布式），accelerator.accumulate() 会自动处理梯度累积步数，无需手动控制。
            with torch.autocast(device_type=device.type) if use_amp else nullcontext():  # 梯度累积上下文
                loss, output_dict = policy.forward(batch)  
            accelerator.backward(loss)  # 封装了 scale + backward + unscale
            if accelerator.sync_gradients:  # 只在同步点裁剪（跨卡梯度聚合后）
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(),
                    grad_clip_norm,
                    error_if_nonfinite=False,
                )
            optimizer.step()
            optimizer.zero_grad()
    else:
        # Standard training loop without accelerate
        with torch.autocast(device_type=device.type) if use_amp else nullcontext():  # 标准 PyTorch（单卡）
            loss, output_dict = policy.forward(batch)  # 1. 前向计算 (统一)
        
        grad_scaler.scale(loss).backward()  # 1. 缩放损失 → 反向传播
        grad_scaler.unscale_(optimizer)  # 2. 反缩放梯度（为裁剪做准备）
        grad_norm = torch.nn.utils.clip_grad_norm_(  # 3. 梯度裁剪（数值稳定性）
            policy.parameters(),
            grad_clip_norm,
            error_if_nonfinite=False,
        )
        grad_scaler.step(optimizer)  # 4. 若梯度无 inf/NaN 则更新参数
        grad_scaler.update()  # 5. 更新缩放器状态（动态调整 loss scale）
        optimizer.zero_grad()

    # Step through pytorch scheduler at every batch instead of epoch，通用后处理（双路径共享）
    if lr_scheduler is not None:  # 学习率调度（按 step 更新，非 epoch）
        lr_scheduler.step()   

    if has_method(policy, "update"):  # 策略特定更新（如 EMA、目标网络同步等）
        if accelerator:
            accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()
        else:
            policy.update()
    # 指标记录（日志输出）
    train_metrics.loss = loss.item()  # 标量损失
    train_metrics.grad_norm = grad_norm.item()  # 梯度范数（监控训练稳定性）
    train_metrics.lr = optimizer.param_groups[0]["lr"]  # 当前学习率
    train_metrics.update_s = time.perf_counter() - start_time  # 迭代耗时
    return train_metrics, output_dict


@parser.wrap()  # 直接把解析参数的部分放装饰器了，这样train()函数接收参数前就不需要再进行参数解析配置了
def train(cfg: TrainPipelineConfig):  # 训练主入口：初始化环境、模型、优化器并执行离线训练循环
    cfg.validate()  # 校验配置参数合法性
    
    accelerator = None  # 初始化 accelerator 占位符（单卡时保持 None）
    
    if is_launched_with_accelerate():  # 若通过 Accelerate 启动，进入分布式初始化
        import accelerate

        # For example pi0 has unused params (last llm block)
        from accelerate import DistributedDataParallelKwargs
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        # accelerator = accelerate.Accelerator(step_scheduler_with_optimizer=False, kwargs_handlers=[ddp_kwargs])
        from accelerate import InitProcessGroupKwargs
        # Set NCCL timeout (default 30 minutes = 1800 seconds)
        nccl_timeout = getattr(cfg, 'nccl_timeout', 1800)  # 读取 NCCL 通信超时配置
        ddp_init_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=nccl_timeout))  # 设置进程组超时
        # Set gradient accumulation steps (default 1)
        gradient_accumulation_steps = getattr(cfg, 'gradient_accumulation_steps', 1)  # 读取梯度累积步数
        accelerator = accelerate.Accelerator(step_scheduler_with_optimizer=False, gradient_accumulation_steps=gradient_accumulation_steps, kwargs_handlers=[ddp_init_kwargs, ddp_kwargs])  # 实例化 Accelerator，关闭自动 scheduler step，支持梯度累积
        if accelerator is not None and not accelerator.is_main_process:  # 非主进程降低日志级别，避免重复输出
            # Disable duplicate logging on non-main processes
            logging.info(f"Setting logging level on non-main process {accelerator.process_index} to WARNING.")
            logging.getLogger().setLevel(logging.WARNING)

    logging.info(pformat(cfg.to_dict()))  # 打印完整配置到日志

    if accelerator and not accelerator.is_main_process:  # 非主进程关闭在线日志记录器
            # Disable logging on non-main processes.
            cfg.wandb.enable = False
            cfg.trackio.enable = False

    # Initialize loggers
    wandb_logger = None
    trackio_logger = None
    
    if cfg.wandb.enable and cfg.wandb.project:  # 初始化 WandB 日志器
        wandb_logger = WandBLogger(cfg)
    elif cfg.trackio.enable and cfg.trackio.project:  # 否则初始化 TrackIO 日志器
        trackio_logger = TrackIOLogger(cfg)
    else:
        logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    if cfg.seed is not None:  # 若指定种子，设置全局随机种子保证可复现
        set_seed(cfg.seed)

    # Check device is available
    device = get_safe_torch_device(cfg.policy.device, log=True)  # 获取并校验训练设备（cuda/cpu）
    torch.backends.cudnn.benchmark = True  # 启用 cudnn benchmark 加速固定尺寸输入
    torch.backends.cuda.matmul.allow_tf32 = True  # 允许 TF32 加速矩阵运算

    logging.info("Creating dataset")
    dataset = make_dataset(cfg)  # 根据配置构建训练用的数据集（工厂函数）（这是纯离线训练——make_dataset 加载的是预先录制的机器人演示数据（如 ALOHA 数据集），而非实时环境交互。）

    # Create environment used for evaluating checkpoints during training on simulation data.
    # On real-world data, no need to create an environment as evaluations are done outside train.py,
    # using the eval.py instead, with gym_dora environment and dora-rs.
    eval_env = None  # 初始化评估环境占位符（当前预训练阶段禁用）
    # Environment evaluation disabled for SmolVLA2 pretraining
    # if cfg.eval_freq > 0 and cfg.env is not None:
    #     logging.info("Creating env")
    #     eval_env = make_env(cfg.env, n_envs=cfg.eval.batch_size, use_async_envs=cfg.eval.use_async_envs)

    logging.info("Creating policy")
    policy = make_policy(
        cfg=cfg.policy,
        ds_meta=dataset.meta,
    )  # 实例化策略模型（网络结构），根据配置文件构建 SmolVLA 的模型架构

    logging.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)  # 构建优化器与学习率调度器
    grad_scaler = GradScaler(device.type, enabled=cfg.policy.use_amp)  # 初始化自动混合精度梯度缩放器

    step = 0  # 当前参数更新步数（forward + backward + optim）

    if cfg.resume:  # 是否从断点恢复训练
        step, optimizer, lr_scheduler = load_training_state(cfg.checkpoint_path, optimizer, lr_scheduler)  # 加载模型、优化器、调度器状态

    num_learnable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)  # 统计可训练参数量
    num_total_params = sum(p.numel() for p in policy.parameters())  # 统计总参数量

    logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")
    if cfg.env is not None:  # 若配置了环境，打印任务名
        logging.info(f"{cfg.env.task=}")
    logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
    logging.info(f"{dataset.num_frames=} ({format_big_number(dataset.num_frames)})")
    logging.info(f"{dataset.num_episodes=}")
    logging.info(f"{num_learnable_params=} ({format_big_number(num_learnable_params)})")
    logging.info(f"{num_total_params=} ({format_big_number(num_total_params)})")

    # create dataloader for offline training  # 1. 创建采样器（可选）
    if hasattr(cfg.policy, "drop_n_last_frames"):  # 若策略需要丢弃 episode 末尾帧，使用 EpisodeAwareSampler
        shuffle = False
        sampler = EpisodeAwareSampler(
            dataset.episode_data_index,
            drop_n_last_frames=cfg.policy.drop_n_last_frames,
            shuffle=True,
        )  # 构建感知 episode 边界的数据采样器
    else:
        shuffle = True  # 普通随机打乱
        sampler = None  # 不使用自定义 sampler
    # 2. 定义批处理函数
    keys_to_max_dim = getattr(dataset.meta, "keys_to_max_dim", {})  # 读取多数据集对齐所需的最大维度
    keys_to_max_dim = {
    "action": (32,),
    "observation.state": (32,),
    "observation.images.image": (3, 1080, 1920),
    "observation.images.image2": (3, 1080, 1920),
}
    collate_fn = partial(multidataset_collate_fn, keys_to_max_dim=keys_to_max_dim)  # 构建支持多数据集维度对齐的 collate 函数
    dataloader = torch.utils.data.DataLoader(  # 3. 实例化 DataLoader
        dataset,
        collate_fn=collate_fn,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        pin_memory=device.type != "cpu",
        drop_last=False,
    )  # 创建训练数据加载器（核心：批量组装 + 多进程加速）
    if accelerator:  # 分布式训练下，用 accelerator 包装模型、优化器、数据加载器
        policy, optimizer, dataloader, lr_scheduler = accelerator.prepare(
            policy, optimizer, dataloader, lr_scheduler
        )  # 自动处理 DDP 包装、设备迁移、分布式 sampler
    dl_iter = cycle(dataloader)  # 将 DataLoader 转为无限循环迭代器，无需关心 epoch 边界  # 4. 包装为无限迭代器

    policy.train()

    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),  # 损失滑动平均
        "grad_norm": AverageMeter("grdn", ":.3f"),  # 梯度范数滑动平均（监控稳定性）
        "lr": AverageMeter("lr", ":0.1e"),  # 学习率滑动平均
        "update_s": AverageMeter("updt_s", ":.3f"),  # 单次参数更新耗时
        "dataloading_s": AverageMeter("data_s", ":.3f"),  # 数据加载耗时
    }

    train_tracker = MetricsTracker(
        cfg.batch_size, dataset.num_frames, dataset.num_episodes, train_metrics, initial_step=step
    )  # 初始化训练指标追踪器，用于格式化输出和在线日志

    logging.info("Start offline training on a fixed dataset")  # 标记离线训练开始
    for _ in range(step, cfg.steps):  # 主训练循环：从恢复步数到总步数
        start_time = time.perf_counter()  # 记录本步数据加载开始时间
        batch = next(dl_iter)  # 从无限迭代器取下一个 batch
        train_tracker.dataloading_s = time.perf_counter() - start_time  # 记录数据加载耗时

        for key in batch:  # 遍历 batch 中每个字段
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device, non_blocking=True)  # 异步将张量搬到训练设备

        train_tracker, output_dict = update_policy(
            train_tracker,
            policy,
            batch,
            optimizer,
            cfg.optimizer.grad_clip_norm,
            grad_scaler=grad_scaler,
            lr_scheduler=lr_scheduler,
            use_amp=cfg.policy.use_amp,
            accelerator=accelerator,
        )  # 执行一次完整的训练迭代：前向 → 反向 → 梯度裁剪 → 参数更新

        # Note: eval and checkpoint happens *after* the `step`th training update has completed, so we
        # increment `step` here.
        step += 1  # 完成一次参数更新，步数加一
        train_tracker.step()  # 通知指标追踪器进入下一步
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0  # 判断本步是否需要打印日志
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps  # 判断本步是否需要保存 checkpoint
        is_eval_step = cfg.eval_freq > 0 and step % cfg.eval_freq == 0  # 判断本步是否触发评估（当前已禁用）

        if is_log_step:  # 若到日志步，输出当前训练指标
            logging.info(train_tracker)  # 打印格式化后的指标到终端
            # Log metrics to enabled logger
            if wandb_logger:  # 若启用 WandB
                wandb_log_dict = train_tracker.to_dict()  # 序列化指标
                if output_dict:
                    wandb_log_dict.update(output_dict)  # 合并策略额外输出（如 aux_loss）
                wandb_logger.log_dict(wandb_log_dict, step)  # 上传指标到 WandB
            elif trackio_logger:  # 若启用 TrackIO
                trackio_log_dict = train_tracker.to_dict()  # 序列化指标
                if output_dict:
                    trackio_log_dict.update(output_dict)  # 合并额外输出
                trackio_logger.log_dict(trackio_log_dict, step)  # 上传指标到 TrackIO
            train_tracker.reset_averages()  # 重置滑动平均，开始下一轮统计

        if cfg.save_checkpoint and is_saving_step:  # 若允许保存且到保存步
            logging.info(f"Checkpoint policy after step {step}")  # 打印保存提示
            checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)  # 生成本 step 的 checkpoint 目录
            # Unwrap policy from accelerate if needed
            unwrapped_policy = accelerator.unwrap_model(policy) if accelerator else policy  # 解包 DDP 模型，获取原始 policy
            save_checkpoint(checkpoint_dir, step, cfg, unwrapped_policy, optimizer, lr_scheduler)  # 保存模型权重、配置、优化器状态
            update_last_checkpoint(checkpoint_dir)  # 更新最新 checkpoint 符号链接
            # Log checkpoint to enabled logger
            if wandb_logger:  # 向 WandB 记录保存的模型路径
                wandb_logger.log_policy(checkpoint_dir)  # 上传/记录 checkpoint 路径
            elif trackio_logger:  # 向 TrackIO 记录保存的模型路径
                trackio_logger.log_policy(checkpoint_dir)  # 上传/记录 checkpoint 路径

        # Environment evaluation disabled for SmolVLA2 pretraining
        # if cfg.env and is_eval_step:
        #     step_id = get_step_identifier(step, cfg.steps)
        #     logging.info(f"Eval policy at step {step}")
        #     with (
        #         torch.no_grad(),
        #         torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext(),
        #     ):
        #         # Unwrap policy from accelerate if needed for evaluation
        #         unwrapped_policy = accelerator.unwrap_model(policy) if accelerator else policy
        #         eval_info = eval_policy(
        #             eval_env,
        #             unwrapped_policy,
        #             cfg.eval.n_episodes,
        #             videos_dir=cfg.output_dir / "eval" / f"videos_step_{step_id}",
        #             max_episodes_rendered=4,
        #             start_seed=cfg.seed,
        #         )

        #         )

        #         eval_metrics = {
        #             "avg_sum_reward": AverageMeter("∑rwrd", ":.3f"),
        #             "pc_success": AverageMeter("success", ":.1f"),
        #             "eval_s": AverageMeter("eval_s", ":.3f"),
        #         }
        #         eval_tracker = MetricsTracker(
        #             cfg.batch_size, dataset.num_frames, dataset.num_episodes, eval_metrics, initial_step=step
        #         )
        #         eval_tracker.eval_s = eval_info["aggregated"].pop("eval_s")
        #         eval_tracker.avg_sum_reward = eval_info["aggregated"].pop("avg_sum_reward")
        #         eval_tracker.pc_success = eval_info["aggregated"].pop("pc_success")
        #         logging.info(eval_tracker)
        #         if wandb_logger:
        #             wandb_log_dict = {**eval_tracker.to_dict(), **eval_info}
        #             wandb_logger.log_dict(wandb_log_dict, step, mode="eval")
        #             wandb_logger.log_video(eval_info["video_paths"][0], step, mode="eval")

    # Environment evaluation disabled for SmolVLA2 pretraining
    # if eval_env:
    #     eval_env.close()
    logging.info("End of training")  # 标记训练结束

    if cfg.policy.push_to_hub:  # 若配置推送到 Hugging Face Hub
        # Unwrap policy from accelerate if needed
        unwrapped_policy = accelerator.unwrap_model(policy) if accelerator else policy  # 解包模型准备上传
        unwrapped_policy.push_model_to_hub(cfg)  # 推送模型权重与配置到 HF Hub


if __name__ == "__main__":
    init_logging()  # 初始化日志格式与级别
    train()  # 启动训练主函数
