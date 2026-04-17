#!/usr/bin/env python

# Copyright 2025 HuggingFace Inc. team. All rights reserved.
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

"""
SmolVLA:

[Paper](https://huggingface.co/papers/2506.01844)

Designed by Hugging Face.

Install smolvla extra dependencies:
```bash
pip install -e ".[smolvla]"
```

Example of finetuning the smolvla pretrained model (`smolvla_base`):
```bash
python lerobot/scripts/train.py \
--policy.path=lerobot/smolvla_base \
--dataset.repo_id=danaaubakirova/svla_so100_task1_v3 \
--batch_size=64 \
--steps=200000
```

Example of finetuning a smolVLA. SmolVLA is composed of a pretrained VLM,
and an action expert.
```bash
python lerobot/scripts/train.py \
--policy.type=smolvla \
--dataset.repo_id=danaaubakirova/svla_so100_task1_v3 \
--batch_size=64 \
--steps=200000
```

Example of using the smolvla pretrained model outside LeRobot training framework:
```python
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
```

"""

import math
import os
import random
import re
from collections import deque

import safetensors
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from transformers import AutoProcessor

from lerobot.constants import ACTION, OBS_STATE
from lerobot.configs.datasets import IMAGES_ORDER
from lerobot.policies.normalize import (
    Normalize,
    Unnormalize,
)
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.smolvla2.smolvlm_with_expert2 import SmolVLMWithExpertModel
from lerobot.policies.smolvla2.configuration_smolvla2 import SmolVLA2Config
from lerobot.policies.utils import (
    populate_queues,
)
from lerobot.utils.utils import get_safe_dtype

# Matches ".soNNN", optionally followed by "-something", up to the "_buffer_" marker
_VARIANT_RE = re.compile(r"\.so\d+(?:-[\w]+)?_buffer_")


def canonicalise(k: str) -> str:  # 标准化key
    """
    Remove dataset-variant markers like '.so100-blue_' or '.so100_' from a
    normalisation-buffer key.
    """
    return _VARIANT_RE.sub(".buffer_", k)


def standardise_state_dict(
    checkpoint: dict[str, torch.Tensor], ref_keys: set[str], *, verbose: bool = True
) -> tuple[dict[str, torch.Tensor], list[str]]:  # 校正state_dict keys
    """
    • Re-keys `checkpoint ` so that every entry matches the *reference* key set.
    • If several variant keys collapse to the same canonical name we keep the
      first one and log the collision.
    • Returns the new dict + a list of entries that could not be matched.
    """
    out, collisions, unmatched = {}, {}, []

    for k, v in checkpoint.items():
        canon = canonicalise(k)
        if canon in ref_keys:
            if canon in out:  # duplicate after collapsing
                collisions.setdefault(canon, []).append(k)
            else:
                out[canon] = v
        else:
            unmatched.append(k)

    if verbose:
        for canon, variants in collisions.items():
            print(f"[standardise_state_dict] '{canon}'  ←  {variants}")
        if unmatched:
            print(f"[standardise_state_dict] kept {len(unmatched)} unmatched keys")

    out.update({k: checkpoint[k] for k in unmatched})
    return out, unmatched


def rename_checkpoint_keys(checkpoint: dict, rename_str: str):  # 重命名checkpoint keys
    """
    Renames keys in a checkpoint dictionary based on the given rename string.

    Args:
        checkpoint (dict): The checkpoint dictionary.
        rename_str (str): A string specifying key mappings in the format "old1//new1,old2//new2".

    Returns:
        dict: The modified checkpoint with renamed keys.
    """

    rename_dict = dict(pair.split("//") for pair in rename_str.split(","))

    new_checkpoint = {}
    for k, v in checkpoint.items():
        for old_key, new_key in rename_dict.items():
            if old_key in k:
                k = k.replace(old_key, new_key)
        new_checkpoint[k] = v
    return new_checkpoint


def load_smolvla(
    model: torch.nn.Module,
    filename: str | os.PathLike,
    *,
    device: str = "cpu",
    checkpoint_keys_mapping: str = "",
) -> torch.nn.Module:  # 加载smolvla权重（加载 checkpoint）
    state_dict = safetensors.torch.load_file(filename, device=device)

    # Optional user-supplied renames (e.g. "model._orig_mod.//model.")
    if checkpoint_keys_mapping and "//" in checkpoint_keys_mapping:
        state_dict = rename_checkpoint_keys(state_dict, checkpoint_keys_mapping)

    state_dict, _ = standardise_state_dict(state_dict, set(model.state_dict().keys()))

    # HACK(aliberts): to not overwrite normalization parameters as they should come from the dataset
    norm_keys = ("normalize_inputs", "normalize_targets", "unnormalize_outputs")
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith(norm_keys)}

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if not all(key.startswith(norm_keys) for key in missing) or unexpected:
        raise RuntimeError(
            "SmolVLA %d missing / %d unexpected keys",
            len(missing),
            len(unexpected),
        )

    return model


def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:  # 计算时序pos emb（ = 给"时间"加上位置编码，这是 flow matching 需要的，用于表面去噪的进度）
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    pos_emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    return pos_emb


def sample_beta(alpha, beta, bsize, device):  # 采样Beta分布
    gamma1 = torch.empty((bsize,), device=device).uniform_(0, 1).pow(1 / alpha)
    gamma2 = torch.empty((bsize,), device=device).uniform_(0, 1).pow(1 / beta)
    return gamma1 / (gamma1 + gamma2)  # 生成 Beta 分布 的随机数，用于扩散模型的时间步采样（让某些时间步被采样得更多）。


def make_att_2d_masks(pad_masks, att_masks):  # 生成2D注意力mask
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)  # # (B, N, N)；B = batch size（批次大小），N = sequence length（序列长度）
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]  # 核心逻辑：cumsum[i] <= cumsum[j] 表示 i 和 j 在同一个"可见区块"，下三角矩阵为 True（可见）（因果注意力 或 自回归注意力）
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]  # 屏蔽掉 padding 位置，padding 是凑数的 tokens，它们存在是为了让输入长度满足要求，它们不应该被任何 token 看到
    att_2d_masks = att_2d_masks & pad_2d_masks  # 当前 token 的前面可见 且 非 padding 的可见，同时满足二者才可见，别的都不可见
    return att_2d_masks


def resize_with_pad(img, width, height, pad_value=-1):  # 对输入图像预处理：缩放+pad，以确保所有输入图像进入 NN 的时候都是固定的分辨率
    if img.ndim != 4:
        raise ValueError(f"(b,c,h,w) expected, but {img.shape}")

    cur_height, cur_width = img.shape[2:]

    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_img = F.interpolate(
        img, size=(resized_height, resized_width), mode="bilinear", align_corners=False
    )

    pad_height = max(0, int(height - resized_height))
    pad_width = max(0, int(width - resized_width))

    # pad on left and top of image
    padded_img = F.pad(resized_img, (pad_width, 0, pad_height, 0), value=pad_value)
    return padded_img


def pad_vector(vector, new_dim):  # pad向量：在特征维度（最后一维）上补零填充，把向量/张量扩展到固定维度
    """Can be (batch_size x sequence_length x features_dimension)
    or (batch_size x features_dimension)
    """
    if vector.shape[-1] == new_dim:
        return vector
    shape = list(vector.shape)
    current_dim = shape[-1]
    shape[-1] = new_dim
    new_vector = torch.zeros(*shape, dtype=vector.dtype, device=vector.device)
    new_vector[..., :current_dim] = vector
    return new_vector


def normalize(x, min_val, max_val):  # 归一化（min-max 归一化），用于关节状态（关节值）
    return (x - min_val) / (max_val - min_val)


def unnormalize(x, min_val, max_val):  # 反归一化（min-max 反归一化），用于关节状态（关节值）
    return x * (max_val - min_val) + min_val


def safe_arcsin(value):  # 反正弦函数 arsin 限幅，防止输入超出 arcsin 的定义域导致 NaN
    # This ensures that the input stays within
    # [−1,1] to avoid invalid values for arcsin
    return torch.arcsin(torch.clamp(value, -1.0, 1.0))


def aloha_gripper_to_angular(value):  # Aloha gripper变换：把 Aloha 的"推杆伸了多长"转成 SmolVLA 预训练用的"爪子张开多大角度"，通过连杆几何公式计算。
    # Aloha transforms the gripper positions into a linear space. The following code
    # reverses this transformation to be consistent with smolvla which is pretrained in
    # angular space.
    #
    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_POSITION_OPEN, PUPPET_GRIPPER_POSITION_CLOSED
    value = unnormalize(value, min_val=0.01844, max_val=0.05800)

    # This is the inverse of the angular to linear transformation inside the Interbotix code.
    def linear_to_radian(linear_position, arm_length, horn_radius):
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return safe_arcsin(value)

    # The constants are taken from the Interbotix code.
    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)

    # Normalize to [0, 1].
    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    return normalize(value, min_val=0.4, max_val=1.5)


def aloha_gripper_from_angular(value):  # Aloha gripper变换，把 SmolVLA 预训练用的"爪子张开多大角度"转成 Aloha 的"推杆伸了多长"，通过连杆几何公式计算。
    # Convert from the gripper position used by smolvla to the gripper position that is used by Aloha.
    # Note that the units are still angular but the range is different.

    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    value = unnormalize(value, min_val=0.4, max_val=1.5)

    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_JOINT_OPEN, PUPPET_GRIPPER_JOINT_CLOSE
    return normalize(value, min_val=-0.6213, max_val=1.4910)


def aloha_gripper_from_angular_inv(value):  # Aloha gripper逆变换，把编码再转回 SmolVLA 的 关节值 空间
    # Directly inverts the gripper_from_angular function.
    value = unnormalize(value, min_val=-0.6213, max_val=1.4910)
    return normalize(value, min_val=0.4, max_val=1.5)


class SmolVLA2Policy(PreTrainedPolicy):  # SmolVLA2Policy = SmolVLA 模型的完整策略封装类，负责训练、推理和机器人控制的全流程。
    """Wrapper class around VLAFlowMatching model to train and run inference within LeRobot."""

    config_class = SmolVLA2Config
    name = "smolvla2"

    def __init__(
        self,
        config: SmolVLA2Config,
        dataset_stats: dict[str, dict[str, Tensor]] | None = None,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                    the configuration class is used.
            dataset_stats: Dataset statistics to be used for normalization. If not passed here, it is expected
                that they will be passed with a call to `load_state_dict` before the policy is used.
        """

        super().__init__(config)
        config.validate_features()
        self.config = config
        self.normalize_inputs = Normalize(config.input_features, config.normalization_mapping, dataset_stats)
        self.normalize_targets = Normalize(
            config.output_features, config.normalization_mapping, dataset_stats
        )
        self.unnormalize_outputs = Unnormalize(
            config.output_features, config.normalization_mapping, dataset_stats
        )

        self.language_tokenizer = AutoProcessor.from_pretrained(self.config.vlm_model_name).tokenizer
        self.model = VLAFlowMatching(config)
        
        # Set up image processing attributes
        self.include_past_images = self.config.n_obs_steps > 1 and "image" in self.config.past_obs_keys.split(",")
        self.num_past_images = self.config.n_obs_steps if self.include_past_images else 1
        
        self.reset()

    def reset(self):  # 重置队列：每次环境重置（新回合/新 episode）时，清空动作队列和历史观测队列，从头开始。
        """This should be called whenever the environment is reset."""
        self._queues = {
            ACTION: deque(maxlen=self.config.n_action_steps),
        }
        if self.config.n_obs_steps > 1:
            for k in self.config.input_features:
                if any([past_obs_key in k for past_obs_key in self.config.past_obs_keys.split(",")]):
                    self._queues[k] = deque(maxlen=self.config.n_obs_steps)

    # HACK(aliberts, danaaubakirova): we overwrite this classmethod here to fix smolVLA-specific issues
    @classmethod
    def _load_as_safetensor(
        cls,
        model: "SmolVLA2Policy",
        model_file: str,
        map_location: str,
        strict: bool,
    ):  # 类方法加载 Safetensors 权重，处理 PyTorch 编译后的模型命名问题
        safetensors.torch.load_model(model, model_file, strict=strict, device=map_location)  # 1. 标准加载（可能失败，因为 key 名带 _orig_mod）
        return load_smolvla(  # 2. 用 load_smolvla 修复命名（去掉 torch.compile 产生的 _orig_mod 标记）
            model,
            model_file,
            device=map_location,
            checkpoint_keys_mapping="model._orig_mod.//model.",
        )

    def get_optim_params(self) -> dict:  # 返回所有需要优化的参数（全部参数），给优化器用
        return self.parameters()  # 全部神经网络参数

    def _get_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:  # 生成完整动作块（action chunk）的模块函数（解耦子模块）
        for k in batch:
            if k in self._queues:
                batch[k] = torch.stack(list(self._queues[k]), dim=1)  # 把队列里的历史观测堆叠成张量

        images, img_masks = self.prepare_images(batch)  # 图像预处理（缩放、归一化、padding）
        state = self.prepare_state(batch)  # 状态（机器人 intern 关节值）提取并 padding
        lang_tokens, lang_masks = self.prepare_language(batch)  # 文本tokenize

        actions = self.model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise)  # Flow Matching推理，生成动作

        # Unpad actions
        original_action_dim = self.config.action_feature.shape[0]
        actions = actions[:, :, :original_action_dim]  # 截断padding维度，只保留真实动作

        actions = self.unnormalize_outputs({ACTION: actions})[ACTION]  # [0,1] → 真实物理值

        if self.config.adapt_to_pi_aloha:
            actions = self._pi_aloha_encode_actions(actions)  # 转Aloha编码（若启用）

        return actions  # 训练/评估时一次生成整个动作块	，(B, n_action_steps, action_dim)

    def merge_peft_model_weights(self) -> None:  # 推理前把 LoRA 权重合并回原模型（如果使用了 LoRA 微调）
        if "lora" in self.config.peft_method:
            self.model.vlm_with_expert.merge_lora_weights()

    def predict_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:  # 预测动作块的完整推理接口（带队列管理）
        self.eval()  # 1. 切换到推理模式（Dropout关闭，BN固定）

        batch = self._prepare_batch(batch)  # 2. 批次预处理（如转设备、格式检查）
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])  # 3. 填充历史观测队列，但不填充动作（还没生成）

        actions = self._get_action_chunk(batch, noise)  # 4. 调用 action chunks 生成逻辑（解耦模块函数）
        return actions  # 5. 返回完整动作块 (B, n_action_steps, action_dim)

    @torch.no_grad  # 禁用梯度计算，节省显存，加速推理。
    def select_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:  # 无梯度、无队列的单步实时推理接口，直接生成完整动作块，适合真机控制的单次调用。
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """
        self.eval()  # 推理模式

        if self.config.adapt_to_pi_aloha:  # 1. Aloha 状态解码（若启用）
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])

        batch = self.normalize_inputs(batch)  # 2. 输入归一化

        images, img_masks = self.prepare_images(batch)  # 3. 预处理多模态输入
        state = self.prepare_state(batch)
        lang_tokens, lang_masks = self.prepare_language(batch)

        actions = self.model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise)  # 4. Flow Matching 生成动作
        # Unpad actions
        original_action_dim = self.config.action_feature.shape[0]
        actions = actions[:, :, :original_action_dim]  # 5. 截断

        actions = self.unnormalize_outputs({"action": actions, "robot_type": batch["robot_type"]})["action"]  # 6. 反归一化到物理值

        if self.config.adapt_to_pi_aloha:  # 7. Aloha 动作编码（若启用）
            actions = self._pi_aloha_encode_actions(actions)

        return actions  # (B, n_action_steps, action_dim)，返回整个动作块 (B, n_action_steps, D)

    @torch.no_grad
    def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:  # 实时控制接口：维护动作队列，逐帧执行，队空时自动生成新动作块。和select_action_chunk()区别在于返回对象不同。
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """
        self.eval()

        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])  # Aloha 状态解码

        batch = self.normalize_inputs(batch)

        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])  # 填充历史观测队列
        # Action queue logic for n_action_steps > 1. When the action_queue is depleted, populate it by
        # querying the policy.
        if len(self._queues[ACTION]) == 0:  # 关键：判断动作队列是否空了
            for k in batch:
                if k in self._queues:
                    batch[k] = torch.stack(list(self._queues[k]), dim=1)  # 历史观测堆叠
            images, img_masks = self.prepare_images(batch)
            state = self.prepare_state(batch)
            lang_tokens, lang_masks = self.prepare_language(batch)

            actions = self.model.sample_actions(
                images, img_masks, lang_tokens, lang_masks, state, noise=noise
            )  # 生成新动作块
            if self.config.predict_relative_actions and actions.ndim == 3:  # 相对动作后处理：如果模型输出的是相对动作，则需要把它们转换回绝对动作。相对动作的计算方式有几种，取决于配置。
                # If the model predicts relative actions, we need to unpad the actions
                # and then convert them to absolute actions.
                if self.config.relative_actions_mode == "first":
                    actions = torch.cat((actions[:, :1], actions[:, 1:] + actions[:, :1]), dim=1)
                elif self.config.relative_actions_mode == "state":
                    actions = actions + state.unsqueeze(1)
                else:
                    actions = torch.cat((actions[:, :1], actions[:, 1:] + actions[:, :-1]), dim=1)
            # Unpad actions

            original_action_dim = self.config.action_feature.shape[0]
            actions = actions[:, :, :original_action_dim]

            actions = self.unnormalize_outputs({"action": actions})["action"]

            if self.config.adapt_to_pi_aloha:
                actions = self._pi_aloha_encode_actions(actions)  # (batch_size, n_action_steps, D) ， 比如 (1, 10, 14)

            # `self.model.forward` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
            # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
            self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])  # (B, T, D) → (T, B, D) 适配队列，并且只保留 n_action_steps 步（如果模型输出了更多步的话），填入动作队列_queue，供后续逐帧执行。 # extend 会迭代这个张量的第0维（最外层）
        return self._queues[ACTION].popleft()  # 返回单个动作 (D,)，（单个动作执行）

    def forward(self, batch: dict[str, Tensor], noise=None, time=None) -> dict[str, Tensor]:  # 训练时计算prefix→loss
        """Do a full training forward pass to compute the loss"""
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])
        batch = self.normalize_inputs(batch)
        batch = self.normalize_targets(batch)
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens, lang_masks = self.prepare_language(batch)
        actions = self.prepare_action(batch, state=state)
        actions_is_pad = batch.get("actions_id_pad")
        loss_dict = {}
        losses = self.model.forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)
        loss_dict["losses_after_forward"] = losses.clone()

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.clone()

        # Remove padding
        losses = losses[:, :, : self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.clone()

        # For backward pass
        loss = losses.mean()
        # For backward pass
        loss_dict["loss"] = loss.item()
        return loss, loss_dict

    def prepare_images(self, batch):  # 整理存在的相机图像（排序、缩放、归一化），为缺失相机填充占位符，返回图像列表和对应的有效/无效 mask。
        """Apply Pi0 preprocessing to the images, like resizing to 224x224 and padding to keep aspect ratio, and
        convert pixel range from [0.0, 1.0] to [-1.0, 1.0] as requested by SigLIP.
        """
        images = []
        img_masks = []
        present_img_keys = [key for key in self.config.image_features if key in batch]  # 实际有的（区分存在/缺失的相机）
        missing_img_keys = [key for key in self.config.image_features if key not in batch]  # 缺失的（区分存在/缺失的相机）

        present_img_keys = sorted(  # 排序（固定顺序，保证一致性）
            present_img_keys,
            key=lambda k: IMAGES_ORDER.get(k, float("inf")),
            reverse=self.config.reverse_images_order,  # 是否倒序
        )
        if self.config.shuffle_camera_positions and ACTION in batch:  # only during training
            present_img_keys = random.sample(present_img_keys, len(present_img_keys))  # 训练时随机打乱相机位置（数据增强）
        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch. At least one expected. (batch: {batch.keys()}) (image_features:{self.config.image_features})"
            )
        for i in range(self.num_past_images):  #  遍历每个历史帧，num_past_images = 历史帧数（如 2 帧：当前 + 前一帧）
            # Preprocess image features present in the batch
            for key in present_img_keys:  # 遍历每个存在的相机，present_img_keys = 相机列表（如 2 个相机：cam_left, cam_right）
                img = batch[key][:, i, :, :, :] if batch[key].ndim == 5 else batch[key]  # 取第 i 帧 (如果 batch 是 5D: (B, T, C, H, W))
                if self.config.resize_imgs_with_padding is not None:
                    img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)  # 等比例缩放 + padding 到 224x224

                # Normalize from range [0,1] to [-1,1] as expacted by siglip
                img = img * 2.0 - 1.0  # [0,1] → [-1,1] 归一化（SigLIP 要求）

                bsize = img.shape[0]  
                device = img.device
                if f"{key}_padding_mask" in batch:  # 生成 mask：batch 里有就用，没有就默认全有效
                    mask = batch[f"{key}_padding_mask"].bool()
                else:
                    mask = torch.ones(bsize, dtype=torch.bool, device=device)
                images.append(img)  # (B, 3, 224, 224)
                img_masks.append(mask)  # (B,)

            # Create image features not present in the batch
            # as fully 0 padded images.
            for num_empty_cameras in range(len(missing_img_keys)):  # 填充缺失的相机（全 -1，mask=0）
                if num_empty_cameras >= self.config.empty_cameras:  # 最多填充 empty_cameras 个
                    break
                img = torch.ones_like(img) * -1  # 图像全填 -1
                mask = torch.zeros_like(mask)  # mask 全填 0（无效）
                images.append(img)
                img_masks.append(mask)
        return images, img_masks  # images：(B, 3, 224, 224)，像素值区间是[-1,1]（SigLIP/CLIP要求）；img_masks：(B,)，img_masks 标记的是"这张图像是否有效"，不是像素级别的 mask

    def prepare_language(self, batch) -> tuple[Tensor, Tensor]:  # 文本指令预处理：tokenize、padding、加换行、转设备
        """Tokenize the text input"""
        device = batch[OBS_STATE].device
        tasks = batch["task"]  # 取任务描述文本
        if isinstance(tasks, str):  # 单条转列表
            tasks = [tasks]

        if len(tasks) == 1:  # 广播到 batch 每条样本
            tasks = [tasks[0] for _ in range(batch[OBS_STATE].shape[0])]

        tasks = [task if task.endswith("\n") else f"{task}\n" for task in tasks]  # 强制加换行结尾

        tokenized_prompt = self.language_tokenizer.__call__(
            tasks,  
            padding=self.config.pad_language_to,
            padding_side="right",
            max_length=self.config.tokenizer_max_length,
            return_tensors="pt",
            truncation=True,
        )  # tokenize + padding + 截断
        lang_tokens = tokenized_prompt["input_ids"].to(device=device)  # 转 GPU/CPU
        lang_masks = tokenized_prompt["attention_mask"].to(device=device, dtype=torch.bool)  # token ID + 有效位mask

        return lang_tokens, lang_masks

    def _pi_aloha_decode_state(self, state):  # 输入状态预处理（传感器获取机器人状态）。Aloha 状态解码：关节符号翻转 + 夹爪线性位置转角度。
        # Flip the joints. Aloha 是双臂机器人，14维状态向量。Aloha 和 SmolVLA 对同一个物理关节的正方向定义相反，所以需要翻转符号对齐坐标系。1,2,8,9 是需要翻转的关节索引。
        for motor_idx in [1, 2, 8, 9]:
            state[:, motor_idx] *= -1  # 4个关节符号翻转（坐标系对齐）
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            state[:, motor_idx] = aloha_gripper_to_angular(state[:, motor_idx])  # 2个夹爪线性位置 → 角度弧度
        return state

    def _pi_aloha_encode_actions(self, actions):  # 推理输出给机器人执行。Aloha 动作编码：SmolVLA 格式 → Aloha 运行时格式
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular(actions[:, :, motor_idx])  # SmolVLA[0,1] → Aloha编码[-0.62,1.49]
        return actions  # 用于驱动 aloha 机器人

    def _pi_aloha_encode_actions_inv(self, actions):  # 训练时数据增强/验证。把 aloha 的训练数据转化为 smolvla 形式。
        # Flip the joints again.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular_inv(actions[:, :, motor_idx])  # Aloha编码[-0.62,1.49] → SmolVLA[0,1]
        return actions  # 用于 smolvla 训练的输入

    def prepare_state(self, batch):  # 从obs state提取并pad状态向量（状态提取）
        """Pad state"""
        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]  # 取最后一帧（当前时刻）
        state = pad_vector(state, self.config.max_state_dim)  # 填充到固定维度
        return state

    def prepare_action(self, batch, state=None):  # padding + 相对动作转换（若开启）
        """Pad action"""
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)  # # (B, T, action_dim) → (B, T, max_action_dim)，T = n_action_steps，即一次预测的未来动作步数（chunk size）
        if self.config.predict_relative_actions and actions.ndim == 3:
            if self.config.relative_actions_mode == "first":
                actions = torch.cat((actions[:, :1], actions[:, 1:] - actions[:, :1]), dim=1)
            elif self.config.relative_actions_mode == "state":
                assert batch[ACTION].shape[-1] == batch[OBS_STATE].shape[-1], (
                    "Relative action mode 'state' requires the action and state to have the same dimension."
                )
                if state.ndim == 2:
                    state = state.unsqueeze(1)
                actions = actions - state
            else:
                actions = torch.cat((actions[:, :1], actions[:, 1:] - actions[:, :-1]), dim=1)
        return actions  # 输出相对动作


def pad_tensor(tensor, max_len, pad_value=0):  # 序列维度（第2维）的padding，把变长序列填充到固定长度。保证输入序列长度固定，满足模型要求。
    """
    Efficiently pads a tensor along sequence dimension to match max_len.

    Args:
        tensor (torch.Tensor): Shape (B, L, ...) or (B, L).
        max_len (int): Fixed sequence length.
        pad_value (int/float): Value for padding.

    Returns:
        torch.Tensor: Shape (B, max_len, ...) or (B, max_len).
    """
    b, d = tensor.shape[:2]

    # Create a padded tensor of max_len and copy the existing values
    padded_tensor = torch.full(
        (b, max_len, *tensor.shape[2:]), pad_value, dtype=tensor.dtype, device=tensor.device
    )
    padded_tensor[:, :d] = tensor  # Efficient in-place copy

    return padded_tensor


class VLAFlowMatching(nn.Module):  # 构建VLM+专家及prefix/suffix投影
    """
    SmolVLA

    [Paper]()

    Designed by Hugging Face.
    ┌──────────────────────────────┐
    │                 actions      │
    │                    ▲         │
    │ ┌─────────┐      ┌─|────┐    │
    │ |         │────► │      │    │
    │ |         │ kv   │      │    │
    │ |         │────► │Action│    │
    │ |   VLM   │cache │Expert│    |
    │ │         │────► |      │    │
    │ │         │      │      │    │
    │ └▲──▲───▲─┘      └───▲──┘    |
    │  │  |   |            │       |
    │  |  |   |          noise     │
    │  │  │ state                  │
    │  │ language tokens           │
    │  image(s)                    │
    └──────────────────────────────┘
    """

    def __init__(self, config):  # 构建 VLM+Action Expert 骨干网络，配置投影层和特殊 token
        super().__init__()
        self.config = config

        self.vlm_with_expert = SmolVLMWithExpertModel(  # 包含：VLM（视觉-语言）+ Action Expert（动作去噪）
            model_id=self.config.vlm_model_name,
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            load_vlm_weights=self.config.load_vlm_weights,
            attention_mode=self.config.attention_mode,
            num_expert_layers=self.config.num_expert_layers,
            num_vlm_layers=self.config.num_vlm_layers,
            self_attn_every_n_layers=self.config.self_attn_every_n_layers,
            expert_width_multiplier=self.config.expert_width_multiplier,
        )  # 参数控制：冻视觉、只训 expert、加载预训练权重等
        self.vlm_with_expert.configure_peft(config=self.config)  # 配置 LoRA 等参数高效微调
        # Projections are float32，投影层（连接不同模态维度）
        self.state_to_prefix = self.config.state_to_prefix
        if self.state_to_prefix:
            self.state_proj = nn.Linear(
                self.config.max_state_dim, self.vlm_with_expert.config.text_config.hidden_size
            )  # 状态嵌入到 VLM 文本空间维度
        else:
            self.state_proj = nn.Linear(self.config.max_state_dim, self.vlm_with_expert.expert_hidden_size)
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.vlm_with_expert.expert_hidden_size)  # 动作维度投影到专家空间维度
        self.action_out_proj = nn.Linear(self.vlm_with_expert.expert_hidden_size, self.config.max_action_dim)  # 从专家空间维度投影回动作维度
        # Action 和 Expert 不是两个空间，是"动作维度"和"专家隐藏维度"的转换。动作 14 维太稀疏，直接送 Transformer 效果不好，投影到 1024 维，和 Expert 的 hidden size 匹配。让网络在高维空间做复杂计算。
        self.action_time_mlp_in = nn.Linear(  
            self.vlm_with_expert.expert_hidden_size * 2, self.vlm_with_expert.expert_hidden_size  # 输入维度：2 * hidden（通常是 action + time 拼接）， 输出维度：hidden（压缩回统一语义空间）
        )  # 将 (action_feature ⊕ time_feature) 的拼接结果映射回 hidden 维度
        self.action_time_mlp_out = nn.Linear(  # 对融合后的特征再做一次线性变换（通常配合中间激活函数形成 MLP）
            self.vlm_with_expert.expert_hidden_size, self.vlm_with_expert.expert_hidden_size  # # 输入/输出维度一致：hidden → hidden
        )  # 作用：进一步重组特征（refine 表示）

        self.set_requires_grad()  # 根据配置设置哪些参数需要梯度（如只训练专家层）
        # SmolVLM2 has: [fake_tok + crop_tok + crop + fake_tok + crop_tok ... + fake_tok + global_tok + global + fake_tok] + [second image] + ...
        self.fake_image_token = self.vlm_with_expert.processor.tokenizer.fake_image_token_id  # 图像占位 token（在每个图像前后添加，帮助模型区分图像边界和不同图像；如果不启用特殊 token，则直接拼接图像特征，没有明显边界标记）
        self.global_image_token = self.vlm_with_expert.processor.tokenizer.global_image_token_id  # 全局图像 token（在每个图像前添加一个 global_image_token，帮助模型区分局部图像特征和全局图像特征；如果不启用特殊 token，则没有明显的全局/局部区分标记）
        self.global_image_start_token = torch.tensor(
            [self.fake_image_token, self.global_image_token], dtype=torch.long
        )  # 图像开始 token（如果启用特殊 token，则在每个图像前添加 fake_image_token + global_image_token 作为开始标记）

        self.add_image_special_tokens = self.config.add_image_special_tokens  # 是否在每个图像前后添加特殊 token（如 fake_image_token 和 global_image_token），帮助模型区分不同图像和图像边界
        self.image_end_token = torch.tensor([self.fake_image_token], dtype=torch.long)  # 图像结束 token（如果启用特殊 token，则在每个图像后添加一个 fake_image_token 作为结束标记）
        self.prefix_length = self.config.prefix_length
        self.include_past_images = self.config.n_obs_steps > 1 and "image" in self.config.past_obs_keys.split(
            ","
        )
        self.num_past_images = self.config.n_obs_steps if self.include_past_images else 1  # 历史图像帧数（如果启用历史图像，则等于 n_obs_steps，否则为 1）
        self.causal_attention_on_history = self.config.causal_attention_on_history  # 是否在历史图像上使用因果注意力（如果启用，则模型只能看到当前帧和之前的历史帧，不能看到未来帧，适合在线推理；如果禁用，则模型可以同时看到所有历史帧，适合离线训练）

    def set_requires_grad(self):  # 根据配置设置哪些参数需要梯度（如只训练专家层）
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj

    def sample_noise(self, shape, device):  # 生成噪声（正态分布），用于训练时的动作去噪（Flow Matching 需要在训练时给动作添加噪声，模型学习从噪声中恢复干净动作的能力）
        noise = torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )
        return noise

    def sample_time(self, bsize, device):  # 生成时间编码（Beta 分布），用于训练时的时间条件（Flow Matching 需要在训练时给模型提供一个时间条件，表示当前动作距离未来动作的时间距离，模型学习根据这个时间条件进行去噪）
        time_beta = sample_beta(1.5, 1.0, bsize, device)  # 分布“偏向大时间（接近1）”，分布位于[0，1]，表示时间距离的相对位置，接近0表示当前动作，接近1表示未来动作
        time = time_beta * 0.999 + 0.001  # 采样范围：[0.001,1]
        return time.to(dtype=torch.float32, device=device)  # 时间编码张量，形状 (B,)，值在 [0.001,1] 之间，表示时间距离的相对位置

    def embed_prefix(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state: torch.Tensor = None,
        pointtrackers=None,
        pt_masks=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 构建多模态前缀嵌入：图像 + 语言 + 可选状态，拼接成统一序列。
        """Embed multiple modalities for vlm processing.

        Simple, extensible approach using list + torch.cat.
        Easy to add new information/modalities like point trackers, audio, etc.

        Args:
            images: List of image tensors
            img_masks: List of image masks
            lang_tokens: Language token tensor
            lang_masks: Language mask tensor
            state: Optional state tensor
            pointtrackers: Optional point tracker tensors (future extension)
            pt_masks: Optional point tracker masks (future extension)
            **kwargs: Additional modalities for future extensions
        """
        embs = []  # 存储不同模态的嵌入列表，最后会拼接成一个统一的序列
        pad_masks = []  # 存储不同模态的 padding mask 列表，标记哪些位置是有效的，哪些是填充的，最后会拼接成一个统一的 mask
        att_masks = []  # 存储不同模态的 attention mask 列表，标记哪些位置需要因果注意力（如状态），哪些位置不需要，最后会拼接成一个统一的 mask

        # Process each modality type
        self._add_image_embeddings(images, img_masks, embs, pad_masks, att_masks)  # 添加图像嵌入和对应的 mask
        self._add_language_embeddings(lang_tokens, lang_masks, embs, pad_masks, att_masks)  # 添加语言嵌入和对应的 mask

        if state is not None and self.state_to_prefix:  # 如果需要将状态嵌入到前缀，且状态不为空
            self._add_state_embeddings(state, embs, pad_masks, att_masks)  # 添加状态嵌入

        # Future extensions - easy to add new modalities
        if pointtrackers is not None:  # 如果需要将点追踪器嵌入到前缀
            self._add_pointtracker_embeddings(pointtrackers, pt_masks, embs, pad_masks, att_masks)  # 添加点追踪器嵌入

        # Add more modalities here as needed:
        # if audio is not None:
        #     self._add_audio_embeddings(audio, audio_masks, embs, pad_masks, att_masks)

        # Concatenate all embeddings
        embs = torch.cat(embs, dim=1)  # 拼接所有模态的嵌入，形状为 (B, seq_len, dim)
        pad_masks = torch.cat(pad_masks, dim=1)  # 拼接所有模态的 padding mask，形状为 (B, seq_len)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)  # 将 attention mask 转换为布尔张量

        # Handle prefix length padding
        seq_len = pad_masks.shape[1]  # 获取序列长度
        if seq_len < self.prefix_length:  # 如果序列长度小于前缀长度
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)  # 填充嵌入
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)  # padding mask：标记哪些位置是有效 token，哪些是 padding）
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)  # attention mask：标记注意力模式（双向 vs 因果），哪些 token 需要因果注意力（+1），双向的是 0

        # Expand attention masks to batch size
        bsize = pad_masks.shape[0]  # 获取批次大小
        att_masks = att_masks[None, :].expand(bsize, -1)  # 扩展 attention mask，形状为 (B, seq_len)

        return embs, pad_masks, att_masks  # 返回嵌入，padding mask，attention mask

    def _add_image_embeddings(self, images, img_masks, embs, pad_masks, att_masks):  # 图像嵌入添加：特殊 token + 图像编码 + 归一化 + mask 扩展
        """Add image embeddings with special tokens to the lists."""  # 给图像加起始/结束标记，用 VLM 编码图像 patch，归一化缩放，扩展 mask 到 patch 级别，全部标记为双向注意力。
        for img, img_mask in zip(images, img_masks, strict=False):
            # Add image start tokens if enabled
            if self.add_image_special_tokens:  # 如果需要添加图像特殊 token（加图像起始标记 [fake, global] ）
                start_emb = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.global_image_start_token.to(device=img.device)  # 把特殊 token ID 转成嵌入向量
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)  # 复制到 batch 每条样本
                )

                start_mask = torch.ones_like(start_emb[:, :, 0], dtype=torch.bool)
                embs.append(start_emb)
                pad_masks.append(start_mask)
                att_masks += [0] * start_emb.shape[1]  # 起始 token 双向注意力

            # Process image embedding
            img_emb = self.vlm_with_expert.embed_image(img)  # VLM 视觉编码器处理图像，输入: (B, 3, 224, 224)，输出: (B, 197, 768)；196 个 patch（224×224 切为 14×14=196 个 patches ）； 每个 patch 像素通道为 16×16×3=768，768 是展平的结果

            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            # Expand mask to match image embedding sequence length
            bsize, num_img_embs = img_emb.shape[:2]
            expanded_mask = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(expanded_mask)
            att_masks += [0] * num_img_embs  # 图像 patch 双向注意力

            # Add image end tokens if enabled
            if self.add_image_special_tokens:
                end_emb = (
                    self.vlm_with_expert.embed_language_tokens(self.image_end_token.to(device=img.device))
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )  # 加图像结束标记（[fake]）

                end_mask = torch.ones_like(end_emb[:, :, 0], dtype=torch.bool)
                embs.append(end_emb)
                pad_masks.append(end_mask)
                att_masks += [0] * end_emb.shape[1]  # 结束 token 双向注意力

    def _add_language_embeddings(self, lang_tokens, lang_masks, embs, pad_masks, att_masks):  # 语言嵌入添加：token 嵌入 + 归一化 + 双向注意力标记。
        """Add language embeddings to the lists."""
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)  # 文本 token ID → 嵌入向量，输出：(B, L, 768)；lang_tokens = 文本指令序列转化为对应的 token ID 列表（元素是 token ID），lang_token 形状: (B, L) = (batch_size, sequence_length)

        # Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)  

        embs.append(lang_emb)  
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]  # 语言双向注意力

    def _add_state_embeddings(self, state, embs, pad_masks, att_masks):  # 机器人状态添加：token 化 + 双向注意力标记
        """Add state embeddings to the lists."""
        state_emb = self.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb

        bsize, states_seq_len = state_emb.shape[:2]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=state_emb.device)  # 状态全部有效，没有 padding。因为机器人状态维度是固定的。

        embs.append(state_emb)
        pad_masks.append(state_mask)
        att_masks += [1] * states_seq_len  # State tokens get causal attention（和文本、图像是不一样的）

    def _add_pointtracker_embeddings(self, pointtrackers, pt_masks, embs, pad_masks, att_masks):  # 一个占位函数，暂时没实现，但是留了扩展接口
        """Add point tracker embeddings to the lists (future extension)."""
        pass

    def embed_suffix(self, state, noisy_actions, timestep):  # 构建后缀嵌入：状态(可选)+噪声动作+时间步，专供 Action Expert 处理
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []
        # Embed state （可选）
        if not self.state_to_prefix:  # 状态不放 prefix，就放 suffix
            state_emb = self.state_proj(state)  # (B, 1, hidden)
            state_emb = (
                state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
            )  # .to(dtype=self.vlm_with_expert.type)
            embs.append(state_emb)
            bsize = state_emb.shape[0]
            dtype = state_emb.dtype
            device = state_emb.device

            states_seq_len = state_emb.shape[1]
            state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
            pad_masks.append(state_mask)

            # Set attention masks so that image and language inputs do not attend to state or actions
            att_masks += [1] + [0] * (states_seq_len - 1)  # 因果：prefix不看state
        # Fuse timestep + action information using an MLP （动作 + 时间融合），这部分是核心
        action_emb = self.action_in_proj(noisy_actions)  # (B, T, action_dim) → (B, T, hidden)，action_in_proj 是一个映射维度的关系的线性层
        device = action_emb.device
        bsize = action_emb.shape[0]
        dtype = action_emb.dtype
        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.vlm_with_expert.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        )  # (B, hidden)， 正弦编码 
        time_emb = time_emb.type(dtype=dtype)  # (B, T, hidden)

        time_emb = time_emb[:, None, :].expand_as(action_emb)  # 时间 (B, 1, hidden) → 复制T份 (B, T, hidden)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)  # 拼接 (B, T, hidden*2)

        action_time_emb = self.action_time_mlp_in(action_time_emb)  # MLP融合降维 (B, T, hidden)
        action_time_emb = F.silu(action_time_emb)  # swish == silu
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] * self.config.chunk_size  # 全部因果，动作不看prefix/state
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks  # 返回 suffix 的三件套：嵌入、有效标记、注意力规则，emb 是融合后的嵌入向量（状态+动作+时间）：(B, T, hidden)

    def forward(
        self, images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None
    ) -> Tensor:  # 训练前向传播：构造噪声样本、拼接 prefix/suffix、通过 VLM+Expert、预测速度、计算 MSE loss。
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)  # 随机采样噪声（若未提供）

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)  # Beta 分布采样时间步（若未提供）

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions  # 构造带噪动作（插值）
        u_t = noise - actions  # 计算真实速度（监督信号）
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )  # 编码视觉-语言条件
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(state, x_t, time)  # 编码状态+噪声动作+时间步

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)  # 拼接完整输入序列，合并有效标记
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)  # 拼接完整输入序列，合并注意力规则

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)  # 生成2D注意力mask
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )  # 子耦合模块的前向传播
        suffix_out = suffix_out[:, -self.config.chunk_size :]  # 取最后 chunk_size 个输出（动作部分）
        # Original openpi code, upcast attention output
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)  # 投影到动作维度，预测 v_t
        losses = F.mse_loss(u_t, v_t, reduction="none")  # 计算 v_t 预测的 loss
        return losses

    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None) -> Tensor:  # 推理时迭代去噪：先编码 prefix 生成 KV Cache，再逐步 denoise 生成干净动作
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = state.shape[0]
        device = state.device

        if noise is None:  # 1. 初始化噪声（若未提供）
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)  # 标准正态分布

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )  # 2. 编码 prefix（图像+语言+状态）
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        # Compute image and language key value cache
        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],  # suffix=None，只处理 prefix
            use_cache=self.config.use_cache,
            fill_kv_cache=True,  # 保存 KV Cache 供后续复用
        )  # 3. 只编码 prefix，生成 KV Cache（关键优化！）
        if self.config.regression_loss:  # 4. 两种模式：regression 或 Flow Matching
            x_t = torch.zeros_like(noise, dtype=torch.float32, device=device)  # 特殊模式：直接从 0 开始
            expanded_time = torch.zeros(bsize, dtype=torch.float32, device=device)
            x_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )
        else:  # 标准 Flow Matching：从 t=1 积分到 t=0
            dt = -1.0 / self.config.num_steps  # 负步长（逆向时间）
            dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise  # 起点：纯噪声，t=1.0
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:  # 5. Euler 积分迭代去噪，直到 t≈0
            expanded_time = time.expand(bsize)  # 当前时间步广播到 batch
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,  # 复用！不再重新计算 prefix
                x_t,
                expanded_time,
            )  # 关键：denoise_step 复用 KV Cache，只处理 suffix
            # Euler step，# Euler 积分更新
            x_t += dt * v_t  # x_{t+dt} = x_t + dt * v_t
            time += dt  # t 递减
        return x_t  # 终点：干净动作，t≈0

    def denoise_step(
        self,
        state,
        prefix_pad_masks,  # prefix 的 padding mask（复用）
        past_key_values,  # prefix 的 KV Cache（复用！关键）
        x_t,  # 当前带噪动作
        timestep,   # 当前时间步
    ):  # 单步去噪：构造 suffix、拼接 attention mask、复用 KV Cache、预测速度 v_t。
        """Apply one denoising step of the noise `x_t` at a given timestep."""  # 1. 构造 suffix 嵌入（状态 + 噪声动作 + 时间）
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(state, x_t, timestep)  # suffix_embs: (B, suffix_len, hidden)

        suffix_len = suffix_pad_masks.shape[1]   # 通常 1+T 或 T
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]  # prefix_pad_masks: (B, prefix_len) → (B, suffix_len, prefix_len)
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)  # 2. 构造 prefix 对 suffix 的可见 mask， 表示 suffix 每个位置都能看到哪些 prefix 位置

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)  # 3. suffix 内部的因果 attention mask

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)  # 4. 拼接完整 attention mask: [prefix可见性 | suffix因果性]，形状: (B, suffix_len, prefix_len + suffix_len)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]  # 5. 计算 position_ids（考虑 prefix 长度偏移），每个样本 prefix 实际长度
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,  # ← 复用！不再计算 prefix
            inputs_embeds=[None, suffix_embs],  # ← prefix=None，只处理 suffix
            use_cache=self.config.use_cache,
            fill_kv_cache=False,  # 不更新 KV Cache
        )  # 6. 核心：只传 suffix，复用 KV Cache！
        suffix_out = outputs_embeds[1]  # Expert 输出
        suffix_out = suffix_out[:, -self.config.chunk_size :]  # 7. 取 Expert 输出（最后 chunk_size 个位置）
        suffix_out = suffix_out.to(dtype=torch.float32)  
        v_t = self.action_out_proj(suffix_out)  # 8. 投影到动作维度，得到速度 v_t； (B, T, hidden) → (B, T, action_dim)
        return v_t
