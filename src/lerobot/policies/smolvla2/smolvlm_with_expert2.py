# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

import copy
from typing import List, Optional

import torch
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForImageTextToText,  # "看图说话"专用接口 —— 你给它一张图 + 一个问题，它返回文字答案。
    AutoProcessor,
    SmolVLMForConditionalGeneration,
)
from peft import LoraConfig, TaskType, get_peft_model


def apply_rope(x, positions, max_wavelength=10_000):
    """
    Applies RoPE positions [B, L] to x [B, L, H, D].
    """
    d_half = x.shape[-1] // 2
    device = x.device
    dtype = x.dtype
    x = x.to(torch.float32)

    freq_exponents = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=device)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(torch.float32)

    radians = radians[..., None, :]

    sin = torch.sin(radians)  # .to(dtype=dtype)
    cos = torch.cos(radians)  # .to(dtype=dtype)

    x1, x2 = x.split(d_half, dim=-1)
    res = torch.empty_like(x)
    res[..., :d_half] = x1 * cos - x2 * sin
    res[..., d_half:] = x2 * cos + x1 * sin

    return res.to(dtype)


def get_intermediate_size(hidden_dim, ffn_dim_multiplier=4, multiple_of=256):
    hidden_dim = int(2 * hidden_dim / 3)
    hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
    return hidden_dim


class SmolVLMWithExpertModel(nn.Module):  # 在标准 SmolVLM 旁边并联一个轻量级的 LLM Expert，实际上就是 action expert，通过交替注意力机制让两者协同工作。（Expert 架构是「隐式继承」而非显式定义）
    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        load_vlm_weights: bool = True,
        train_expert_only: bool = True,
        freeze_vision_encoder: bool = False,
        attention_mode: str = "self_attn",
        num_expert_layers: int = -1,
        num_vlm_layers: int = -1,
        self_attn_every_n_layers: int = -1,
        expert_width_multiplier: float = 0.5,
    ): # 初始化模型
        super().__init__()
        if load_vlm_weights:
            print(f"Loading  {model_id} weights ...")
            # Disable device_map when using Accelerate for multi-GPU training
            # Check for accelerate launch (same check as train.py)
            import os
            is_accelerate = "ACCELERATE_MIXED_PRECISION" in os.environ
            # Also check if we're in a distributed environment
            try:
                import torch.distributed as dist
                is_distributed = dist.is_initialized()
            except:
                is_distributed = False
            # Use device_map=None when using accelerate or distributed training
            # This prevents tensor parallel which requires torch>=2.5
            use_device_map = not (is_accelerate or is_distributed)
            device_map = None if not use_device_map else "auto"
            self.vlm = AutoModelForImageTextToText.from_pretrained(
                model_id,
                device_map=device_map,  # 用于多 GPU 或混合设备推理/训练的参数，控制模型各部分加载到哪个设备上
                torch_dtype="bfloat16",
                low_cpu_mem_usage=True,
            )
            config = self.vlm.config
        else:
            config = AutoConfig.from_pretrained(model_id)
            self.vlm = SmolVLMForConditionalGeneration(config=config)
        self.processor = AutoProcessor.from_pretrained(model_id)
        if num_vlm_layers > 0:
            print(f"Reducing the number of VLM layers to {num_vlm_layers} ...")
            self.get_vlm_model().text_model.layers = self.get_vlm_model().text_model.layers[:num_vlm_layers]
        self.num_vlm_layers = len(self.get_vlm_model().text_model.layers)
        self.config = config
        # Smaller lm expert
        lm_expert_config = copy.deepcopy(config.text_config)
        hidden_size = lm_expert_config.hidden_size
        lm_expert_config.hidden_size = int(hidden_size * expert_width_multiplier)  # hidden_size // 2
        lm_expert_config.intermediate_size = get_intermediate_size(int(hidden_size * expert_width_multiplier))
        lm_expert_config.num_hidden_layers = self.num_vlm_layers
        if num_expert_layers > 0:
            assert len(self.get_vlm_model().text_model.layers) % num_expert_layers == 0, (
                f"Number of layers in the VLM {len(self.get_vlm_model().text_model.layers)} are not multiple of num_expert_layers {num_expert_layers}"
            )
            lm_expert_config.num_hidden_layers = num_expert_layers
        self.lm_expert = AutoModel.from_config(lm_expert_config)

        self.num_expert_layers = len(self.lm_expert.layers)
        self.self_attn_every_n_layers = self_attn_every_n_layers
        if "cross" in attention_mode:
            # Reshape qkv projections to have the same input dimension as the vlm
            for layer_idx in range(len(self.lm_expert.layers)):
                if self.self_attn_every_n_layers > 0 and layer_idx % self.self_attn_every_n_layers == 0:
                    continue
                self.lm_expert.layers[layer_idx].self_attn.k_proj = nn.Linear(
                    config.text_config.num_key_value_heads * config.text_config.head_dim,
                    lm_expert_config.num_key_value_heads * lm_expert_config.head_dim,
                    bias=lm_expert_config.attention_bias,
                )
                self.lm_expert.layers[layer_idx].self_attn.v_proj = nn.Linear(
                    config.text_config.num_key_value_heads * config.text_config.head_dim,
                    lm_expert_config.num_key_value_heads * lm_expert_config.head_dim,
                    bias=lm_expert_config.attention_bias,
                )
        # Remove unused embed_tokens
        self.lm_expert.embed_tokens = None

        self.num_attention_heads = self.config.text_config.num_attention_heads
        self.num_key_value_heads = self.config.text_config.num_key_value_heads

        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.attention_mode = attention_mode
        self.expert_hidden_size = lm_expert_config.hidden_size
        self.set_requires_grad()

    def configure_peft(self, config): # 配置 PEFT（Parameter-Efficient Fine-Tuning）
        # return model
        self.peft_method = config.peft_method
        self.peft_target_model = config.peft_target_model
        if "lora" in self.peft_method:
            peft_config = config.peft_config
            target_modules = peft_config.target_modules
            if not isinstance(target_modules, list):
                target_modules = target_modules.split(",")
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,  # Based on the task type (e.g., language modeling, etc.)
                r=peft_config.r,  # The rank of the low-rank adaptation
                lora_alpha=peft_config.lora_alpha,  # Scaling factor
                lora_dropout=peft_config.lora_dropout,  # Dropout applied to LoRA layers
                target_modules=target_modules,  # The components where LoRA is applied
                exclude_modules=[
                    "lm_expert",
                    "model.lm_expert.model.layers",
                ],
            )
            self.lora_config = lora_config
            # Apply LoRA and ensure only LoRA parameters are trainable
            if "text" in self.peft_target_model:
                self.get_vlm_model().text_model = get_peft_model(self.get_vlm_model().text_model, lora_config)
            else:
                self.vlm = get_peft_model(self.vlm, lora_config)
            for name, param in self.vlm.named_parameters():
                if (
                    "lora" in name and "text_model.model.layers.17" not in name
                ):  # lm_head is not a parameter in most LLMs becasue it's tied to the embedding layer
                    param.requires_grad = True
                else:
                    param.requires_grad = False

    def merge_lora_weights(self): # 合并 LoRA 权重
        """
        Merge LoRA weights into the base model.
        """
        if "text" in self.peft_target_model:
            self.get_vlm_model().text_model = self.get_vlm_model().text_model.merge_and_unload()
        else:
            self.vlm = self.vlm.merge_and_unload()

    def get_vlm_model(
        self,
    ): # 获取 VLM 模型
        if hasattr(self.vlm.model, "model"):  # When using peft
            return self.vlm.model.model
        else:
            return self.vlm.model

    def set_requires_grad(self): # 设置 requires_grad（精细控制哪些参数可训练，冻结部分层，节省资源，only in training）
        if self.freeze_vision_encoder:  # 策略1：冻结视觉编码器（常见做法）
            self.get_vlm_model().vision_model.eval()
            for params in self.get_vlm_model().vision_model.parameters():
                params.requires_grad = False
        if self.train_expert_only:  # 策略2：只训练"专家"模块，其他全冻
            self.vlm.eval()
            for params in self.vlm.parameters():
                params.requires_grad = False
        else:   # 策略3：常规训练，但冻最后几层 + 特定层
            # To avoid unused params issue with distributed training
            last_layers = [self.num_vlm_layers - 1]
            if (
                self.num_vlm_layers != self.num_expert_layers
                and self.num_vlm_layers % self.num_expert_layers == 0
            ):
                last_layers.append(self.num_vlm_layers - 2)
            frozen_layers = [  # 构建冻结名单
                "lm_head",
                "text_model.model.norm.weight",
            ]
            for layer in last_layers:
                frozen_layers.append(f"text_model.model.layers.{layer}.")

            for name, params in self.vlm.named_parameters():  # 执行冻结
                if any(k in name for k in frozen_layers):
                    params.requires_grad = False
        # To avoid unused params issue with distributed training
        for name, params in self.lm_expert.named_parameters():  # 额外：lm_expert 的 lm_head 也冻结
            if "lm_head" in name:
                params.requires_grad = False

    def train(self, mode: bool = True): # 重写 train 方法
        super().train(mode)  # 1. 先执行父类的标准 train() 逻辑

        if self.freeze_vision_encoder:  # 2. 强制覆盖：视觉编码器保持 eval 模式（如果被要求冻结）
            self.get_vlm_model().vision_model.eval()

        if self.train_expert_only:  # 3. 强制覆盖：整个 VLM 保持 eval 模式（如果只训专家）
            self.vlm.eval()

    def embed_image(self, image: torch.Tensor): # 嵌入图像
        patch_attention_mask = None
        # Get sequence from the vision encoder。 1. 通过视觉编码器获取图像特征序列
        image_hidden_states = (
            self.get_vlm_model()
            .vision_model(
                pixel_values=image.to(dtype=self.get_vlm_model().vision_model.dtype),
                patch_attention_mask=patch_attention_mask,
            )
            .last_hidden_state  # 提取最后一层隐藏状态
        )
        # Modality projection & resampling。 2. 模态投影 & 重采样（对齐视觉和文本特征空间）
        image_hidden_states = self.get_vlm_model().connector(image_hidden_states)  # Connector = 视觉-文本模态对齐器（huggingface Transformers 库的 api），Pixel Shuffle 压缩视觉 token（729 → 81，重采样） + MLP 将视觉特征映射到文本嵌入空间（投影）
        return image_hidden_states

    def embed_language_tokens(self, tokens: torch.Tensor): # 嵌入 text 语言 tokens
        return self.get_vlm_model().text_model.get_input_embeddings()(tokens)

    def forward_attn_layer(
        self,
        model_layers,
        inputs_embeds,
        layer_idx,
        position_ids,
        attention_mask,
        batch_size,
        head_dim,
        use_cache: bool = True,
        fill_kv_cache: bool = True,
        past_key_values=None,
    ) -> list[torch.Tensor]: # 前向传播注意力层
        query_states = []
        key_states = []
        value_states = []
        for i, hidden_states in enumerate(inputs_embeds):  # 1. 遍历 VLM 和 Expert 的当前层，分别计算 Q/K/V
            layer = model_layers[i][layer_idx]
            if hidden_states is None or layer is None:
                continue
            hidden_states = layer.input_layernorm(hidden_states)

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)

            hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
            query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape)

            query_states.append(query_state)
            key_states.append(key_state)
            value_states.append(value_state)

        # B,L,H,D with L sequence length, H number of heads, D head dim
        # concatenate on the number of embeddings/tokens  2. 拼接 VLM 和 Expert 的 Q/K/V（dim=1 是序列长度维度）
        query_states = torch.cat(query_states, dim=1)
        key_states = torch.cat(key_states, dim=1)
        value_states = torch.cat(value_states, dim=1)
        seq_len = query_states.shape[1]
        if seq_len < position_ids.shape[1]:
            _position_ids = position_ids[:, :seq_len]
            _attention_mask = attention_mask[:, :seq_len, :seq_len]
        else:
            _position_ids = position_ids
            _attention_mask = attention_mask

        attention_mask_ = _attention_mask
        position_ids_ = _position_ids

        query_states = apply_rope(query_states, position_ids_)  # 3. 应用 RoPE（旋转位置编码）到 Q/K（注意：V 不使用位置编码）
        key_states = apply_rope(key_states, position_ids_)

        if use_cache and past_key_values is None:
            past_key_values = {}

        if use_cache:  # 4. KV Cache 处理（推理时缓存历史，训练时重新计算）
            if fill_kv_cache:  # 填充模式：存当前层KV
                past_key_values[layer_idx] = {
                    "key_states": key_states,
                    "value_states": value_states,
                }
            else:  # 增量模式：拼接历史KV + 当前KV
                key_states = torch.cat([past_key_values[layer_idx]["key_states"], key_states], dim=1)
                value_states = torch.cat([past_key_values[layer_idx]["value_states"], value_states], dim=1)

        attention_interface = self.get_attention_interface()

        att_output = attention_interface(
            attention_mask_, batch_size, head_dim, query_states, key_states, value_states
        )  # 5. 统一注意力计算（做Self-Attention时：VLM和Expert互相可见，串联后统一 attention）
        return [att_output], past_key_values

    def forward_cross_attn_layer(
        self,
        model_layers,
        inputs_embeds,
        layer_idx,
        position_ids,
        attention_mask,
        batch_size,
        head_dim,
        use_cache: bool = True,
        fill_kv_cache: bool = True,
        past_key_values=None,
    ) -> list[torch.Tensor]: # 前向传播交叉注意力层
        attention_interface = self.get_attention_interface()

        att_outputs = []
        assert len(inputs_embeds) == 2 or (use_cache and past_key_values is not None and not fill_kv_cache), (
            f"Both len(inputs_embeds) == {len(inputs_embeds)} and past_key_values is {past_key_values}"
        )
        
        if len(inputs_embeds) == 2 and not past_key_values:  # 1. VLM 做 Prefix Self-Attention（Q/K/V 都来自 VLM）
            # Prefix attention，只在第一次前向时执行，处理输入序列的前半部分（prompt）
            seq_len = inputs_embeds[0].shape[1]  # 1.1 拆分位置编码和注意力掩码，sequ_len 是 VLM 序列长度
            position_id, expert_position_id = position_ids[:, :seq_len], position_ids[:, seq_len:]  # VLM 和 expert 的位置ID
            prefix_attention_mask = attention_mask[:, :seq_len, :seq_len]  # VLM 自己的掩码

            layer = model_layers[0][layer_idx]  # 1.2 取 VLM 当前层

            hidden_states = layer.input_layernorm(inputs_embeds[0])  # 1.3 LayerNorm + 投影得到 Q/K/V

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)

            hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
            query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)  # [B, L, H, D]
            key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape)

            # B,L,H,D with L sequence length, H number of heads, D head dim
            query_states = apply_rope(query_state, position_id)  # 1.4 应用 RoPE 位置编码
            key_states = apply_rope(key_state, position_id)

            att_output = attention_interface(
                prefix_attention_mask, batch_size, head_dim, query_states, key_states, value_states
            )  # 1.5 计算 VLM 自注意力输出
            att_outputs.append(att_output)  # att_outputs[0] = VLM 输出
        else:  # 如果走 KV Cache，Expert 用完整 position_ids
            expert_position_id = position_ids

        if use_cache and past_key_values is None:
            past_key_values = {}

        if use_cache:  # 2. KV Cache 处理
            if fill_kv_cache:  # 第一次：缓存当前层的 K/V
                past_key_values[layer_idx] = {
                    "key_states": key_states,
                    "value_states": value_states,
                }
            else:  # 后续：取出缓存的 K/V 用于 Expert
                key_states = past_key_values[layer_idx]["key_states"]
                value_states = past_key_values[layer_idx]["value_states"]

        # Expert
        expert_layer = model_layers[1][layer_idx]  # 3. Expert 交叉注意力（Cross-Attention）
        if expert_layer is not None:
            expert_hidden_states = expert_layer.input_layernorm(inputs_embeds[1])  # 3.1 Expert 自己的 Q（从 Expert hidden states 来）

            expert_input_shape = expert_hidden_states.shape[:-1]
            expert_hidden_shape = (*expert_input_shape, -1, expert_layer.self_attn.head_dim)

            expert_hidden_states = expert_hidden_states.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
            expert_query_state = expert_layer.self_attn.q_proj(expert_hidden_states).view(expert_hidden_shape)

            _key_states = key_states.to(dtype=expert_layer.self_attn.k_proj.weight.dtype).view(
                *key_states.shape[:2], -1
            )  # 3.2 Expert 的 K/V 来自 VLM！（关键：Cross-Attention）
            expert_key_states = expert_layer.self_attn.k_proj(_key_states).view(
                *_key_states.shape[:-1], -1, expert_layer.self_attn.head_dim
            )  # k_proj should have same dim as kv，把 VLM 的 K/V 投影到 Expert 的维度

            _value_states = value_states.to(dtype=expert_layer.self_attn.v_proj.weight.dtype).view(
                *value_states.shape[:2], -1
            )
            expert_value_states = expert_layer.self_attn.v_proj(_value_states).view(
                *_value_states.shape[:-1], -1, expert_layer.self_attn.head_dim
            )

            expert_position_id = (
                expert_position_id - torch.min(expert_position_id, dim=1, keepdim=True).values
            )  # start from 0，3.3 Expert 位置编码归零（相对位置）
            expert_attention_mask = attention_mask[
                :, -inputs_embeds[1].shape[1] :, : expert_key_states.shape[1] :
            ]  # take into account kv， 3.4 Expert 的注意力掩码（只看 VLM 的 K/V 长度）

            expert_query_states = apply_rope(expert_query_state, expert_position_id)  # 3.5 应用 RoPE

            att_output = attention_interface(
                expert_attention_mask,
                batch_size,
                head_dim,
                expert_query_states,  # ← Expert 的 Q
                expert_key_states,  # ← VLM 投影来的 K
                expert_value_states,  # ← VLM 投影来的 V
            )  # 3.6 计算 Expert 交叉注意力：Q来自Expert，K/V来自VLM
            att_outputs.append(att_output)  # att_outputs[1] = Expert 输出
        else:
            att_outputs.append(None)  # 该层无 Expert

        # att_output = att_output.to(dtype=models[i].dtype)
        return att_outputs, past_key_values  # [[vlm_out, expert_out], cache]

    def get_model_layers(self, models: list) -> list: # 获取模型层，计算 VLM 层数是 Expert 层数的多少倍
        vlm_layers = []
        expert_layers = []
        multiple_of = self.num_vlm_layers // self.num_expert_layers  # 例：VLM 24 层，Expert 6 层 → multiple_of = 4
        for i in range(self.num_vlm_layers):  # 遍历每层 VLM
            if multiple_of > 0 and i > 0 and i % multiple_of != 0:  # 每隔 multiple_of 层插入一个 Expert 层
                expert_layer = None  # 这层没有 Expert
            else:  # 取对应 Expert 层
                expert_layer_index = i // multiple_of if multiple_of > 0 else i
                expert_layer = models[1].layers[expert_layer_index]
            vlm_layers.append(models[0].layers[i])
            expert_layers.append(expert_layer)
        return [vlm_layers, expert_layers]  # [[vlm层0,1,2...], [exp层,None,None,exp层...]]

    def forward(
        self,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: List[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        fill_kv_cache: Optional[bool] = None,
    ): # 前向传播
        models = [self.get_vlm_model().text_model, self.lm_expert]  # 1. 获取 VLM 和 Expert 的层列表
        model_layers = self.get_model_layers(models)
        for hidden_states in inputs_embeds:  # 2. 逐层前向传播（遍历 VLM 的每一层）
            if hidden_states is None:
                continue
            batch_size = hidden_states.shape[0]

        # RMSNorm
        num_layers = self.num_vlm_layers
        head_dim = self.vlm.config.text_config.head_dim
        for layer_idx in range(num_layers):
            if (
                fill_kv_cache
                or "cross" not in self.attention_mode
                or (self.self_attn_every_n_layers > 0 and layer_idx % self.self_attn_every_n_layers == 0)
            ):  # 2.1 选择注意力模式：Self-Attn（融合）或 Cross-Attn（Expert单向查VLM）
                att_outputs, past_key_values = self.forward_attn_layer(
                    model_layers,
                    inputs_embeds,
                    layer_idx,
                    position_ids,
                    attention_mask,
                    batch_size,
                    head_dim,
                    use_cache=use_cache,
                    fill_kv_cache=fill_kv_cache,
                    past_key_values=past_key_values,
                )
            else:
                att_outputs, past_key_values = self.forward_cross_attn_layer(
                    model_layers,
                    inputs_embeds,
                    layer_idx,
                    position_ids,
                    attention_mask,
                    batch_size,
                    head_dim,
                    use_cache=use_cache,
                    fill_kv_cache=fill_kv_cache,
                    past_key_values=past_key_values,
                )
            outputs_embeds = []  # 2.2 处理每层的输出（VLM 和 Expert 各自走自己的 FFN）
            start = 0
            for i, hidden_states in enumerate(inputs_embeds):  # i=0 VLM, i=1 Expert
                layer = model_layers[i][layer_idx]
                att_output = (
                    att_outputs[i] if i < len(att_outputs) else att_outputs[0]
                )  # in case of self_attn
                if hidden_states is not None:
                    if layer is None:  # 这层 Expert 不存在
                        outputs_embeds.append(hidden_states)
                        continue
                    end = start + hidden_states.shape[1]

                    if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                    att_out = att_output[:, start:end]  # 取对应 attention 输出
                    out_emb = layer.self_attn.o_proj(att_out)  # 输出投影

                    out_emb += hidden_states  # 残差连接1
                    after_first_residual = out_emb.clone()

                    out_emb = layer.post_attention_layernorm(out_emb)
                    out_emb = layer.mlp(out_emb)  # FFN

                    out_emb += after_first_residual  # 残差连接2

                    outputs_embeds.append(out_emb)

                    start = end if len(att_outputs) == 1 else 0
                else:
                    outputs_embeds.append(None)

            inputs_embeds = outputs_embeds  # 更新为下一层输入

        # final norm
        outputs_embeds = []
        for i, hidden_states in enumerate(inputs_embeds):  # 3. 最终 LayerNorm
            if hidden_states is not None:
                out_emb = models[i].norm(hidden_states)
                outputs_embeds.append(out_emb)
            else:
                outputs_embeds.append(None)
        return outputs_embeds, past_key_values  # [vlm_out, expert_out]

    def get_attention_interface(self): # 获取注意力计算的 API；作用：解耦注意力计算方式，方便后续扩展
        attention_interface = self.eager_attention_forward  # 工厂方法
        return attention_interface  

    def eager_attention_forward(
        self, attention_mask, batch_size, head_dim, query_states, key_states, value_states
    ): # Transformer Multi-Head Attention 计算；eager 前缀，区别于 FlashAttention 等融合算子，这里是逐步骤显式计算（内存占用高但逻辑清晰）
        num_att_heads = self.num_attention_heads  # 1. GQA（分组查询注意力）：复制 K/V 头数匹配 Q 的头数
        num_key_value_heads = self.num_key_value_heads  # 例：Q 有 32 头，K/V 只有 8 头 → 每组 K/V 复制 4 次
        num_key_value_groups = num_att_heads // num_key_value_heads

        sequence_length = key_states.shape[1]

        key_states = key_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )  # [B, L, 8, 1, 64] → expand → [B, L, 8, 4, 64]
        key_states = key_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )  # 8*4=32，匹配 Q 的头数

        value_states = value_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )  # 和 key_states 一样的处理
        value_states = value_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )  # [B, L, 8, 4, 64] → [B, L, 32, 64]，和 key_states 一样的处理

        # Attention here is upcasted to float32 to match the original eager implementation.
        query_states = query_states.to(dtype=torch.float32)
        key_states = key_states.to(dtype=torch.float32)
        
        query_states = query_states.transpose(1, 2)  # 2. 转置为 [B, num_heads, L, head_dim] 做矩阵乘法 # [B, 32, L, 64]
        key_states = key_states.transpose(1, 2)  # [B, 32, L, 64]

        att_weights = torch.matmul(query_states, key_states.transpose(2, 3))  # 3. 计算注意力分数：Q × K^T / sqrt(d)  # [B, 32, L, L]
        att_weights *= head_dim**-0.5  # 缩放

        att_weights = att_weights.to(dtype=torch.float32)
        big_neg = torch.finfo(att_weights.dtype).min  # -2.3819763e38  # See gemma/modules.py
        masked_att_weights = torch.where(attention_mask[:, None, :, :], att_weights, big_neg)  # 4. 被掩码位置设极小值，保证 softmax 后接近 0
        probs = nn.functional.softmax(masked_att_weights, dim=-1)  # [B, 32, L, L]，每行和为1
        probs = probs.to(dtype=value_states.dtype)

        att_output = torch.matmul(probs, value_states.permute(0, 2, 1, 3))  # 5. 加权求和：概率 × V，# [B, 32, L, 64]

        att_output = att_output.permute(0, 2, 1, 3)  # 6. 还原形状；# [B, L, 32, 64]
        # we use -1 because sequence length can change  # [B, L, 2048]，合并所有头  
        att_output = att_output.reshape(batch_size, -1, num_key_value_heads * num_key_value_groups * head_dim)

        return att_output  # 多头结果拼接，供 o_proj 投影
