# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Tuple

import torch
from torch import autograd
import torch.nn.functional as F

from fairseq import utils
from fairseq.dataclass import FairseqDataclass
from fairseq.models import BaseFairseqModel, register_model

from .wav2vec_u import Discriminator, Generator, RealData


@dataclass
class SegmentationConfig(FairseqDataclass):
    type: str = "NONE"
    subsample_rate: float = 0.25
    mean_pool: bool = True
    mean_pool_join: bool = False
    remove_zeros: bool = False


@dataclass
class Wav2vec_UConfig(FairseqDataclass):
    discriminator_kernel: int = 6
    discriminator_dilation: int = 1
    discriminator_dim: int = 384
    discriminator_causal: bool = True
    discriminator_linear_emb: bool = False
    discriminator_depth: int = 2
    discriminator_max_pool: bool = False
    discriminator_act_after_linear: bool = False
    discriminator_dropout: float = 0.0
    discriminator_spectral_norm: bool = False
    discriminator_weight_norm: bool = False

    generator_kernel: int = 4
    generator_dilation: int = 1
    generator_stride: int = 1
    generator_pad: int = -1
    generator_bias: bool = False
    generator_dropout: float = 0.1
    generator_batch_norm: int = 0
    generator_residual: bool = False
    generator_hidden_dim: int = 256
    generator_bottleneck_dim: int = 128
    generator_input_layer_norm: bool = False

    blank_weight: float = 0.0
    blank_mode: str = "add"
    blank_is_sil: bool = False
    no_softmax: bool = False
    adversarial_loss: str = "bce"

    smoothness_weight: float = 0.0
    smoothing: float = 0.0
    smoothing_one_sided: bool = False
    gradient_penalty: float = 0.0
    probabilistic_grad_penalty_slicing: bool = False
    code_penalty: float = 0.0
    mmi_weight: float = 0.0
    target_dim: int = 64
    target_downsample_rate: int = 1
    gumbel: bool = False
    hard_gumbel: bool = False
    temp: Tuple[float, float, float] = (2.0, 0.1, 0.99995)
    input_dim: int = 512

    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)


@register_model("wav2vec_u", dataclass=Wav2vec_UConfig)
class Wav2vec_U(BaseFairseqModel):
    def __init__(self, cfg: Wav2vec_UConfig, target_dict):
        super().__init__()
        self.cfg = cfg
        self.pad = target_dict.pad()
        self.eos = target_dict.eos()
        self.blank_index = target_dict.index("<SIL>") if cfg.blank_is_sil else 0
        assert self.blank_index != target_dict.unk()

        self.blank_weight = cfg.blank_weight
        self.blank_mode = cfg.blank_mode
        self.no_softmax = cfg.no_softmax
        self.smoothing = cfg.smoothing
        self.smoothing_one_sided = cfg.smoothing_one_sided
        self.gradient_penalty = cfg.gradient_penalty
        self.code_penalty = cfg.code_penalty
        self.smoothness_weight = cfg.smoothness_weight
        self.adversarial_loss = cfg.adversarial_loss.lower()
        self.gumbel = cfg.gumbel
        self.hard_gumbel = cfg.hard_gumbel
        self.max_temp, self.min_temp, self.temp_decay = cfg.temp
        self.curr_temp = self.max_temp
        self.update_num = 0

        if self.adversarial_loss not in {"bce", "wgan"}:
            raise ValueError(f"Unsupported adversarial_loss '{cfg.adversarial_loss}'. Use 'bce' or 'wgan'.")

        output_size = len(target_dict)
        self.generator = Generator(
            input_dim=cfg.input_dim,
            output_dim=output_size,
            kernel_size=cfg.generator_kernel,
            dropout=cfg.generator_dropout,
            dilation=cfg.generator_dilation,
            bias=cfg.generator_bias,
        )
        self.real_data = RealData(output_size, self.pad)
        self.discriminator = Discriminator(
            input_dim=output_size,
            hidden_dim=cfg.discriminator_dim,
            kernel_size=cfg.discriminator_kernel,
            depth=cfg.discriminator_depth,
            dropout=cfg.discriminator_dropout,
            max_pool=cfg.discriminator_max_pool,
            dilation=cfg.discriminator_dilation,
        )

        for p in self.generator.parameters():
            p.param_group = "generator"
        for p in self.discriminator.parameters():
            p.param_group = "discriminator"

    @classmethod
    def build_model(cls, cfg, task):
        return cls(cfg, task.target_dictionary)

    def upgrade_state_dict_named(self, state_dict, name):
        super().upgrade_state_dict_named(state_dict, name)

        prefix = f"{name}." if name else ""
        keys = list(state_dict.keys())
        for full_key in keys:
            if not full_key.startswith(prefix):
                continue
            key = full_key[len(prefix) :]
            new_key = None

            m = re.match(r"generator\.proj\.[01]\.(weight|bias)$", key)
            if m:
                new_key = f"generator.proj.conv.{m.group(1)}"

            m = re.match(r"discriminator\.net\.0\.(weight|bias)$", key)
            if m:
                new_key = f"discriminator.in_conv.conv.{m.group(1)}"

            m = re.match(r"discriminator\.net\.3\.(\d+)\.(weight|bias)$", key)
            if m:
                new_key = f"discriminator.hidden.{m.group(1)}.conv.{m.group(2)}"

            m = re.match(r"discriminator\.net\.4\.(weight|bias)$", key)
            if m:
                new_key = f"discriminator.out_conv.conv.{m.group(1)}"

            if new_key is None:
                continue

            full_new_key = prefix + new_key
            if full_new_key not in state_dict:
                state_dict[full_new_key] = state_dict[full_key]
            del state_dict[full_key]

    def set_num_updates(self, num_updates):
        super().set_num_updates(num_updates)
        self.update_num = num_updates
        self.curr_temp = max(self.max_temp * self.temp_decay ** num_updates, self.min_temp)

    def discrim_step(self, num_updates: int) -> bool:
        return num_updates % 2 == 1

    def get_groups_for_update(self, num_updates: int):
        return "discriminator" if self.discrim_step(num_updates) else "generator"

    def calc_gradient_penalty(self, real_x: torch.Tensor, fake_x: torch.Tensor):
        b_size = min(real_x.size(0), fake_x.size(0))
        t_size = min(real_x.size(1), fake_x.size(1))
        real_x = real_x[:b_size, :t_size]
        fake_x = fake_x[:b_size, :t_size]

        alpha = torch.rand(b_size, t_size, 1, device=real_x.device)
        interpolates = alpha * real_x + (1.0 - alpha) * fake_x.detach()
        interpolates.requires_grad_(True)

        disc_interpolates = self.discriminator(interpolates, None)
        gradients = autograd.grad(
            outputs=disc_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(disc_interpolates),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.reshape(gradients.size(0), -1)
        return ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()

    def _compute_code_stats(self, dense_logits: torch.Tensor):
        if dense_logits.numel() == 0:
            return None, None

        probs = dense_logits.float().softmax(-1)
        avg_probs = probs.mean(dim=(0, 1))
        prob_ppl = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-7), dim=-1))

        hard_idx = dense_logits.argmax(dim=-1)
        hard = F.one_hot(hard_idx, num_classes=dense_logits.size(-1)).float()
        hard_probs = hard.mean(dim=(0, 1))
        code_ppl = torch.exp(-torch.sum(hard_probs * torch.log(hard_probs + 1e-7), dim=-1))
        return code_ppl, prob_ppl

    def _sample_fake_distribution(self, dense_logits: torch.Tensor):
        if self.no_softmax:
            return dense_logits
        if self.training and self.gumbel:
            return F.gumbel_softmax(dense_logits.float(), tau=self.curr_temp, hard=self.hard_gumbel).type_as(dense_logits)
        return dense_logits.softmax(-1)

    def get_logits(self, net_output: Optional[Dict[str, List[Optional[torch.Tensor]]]], normalize: bool = False):
        logits = net_output["logits"]
        if self.blank_weight != 0:
            logits = logits.clone()
            if self.blank_mode == "add":
                logits[..., self.blank_index] += self.blank_weight
            elif self.blank_mode == "set":
                logits[..., self.blank_index] = self.blank_weight
            else:
                raise ValueError(f"invalid blank mode: {self.blank_mode}")

        padding = net_output["padding_mask"]
        if padding is not None and padding.any():
            logits = logits.clone()
            logits[padding] = float("-inf")
            pad_logits = logits[padding]
            pad_logits[..., self.blank_index] = float("inf")
            logits[padding] = pad_logits

        if normalize:
            logits = utils.log_softmax(logits.float(), dim=-1)
        return logits.transpose(0, 1)

    def get_normalized_probs(
        self,
        net_output: Tuple[torch.Tensor, Optional[Dict[str, List[Optional[torch.Tensor]]]]],
        log_probs: bool,
        sample: Optional[Dict[str, torch.Tensor]] = None,
    ):
        logits = self.get_logits(net_output)
        probs = super().get_normalized_probs(logits, log_probs, sample)
        return probs.transpose(0, 1)

    def _compute_adversarial_losses(
        self,
        fake_scores: torch.Tensor,
        real_scores: torch.Tensor,
        d_step: bool,
        fake_smooth: float,
        real_smooth: float,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.adversarial_loss == "wgan":
            if d_step:
                return fake_scores.sum(), -real_scores.sum()
            return -fake_scores.sum(), None

        if d_step:
            loss_dense = F.binary_cross_entropy_with_logits(
                fake_scores,
                fake_scores.new_ones(fake_scores.shape) - fake_smooth,
                reduction="sum",
            )
            loss_token = F.binary_cross_entropy_with_logits(
                real_scores,
                real_scores.new_zeros(real_scores.shape) + real_smooth,
                reduction="sum",
            )
            return loss_dense, loss_token

        loss_dense = F.binary_cross_entropy_with_logits(
            fake_scores,
            fake_scores.new_zeros(fake_scores.shape) + fake_smooth,
            reduction="sum",
        )
        return loss_dense, None

    def _compute_adversarial_accuracy(self, fake_scores: torch.Tensor, real_scores: torch.Tensor, d_step: bool):
        if self.adversarial_loss == "wgan":
            if d_step:
                acc_dense = (fake_scores < 0).float().mean()
                acc_token = (real_scores > 0).float().mean()
            else:
                acc_dense = (fake_scores > 0).float().mean()
                acc_token = None
            return acc_dense, acc_token

        fake_target = torch.ones_like(fake_scores) if d_step else torch.zeros_like(fake_scores)
        acc_dense = (torch.sigmoid(fake_scores) > 0.5).eq(fake_target.bool()).float().mean()
        acc_token = None
        if d_step:
            real_target = torch.zeros_like(real_scores)
            acc_token = (torch.sigmoid(real_scores) > 0.5).eq(real_target.bool()).float().mean()
        return acc_dense, acc_token

    def forward(
        self,
        features: torch.Tensor,
        padding_mask: torch.Tensor,
        random_label: Optional[torch.Tensor] = None,
        dense_x_only: bool = False,
        segment: bool = True,
        aux_target: Optional[torch.Tensor] = None,
    ):
        _ = (segment, aux_target)
        dense_logits, dense_padding_mask = self.generator(features, padding_mask)
        code_ppl, prob_ppl = self._compute_code_stats(dense_logits)
        dense_x = dense_logits if (dense_x_only and self.no_softmax) else self._sample_fake_distribution(dense_logits)

        if dense_x_only:
            return {"logits": dense_x, "padding_mask": dense_padding_mask}

        real_x, real_padding_mask = self.real_data(random_label)
        if real_x is None:
            return {"logits": dense_x, "padding_mask": dense_padding_mask}

        fake_scores = self.discriminator(dense_x, dense_padding_mask)
        real_scores = self.discriminator(real_x, real_padding_mask)

        sample_size = features.size(0)
        d_step = self.discrim_step(self.update_num)
        fake_smooth = 0.0 if self.smoothing_one_sided else self.smoothing
        real_smooth = self.smoothing
        loss_dense, loss_token = self._compute_adversarial_losses(fake_scores, real_scores, d_step, fake_smooth, real_smooth)

        grad_pen = None
        code_pen = None
        smoothness = None
        if d_step and self.training and self.gradient_penalty > 0:
            grad_pen = self.calc_gradient_penalty(real_x, dense_x) * self.gradient_penalty
        if not d_step:
            if self.code_penalty > 0 and prob_ppl is not None:
                num_vars = dense_x.size(-1)
                code_pen = ((num_vars - prob_ppl) / num_vars) * sample_size * self.code_penalty
            if self.smoothness_weight > 0 and dense_logits.size(1) > 1:
                diffs = (dense_logits[:, 1:] - dense_logits[:, :-1]).pow(2)
                diffs = diffs.masked_fill(dense_padding_mask[:, 1:].unsqueeze(-1), 0.0)
                smoothness = diffs.mean() * sample_size * self.smoothness_weight

        accuracy_dense, accuracy_token = self._compute_adversarial_accuracy(fake_scores, real_scores, d_step)
        suffix = "_d" if d_step else "_g"
        return {
            "losses": {
                "grad_pen": grad_pen,
                "code_pen": code_pen,
                "smoothness": smoothness,
                "mmi": None,
                "dense" + suffix: loss_dense,
                "token" + suffix: loss_token,
            },
            "temp": self.curr_temp,
            "code_ppl": code_ppl,
            "prob_ppl": prob_ppl,
            "d_steps": int(d_step),
            "sample_size": sample_size,
            "accuracy_dense": accuracy_dense,
            "accuracy_token": accuracy_token,
        }
