import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .models import (
    ConditionalAutoEncoder,
    ConditionalOneStepDenoiser,
    DiffusionMLP,
    GaussianDiffusion,
    GCNEncoder,
)
from .utils import (
    count_trainable_parameters,
    save_checkpoint,
    save_history,
    save_metrics_json,
)


def pair_predict(user, pos, neg):
    return torch.sum(user * pos, dim=-1) - torch.sum(user * neg, dim=-1)


class Trainer:
    def __init__(self, args, data_module, logger):
        self.args = args
        self.data = data_module
        self.logger = logger
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.train_loader = data_module.train_loader
        self.val_loader = data_module.val_loader
        self.test_loader = data_module.test_loader
        self.n_user = data_module.n_user
        self.n_item = data_module.n_item

        self.ui_graph = data_module.ui_graph.to(self.device)
        self.uu_graph = data_module.uu_graph.to(self.device)
        self.clean_uu_graph = data_module.clean_uu_graph.to(self.device)
        self.user_degrees = data_module.user_degrees.to(self.device)
        self.user_out_degrees = data_module.user_out_degrees.to(self.device)
        self.user_total_degrees = data_module.user_total_degrees.to(self.device)

        self.user_text_emb = None
        if args.use_text == 1:
            if data_module.user_text_emb is None:
                raise ValueError('use_text=1 but no text embeddings were loaded.')
            self.user_text_emb = data_module.user_text_emb.to(self.device)

        self.condition_user_map = torch.arange(self.n_user, device=self.device)
        if args.recovery_condition_mode == 'shuffle':
            generator = torch.Generator(device='cpu')
            generator.manual_seed(args.seed + 104729)
            self.condition_user_map = torch.randperm(self.n_user, generator=generator).to(self.device)

        self.encoder = GCNEncoder(args, self.n_user, self.n_item).to(self.device)
        self.diffusion_process = GaussianDiffusion(
            args.noise_schedule,
            args.noise_scale,
            args.noise_min,
            args.noise_max,
            args.steps,
            self.device,
        ).to(self.device)
        self.recovery_model = self._build_recovery_model()

        self.optimizer_main = torch.optim.Adam(self.encoder.parameters(), lr=args.lr, weight_decay=0)
        self.optimizer_recovery = None
        self.scheduler_recovery = None
        if self.recovery_model is not None:
            self.optimizer_recovery = torch.optim.Adam(self.recovery_model.parameters(), lr=args.difflr, weight_decay=0)
            self.scheduler_recovery = torch.optim.lr_scheduler.StepLR(
                self.optimizer_recovery, step_size=args.decay_step, gamma=args.decay
            )
        self.scheduler_main = torch.optim.lr_scheduler.StepLR(
            self.optimizer_main, step_size=args.decay_step, gamma=args.decay
        )

        self.best_ckpt_path = os.path.join(args.model_dir, f'{args.save_name}.pth')
        self.history_path = os.path.join(args.history_dir, args.dataset, f'{args.save_name}.his')
        self.metrics_path = os.path.join(args.history_dir, args.dataset, f'{args.save_name}_metrics.json')

        self.history = {'train_loss': [], 'val': [], 'test': None}

    def _build_recovery_model(self):
        cond_dim = self.args.n_hid if self.args.use_text == 1 else 0
        if self.args.recovery_type == 'none':
            return None
        if self.args.recovery_type == 'diffusion':
            output_dims = [self.args.dims] + [self.args.n_hid]
            input_dims = output_dims[::-1]
            return DiffusionMLP(
                input_dims,
                output_dims,
                self.args.emb_size,
                cond_dim=cond_dim,
                time_type=self.args.time_type,
                norm=self.args.norm,
                dropout=self.args.dropout,
            ).to(self.device)
        if self.args.recovery_type == 'mlp':
            return ConditionalOneStepDenoiser(
                dim=self.args.n_hid,
                cond_dim=cond_dim,
                time_emb_dim=self.args.emb_size,
                hidden_mult=self.args.recovery_hidden_mult,
                dropout=self.args.dropout,
            ).to(self.device)
        if self.args.recovery_type == 'autoencoder':
            return ConditionalAutoEncoder(
                dim=self.args.n_hid,
                cond_dim=cond_dim,
                time_emb_dim=self.args.emb_size,
                hidden_mult=self.args.recovery_hidden_mult,
                bottleneck=self.args.recovery_bottleneck,
                dropout=self.args.dropout,
            ).to(self.device)
        raise ValueError(f'Unknown recovery_type={self.args.recovery_type}')

    def _get_text_batch(self, user_idx, aux):
        if self.args.use_text != 1 or aux['text_proj'] is None:
            return None
        return aux['text_proj'][user_idx]

    def _get_cond_batch(self, user_idx, aux):
        if self.args.use_text != 1 or aux['text_proj'] is None:
            return None
        if self.args.recovery_condition_mode == 'uncond':
            return None
        cond_idx = user_idx
        if self.args.recovery_condition_mode == 'shuffle':
            cond_idx = self.condition_user_map[user_idx]
        return aux['text_proj'][cond_idx] * self.args.cond_scale

    def _use_cfg(self, cond_batch) -> bool:
        return (
            self.args.recovery_type == 'diffusion'
            and self.args.use_cfg == 1
            and cond_batch is not None
            and self.args.recovery_condition_mode != 'uncond'
        )

    def _get_diff_residual_scale(self, user_idx):
        if self.args.use_degree_diff_residual != 1:
            return torch.ones((user_idx.shape[0], 1), device=self.device, dtype=torch.float32)
        degrees = (
            self.user_total_degrees[user_idx]
            if self.args.degree_diff_use_total == 1
            else self.user_out_degrees[user_idx]
        )
        scale = torch.exp(-self.args.degree_diff_alpha * torch.log(degrees + 1.0))
        scale = torch.clamp(scale, min=self.args.degree_diff_min, max=self.args.degree_diff_max)
        return scale.unsqueeze(-1)

    def _align_loss(self, user_vec, text_vec, user_idx, temperature=0.07):
        if text_vec is None or self.args.align_weight <= 0:
            return user_vec.new_tensor(0.0)
        text_vec = text_vec.detach()
        user_vec = F.normalize(user_vec, dim=-1)
        text_vec = F.normalize(text_vec, dim=-1)
        logits = torch.matmul(user_vec, text_vec.T) / temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        base_loss = torch.nn.CrossEntropyLoss(reduction='none')(logits, labels)
        if self.args.degree_alpha > 0.0:
            batch_degrees = self.user_degrees[user_idx]
            adaptive_weights = torch.exp(-self.args.degree_alpha * torch.log(batch_degrees + 1.0))
            return (base_loss * adaptive_weights).mean()
        return base_loss.mean()

    def _current_align_weight(self, epoch):
        warmup_epochs = 5
        hold_epochs = 25
        if epoch <= warmup_epochs:
            return self.args.align_weight * (epoch / max(1, warmup_epochs))
        if epoch <= hold_epochs:
            return self.args.align_weight
        progress = (epoch - hold_epochs) / max(1, self.args.max_decay_epochs - hold_epochs)
        progress = min(progress, 1.0)
        return self.args.align_weight * 0.5 * (1.0 + np.cos(np.pi * progress))

    def _recovery_train(self, social_batch, cond_batch):
        zero = social_batch.new_tensor(0.0)
        if self.recovery_model is None:
            return social_batch, zero

        if self.args.recovery_type == 'diffusion':
            terms = self.diffusion_process.calculate_losses(
                self.recovery_model,
                social_batch,
                reweight=self.args.reweight,
                cond_emb=cond_batch,
                cond_drop_prob=(self.args.cond_dropout if self._use_cfg(cond_batch) else 0.0),
            )
            return terms['pred_xstart'], terms['loss'].mean()

        batch_size = social_batch.shape[0]
        timesteps = torch.randint(0, self.args.steps, (batch_size,), device=self.device).long()
        noisy = self.diffusion_process.q_sample(social_batch, timesteps, torch.randn_like(social_batch))
        pred = self.recovery_model(noisy, timesteps, cond_emb=cond_batch)
        mse = F.mse_loss(pred, social_batch, reduction='none').mean(dim=-1)
        if self.args.reweight:
            mse = mse * (1.0 + timesteps.float() / float(self.args.steps))
        return pred, mse.mean()

    def _recover_inference(self, social_batch, cond_batch):
        if self.recovery_model is None:
            return social_batch

        if self.args.recovery_type == "diffusion":
            return self.diffusion_process.p_sample(
                self.recovery_model,
                social_batch,
                steps=self.args.sampling_steps,
                sampling_noise=self.args.sampling_noise,
                cond_emb=cond_batch,
                use_cfg=self._use_cfg(cond_batch),
                cfg_scale=self.args.cfg_scale,
                legacy_cfg_rescale=self.args.legacy_cfg_rescale,
            )

        # MLP and AutoEncoder are trained on q(x_t | x_0).
        # Construct the same type of input at inference time.
        effective_steps = (
            self.args.sampling_steps
            if self.args.sampling_steps > 0
            else self.args.steps
        )
        effective_steps = min(
            effective_steps,
            self.args.steps,
        )
        start_step = max(0, effective_steps - 1)

        timesteps = torch.full(
            (social_batch.shape[0],),
            start_step,
            device=self.device,
            dtype=torch.long,
        )

        if self.args.sampling_noise:
            initial_noise = torch.randn_like(social_batch)
        else:
            initial_noise = torch.zeros_like(social_batch)

        noisy_social = self.diffusion_process.q_sample(
            social_batch,
            timesteps,
            initial_noise,
        )

        return self.recovery_model(
            noisy_social,
            timesteps,
            cond_emb=cond_batch,
        )

    def _fuse_social(self, base_user, raw_social, recovered_social, user_idx):
        if self.args.user_branch_mode != 'full' or self.args.social_fusion_mode == 'none':
            return base_user
        social = raw_social if self.args.social_fusion_mode == 'raw' else recovered_social
        scale = self._get_diff_residual_scale(user_idx)
        return base_user + self.args.diff_pred_weight * scale * social

    def train(self):
        best_score = -float('inf')
        best_epoch = 0
        patience_counter = 0
        start_time = time.time()

        self.logger.info(vars(self.args))
        self.logger.info(f'Social noise info: {self.data.social_noise_info}')
        self.logger.info(
            f'Checkpoint selection uses validation NDCG@{self.args.selection_k}; '
            'the test split is evaluated only after training.'
        )

        for epoch in range(1, self.args.n_epoch + 1):
            epoch_loss = self.train_one_epoch(epoch)
            self.history['train_loss'].append(epoch_loss)
            self.logger.info(f'Epoch {epoch} | loss: {epoch_loss}')

            if epoch % self.args.eval_interval != 0:
                continue

            val_metrics, _ = self.evaluate(self.val_loader)
            self.history['val'].append({'epoch': epoch, 'metrics': val_metrics})
            score = val_metrics[self.args.selection_k]['ndcg']

            metric_str = ' | '.join(
                [
                    f'Val Recall@{k}: {val_metrics[k]["recall"]:.6f}, '
                    f'Val NDCG@{k}: {val_metrics[k]["ndcg"]:.6f}'
                    for k in self.args.topks
                ]
            )
            self.logger.info(metric_str)

            if score > best_score:
                best_score = score
                best_epoch = epoch
                patience_counter = 0
                save_checkpoint(
                    self.encoder,
                    self.recovery_model,
                    self.optimizer_main,
                    self.optimizer_recovery,
                    self.best_ckpt_path,
                )
            else:
                patience_counter += 1

            save_history(self.history, self.history_path)

            if patience_counter >= self.args.patience:
                self.logger.info(f'Early stopping triggered at epoch {epoch}. Best epoch: {best_epoch}.')
                break

        train_seconds = time.time() - start_time
        self.logger.info(f'Training finished in {train_seconds:.2f} seconds.')
        self.logger.info(f'Best validation epoch: {best_epoch}.')

        if os.path.exists(self.best_ckpt_path):
            checkpoint = torch.load(self.best_ckpt_path, map_location=self.device)
            self.encoder.load_state_dict(checkpoint['model_state'])
            if self.recovery_model is not None and checkpoint.get('recovery_state') is not None:
                self.recovery_model.load_state_dict(checkpoint['recovery_state'])
        else:
            self.logger.warning('Best checkpoint was not found. Current model parameters will be used for test evaluation.')

        test_start = time.time()
        test_metrics, test_user_count = self.evaluate(self.test_loader)
        test_seconds = time.time() - test_start
        diagnostics = self.compute_diagnostics() if self.args.save_diagnostics == 1 else None

        self.history['test'] = test_metrics
        save_history(self.history, self.history_path)
        result_payload = {
            'dataset': self.args.dataset,
            'variant': self.args.variant,
            'seed': self.args.seed,
            'best_epoch': best_epoch,
            'best_val_ndcg': best_score,
            'selection_k': self.args.selection_k,
            'test': test_metrics,
            'test_user_count': test_user_count,
            'runtime': {
                'train_seconds': train_seconds,
                'test_seconds': test_seconds,
                'milliseconds_per_test_user': 1000.0 * test_seconds / max(test_user_count, 1),
            },
            'parameters': {
                'encoder_trainable': count_trainable_parameters(self.encoder),
                'recovery_trainable': count_trainable_parameters(self.recovery_model),
                'total_trainable': count_trainable_parameters(self.encoder) + count_trainable_parameters(self.recovery_model),
            },
            'social_noise': self.data.social_noise_info,
            'diagnostics': diagnostics,
            'args': vars(self.args),
        }
        save_metrics_json(result_payload, self.metrics_path)

        for k in self.args.topks:
            self.logger.info(
                f'Test Recall@{k}: {test_metrics[k]["recall"]:.6f}, '
                f'Test NDCG@{k}: {test_metrics[k]["ndcg"]:.6f}'
            )
        if diagnostics is not None:
            self.logger.info(f'Diagnostics: {diagnostics}')

        return result_payload

    def train_one_epoch(self, epoch):
        self.encoder.train()
        if self.recovery_model is not None:
            self.recovery_model.train()
        self.train_loader.dataset.negative_sampling(self.n_item)

        epoch_losses = {'total': 0.0, 'bpr': 0.0, 'reg': 0.0, 'recovery': 0.0, 'align': 0.0}

        for batch in tqdm(self.train_loader, leave=False):
            user_idx, pos_idx, neg_idx = [x.long().to(self.device) for x in batch]
            batch_size = user_idx.shape[0]

            ui_embeds, uu_embeds, aux = self.encoder(
                self.ui_graph,
                self.uu_graph,
                user_text_emb=self.user_text_emb,
            )
            user_embed = ui_embeds[:self.n_user]
            item_embed = ui_embeds[self.n_user:]

            if self.args.user_branch_mode == 'ui_only':
                base_user = user_embed[user_idx]
            elif self.args.user_branch_mode == 'uu_only':
                base_user = uu_embeds[user_idx]
            else:
                base_user = user_embed[user_idx]
            pos = item_embed[pos_idx]
            neg = item_embed[neg_idx]

            text_batch = self._get_text_batch(user_idx, aux)
            cond_batch = self._get_cond_batch(user_idx, aux)
            raw_social = uu_embeds[user_idx]
            recovered_social, recovery_loss = self._recovery_train(raw_social, cond_batch)
            user = self._fuse_social(base_user, raw_social, recovered_social, user_idx)

            align_loss = user.new_tensor(0.0)
            if self.args.use_text == 1:
                align_loss = self._align_loss(user_embed[user_idx], text_batch, user_idx)
                align_loss = align_loss * self._current_align_weight(epoch)

            score_diff = pair_predict(user, pos, neg)
            bpr_loss = -(score_diff).sigmoid().clamp_min(1e-12).log().sum() / batch_size
            reg_loss = (
                (torch.norm(user) ** 2 + torch.norm(pos) ** 2 + torch.norm(neg) ** 2) * self.args.reg
            ) / batch_size
            loss = bpr_loss + reg_loss + self.args.recovery_loss_weight * recovery_loss + align_loss

            self.optimizer_main.zero_grad()
            if self.optimizer_recovery is not None:
                self.optimizer_recovery.zero_grad()
            loss.backward()
            self.optimizer_main.step()
            if self.optimizer_recovery is not None:
                self.optimizer_recovery.step()

            epoch_losses['total'] += loss.item()
            epoch_losses['bpr'] += bpr_loss.item()
            epoch_losses['reg'] += reg_loss.item()
            epoch_losses['recovery'] += recovery_loss.item()
            epoch_losses['align'] += align_loss.item()

        self.scheduler_main.step()
        if self.scheduler_recovery is not None:
            self.scheduler_recovery.step()

        num_batches = max(len(self.train_loader), 1)
        return {key: value / num_batches for key, value in epoch_losses.items()}

    @staticmethod
    def _calc_batch_metrics(top_locs, test_locations, batch_ids, topks):
        result = {k: {'recall': 0.0, 'ndcg': 0.0} for k in topks}
        for row_idx in range(len(batch_ids)):
            ranking = list(top_locs[row_idx])
            gt_items = test_locations[batch_ids[row_idx]]
            num_gt = len(gt_items)
            for k in topks:
                top_items = ranking[:k]
                max_dcg = np.sum([np.reciprocal(np.log2(loc + 2)) for loc in range(min(num_gt, k))])
                recall = 0.0
                dcg = 0.0
                for item in gt_items:
                    if item in top_items:
                        recall += 1
                        dcg += np.reciprocal(np.log2(top_items.index(item) + 2))
                result[k]['recall'] += recall / num_gt
                result[k]['ndcg'] += dcg / max_dcg
        return result

    def evaluate(self, dataloader) -> Tuple[Dict, int]:
        self.encoder.eval()
        if self.recovery_model is not None:
            self.recovery_model.eval()
        aggregated = {k: {'recall': 0.0, 'ndcg': 0.0} for k in self.args.topks}
        num_users = len(dataloader.dataset)

        with torch.no_grad():
            ui_embeds, uu_embeds, aux = self.encoder(
                self.ui_graph,
                self.uu_graph,
                user_text_emb=self.user_text_emb,
            )
            user_embed = ui_embeds[:self.n_user]
            item_embed = ui_embeds[self.n_user:]

            for batch in tqdm(dataloader, leave=False):
                user_idx, train_mask = batch
                user_idx = user_idx.long().to(self.device)
                train_mask = train_mask.to(self.device)

                if self.args.user_branch_mode == 'ui_only':
                    base_user = user_embed[user_idx]
                elif self.args.user_branch_mode == 'uu_only':
                    base_user = uu_embeds[user_idx]
                else:
                    base_user = user_embed[user_idx]

                raw_social = uu_embeds[user_idx]
                cond_batch = self._get_cond_batch(user_idx, aux)
                recovered_social = self._recover_inference(raw_social, cond_batch)
                user = self._fuse_social(base_user, raw_social, recovered_social, user_idx)

                all_preds = torch.mm(user, item_embed.t()) * (1 - train_mask) - train_mask * 1e8
                _, top_locs = torch.topk(all_preds, max(self.args.topks))
                batch_result = self._calc_batch_metrics(
                    top_locs.cpu().numpy(),
                    dataloader.dataset.tstLocs,
                    user_idx.cpu().numpy(),
                    self.args.topks,
                )
                for k in self.args.topks:
                    aggregated[k]['recall'] += batch_result[k]['recall']
                    aggregated[k]['ndcg'] += batch_result[k]['ndcg']

        for k in self.args.topks:
            aggregated[k]['recall'] /= max(num_users, 1)
            aggregated[k]['ndcg'] /= max(num_users, 1)
        return aggregated, num_users

    @staticmethod
    def _mean_cosine(a, b):
        return F.cosine_similarity(a, b, dim=-1).mean().item()

    @staticmethod
    def _mean_l2(a, b):
        return torch.norm(a - b, dim=-1).mean().item()

    def compute_diagnostics(self):
        """Compare clean and perturbed graphs at identical stages."""
        self.encoder.eval()

        if self.recovery_model is not None:
            self.recovery_model.eval()

        with torch.no_grad():
            ui_active, uu_active, aux_active = self.encoder(
                self.ui_graph,
                self.uu_graph,
                user_text_emb=self.user_text_emb,
            )

            ui_clean, uu_clean, aux_clean = self.encoder(
                self.ui_graph,
                self.clean_uu_graph,
                user_text_emb=self.user_text_emb,
            )

            all_users = torch.arange(
                self.n_user,
                device=self.device,
            )

            ui_user_active = ui_active[:self.n_user]
            ui_user_clean = ui_clean[:self.n_user]

            cond_active = self._get_cond_batch(
                all_users,
                aux_active,
            )
            cond_clean = self._get_cond_batch(
                all_users,
                aux_clean,
            )

            recovered_active = self._recover_inference(
                uu_active,
                cond_active,
            )
            recovered_clean = self._recover_inference(
                uu_clean,
                cond_clean,
            )

            fused_active = self._fuse_social(
                ui_user_active,
                uu_active,
                recovered_active,
                all_users,
            )
            fused_clean = self._fuse_social(
                ui_user_clean,
                uu_clean,
                recovered_clean,
                all_users,
            )

            raw_cosine = self._mean_cosine(
                uu_active,
                uu_clean,
            )
            recovered_cosine = self._mean_cosine(
                recovered_active,
                recovered_clean,
            )
            fused_cosine = self._mean_cosine(
                fused_active,
                fused_clean,
            )

            raw_l2 = self._mean_l2(
                uu_active,
                uu_clean,
            )
            recovered_l2 = self._mean_l2(
                recovered_active,
                recovered_clean,
            )
            fused_l2 = self._mean_l2(
                fused_active,
                fused_clean,
            )

            active_correction_norm = torch.norm(
                recovered_active - uu_active,
                dim=-1,
            ).mean().item()

            clean_correction_norm = torch.norm(
                recovered_clean - uu_clean,
                dim=-1,
            ).mean().item()

            result = {
                # New stage-matched metrics.
                "raw_active_clean_cosine": raw_cosine,
                "recovered_active_clean_cosine": recovered_cosine,
                "fused_active_clean_cosine": fused_cosine,

                "raw_active_clean_l2": raw_l2,
                "recovered_active_clean_l2": recovered_l2,
                "fused_active_clean_l2": fused_l2,

                "recovered_similarity_gain": (
                    recovered_cosine - raw_cosine
                ),
                "recovered_l2_reduction": (
                    raw_l2 - recovered_l2
                ),

                "fused_similarity_gain": (
                    fused_cosine - raw_cosine
                ),
                "fused_l2_reduction": (
                    raw_l2 - fused_l2
                ),

                "active_correction_norm": (
                    active_correction_norm
                ),
                "clean_correction_norm": (
                    clean_correction_norm
                ),

                "ui_active_clean_cosine": (
                    self._mean_cosine(
                        ui_user_active,
                        ui_user_clean,
                    )
                ),

                # Backward-compatible aliases for the existing
                # result-summary script.
                "raw_to_clean_cosine": raw_cosine,
                "recovered_to_clean_cosine": (
                    recovered_cosine
                ),
                "raw_to_clean_l2": raw_l2,
                "recovered_to_clean_l2": recovered_l2,
                "clean_similarity_gain": (
                    recovered_cosine - raw_cosine
                ),
                "clean_l2_reduction": (
                    raw_l2 - recovered_l2
                ),
                "correction_norm": active_correction_norm,
            }

            text_proj = aux_active.get("text_proj")

            if text_proj is not None:
                result["raw_active_to_text_cosine"] = (
                    self._mean_cosine(
                        uu_active,
                        text_proj,
                    )
                )

                result[
                    "recovered_active_to_text_cosine"
                ] = self._mean_cosine(
                    recovered_active,
                    text_proj,
                )

            # Diagnostic-only condition sensitivity.
            # These values should be greater than zero after the
            # conditional branch is successfully activated.
            if (
                self.recovery_model is not None
                and text_proj is not None
                and self.args.recovery_condition_mode == "text"
            ):
                uncond_recovered = (
                    self._recover_inference(
                        uu_active,
                        None,
                    )
                )

                shuffled_indices = torch.roll(
                    all_users,
                    shifts=1,
                )
                shuffled_condition = (
                    text_proj[shuffled_indices]
                    * self.args.cond_scale
                )

                shuffled_recovered = (
                    self._recover_inference(
                        uu_active,
                        shuffled_condition,
                    )
                )

                result[
                    "correct_vs_uncond_recovery_l2"
                ] = torch.norm(
                    recovered_active - uncond_recovered,
                    dim=-1,
                ).mean().item()

                result[
                    "correct_vs_shuffled_recovery_l2"
                ] = torch.norm(
                    recovered_active - shuffled_recovered,
                    dim=-1,
                ).mean().item()

            return result
