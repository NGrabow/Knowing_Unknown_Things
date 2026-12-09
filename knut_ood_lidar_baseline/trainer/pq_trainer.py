import statistics
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import hydra
import MinkowskiEngine as ME
import numpy as np
import pytorch_lightning as pl
import torch
from sklearn.cluster import DBSCAN

from utils.utils import associate_instances, save_predictions
'''
Code adapted from https://github.com/kumuji/stu_dataset
'''

class PanopticSegmentation(pl.LightningModule):
    def __init__(self, config):
        super().__init__()

        self.config = config
        self.save_hyperparameters()
        # model
        self.model = hydra.utils.instantiate(config.model)
        self.optional_freeze = nullcontext

        matcher = hydra.utils.instantiate(config.matcher)
        weight_dict = {
            "loss_ce": matcher.cost_class,
            "loss_mask": matcher.cost_mask,
            "loss_dice": matcher.cost_dice,
            "loss_box": matcher.cost_box,
        }

        aux_weight_dict = {}
        for i in range(self.model.num_levels * self.model.num_decoders):
            aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)

        self.criterion = hydra.utils.instantiate(
            config.loss, matcher=matcher, weight_dict=weight_dict
        )
        # metrics
        self.class_evaluator = hydra.utils.instantiate(config.metric)
        self.last_seq = None

    def forward(self, x, raw_coordinates=None, is_eval=False):
        with self.optional_freeze():
            x = self.model(x, raw_coordinates=raw_coordinates, is_eval=is_eval)
        return x

    def training_step(self, batch, batch_idx):
        data, target = batch

        raw_coordinates = data.raw_coordinates
        data = ME.SparseTensor(
            coordinates=data.coordinates, features=data.features, device=self.device
        )

        output = self.forward(data, raw_coordinates=raw_coordinates)
        losses = self.criterion(output, target)

        for k in list(losses.keys()):
            if k in self.criterion.weight_dict:
                losses[k] *= self.criterion.weight_dict[k]
            else:
                # remove this loss if not specified in `weight_dict`
                losses.pop(k)

        logs = {f"train_{k}": v.detach().cpu().item() for k, v in losses.items()}

        logs["train_mean_loss_ce"] = statistics.mean(
            [item for item in [v for k, v in logs.items() if "loss_ce" in k]]
        )

        logs["train_mean_loss_mask"] = statistics.mean(
            [item for item in [v for k, v in logs.items() if "loss_mask" in k]]
        )

        logs["train_mean_loss_dice"] = statistics.mean(
            [item for item in [v for k, v in logs.items() if "loss_dice" in k]]
        )

        logs["train_mean_loss_box"] = statistics.mean(
            [item for item in [v for k, v in logs.items() if "loss_box" in k]]
        )

        self.log_dict(logs)
        return sum(losses.values())

    def test_step(self, batch, batch_idx):
        data, target = batch
        inverse_maps = data.inverse_maps
        # original_labels = data.original_labels
        raw_coordinates = data.raw_coordinates
        # num_points = data.num_points
        sequences = data.sequences

        data = ME.SparseTensor(
            coordinates=data.coordinates, features=data.features, device=self.device
        )
        output = self.forward(data, raw_coordinates=raw_coordinates, is_eval=True)

        def get_maxlogit(logit, mask, inv_map):
            confid = mask.float().sigmoid().matmul(logit)
            max_logit = torch.max(confid, dim=1).values[inv_map]
            max_logit = (max_logit * -1) + 1
            return max_logit

        def get_max_softmax(logit, mask, inv_map):
            confid = mask.float().sigmoid().matmul(logits)
            max_softmax = torch.max(torch.functional.F.softmax(confid.cpu()), dim=1).values[inv_map]
            max_softmax = (max_softmax*-1)+1
            return max_softmax

        def get_rba(logit, mask, inv_map):
            confid = mask.float().sigmoid().matmul(logit)
            rba = -confid.tanh().sum(dim=1)[inv_map]
            rba[rba < -1] = -1
            rba = rba + 1
            return rba
        pred_logits = output["pred_logits"][..., :-1]
        pred_masks = output["pred_masks"]

        save_path = Path(self.config.general.save_dir) / "prediction"
        for b_idx in range(len(pred_logits)):
            rba_score = get_rba(
                pred_logits[b_idx], pred_masks[b_idx], inverse_maps[b_idx]
            )

            # logits are shape [B, num_queries, num_classes]
            # masks are shape [B, num_queries, num_points]
            # where B is batch size

            ###Prediction
            logits = pred_logits[b_idx]
            masks = pred_masks[b_idx].sigmoid()

            point_logits = torch.matmul(masks, logits)
            probs = torch.softmax(point_logits, dim=-1)
            entropy = (-probs * torch.log(probs + 1e-8)).sum(dim=-1)
            max_softmax = get_max_softmax(pred_logits[b_idx], pred_masks[b_idx], inverse_maps[b_idx])
            base_path = save_path / f"{sequences[b_idx][0]}"
            rba_save_path = base_path / f"rba_{sequences[b_idx][1]}.txt"
            if not rba_save_path.parent.exists():
                rba_save_path.parent.mkdir(exist_ok=True, parents=True)
            np.savetxt(rba_save_path, rba_score.detach().cpu().numpy())

            entropy_save_path = base_path/f"entropy_{sequences[b_idx][1]}.txt"
            if not entropy_save_path.parent.exists():
                entropy_save_path.parent.mkdir(exist_ok=True, parents=True)
            np.savetxt(entropy_save_path,entropy[inverse_maps[b_idx]].detach().cpu().numpy())

            max_softmax_save_path = base_path/f"softmax_max_{sequences[b_idx][1]}.txt"
            if not max_softmax_save_path.parent.exists():
                max_softmax_save_path.parent.mkdir(exist_ok=True, parents=True)
            np.savetxt(max_softmax_save_path, max_softmax)
            # Save inlier predictions
            confid = pred_masks[b_idx].float().sigmoid().matmul(pred_logits[b_idx])
            sem_preds = torch.argmax(confid, dim=1)[inverse_maps[b_idx]].cpu().int().numpy()
            mask_preds = pred_masks[b_idx].float().sigmoid()[inverse_maps[b_idx]].cpu().numpy()
    
            # commented line below is used for SemanticKITTI indexing"
            sem_preds_path = base_path / f"sem_preds_{sequences[b_idx][1]}.txt"
            np.savetxt(sem_preds_path, sem_preds, fmt="%02i")

            softmax_preds_path = base_path / f"softmax_preds_{sequences[b_idx][1]}.txt"
            np.savetxt(softmax_preds_path, torch.softmax(logits, dim=-1).detach().cpu().numpy())

            objectness_preds_path = base_path / f"objectness_preds_{sequences[b_idx][1]}.txt"
            np.savetxt(objectness_preds_path, logits.exp().sum(dim=-1).detach().cpu().numpy())

            mask_preds_path = base_path / f"mask_preds_{sequences[b_idx][1]}.txt"
            np.savetxt(mask_preds_path, mask_preds) #, fmt="%02i")

        return {}


    def test_epoch_end(self, outputs):
        return {}

    def configure_optimizers(self):
        optimizer = hydra.utils.instantiate(
            self.config.optimizer, params=self.parameters()
        )
        if "steps_per_epoch" in self.config.scheduler.scheduler.keys():
            self.config.scheduler.scheduler.steps_per_epoch = len(
                self.train_dataloader()
            )
        lr_scheduler = hydra.utils.instantiate(
            self.config.scheduler.scheduler, optimizer=optimizer
        )
        scheduler_config = {"scheduler": lr_scheduler}
        scheduler_config.update(self.config.scheduler.pytorch_lightning_params)
        return [optimizer], [scheduler_config]

    def prepare_data(self):
        if self.trainer.testing:
            self.test_dataset = hydra.utils.instantiate(self.config.data.test_dataset)
            return

    def test_dataloader(self):
        c_fn = hydra.utils.instantiate(self.config.data.test_collation)
        return hydra.utils.instantiate(
            self.config.data.test_dataloader,
            self.test_dataset,
            collate_fn=c_fn,
        )
