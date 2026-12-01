import torch
import torch.nn as nn
import models.clip as clip
from datasets.data_manager import DatasetManager
from torch.nn import functional as F
from tqdm import tqdm
from utils.evaluator import AccuracyEvaluator
from utils.finegrained_diagnostics import summarize_class_confusions
from utils.experiment_logger import log_metrics
from models.bimc import BiMC
from models.endpoint_calibration import EndpointCalibrator
from pathlib import Path
import numpy as np
import time
import json


class Runner:

    def __init__(self, cfg):
        self.cfg = cfg
        self.data_manager = DatasetManager(cfg,) 
        self.device = cfg.DEVICE.DEVICE_NAME

        self.model = BiMC(cfg, self.data_manager.template, self.device)

        # device
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)
            self.is_distributed = True
        else:
            self.is_distributed = False
            

        self.endpoint = (EndpointCalibrator(cfg.TRAINER.BiMC,cfg.DATASET.BETA,cfg.SEED)
                         if cfg.TRAINER.BiMC.ENDPOINT_MODE != 'off' else None)
        if self.endpoint is not None and (cfg.TRAINER.BiMC.VDT_MODE != 'endpoint' or cfg.TRAINER.BiMC.VDT_USE_VISUAL_ADAPTER):
            raise ValueError('Endpoint mode requires VDT_MODE=endpoint and no visual attention adapter')
        self.acc_list = []
        self.task_acc_list = []
        self.bias_history = []
        self.evaluator = AccuracyEvaluator(self.data_manager.class_index_in_task)


    def merge_dicts(self, dict_list):
        result = {}

        keys_to_merge = [
            'description_proto', 
            'description_features', 
            'vdt_features',
            'vdt_targets',
            'description_targets',
            'text_features', 
            'text_targets',
            'image_proto',
            'raw_visual_proto',
            'images_features', 
            'images_targets'
        ]

        for key in keys_to_merge:
            result[key] = torch.cat([d[key] for d in dict_list], dim=0)


        weights = [len(d['class_index']) for d in dict_list]


        cov_keys = [
            'cov_image',
        ]
        cov_sums = {key: torch.zeros_like(dict_list[0][key]) for key in cov_keys}
        weight_sum = sum(weights)

        for i, d in enumerate(dict_list):
            for key in cov_keys:
                cov_sums[key] += d[key] * weights[i]

        for key in cov_keys:
            if weight_sum > 0: 
                result[key] = cov_sums[key] / weight_sum

        return result



    @torch.no_grad()
    def run(self):
        print(f'Start inferencing on all tasks: [0, {self.data_manager.num_tasks - 1}]')
        state_dict_list = []
        for i in range(self.data_manager.num_tasks):
            self.model.eval()

            current_class_name = np.array(self.data_manager.class_names)[self.data_manager.class_index_in_task[i]]
            loader = self.data_manager.get_dataloader(i, source='train', mode='test', accumulate_past=False)            



            use_visual = self.cfg.TRAINER.BiMC.VDT_USE_VISUAL_ADAPTER
            current_state_dict = self.model.build_task_statistics(
                current_class_name, loader,
                class_index=self.data_manager.class_index_in_task[i],
                # In visual mode, apply BiMC calibration *after* attention
                # aggregation; otherwise preserve the original mean path.
                calibrate_novel_vision_proto=(
                    self.cfg.TRAINER.BiMC.VISION_CALIBRATION and not use_visual
                    and self.cfg.TRAINER.BiMC.ENDPOINT_MODE != 'visual'
                ),
            )

            core_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
            if i == 0:
                # Train text first so the fusion-trained Visual Adapter
                # can use a fixed, fully-trained text classifier. The visual
                # init and training RNG are isolated, preserving text-only
                # comparison results.
                core_model.train_base_text_adapter(current_state_dict)
                if use_visual:
                    core_model.train_base_visual_adapter(current_state_dict)
                    current_state_dict["image_proto"] = core_model.vdt_visual_prototypes(
                        current_state_dict, task_id=i
                    )
            elif use_visual:
                # Frozen visual adapter, new-class support images only.
                current_state_dict["image_proto"] = core_model.vdt_visual_prototypes(
                    current_state_dict, task_id=i
                )

            state_dict_list.append(current_state_dict)
            merged_state_dict = self.merge_dicts(state_dict_list)
            if i > 0 and self.cfg.TRAINER.BiMC.VDT_MODE in ("linear", "loop"):
                # Only current-session labeled 5-shot images supervise the
                # adapter; all seen text prototypes compete in the CE logits.
                core_model.train_incremental_text_adapter(
                    current_state_dict, merged_state_dict, task_id=i
                )
            if self.cfg.TRAINER.BiMC.VDT_MODE in ("linear", "loop"):
                core_model.text_adapter.eval()
                with torch.no_grad():
                    adapted_text, class_ids = core_model.vdt_prototypes(
                        merged_state_dict['vdt_features'],
                        merged_state_dict['vdt_targets']
                    )
                expected = torch.arange(len(adapted_text), device=class_ids.device)
                if not torch.equal(class_ids, expected):
                    raise ValueError("Unexpected class IDs for linear text prototypes")
                merged_state_dict['text_features'] = adapted_text

            if self.endpoint is not None:
                self.endpoint.update(current_state_dict,merged_state_dict,core_model,i)
                merged_state_dict["image_proto"]=torch.cat([s["image_proto"] for s in state_dict_list])
                merged_state_dict["text_features"]=torch.cat([s["text_features"] for s in state_dict_list])
                export=self.cfg.TRAINER.BiMC.ENDPOINT_EXPORT
                if export:
                    folder=Path(export)
                    folder.mkdir(parents=True,exist_ok=True)
                    torch.save({"session":i,"class_ids":torch.arange(len(self.endpoint.means)),
                                "visual_proto":F.normalize(self.endpoint.visual_bank,dim=-1).cpu(),
                                "text_proto":F.normalize(self.endpoint.text_bank,dim=-1).cpu(),
                                "visual_mean":self.endpoint.means.cpu(),"visual_diag_var":self.endpoint.vars.cpu()},
                               folder/("session_%02d.pt"%i))
            # Inference needs only prototypes, covariance and text.
            for key in ("images_features", "images_targets"):
                x = current_state_dict[key]
                current_state_dict[key] = x.new_empty((0, *x.shape[1:]))
                merged_state_dict.pop(key, None)
                del x
            start_time = time.time()
            acc = self.inference_task_covariance(i, merged_state_dict)
            end_time = time.time()
            elapsed_time = end_time - start_time
            print(f'+++++++++++  task {i}, time: {elapsed_time} ++++++++++++++++')

            print(f'=> Task [{i}], Acc: {acc["mean_acc"]:.3f}')
            self.acc_list.append(round(acc["mean_acc"], 3))
            self.task_acc_list.append(acc['task_acc'])
            self.bias_history.append(acc['bias'])
            forgetting = (sum(max(row[j] for row in self.task_acc_list[j:]) -
                              self.task_acc_list[-1][j] for j in range(i))/i
                          if i else 0.)
            print("FORGETTING_JSON:"+json.dumps({"session":i,"forgetting":forgetting}))
            print("BIAS_METRICS_JSON:" + json.dumps({"session": i, **acc['bias']}, sort_keys=True))
            if i == self.data_manager.num_tasks - 1:
                print("Final base acc:{:.2f} | Final novel mean acc:{:.2f} | Final harmonic acc:{:.2f}".format(
                    acc['base_avg_acc'], acc['inc_avg_acc'], acc['harmonic_acc']
                ))

            metrics = {
                'task_id': i,
                'mean_acc': acc['mean_acc'],
                'base_avg_acc': acc['base_avg_acc'],
                'inc_avg_acc': acc['inc_avg_acc'],
                'harmonic_acc': acc['harmonic_acc'],
                'elapsed_time': elapsed_time,
                'forgetting': forgetting,
            }
            # None in the base session is not a valid numeric SwanLab metric.
            for metric in ('base_to_novel_pct', 'novel_to_base_pct',
                           'base_to_novel_count', 'novel_to_base_count'):
                if acc['bias'][metric] is not None:
                    metrics[metric] = acc['bias'][metric]
            log_metrics(metrics, step=i)

        print(f'Final acc:{self.acc_list}')
        print('FINAL_BIAS_JSON:' + json.dumps(self.bias_history[-1], sort_keys=True))
        print('Task-wise acc:')
        for i, task_acc in enumerate(self.task_acc_list):
            print(f'task {i:2d}, acc:{task_acc}')
        log_metrics({
            'final_acc': self.acc_list[-1] if self.acc_list else 0.0,
            "avg_acc": sum(self.acc_list) / len(self.acc_list),
            
        })
    

    @torch.no_grad()
    def inference_task_covariance(self, task_id, state_dict):

        beta = self.cfg.DATASET.BETA

        image_proto = state_dict['image_proto']
        cov_image = state_dict['cov_image']
        text_features = state_dict['text_features']
        description_proto = state_dict['description_proto']
        description_features = state_dict['description_features']
        description_targets = state_dict['description_targets']

        num_base_class = len(self.data_manager.class_index_in_task[0])
        num_accumulated_class = max(self.data_manager.class_index_in_task[task_id]) + 1
        
        test_loader = self.data_manager.get_dataloader(task_id, source='test', mode='test')
        all_logits = []
        all_targets = []

        for i, batch in enumerate(tqdm(test_loader)):
            data, targets = self.parse_batch(batch)
            logits = self.model.forward_ours(data, num_accumulated_class, num_base_class,
                                                   image_proto, 
                                                   cov_image,
                                                   description_proto,
                                                   description_features, 
                                                   description_targets,
                                                   text_features,
                                                   beta=beta)

            all_logits.append(logits)
            all_targets.append(targets)

        all_logits = torch.cat(all_logits, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        eval_acc = self.evaluator.calc_accuracy(all_logits, all_targets, task_id)
        eval_acc['bias'] = self.evaluator.calc_base_novel_bias(all_logits, all_targets, task_id)
        # Only the final CUB200 session needs the full 200-way confusion
        # diagnostic; no test labels are used in any training path.
        if (self.cfg.DATASET.NAME.lower() == "cub200" and
                task_id == self.data_manager.num_tasks - 1):
            diagnostics = summarize_class_confusions(
                all_logits, all_targets, self.data_manager.class_names,
                self.data_manager.class_index_in_task[0], top_k=30
            )
            print("FINEGRAINED_DIAGNOSTICS_JSON:" + json.dumps(diagnostics, ensure_ascii=False))
 
        print(f"Test acc mean: {eval_acc['mean_acc']}, task-wise acc: {eval_acc['task_acc']}")
        return eval_acc
    

    def parse_batch(self, batch):
        data = batch['image']
        targets = batch['label']
        data = data.to(self.device)
        targets = targets.to(self.device)
        return data, targets
