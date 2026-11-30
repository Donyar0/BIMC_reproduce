import torch
import torch.nn as nn
import models.clip as clip
from datasets.data_manager import DatasetManager
from torch.nn import functional as F
from tqdm import tqdm
from utils.evaluator import AccuracyEvaluator
from utils.experiment_logger import log_metrics
from models.bimc import BiMC
from models.mm_flow import MMFlow
from models.distribution_decision import fuse_descriptions, BalancedRidge
import numpy as np
import time


class Runner:

    def __init__(self, cfg):
        self.cfg = cfg
        self.data_manager = DatasetManager(cfg,) 
        self.device = cfg.DEVICE.DEVICE_NAME

        self.model = BiMC(cfg, self.data_manager.template, self.device)

        # device
        device_count = torch.cuda.device_count()
        if device_count > 1 and not (cfg.TRAINER.MM_FLOW.ENABLED or cfg.TRAINER.MM_FLOW.DCDF or cfg.TRAINER.MM_FLOW.RIDGE):
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)
            self.is_distributed = True
        else:
            self.is_distributed = False
            

        self.mm_flow = MMFlow(cfg.TRAINER.MM_FLOW, self.device) if cfg.TRAINER.MM_FLOW.ENABLED else None
        self.ridge = BalancedRidge(cfg.TRAINER.MM_FLOW) if cfg.TRAINER.MM_FLOW.RIDGE else None
        self.acc_list = []
        self.task_acc_list = []
        self.evaluator = AccuracyEvaluator(self.data_manager.class_index_in_task)


    def merge_dicts(self, dict_list):
        result = {}

        keys_to_merge = [
            'description_proto', 
            'description_features', 
            'description_targets',
            'text_features', 
            'text_targets',
            'image_proto', 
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



            current_state_dict = self.model.build_task_statistics(current_class_name, loader,
                                                             class_index=self.data_manager.class_index_in_task[i], 
                                                             calibrate_novel_vision_proto=self.cfg.TRAINER.BiMC.VISION_CALIBRATION and self.mm_flow is None and self.ridge is None,)

            if self.cfg.TRAINER.MM_FLOW.DCDF:
                current_state_dict = fuse_descriptions(current_state_dict, self.cfg.TRAINER.MM_FLOW)
            if self.mm_flow is not None:
                current_state_dict = self.mm_flow.process(current_state_dict, base=(i == 0))
            if self.ridge is not None:
                self.ridge.update(current_state_dict, base=(i == 0))
            current_state_dict.pop('generated_features', None)
            # Raw historical image features are not required by inference.
            if self.mm_flow is not None or self.ridge is not None:
                current_state_dict['images_features'] = current_state_dict['images_features'].new_empty((0, current_state_dict['images_features'].shape[-1]))
                current_state_dict['images_targets'] = current_state_dict['images_targets'].new_empty((0,))
            state_dict_list.append(current_state_dict)            
            merged_state_dict = self.merge_dicts(state_dict_list)

            start_time = time.time()
            acc = self.inference_task_covariance(i, merged_state_dict)
            end_time = time.time()
            elapsed_time = end_time - start_time
            print(f'+++++++++++  task {i}, time: {elapsed_time} ++++++++++++++++')

            print(f'=> Task [{i}], Acc: {acc["mean_acc"]:.3f}')
            self.acc_list.append(round(acc["mean_acc"], 3))
            self.task_acc_list.append(acc['task_acc'])
            log_metrics({
                'task_id': i,
                'mean_acc': acc['mean_acc'],
                'base_avg_acc': acc['base_avg_acc'],
                'inc_avg_acc': acc['inc_avg_acc'],
                'harmonic_acc': acc['harmonic_acc'],
                'elapsed_time': elapsed_time,
            }, step=i)

        print(f'Final acc:{self.acc_list}')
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
            if self.ridge is not None:
                text = F.normalize((text_features.float()+description_proto.float())/2,dim=-1)
                logits = self.ridge.scores(self.model.extract_img_feature(data),text)
            else:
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

        pred = all_logits.argmax(1)
        base_mask = all_targets < num_base_class
        novel_mask = ~base_mask
        def rate(mask, event):
            return 100.0*(event[mask].float().mean().item()) if mask.any() else None
        import json
        bias = dict(task=task_id, base_acc=rate(base_mask,pred==all_targets),
                    novel_acc=rate(novel_mask,pred==all_targets),
                    novel_to_base_pct=rate(novel_mask,pred<num_base_class),
                    base_to_novel_pct=rate(base_mask,pred>=num_base_class))
        print('BIAS_JSON:'+json.dumps(bias))
        eval_acc = self.evaluator.calc_accuracy(all_logits, all_targets, task_id) 
        print(f"Test acc mean: {eval_acc['mean_acc']}, task-wise acc: {eval_acc['task_acc']}")
        return eval_acc
    

    def parse_batch(self, batch):
        data = batch['image']
        targets = batch['label']
        data = data.to(self.device)
        targets = targets.to(self.device)
        return data, targets
