
'''
Testing code for CT Lung Classification (192^3 input)
Modified for classification task with mat format data
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import os
from collections import OrderedDict
from sklearn.metrics import roc_auc_score
from setting import parse_opts 
from datasets.ct50 import CT50ClassificationDataset
from model import generate_model
from utils.logger import log

def load_checkpoint_robust(model, resume_path, no_cuda):
    if not os.path.exists(resume_path):
        raise FileNotFoundError(f"未找到检查点文件: {resume_path}")

    log.info(f'Loading checkpoint from {resume_path}')
    checkpoint = torch.load(resume_path, map_location='cpu' if no_cuda else None, weights_only=False)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    model_state_dict = model.state_dict()
    model_keys = list(model_state_dict.keys())
    ckpt_keys = list(state_dict.keys())
    is_model_dp = any(k.startswith('module.') for k in model_keys)
    is_ckpt_dp = any(k.startswith('module.') for k in ckpt_keys)

    new_state_dict = OrderedDict()

    if is_model_dp and not is_ckpt_dp:
        log.info("Adding 'module.' prefix to state_dict keys")
        for k, v in state_dict.items():
            new_state_dict[f'module.{k}'] = v
    elif not is_model_dp and is_ckpt_dp:
        log.info("Removing 'module.' prefix from state_dict keys")
        for k, v in state_dict.items():
            new_state_dict[k.replace('module.', '')] = v
    else:
        new_state_dict = state_dict
    try:
        model.load_state_dict(new_state_dict, strict=True)
        log.info("Successfully loaded state_dict with strict=True")
    except RuntimeError as e:
        log.error(f"Strict load failed: {e}")
        log.warn("Attempting loose load (strict=False) as fallback...")
        model.load_state_dict(new_state_dict, strict=False)

    return model

def test(data_loader, model, sets, threshold=0.4):
    model.eval()
    predictions, probabilities, labels = [], [], []

    log.info('Starting testing...')
    with torch.no_grad():
        for batch_id, batch_data in enumerate(data_loader):
            volumes, batch_labels = batch_data 
            if batch_id == 0:
                v_min = volumes.min().item()
                v_max = volumes.max().item()
                v_mean = volumes.mean().item()
                v_std = volumes.std().item()
                
                log.info(f"--- DATA DISTRIBUTION CHECK ---")
                log.info(f"Input Tensor Shape: {volumes.shape}")
                log.info(f"Value Range: [{v_min:.4f}, {v_max:.4f}]")
                log.info(f"Mean: {v_mean:.4f} | Std: {v_std:.4f}")
                log.info(f"--------------------------------")
            # ===========================

            if not sets.no_cuda:
                volumes = volumes.cuda()

            outputs = model(volumes)
            probs = F.softmax(outputs, dim=1)
            #_, preds = torch.max(outputs, 1)
            preds = (probs[:, 1] >= threshold).long()

            predictions.extend(preds.cpu().numpy())
            probabilities.extend(probs.cpu().numpy())
            labels.extend(batch_labels.numpy())

    return np.array(predictions), np.array(probabilities), np.array(labels)
def calculate_metrics(predictions, labels, probabilities, n_classes):
    accuracy = np.mean(predictions == labels) * 100

    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(labels, predictions):
        cm[t, p] += 1
        
    metrics = {"accuracy": accuracy}
    
    if n_classes == 2:
        tn, fp, fn, tp = cm.ravel()
        eps = 1e-8
        try:
            auc = roc_auc_score(labels, probabilities[:, 1]) * 100
        except ValueError:
            auc = 0.0
        metrics.update({
            "sensitivity": tp / (tp + fn + eps) * 100,
            "specificity": tn / (tn + fp + eps) * 100,
            "precision": tp / (tp + fp + eps) * 100,
            "f1": 2 * tp / (2 * tp + fp + fn + eps) * 100,
            "auc": auc  
        })
    return metrics, cm

if __name__ == '__main__':
    sets = parse_opts()
    sets.phase = 'test'
    log.info(f"Current Model Configuration: ResNet-{sets.model_depth}")
    model, _ = generate_model(sets)
    if not sets.no_cuda:
        model = model.cuda()

    model = load_checkpoint_robust(model, sets.resume_path, sets.no_cuda)

    testing_data = CT50ClassificationDataset(sets.data_root, sets.img_list, sets)
    data_loader = DataLoader(
        testing_data,
        batch_size=sets.batch_size,
        shuffle=False,
        num_workers=sets.num_workers,
        pin_memory=not sets.no_cuda
    )

    preds, probs, gts = test(data_loader, model, sets)
    metrics, cm = calculate_metrics(preds, gts, probs, sets.n_classes)
    
    log.info('\n' + '='*30 + ' TEST REPORT ' + '='*30)
    log.info(f"Overall Accuracy: {metrics['accuracy']:.2f}%")
    if sets.n_classes == 2:
        log.info(f"Sensitivity: {metrics['sensitivity']:.2f}% | Specificity: {metrics['specificity']:.2f}%")
        log.info(f"AUC: {metrics['auc']:.2f}%")
        log.info(f"F1-Score: {metrics['f1']:.2f}%")
    
    log.info(f"Confusion Matrix:\n{cm}")
    log.info('='*73)