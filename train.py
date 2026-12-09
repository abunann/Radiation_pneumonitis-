'''
Training code for CT Lung Classification (192^3 input)
Modified for classification task with mat format data
Auto 80/20 train/val split from single data list
Added loss history saving functionality
'''
import monai
from setting import parse_opts 
from datasets.ct50 import CT50ClassificationDataset
from model import generate_model
import torch
import numpy as np
from torch import nn
from torch import optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import time
from utils.logger import log
import os
import scipy.io as sio
from torch.utils.data import random_split
import json
import csv
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def load_mat_samples(data_list_file, data_root):
    samples = []
    
    with open(data_list_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            mat_file = parts[0]
            label = int(parts[1])
            
            mat_path = os.path.join(data_root, mat_file)
            mat_data = sio.loadmat(mat_path)
            if 'CT' in mat_data:
                ct = mat_data['CT']
            elif 'data' in mat_data:
                ct = mat_data['data']
            else:
                raise KeyError(f"Cannot find CT data in {mat_file}")
            assert ct.shape == (192, 192, 192), \
                f"CT shape {ct.shape} != (192, 192, 192) in {mat_file}"

            samples.append({
                'CT': ct.astype(np.float32),
                'label': label
            })
    
    log.info(f'Loaded {len(samples)} samples from {data_list_file}')
    return samples


def validate(data_loader, model, criterion, sets):
    model.eval()
    
    total_loss = 0.0
    all_labels = []
    all_probs = [] 
    with torch.no_grad():
        for batch_data in data_loader:
            volumes, labels = batch_data
            if not sets.no_cuda:
                volumes, labels = volumes.cuda(), labels.cuda()
            outputs = model(volumes)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            del volumes, labels, outputs, probs
        torch.cuda.empty_cache()
    avg_loss = total_loss / len(data_loader)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    try:
        auc_value = roc_auc_score(all_labels, all_probs)
    except:
        auc_value = 0.5
    preds_05 = (all_probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(all_labels, preds_05).ravel()
    acc_05 = 100.0 * (tp + tn) / len(all_labels)
    sen_05 = 100.0 * tp / (tp + fn) if (tp + fn) > 0 else 0
    spe_05 = 100.0 * tn / (tn + fp) if (tn + fp) > 0 else 0
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    optimal_idx = np.argmax(tpr - fpr)
    best_threshold = thresholds[optimal_idx]  
    preds_best = (all_probs >= best_threshold).astype(int)
    tn_b, fp_b, fn_b, tp_b = confusion_matrix(all_labels, preds_best).ravel()
    acc_best = 100.0 * (tp_b + tn_b) / len(all_labels)
    sen_best = 100.0 * tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else 0
    spe_best = 100.0 * tn_b / (tn_b + fp_b) if (tn_b + fp_b) > 0 else 0

    log.info(f'Validation Result (Threshold 0.5): Acc: {acc_05:.2f}%, Sen: {sen_05:.2f}%, Spe: {spe_05:.2f}%')
    log.info(f'Best Threshold: {best_threshold:.4f} | Acc: {acc_best:.2f}%, Sen: {sen_best:.2f}%, Spe: {spe_best:.2f}%')

    model.train()
    return avg_loss, acc_05, sen_05, spe_05, auc_value, best_threshold
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

def evaluate_on_loader(data_loader, model, criterion, sets):
    model.eval()

    total_loss = 0.0
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for volumes, labels in data_loader:
            if not sets.no_cuda:
                volumes = volumes.cuda()
                labels = labels.cuda()

            outputs = model(volumes)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(data_loader)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.5

    preds = (all_probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(all_labels, preds).ravel()

    acc = 100.0 * (tp + tn) / len(all_labels)
    sen = 100.0 * tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spe = 100.0 * tn / (tn + fp) if (tn + fp) > 0 else 0.0

    model.train()
    return avg_loss, acc, sen, spe, auc


def save_loss_history(loss_history, save_folder):
    json_path = os.path.join(save_folder, 'loss_history.json')
    with open(json_path, 'w') as f:
        json.dump(loss_history, f, indent=4)
    log.info(f'Loss history saved to {json_path}')
    csv_path = os.path.join(save_folder, 'loss_history.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Train_Loss', 'Train_Acc', 'Val_Loss', 'Val_Acc'])
        
        for i in range(len(loss_history['train_loss'])):
            writer.writerow([
                i + 1,
                loss_history['train_loss'][i],
                loss_history['train_acc'][i],
                loss_history['val_loss'][i],
                loss_history['val_acc'][i]
            ])
    log.info(f'Loss history saved to {csv_path}')


def train(train_loader, val_loader, model, optimizer, scheduler, 
          total_epochs, save_interval, save_folder, sets):
    batches_per_epoch = len(train_loader)
    log.info('{} epochs in total, {} batches per epoch'.format(
        total_epochs, batches_per_epoch))
    log.info('Training samples: {}, Validation samples: {}'.format(
        len(train_loader.dataset), len(val_loader.dataset)))
    criterion = nn.CrossEntropyLoss()
    
    print("Current setting is:")
    print(sets)
    print("\n\n")
    
    if not sets.no_cuda:
        criterion = criterion.cuda()
    best_val_loss = float('inf') 
    best_epoch = 0
    best_metrics = {'epoch': None,'train': {},'val': {}}
    loss_history = {
        'train_loss': [],
        'train_acc': [],
        'train_eval_loss': [],
        'train_eval_acc': [],
        'train_eval_sen': [],
        'train_eval_spe': [],
        'train_eval_auc': [],
        'val_loss': [],
        'val_acc': [],
        'val_sen': [],
        'val_spe': [], 
        'val_auc': []  
    }
    
    model.train()
    train_time_sp = time.time()
    for epoch in range(total_epochs):
        log.info('='*50)
        log.info('Start epoch {}/{}'.format(epoch + 1, total_epochs))
        #scheduler.step()
        #log.info('lr = {}'.format(scheduler.get_lr()))
        current_lr = optimizer.param_groups[0]['lr']
        log.info('Current learning rate: {}'.format(current_lr))
        # ========== Training Phase ==========
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for batch_id, batch_data in enumerate(train_loader):
            batch_id_sp = epoch * batches_per_epoch + batch_id
            volumes, labels = batch_data
            
            if not sets.no_cuda:
                volumes = volumes.cuda()
                labels = labels.cuda()
            optimizer.zero_grad()
            outputs = model(volumes)
            #loss = criterion(outputs, labels)
            l1_lambda = sets.l1_lambda
            l1_norm = torch.tensor(0., device=outputs.device)
            for p in model.parameters():
                l1_norm += torch.norm(p, 1)

            loss = criterion(outputs, labels) + l1_lambda * l1_norm
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            if batch_id % 10 == 0:
                avg_batch_time = (time.time() - train_time_sp) / (1 + batch_id_sp)
                train_acc = 100.0 * correct / total
                log.info(
                    'Epoch: [{}/{}], Batch: [{}/{}], Loss: {:.4f}, '
                    'Train_Acc: {:.2f}%, Time: {:.3f}s'.format(
                        epoch + 1, total_epochs, batch_id, batches_per_epoch,
                        loss.item(), train_acc, avg_batch_time))
            if not sets.ci_test:
                if batch_id == 0 and batch_id_sp != 0 and \
                   batch_id_sp % save_interval == 0:
                    model_save_path = '{}_epoch_{}_batch_{}.pth.tar'.format(
                        save_folder, epoch, batch_id)
                    model_save_dir = os.path.dirname(model_save_path)
                    if not os.path.exists(model_save_dir):
                        os.makedirs(model_save_dir)
                    
                    log.info('Save checkpoint: epoch={}, batch={}'.format(
                        epoch, batch_id))
                    torch.save({
                        'epoch': epoch,
                        'batch_id': batch_id,
                        'state_dict': model.state_dict(),
                        'optimizer': optimizer.state_dict()},
                        model_save_path)
        avg_train_loss = epoch_loss / batches_per_epoch
        train_accuracy = 100.0 * correct / total
        
        # ========== Validation Phase ==========
        log.info('Starting validation...')
        #val_loss, val_accuracy = validate(val_loader, model, criterion, sets)
        val_loss, val_acc, val_sen, val_spe, val_auc, best_thr = validate(val_loader, model, criterion, sets)
        train_eval_loss, train_acc_e, train_sen_e, train_spe_e, train_auc_e = evaluate_on_loader(train_loader, model, criterion, sets)
        loss_history['train_loss'].append(float(avg_train_loss))
        loss_history['train_acc'].append(float(train_accuracy))
        loss_history['train_eval_loss'].append(float(train_eval_loss))
        loss_history['train_eval_acc'].append(float(train_acc_e))
        loss_history['train_eval_sen'].append(float(train_sen_e))
        loss_history['train_eval_spe'].append(float(train_spe_e))
        loss_history['train_eval_auc'].append(float(train_auc_e))
        loss_history['val_loss'].append(float(val_loss))
        loss_history['val_acc'].append(float(val_acc))
        loss_history['val_sen'].append(float(val_sen))
        loss_history['val_spe'].append(float(val_spe))
        loss_history['val_auc'].append(float(val_auc))
        
        log.info(
            'Epoch [{}/{}] Summary:\n'
            '  Train Loss: {:.4f}, Train Acc: {:.2f}%, Train Eval AUC: {:.2f}%\n'
            '  Val Loss:   {:.4f}, Val Acc:   {:.2f}%, Val Sen: {:.2f}%, Val Spe: {:.2f}%, Val AUC: {:.2f}%'.format(
                epoch + 1, total_epochs,
                avg_train_loss, train_accuracy, train_auc_e,
                val_loss, val_acc, val_sen, val_spe, val_auc))
        if scheduler is not None:
            scheduler.step(val_loss)
        else:
            log.info('Learning rate is fixed at: {}'.format(optimizer.param_groups[0]['lr']))
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch

            best_metrics['epoch'] = epoch + 1
            best_metrics['train'] = {
                'acc': train_acc_e,
                'sen': train_sen_e,
                'spe': train_spe_e,
                'auc': train_auc_e
            }
            best_metrics['val'] = {
                'acc': val_acc,
                'sen': val_sen,
                'spe': val_spe,
                'auc': val_auc
            }

            best_model_path = os.path.join(save_folder, 'best_model.pth.tar')
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'metrics': best_metrics
            }, best_model_path)

        latest_model_path = os.path.join(save_folder, 'latest_model.pth.tar')
        torch.save({
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'val_acc': val_acc,
            'val_loss': val_loss,
            'val_sen': val_sen,
            'val_spe': val_spe,
            'val_auc': val_auc},
            latest_model_path)
        save_loss_history(loss_history, save_folder)
    
    log.info('='*50)
    log.info('Training finished!')
    log.info('Best validation loss: {:.4f} at epoch {}'.format(
        best_val_loss, best_epoch + 1))
    save_loss_history(loss_history, save_folder)
    
    if sets.ci_test:
        exit()
    del criterion
    torch.cuda.empty_cache()
    return best_metrics

if __name__ == '__main__':
    sets = parse_opts()
    all_folds = [sets.fold] if sets.fold is not None else ['f1', 'f2', 'f3', 'f4']
    base_save_folder = sets.save_folder 
    #base_save_folder = "/mnt/Yuan/MedicalNet/dataspilt3-L1"

    with open(sets.img_list, 'r') as f:
        all_lines = [line.strip() for line in f if line.strip()]

    all_fold_results = []
    for current_fold in all_folds:
        log.info(f"\n{'#'*30}\nWORKING ON FOLD: {current_fold}\n{'#'*30}")

        train_lines, val_lines = [], []
        for line in all_lines:
            parts = line.split()
            if parts[2] == current_fold:
                val_lines.append(f"{parts[0]} {parts[1]}")
            else:
                train_lines.append(f"{parts[0]} {parts[1]}")
        sets.save_folder = os.path.join(base_save_folder, current_fold)
        os.makedirs(sets.save_folder, exist_ok=True)
        torch.manual_seed(sets.manual_seed)
        model, _ = generate_model(sets)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=sets.learning_rate,
            betas=(0.9, 0.999)
        )

        scheduler = None

        import tempfile
        tmp_dir = tempfile.mkdtemp()
        train_txt = os.path.join(tmp_dir, f"train_{current_fold}.txt")
        val_txt   = os.path.join(tmp_dir, f"val_{current_fold}.txt")

        with open(train_txt, 'w') as f:
            f.write('\n'.join(train_lines))
        with open(val_txt, 'w') as f:
            f.write('\n'.join(val_lines))

        train_dataset = CT50ClassificationDataset(sets.data_root, train_txt, sets, is_train=True)
        val_dataset   = CT50ClassificationDataset(sets.data_root, val_txt, sets, is_train=False)

        train_loader = DataLoader(train_dataset,batch_size=sets.batch_size,shuffle=True,num_workers=sets.num_workers,pin_memory=True)
        val_loader = DataLoader(val_dataset,batch_size=sets.batch_size,shuffle=False,num_workers=sets.num_workers,pin_memory=True)

        best_metrics = train(
            train_loader=train_loader,
            val_loader=val_loader,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            total_epochs=sets.n_epochs,
            save_interval=sets.save_intervals,
            save_folder=sets.save_folder,
            sets=sets
        )
        del model, optimizer, scheduler
        del train_loader, val_loader
        del train_dataset, val_dataset
        torch.cuda.empty_cache()
        import gc; gc.collect()
        all_fold_results.append(best_metrics)
        log.info(
            f"""
================ Fold {current_fold} Best Model =================
Best Epoch: {best_metrics['epoch']}

[Training]
  Acc: {best_metrics['train']['acc']:.2f}%
  Sen: {best_metrics['train']['sen']:.2f}%
  Spe: {best_metrics['train']['spe']:.2f}%
  AUC: {best_metrics['train']['auc']:.4f}

[Validation]
  Acc: {best_metrics['val']['acc']:.2f}%
  Sen: {best_metrics['val']['sen']:.2f}%
  Spe: {best_metrics['val']['spe']:.2f}%
  AUC: {best_metrics['val']['auc']:.4f}
===============================================================
"""
        )
   