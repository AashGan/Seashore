# A CTV specific lightning module
import pytorch_lightning as pl
import torch
import wandb
import h5py
from Utils import process_and_route_single
import torch.nn as nn
import torch.nn.functional as F
from .base_trainer import MetadataStore
from collections.abc import Callable
from scipy.ndimage import gaussian_filter1d
import numpy as np
from Models.ctv.ctv_utils import ctv_loss_model_train,ctv_loss_model_pred
class BaseTrainerCTV(pl.LightningModule):
    """
    A CTV Style Video Summarizer 
    """
    def __init__(self,model:nn.Module,datasets:list|dict, eval_type:dict[str],
                 post_process_dict:dict[str],criterion:Callable = ctv_loss_model_train,
                 pred_criterion=ctv_loss_model_pred,train_div = 20, use_unif=True,use_unq = False,
                 alpha = 0.5,ratio_s =0 ,ratio_k1 = 0.1 , lr:float=1e-5,
                 eval_criterion='corr'):
        super().__init__()
        self.model = model
        self.eval_type = eval_type
        self.metadata_stores = MetadataStore(datasets)
        self.metadata_stores.open()
        self.eval_criterion = eval_criterion
        self.post_process_dict = post_process_dict
        self.criterion = criterion
        self.pred_criterion = pred_criterion
        self.lr = lr
        self.train_div = train_div
        self.ratio_s = ratio_s
        self.ratio_k1 = ratio_k1 
        self.use_unq = use_unq
        self.alpha = alpha
        self.use_unif = use_unif
    def training_step(self,batch,batch_idx):
        x, _ = batch['visual_features'] ,  batch['gtscore']
        y_outputs  = self.model(x)
        proj = y_outputs['projection']
        y_preds = y_outputs['model_predictions']
        laln, lunif, lunif_fv, lunq = self.criterion(x,proj,scores= y_preds,ratio_s = self.ratio_s,ratio_k1= self.ratio_k1,s=self.train_div)

        if self.use_unq:
            total_loss =  laln.mean() + self.alpha * lunif.mean()  + 0.1 * lunif_fv.mean() + 0.1 * lunq
        else:
            total_loss = laln.mean() +self.alpha*lunif.mean()
        self.log('train_loss', total_loss,prog_bar = True,)  
        return total_loss

    def validation_step(self, batch, batch_idx):
        x, y, video_key = batch['visual_features'] ,  batch['gtscore'],batch['data_points']
        proj, y_preds = self.model(x)
        y_outputs  = self.model(x)
        proj = y_outputs['projection']
        y_preds = y_outputs['model_predictions']
        y_output = self.pred_criterion(x,proj,y_preds,self.ratio_s,self.ratio_k1,self.use_unif,self.use_unq)
        dataset,video_index = video_key[0].split('/')
        y_output = BaseTrainerCTV.post_process_ctv(y_output,dataset)
        metadata = self.metadata_stores.get(dataset,video_index)
        dataloader = self.trainer.val_dataloaders
        dataset_obj = dataloader.dataset
        positions = dataset_obj.get_positions(dataset,video_index)
        metadata['positions'] = positions
        ground_truth_data = self.metadata_stores.get_gt(dataset,video_index)
        dataloader = self.trainer.val_dataloaders
        dataset_obj = dataloader.dataset
        positions = dataset_obj.get_positions(dataset,video_index)
        metadata['positions'] = positions
        eval_type = self.eval_type[dataset]
        post_process = self.post_process_dict[dataset]
        if self.eval_criterion =='corr':
            result_dict = process_and_route_single(y_output,y,metadata,ground_truth_data,eval_type,post_process,self.eval_criterion)
            self.log('kendall',result_dict['kendall'],prog_bar = True,on_epoch=True)
            self.log('spearman',result_dict['spearman'],prog_bar = True,on_epoch=True)
        elif self.eval_criterion == 'f1':
            f1 = process_and_route_single(y_output,y,metadata,ground_truth_data,eval_type,post_process,self.eval_criterion)
            self.log('f1',f1)
    @staticmethod
    def post_process_ctv(scores:torch.tensor,dataset='tvsum'):
        scores = gaussian_filter1d(scores.numpy(), 1)
        if dataset =='tvsum':
            scores = np.exp(scores - 1) 
        elif dataset =='summe':
            scores = scores + 0.05
        return scores 
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer