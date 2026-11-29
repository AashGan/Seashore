import pytorch_lightning as pl
import torch
import wandb
import h5py
from Utils import process_and_route_single
import torch.nn as nn
import torch.nn.functional as F
from .base_trainer import MetadataStore
from collections.abc import Callable



class BaseTrainerVideoXUM(pl.LightningModule):
    """
    A videoxum style module.
    We assume a Huggingface style text loss, where the loss is computed within text object

    """

    def __init__(self, model:nn.Module, datasets:list|dict, eval_type:dict[str],
                 post_process_dict:dict[str], lr:float=1e-5,criterion:Callable = F.mse_loss,
                 eval_criterion='corr',loss_weights = [0.5,0.5]):

        super().__init__()
        self.model = model
        self.eval_type = eval_type # Stores how each dataset has to be evaluated 
        self.metadata_stores = MetadataStore(datasets)
        self.metadata_stores.open()
        self.eval_criterion = eval_criterion
        self.post_process_dict = post_process_dict
        self.criterion = criterion
        self.lr = lr
        self.loss_weights = loss_weights 

    def training_step(self, batch, batch_idx):
        x_vision, y_text, y_scores = batch['visual_features'], batch['text_labels'], batch['gtscore']
        mask = None
        if "mask" in batch.keys():
            mask = batch['mask']

        y_output = self.model(x_vision,y_text,mask)
        text_loss = y_output['text_decoder_output'].loss
        vision_loss = self.criterion(y_output['model_predictions'].float(),y_scores.float(),mask)
        total_loss = self.loss_weights[0]*vision_loss + self.loss_weights[1]*text_loss
        self.log('train_vision_loss',vision_loss,on_epoch=True)
        self.log('train_text_loss',text_loss,on_epoch=True)
        self.log('train_total_loss',total_loss,on_epoch=True)
        return total_loss.float()

    def validation_step(self, batch, batch_idx):
        x_vision, y_text, y,video_key = batch['visual_features'], batch['text_labels'], batch['gtscore'],batch['data_points'] 
        y_output = self.model(x_vision,y_text)
        y = y.to('cpu')
        dataset,video_index = video_key[0].split('/')
        metadata = self.metadata_stores.get(dataset,video_index)
        ground_truth_data = self.metadata_stores.get_gt(dataset,video_index)
        dataloader = self.trainer.val_dataloaders
        dataset_obj = dataloader.dataset
        positions = dataset_obj.get_positions(dataset,video_index)
        metadata['positions'] = positions
        
        eval_type = self.eval_type[dataset]
        post_process = self.post_process_dict[dataset]
        if self.eval_criterion =='corr':
            
            result_dict = process_and_route_single(y_output['model_predictions'],y,metadata,ground_truth_data,eval_type,post_process,self.eval_criterion)
            self.log('kendall',result_dict['kendall'],prog_bar = True,on_epoch=True)
            self.log('spearman',result_dict['spearman'],prog_bar = True,on_epoch=True)
        elif self.eval_criterion == 'f1':
            f1 = process_and_route_single(y_output['model_predictions'],y,metadata,ground_truth_data,eval_type,post_process,self.eval_criterion)
            self.log('f1',f1,on_epoch=True)


    def configure_optimizers(self):
            optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
            return optimizer

        

class BaseTrainerMulti(pl.LightningModule):
    """ Trainer for CLIP-IT and SD-VSUM model strategies,
    Assumes that models receive visual and textual features as a batch
    """
    def __init__(self, model:nn.Module, datasets:list|dict, eval_type:dict[str],
                      post_process_dict:dict[str],lr:float=1e-5, criterion:Callable = F.mse_loss,include_features=False,
                 eval_criterion='corr'):
        super().__init__()
        self.model = model
        self.eval_type = eval_type # Stores how each dataset has to be evaluated 
        self.metadata_stores = MetadataStore(datasets)
        self.metadata_stores.open()
        self.eval_criterion = eval_criterion
        self.post_process_dict = post_process_dict
        self.criterion = criterion
        self.lr = lr  
        self.include_feature = include_features
    def training_step(self, batch, batch_idx):
        x_vision, x_text, y_scores = batch['visual_features'], batch['text_features'], batch['gtscore']
        visual_mask = None
        text_mask = None 
        if "visual_mask" in batch.keys():
            visual_mask = batch['visual_mask']
            text_mask = batch['text_mask']

        y_pred = self.model(x_vision,x_text,visual_mask,text_mask) # This might return embeddings, we need to account for this
        if self.include_feature:
                    y_pred['frame_features'] = x_vision
        loss = self.criterion(**y_pred,keyframe_labels= y_scores, keyframe_mask = visual_mask) 
        
        # Log the loss
        self.log('train_loss', loss,prog_bar = True,)
        return loss 
    def validation_step(self,batch,batch_idx):
        x_vision, x_text, y_scores, video_key = batch['visual_features'], batch['text_features'], batch['gtscore'], batch['data_points'] 
        y_pred = self.model(x_vision,x_text)
        y = y_scores.to('cpu')
        dataset,video_index = video_key[0].split('/')
        y_output = y_pred['model_predictions']
        metadata = self.metadata_stores.get(dataset,video_index)
        dataloader = self.trainer.val_dataloaders
        dataset_obj = dataloader.dataset
        positions = dataset_obj.get_positions(dataset,video_index)
        metadata['positions'] = positions
        ground_truth_data = self.metadata_stores.get_gt(dataset,video_index)
        eval_type = self.eval_type[dataset]
        post_process = self.post_process_dict[dataset]
        if y_output.shape[0]>1:
            for i in range(len(y_output)):
                if self.eval_criterion =='corr':
                    result_dict = process_and_route_single(y_output[i],y[i],metadata,ground_truth_data,eval_type,post_process,self.eval_criterion)
                    self.log('kendall',result_dict['kendall'],prog_bar = True,on_epoch=True)
                    self.log('spearman',result_dict['spearman'],prog_bar = True,on_epoch=True)
                elif self.eval_criterion == 'f1':
                    f1 = process_and_route_single(y_output[i],y[i],metadata,ground_truth_data,eval_type,post_process,self.eval_criterion)
                    self.log('f1',f1)
        else:
            if self.eval_criterion =='corr':
                result_dict = process_and_route_single(y_output,y,metadata,ground_truth_data,eval_type,post_process,self.eval_criterion)
                self.log('kendall',result_dict['kendall'],prog_bar = True,on_epoch=True)
                self.log('spearman',result_dict['spearman'],prog_bar = True,on_epoch=True)
            elif self.eval_criterion == 'f1':
                f1 = process_and_route_single(y_output,y,metadata,ground_truth_data,eval_type,post_process,self.eval_criterion)
                self.log('f1',f1)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer