
import json
import os
#dataset_obj_dict = {'unimodal_loader':MultiH5Loader,'multimodal_loader':MultiModalh5Loader}
#collate_dict = {'visual_feat':batch_collate_fn,'visual_text_feat':batch_text_visual,'visual_feat_text_sum':batch_text_sum_visual,'multi_feat_text_sum':batch_text_sum_multi}
#model_dict = {'casum':CA_SUM,'ctv_raw':ctv_functional,'mars':MARs,'pgl_sum':PGL_SUM,'vasnet':VASNet,'sl_module':SL_module,'sumgda':SUM_GDA,'csta':set_model,'vtsum_blip_tt':VTSum_BLIP_TT,'vtsum_blip_tt_ca':VTSum_BLIP_TT_CA,'sd_vsum':SD_VSum}
def generate_json(batch_size,config_path,model_name,
                  dataset,feature_name,split_type,split_file,
                  eval_target,post_process):
    data_configs= {
        'batch_size':batch_size,
        'collate_type':'custom_videoxum_collator',
        'val_collate_type': 'custom_videoxum_collator',
        'lr':5e-5,
        'epochs':30,
        'shuffle_params': {},
        'loader_config': {'name':'multimodal_loader',
                          'params':{'split_file':split_file,'included_keys':['frame_features','text_features'],
                                    'multi_obj':False,'file_name':feature_name}}
    }
    eval_configs  = {
    
        'eval_type':{dataset:eval_target},
        'post_process_dict':{dataset:post_process},
        'eval_criterion': 'corr',
        'log_metric':'kendall',
        'eval_dataset': dataset,
        'split_type':split_type
        }
    model_configs = {
        'model_name':f'{model_name}',
        'model_parameter_path':f'Configs/model_configs/{model_name}/{model_name}_{dataset}.json',
        'loss_function':{'bce':{"params":{}}},
        'leaderboard_id':f'{model_name}_test'
    }
    meta_configs = {
        'save_top_k':0,
        'device':'cuda:0'
    }
    training_config = {'data_configs':data_configs,'eval_configs':eval_configs,'model_configs':model_configs,'meta_configs':meta_configs}
    with open(config_path,'w') as f:
        json.dump(training_config,f,indent=2)


if __name__ == "__main__":
    batch_size = 1
    model_name = 'sd_vsum'
    dataset = 'videoxum'
    feature_name = 'clip_sm'
    split_type = 'can'
    split_file = 'Splits/sd_vsum_with_correct_split.json'
    eval_target = 'gt'
    post_process = 'none'
    file_directory = f'sd_vsum_{eval_target}_{post_process}'
    if not os.path.exists(f'Configs/{file_directory}'):
                os.mkdir(f'Configs/{file_directory}')
    config_path = f'Configs/{file_directory}/train_{model_name}_{dataset}_{split_type}.json'
    generate_json(batch_size,config_path,model_name,dataset,feature_name,split_type,split_file,eval_target,post_process)