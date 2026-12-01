
import json
import os
#dataset_obj_dict = {'unimodal_loader':MultiH5Loader,'multimodal_loader':MultiModalh5Loader}
#collate_dict = {'visual_feat':batch_collate_fn,'visual_text_feat':batch_text_visual,'visual_feat_text_sum':batch_text_sum_visual,'multi_feat_text_sum':batch_text_sum_multi}
#model_dict = {'casum':CA_SUM,'ctv_raw':ctv_functional,'mars':MARs,'pgl_sum':PGL_SUM,'vasnet':VASNet,'sl_module':SL_module,'sumgda':SUM_GDA,'csta':set_model,'vtsum_blip_tt':VTSum_BLIP_TT,'vtsum_blip_tt_ca':VTSum_BLIP_TT_CA,'sd_vsum':SD_VSum}
#eval target: gt, user_score, user_summary
# post_process type: upsample, summary_gen, binarize_top_k,summary_gen_no_upsample
def generate_json(batch_size,config_path,model_name,dataset,
                  feature_name,split_type,split_file,eval_target,post_process,seed=15):
    
    data_configs= {
        'batch_size':batch_size,
        'collate_type':"multi_feat_text_sum",
        'val_collate_type' : "single_gt_text_sum",
        'lr':5e-5,
        'epochs':80,
        'shuffle_params': {},
        'loader_config': {'name': "multimodal_loader",
                          'params':{'split_file':split_file,
                                    'multi_obj':True,'file_name':feature_name,
                                    'included_keys': ['frame_features', 'text_summary']}}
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
        'loss_function':{'mse_multi':{"params":{}}},
        'leaderboard_id':f'{model_name}_with_text_summary',
        'loss_weights': [17.0,1]
    }
    meta_configs = {
        'save_top_k':0,
        'device':[1],
           'seed':seed
    }
    training_config = {'data_configs':data_configs,'eval_configs':eval_configs,'model_configs':model_configs,'meta_configs':meta_configs}
    with open(config_path,'w') as f:
        json.dump(training_config,f,indent=2)


if __name__ == "__main__":
    batch_size = 10 
    config_path = 'Configs/xum_style_config/train_vtsum_blip_tt_ca_mrhisum_can.json'
    model_name =  'vtsum_blip_tt_ca'
    dataset = 'mrhisum'
    feature_name = 'clip_sm'
    split_type = 'orig'
    split_file = 'Splits/sm_mrhisum_split_adjusted.json'
    eval_target = 'gt'
    post_process = 'none'
    generate_json(batch_size,config_path,model_name,dataset,feature_name,split_type,split_file,eval_target,post_process)