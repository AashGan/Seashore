
import json
import os
#dataset_obj_dict = {'unimodal_loader':MultiH5Loader,'multimodal_loader':MultiModalh5Loader}
#collate_dict = {'visual_feat':batch_collate_fn,'visual_text_feat':batch_text_visual,'visual_feat_text_sum':batch_text_sum_visual,'multi_feat_text_sum':batch_text_sum_multi}
#model_dict = {'casum':CA_SUM,'ctv_raw':ctv_functional,'mars':MARs,'pgl_sum':PGL_SUM,'vasnet':VASNet,'sl_module':SL_module,'sumgda':SUM_GDA,'csta':set_model,'vtsum_blip_tt':VTSum_BLIP_TT,'vtsum_blip_tt_ca':VTSum_BLIP_TT_CA,'sd_vsum':SD_VSum}
def generate_json(batch_size,config_path,model_name,
                  dataset,feature_name,split_type,split_file,
                  eval_target,post_process,eval_criterion,log_metric,seed=15):
    data_configs= {
        'batch_size':batch_size,
        'collate_type':'visual_text_feat',
        'val_collate_type': 'visual_text_feat',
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
        'eval_criterion': eval_criterion,
        'log_metric':log_metric,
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
        'device':'cuda:0',
        'seed':seed
    }
    training_config = {'data_configs':data_configs,'eval_configs':eval_configs,'model_configs':model_configs,'meta_configs':meta_configs}
    with open(config_path,'w') as f:
        json.dump(training_config,f,indent=2)


if __name__ == "__main__":
    batch_size = 1
    model = 'clip_it'
    # datasets_with_params = {'tvsum':['can','Splits/tvsum_can_1.json','siglip2_multimodal',1],'summe':['can','Splits/summe_can_1.json','siglip2_multimodal',1]}
    # eval_combinations = [('gt','none','corr','kendall'),('user_score','upsample','corr','kendall'),
    #                          ('user_score','summary_gen','corr','kendall'),('user_summary','binarize_top_k_up','f1','f1')]
    # if not os.path.exists(f'Configs/{model}_expt_configs'):
    #         os.mkdir(f'Configs/{model}_expt_configs')
    # for eval_combination in eval_combinations:
    #         for dataset,params in datasets_with_params.items():
    #             split_type = params[0]
    #             split_file = params[1]
    #             feature_name = params[2]
    #             batch_size = 1
    #             eval_target = eval_combination[0]
    #             post_process = eval_combination[1]
    #             eval_criterion = eval_combination[2]
    #             log_metric = eval_combination[3]
    #             config_path = f'Configs/{model}_expt_configs/{dataset}_{eval_target}_{post_process}.json'
    #             generate_json(batch_size,config_path,model,dataset,feature_name,
    #                           split_type,split_file,eval_target,post_process,
    #                           eval_criterion,log_metric)
    eval_combinations = [('gt','none','corr','kendall'),('gt','binarize_top_k','corr','kendall'),('user_summary','binarize_top_k','f1','f1')]
    for eval_combination in eval_combinations:
            dataset = 'mrhisum'
            split_type = 'orig'
            split_file = 'Splits/sm_mrhisum_split_adjusted.json'
            feature_name = 'clip_sm'
            batch_size = 50
            eval_target = eval_combination[0]
            post_process = eval_combination[1]
            eval_criterion = eval_combination[2]
            log_metric = eval_combination[3]
            config_path = f'Configs/{model}_expt_configs/{dataset}_{eval_target}_{post_process}.json'
            generate_json(batch_size,config_path,model,dataset,feature_name,
                            split_type,split_file,eval_target,post_process,eval_criterion,log_metric)
        # batch_size = 1
        # model = 'clip_it'
        # datasets_with_params = {'tvsum':['can','Splits/tvsum_can_1.json','siglip2_multimodal',1],'summe':['can','Splits/summe_can_1.json','siglip2_multimodal',1]}
        # eval_combinations = [('gt','none','corr','kendall'),('user_score','upsample','corr','kendall'),
        #                         ('user_score','summary_gen','corr','kendall'),('user_summary','binarize_top_k_up','f1','f1')]
        # if not os.path.exists(f'Configs/{model}_expt_configs'):
        #         os.mkdir(f'Configs/{model}_expt_configs')
        # for eval_combination in eval_combinations:
        #         for dataset,params in datasets_with_params.items():
        #             split_type = params[0]
        #             split_file = params[1]
        #             feature_name = params[2]
        #             batch_size = 1
        #             eval_target = eval_combination[0]
        #             post_process = eval_combination[1]
        #             eval_criterion = eval_combination[2]
        #             log_metric = eval_combination[3]
        #             config_path = f'Configs/{model}_expt_configs/{dataset}_{eval_target}_{post_process}.json'
        #             generate_json(batch_size,config_path,model,dataset,feature_name,
        #                         split_type,split_file,eval_target,post_process,
        #                         eval_criterion,log_metric)
        

        