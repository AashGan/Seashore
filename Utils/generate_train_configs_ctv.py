
import json
import os

def generate_json(batch_size,config_path,
                  dataset,feature_name,split_type,split_file,
                  eval_target,post_process):
    data_configs= {
        'batch_size':batch_size,
        'collate_type':None,
        'val_collate_type': None,
        'lr':5e-5,
        'epochs':30,
        'shuffle_params': {},
        'loader_config': {'name': "unimodal_loader",
                          'params':{'split_file':split_file,
                                    'multi_obj':False,'feature_name':feature_name,'sampled_frames':128}}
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
        'model_name':'ctv_model',
        'model_parameter_path':f'Configs/model_configs/ctv_model/ctv_model_{dataset}.json',
        'leaderboard_id':f'ctv_model_test'
    }
    meta_configs = {
        'save_top_k':0,
        'device':'cuda:0'
    }
    ctv_params = {'train_div':16,
                  'use_unif':True,
                  'alpha': 0.5,
                  'ratio_s': 0.0,
                  'ratio_k1':0.1

    }
    training_config = {'data_configs':data_configs,'eval_configs':
                       eval_configs,'model_configs':model_configs,
                       'meta_configs':meta_configs,'ctv_params':ctv_params}
    with open(config_path,'w') as f:
        json.dump(training_config,f,indent=2)

if __name__ == "__main__":
    datasets = {'tvsum':['can','Splits/tvsum_can_1.json','googlenet'],'summe':['can','Splits/summe_can_1.json','googlenet']}
    eval_target = 'user_score'
    post_process = 'upsample'
    if not os.path.exists(f'Configs/ctv_model_{eval_target}_{post_process}_configs'):
            os.mkdir(f'Configs/ctv_model_{eval_target}_{post_process}_configs')
    for dataset,params_list in datasets.items():
        split_type = params_list[0]
        split_file = params_list[1]
        feature_name = params_list[2]
        config_path = f'Configs/ctv_model_{eval_target}_{post_process}_configs/train_ctv_model_{dataset}_{split_type}.json'
        generate_json(300,config_path,dataset,feature_name,split_type,split_file,eval_target,post_process)
         