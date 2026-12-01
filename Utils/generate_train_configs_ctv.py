
import json
import os

def generate_json(batch_size,config_path,
                  dataset,feature_name,split_type,split_file,
                  eval_target,post_process, eval_criterion,
                  log_metric,sampled_frames,
                    train_div = 32,seed=15):
    data_configs= {
        'batch_size':batch_size,
        'collate_type':None,
        'val_collate_type': None,
        'lr':5e-5,
        'epochs':30,
        'shuffle_params': {},
        'loader_config': {'name': "unimodal_loader",
                          'params':{'split_file':split_file,
                                    'multi_obj':False,'feature_name':feature_name,'sampled_frames':sampled_frames}}
    }
    eval_configs  = {
    
        'eval_type':{dataset:eval_target},
        'post_process_dict':{dataset:post_process},
        'eval_criterion': eval_criterion,
        'log_metric': log_metric,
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
        'device':'cuda:0',
           'seed':seed
    }
    ctv_params = {'train_div':train_div,
                  'use_unif':True,
                  "use_unq":False,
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
    model = 'ctv_model'
    datasets_with_params = {'tvsum':['can','Splits/tvsum_can_1.json','googlenet',1],'summe':['can','Splits/summe_can_1.json','googlenet',1]}
    eval_target = 'user_score'
    eval_combinations = [('gt','none','corr','kendall'),('user_score','upsample','corr','kendall'),
                             ('user_score','summary_gen','corr','kendall'),('avg','binarize_top_k_up','f1','f1')]
    if not os.path.exists(f'Configs/ctv_model_expt_configs'):
            os.mkdir(f'Configs/ctv_model_expt_configs')
    for eval_combination in eval_combinations:
            for dataset,params in datasets_with_params.items():
                split_type = params[0]
                split_file = params[1]
                feature_name = params[2]
                batch_size = 5
                eval_target = eval_combination[0]
                post_process = eval_combination[1]
                eval_criterion = eval_combination[2]
                log_metric = eval_combination[3]
                sampled_frames = 256
                train_div = 32
                config_path = f'Configs/{model}_expt_configs/{dataset}_{eval_target}_{post_process}.json'
                generate_json(batch_size = batch_size,config_path=config_path,feature_name=feature_name,dataset=dataset,
                            split_type = split_type,split_file=split_file,eval_target=eval_target,post_process=post_process,
                            eval_criterion=eval_criterion,log_metric=log_metric,sampled_frames=sampled_frames,train_div=train_div)
    eval_combinations = [('gt','none','corr','kendall'),('user_score','none','corr','kendall'),('avg','binarize_top_k','f1','f1')]
    for eval_combination in eval_combinations:
        dataset = 'videoxum'
        split_type = 'orig'
        split_file = 'Splits/sd_vsum_with_correct_split.json'
        feature_name = 'resnet'
        batch_size = 50
        eval_target = eval_combination[0]
        post_process = eval_combination[1]
        eval_criterion = eval_combination[2]
        log_metric = eval_combination[3]
        sampled_frames = 96
        train_div = 16
        config_path = f'Configs/{model}_expt_configs/{dataset}_{eval_target}_{post_process}.json'
        generate_json(batch_size = batch_size,config_path=config_path,feature_name=feature_name,dataset=dataset,
                                    split_type = split_type,split_file=split_file,eval_target=eval_target,post_process=post_process,
                                    eval_criterion=eval_criterion,log_metric=log_metric,sampled_frames=sampled_frames,train_div=train_div)
