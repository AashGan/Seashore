import json 
import os

def generate_json(save_path):
    parameter_dict = {"input_dim":2560, 
                      "transformer_dim":1024, 
                      "heads":8,
                        "num_layers":1}
    with open(save_path,'w') as f:
        json.dump(parameter_dict,f,indent = 2)


if __name__ == "__main__":
    directory = 'Configs/model_configs/llmvs'
    if not os.path.exists(directory):
        os.makedirs(directory,exist_ok=True)
    save_name = 'llmvs_summe'
    save_path = os.path.join(directory,save_name)
    generate_json(save_path)