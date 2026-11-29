import json 
import os

def generate_json(save_path):
    parameter_dict = {"d_inp":1024, 
                    "n_layers":4, 
                    "n_head":1,
                    "d_k":64,
                    "d_v":64, 
                    "d_model":128, 
                    "d_inner":512,
                    "dropout":0.2}
    with open(save_path,'w') as f:
        json.dump(parameter_dict,f,indent = 2)


if __name__ == "__main__":
    directory = 'Configs/model_configs/ctv_model'
    if not os.path.exists(directory):
        os.makedirs(directory,exist_ok=True)
    save_name = 'ctv_model_summe.json'
    save_path = os.path.join(directory,save_name)
    generate_json(save_path)