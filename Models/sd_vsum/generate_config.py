import json 
import os

def generate_json(save_path):
    parameter_dict = {"input_size":512, "text_size":512, 
                      "output_size":512, "pos_enc":True,
                      "heads":8}
    with open(save_path,'w') as f:
        json.dump(parameter_dict,f,indent = 2)


if __name__ == "__main__":
    directory = 'Configs/model_configs/sd_vsum'
    if not os.path.exists(directory):
        os.makedirs(directory,exist_ok=True)
    dataset = 'videoxum'
    save_name = f'sd_vsum_{dataset}.json'
    save_path = os.path.join(directory,save_name)
    print(save_path)
    generate_json(save_path)