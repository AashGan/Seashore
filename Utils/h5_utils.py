import h5py
import json 

def read_and_rename(h5path,name_map_dict):
    """
    Function that renames h5 files 
    """
    with h5py.File(h5path,"r+") as h5file:
        for key in h5file.keys():
            for old_name,new_name in name_map_dict.items():
                if old_name in h5file[key].keys():
                    h5file[key].move(old_name,new_name)
        h5file.close()



def combine_h5(h5_1_file,h5_2_file,final_h5):
    """
    Function that combines multiple h5 files 
    """
    with h5py.File(h5_1_file, "r") as h5_1, \
         h5py.File(h5_2_file, "r") as h5_2, \
         h5py.File(final_h5, "w") as h5_out:
        for key in h5_1.keys():
            h5_1.copy(key, h5_out)

        for key in h5_2.keys():
            print(key)
            for sub_key in h5_2[key].keys():
                h5_2[key].copy(sub_key, h5_out[key])
def copy_h5(source_h5,dest_h5):
    for key in source_h5.keys():
        source_h5.copy(key,dest_h5)

def copy_captions(h5_file,captions_source):
    with open(captions_source,'r') as f:
        caption_dict = json.load(f)
    with h5py.File(h5_file,'r+') as dst:
        for key in dst.keys():
            dst.create_dataset(f'{key}/text_summary',data = caption_dict[key])

def copy_subkey(src_path, dst_path, subkey):
        with h5py.File(src_path, "r") as src, \
            h5py.File(dst_path, "a") as dst:
            for key in src.keys():
                src.copy(src[key][subkey], dst[key], name=subkey)