import json
import numpy as np
from sklearn.model_selection import KFold

def create_canonical_splits(dataset_name,seed = 15,additional_name='1'):
    all_splits = []
    if dataset_name == 'tvsum':
        video_names = [f'video_{i}' for i in range(1,51)]
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        for split, (train_idx, val_idx) in enumerate(kf.split(video_names), start=1):
                    train = [video_names[i] for i in train_idx]
                    validation = [video_names[i] for i in val_idx]
                    data = {
                            "train": train,
                            "val": validation
                        }
                    all_splits.append(data)
    if dataset_name == 'summe':
            video_names = [f'video_{i}' for i in range(1,26)]
            kf = KFold(n_splits=5, shuffle=True, random_state=seed)
            for split, (train_idx, val_idx) in enumerate(kf.split(video_names), start=1):
                        train = [video_names[i] for i in train_idx]
                        validation = [video_names[i] for i in val_idx]
                        data = {
                                "train": train,
                                "val": validation
                            }
                        all_splits.append(data)

    with open(f"{dataset_name}_can_{additional_name}.json", "w") as f:
                                    json.dump(all_splits, f, indent=2)


if __name__ == "__main__":
        create_canonical_splits('tvsum',15,'2')
        create_canonical_splits('tvsum',25,'3')
        create_canonical_splits('tvsum',35,'4')
        create_canonical_splits('tvsum',45,'5')
        create_canonical_splits('summe',25,'3')
        create_canonical_splits('summe',35,'4')
        create_canonical_splits('summe',45,'5')
