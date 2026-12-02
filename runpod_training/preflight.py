import argparse
from pathlib import Path
import json
import hashlib

def main():
    # reading arguments
    parser = argparse.ArgumentParser(description = "Check Wam dataset")
    parser.add_argument("dataset_dir", type = Path, help = "dir contains the embedddings")
    args = parser.parse_args()
    
    # finding the index
    indexpath = args.dataset_dir / "dataset_index.json"
    
    if indexpath.is_file():
        print("Dataset index found :", indexpath)
    else:
        parser.exit(2, f"Dataset index not found : {indexpath}\n")

    index = json.loads(indexpath.read_text(encoding = "utf-8"))
    trajectories = index["trajectories"]
    missing = []
    
    # checking embeddings
    for traject in trajectories:
        embedding_path = args.dataset_dir / traject["file"]
        if embedding_path.is_file():
            print("Embedding found :", embedding_path)
        else:
            print("Embedding not found :", embedding_path)
            missing.append(embedding_path)
    if missing:
        print("Missing embeddings")
        parser.error(
            f"{len(missing)} embeddings are missing\n"
            f"first missing embedding : {missing[0]}"
        )
    print("All embeddings found")
    print(f"all {len(trajectories)} embeddings are present")
    
    
    # reading split
    splitpath = args.dataset_dir / "train_val_split.json"
    if splitpath.is_file():
        print("Dataset split found :", splitpath)
    else:
        parser.exit(2, f"Dataset split not found : {splitpath}\n")
        
    split = json.loads(splitpath.read_text(encoding = "utf-8"))
    
    train = split["splits"]["train"]["trajectories"]
    
    validation = split["splits"]["validation"]["trajectories"]
    
    index_names = set()
    for traject in trajectories:
        index_names.add(traject["trajectory"])

    # check split cover
    checked = set()
    for name in train + validation:
        if name in index_names:
            if name in checked:
                parser.error(f"Trajectory appears twice : {name}")
            else:
                checked.add(name)
        else:
            parser.error(f"Trajectory not found in the index : {name}")

    if len(checked) == len(index_names):
        print("Train trajectories :", len(train))
        print("Validation trajectories :", len(validation))
        print("Dataset split passed")
    else:
        parser.error("Some trajectories are missing from the split")

    # matching file hashes
    actionpath = args.dataset_dir / "action_stats.json"

    if actionpath.is_file():
        action_stats = json.loads(actionpath.read_text(encoding = "utf-8"))

        indexhash = hashlib.sha256(indexpath.read_bytes()).hexdigest()
        splithash = hashlib.sha256(splitpath.read_bytes()).hexdigest()

        if split["index_sha256"] == indexhash:
            if action_stats["split_sha256"] == splithash:
                print("Index, split and action stats match")
            else:
                parser.error("Action stats were made from a different split")
        else:
            parser.error("Dataset split was made from a different index")
    else:
        parser.exit(2, f"Action stats not found : {actionpath}\n")


if __name__ == "__main__":
    main()
