import os
import shutil
import random
from collections import defaultdict

# Set random seed for reproducibility
random.seed(42)

CLASSES = {
    0: "helmet",
    1: "gloves",
    2: "vest",
    3: "boots",
    4: "goggles",
    5: "none",
    6: "Person",
    7: "no_helmet",
    8: "no_goggle",
    9: "no_gloves",
    10: "no_boots"
}

def analyze_labels(labels_dir):
    """
    Analyzes the YOLO label files in a directory and returns class counts
    and a mapping of filename -> list of class IDs.
    """
    class_counts = defaultdict(int)
    image_classes = {}
    
    if not os.path.exists(labels_dir):
        print(f"Directory {labels_dir} does not exist.")
        return class_counts, image_classes

    for filename in os.listdir(labels_dir):
        if filename.endswith('.txt'):
            file_path = os.path.join(labels_dir, filename)
            image_name = filename[:-4]
            image_classes[image_name] = []
            
            with open(file_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(parts[0])
                        class_counts[class_id] += 1
                        image_classes[image_name].append(class_id)
                        
    return class_counts, image_classes

def print_statistics(class_counts, title="Dataset Statistics"):
    print(f"\n=== {title} ===")
    total = sum(class_counts.values())
    for class_id in sorted(CLASSES.keys()):
        count = class_counts.get(class_id, 0)
        percentage = (count / total * 100) if total > 0 else 0
        print(f"Class {class_id:2d} ({CLASSES[class_id]:<10}): {count:5d} ({percentage:5.2f}%)")
    print(f"Total instances: {total}")

def balance_dataset(src_root, dest_root, undersample_majority_ratio=0.5, oversample_target=150):
    """
    Balances the dataset and copies it to dest_root.
    """
    train_images_src = os.path.join(src_root, "images", "train")
    train_labels_src = os.path.join(src_root, "labels", "train")
    
    print("Analyzing original training split...")
    original_counts, image_classes = analyze_labels(train_labels_src)
    print_statistics(original_counts, "Original Train Distribution")
    
    # Identify minority and majority classes based on counts
    # Majority classes: helmet (0), vest (2), Person (6)
    # Minority classes: gloves (1), boots (3), goggles (4), none (5), no_helmet (7), no_goggle (8), no_gloves (9), no_boots (10)
    majority_classes = {0, 2, 6}
    
    # We want to resample the training files
    image_copy_counts = defaultdict(int)
    
    # Class-to-images index for minority classes (using set to avoid duplicate images)
    minority_class_images = defaultdict(set)
    for img, cls_ids in image_classes.items():
        has_minority = False
        for c in cls_ids:
            if c not in majority_classes:
                minority_class_images[c].add(img)
                has_minority = True
        
        if not has_minority:
            # This image contains ONLY majority classes
            # We undersample it
            if random.random() < undersample_majority_ratio:
                image_copy_counts[img] = 1
        else:
            # This image contains at least one minority class
            # We keep it as is
            image_copy_counts[img] = 1

    # Oversample minority classes that have too few instances in our selected set
    for c in CLASSES.keys():
        if c in majority_classes:
            continue
        
        imgs_with_c = list(minority_class_images[c])
        if not imgs_with_c:
            continue
            
        # Count current instances in our selected set
        current_instances = sum(image_copy_counts[img] * image_classes[img].count(c) for img in imgs_with_c)
        if current_instances < oversample_target:
            diff = oversample_target - current_instances
            print(f"Class {c} ({CLASSES[c]}) has only {current_instances} instances in selected set. Oversampling by {diff}...")
            # Pick random images containing this class and increment their copy count
            duplicates = random.choices(imgs_with_c, k=diff)
            for img in duplicates:
                if image_copy_counts[img] == 0:
                    image_copy_counts[img] = 1
                image_copy_counts[img] += 1

    # Let's count occurrences in the balanced setup to verify
    balanced_counts = defaultdict(int)
    for img, copies in image_copy_counts.items():
        for c in image_classes[img]:
            balanced_counts[c] += copies
            
    print_statistics(balanced_counts, "Balanced Train Distribution (Simulated)")
    
    # Let's create the balanced dataset folders
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(dest_root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dest_root, "labels", split), exist_ok=True)
        
    # Copy train split (with duplication if needed)
    print("\nCopying training split to destination...")
    total_copied = 0
    for img_name, copies in image_copy_counts.items():
        if copies == 0:
            continue
            
        # Source file paths
        img_ext = None
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            if os.path.exists(os.path.join(train_images_src, img_name + ext)):
                img_ext = ext
                break
        
        if img_ext is None:
            print(f"Warning: Image file for {img_name} not found!")
            continue
            
        img_src_path = os.path.join(train_images_src, img_name + img_ext)
        lbl_src_path = os.path.join(train_labels_src, img_name + ".txt")
        
        for copy_idx in range(copies):
            if copy_idx == 0:
                dest_name = img_name
            else:
                dest_name = f"{img_name}_aug{copy_idx}"
                
            img_dest_path = os.path.join(dest_root, "images", "train", dest_name + img_ext)
            lbl_dest_path = os.path.join(dest_root, "labels", "train", dest_name + ".txt")
            
            shutil.copy2(img_src_path, img_dest_path)
            shutil.copy2(lbl_src_path, lbl_dest_path)
            total_copied += 1
            
    print(f"Copied {len(image_copy_counts)} unique training images (total copies written: {total_copied})")

    # Copy val and test splits as-is
    for split in ["val", "test"]:
        print(f"Copying {split} split as-is...")
        img_src_dir = os.path.join(src_root, "images", split)
        lbl_src_dir = os.path.join(src_root, "labels", split)
        
        img_dest_dir = os.path.join(dest_root, "images", split)
        lbl_dest_dir = os.path.join(dest_root, "labels", split)
        
        for file in os.listdir(img_src_dir):
            shutil.copy2(os.path.join(img_src_dir, file), os.path.join(img_dest_dir, file))
            
        for file in os.listdir(lbl_src_dir):
            shutil.copy2(os.path.join(lbl_src_dir, file), os.path.join(lbl_dest_dir, file))
            
    # Generate data_balanced.yaml
    yaml_content = f"""# Balanced Construction-PPE dataset
path: {os.path.abspath(dest_root)} # dataset root dir
train: images/train
val: images/val
test: images/test

# Classes
names:
  0: helmet
  1: gloves
  2: vest
  3: boots
  4: goggles
  5: none
  6: Person
  7: no_helmet
  8: no_goggle
  9: no_gloves
  10: no_boots
"""
    yaml_path = os.path.join(dest_root, "data_balanced.yaml")
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"Generated config file at {yaml_path}")

if __name__ == "__main__":
    src = r"f:\MEET\Technoyuga\Model\dataset"
    dest = r"f:\MEET\Technoyuga\Model\dataset_balanced"
    balance_dataset(src, dest, undersample_majority_ratio=0.4, oversample_target=120)
