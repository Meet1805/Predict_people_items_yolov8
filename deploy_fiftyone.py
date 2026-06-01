import os
import fiftyone as fo
from ultralytics import YOLO

def main():
    dataset_name = "ppe_balanced_detection"
    
    # 1. Clean up existing dataset if any to avoid duplicates
    if dataset_name in fo.list_datasets():
        print(f"Dataset '{dataset_name}' already exists. Re-creating it to start fresh...")
        fo.delete_dataset(dataset_name)

    # Create empty dataset
    dataset = fo.Dataset(dataset_name)

    # YAML path and classes
    dataset_dir = r"f:\MEET\Technoyuga\Model\dataset_balanced"
    yaml_path = os.path.join(dataset_dir, "data_balanced.yaml")
    
    # Class names from dataset config
    classes = [
        "helmet", "gloves", "vest", "boots", "goggles", "none", 
        "Person", "no_helmet", "no_goggle", "no_gloves", "no_boots"
    ]
    dataset.default_classes = classes

    # 2. Import each split explicitly and tag them
    splits = ["train", "val", "test"]
    for split in splits:
        print(f"\nImporting '{split}' split...")
        images_dir = os.path.join(dataset_dir, "images", split)
        labels_dir = os.path.join(dataset_dir, "labels", split)
        
        if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
            print(f"Skipping '{split}' split (directories not found)")
            continue
            
        # Import split into a temporary dataset
        split_dataset = fo.Dataset.from_dir(
            dataset_type=fo.types.YOLOv5Dataset,
            dataset_dir=dataset_dir,
            yaml_path=yaml_path,
            split=split,
            name=f"temp_{split}"
        )
        
        # Tag each sample with its split name
        for sample in split_dataset:
            sample.tags.append(split)
            sample.save()
            
        # Merge into the main dataset
        dataset.merge_samples(split_dataset)
        
        # Delete temporary dataset to clean up
        fo.delete_dataset(f"temp_{split}")

    print(f"\nSuccessfully imported dataset. Total samples: {len(dataset)}")
    print(f"Splits summary:")
    for split in splits:
        print(f" - {split}: {len(dataset.match_tags(split))} samples")

    # 3. Load the YOLOv8 model and generate predictions
    model_path = os.path.abspath(r"f:\MEET\Technoyuga\Model\runs\detect\train\weights\best.pt")
    if not os.path.exists(model_path):
        print(f"\nWARNING: Trained model not found at {model_path}")
        print("Starting FiftyOne with Ground Truth annotations only.")
    else:
        print(f"\nLoading trained YOLOv8 model from {model_path}...")
        model = YOLO(model_path)
        
        # Run inference on validation and test sets
        inference_view = dataset.match_tags(["val", "test"])
        print(f"Generating model predictions for {len(inference_view)} samples (validation + test)...")
        
        with fo.ProgressBar() as pb:
            for sample in pb(inference_view):
                # Run YOLOv8 detection
                # conf=0.25 is standard detection confidence threshold
                result = model(sample.filepath, conf=0.25, verbose=False)[0]
                
                # Convert results to FiftyOne format
                detections = []
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    label = model.names[cls]
                    
                    # Convert bounding box coordinates to FiftyOne normalized format:
                    # [x_min, y_min, width, height] relative to image dimensions
                    h, w = result.orig_shape
                    rel_box = [
                        x1 / w,
                        y1 / h,
                        (x2 - x1) / w,
                        (y2 - y1) / h
                    ]
                    
                    detections.append(
                        fo.Detection(
                            label=label,
                            bounding_box=rel_box,
                            confidence=conf
                        )
                    )
                
                # Save predictions to the 'yolov8_predictions' field
                sample["yolov8_predictions"] = fo.Detections(detections=detections)
                sample.save()
        
        print("\nModel predictions successfully added.")

        # 4. Run FiftyOne model evaluation
        print("\nRunning evaluation on validation split...")
        val_view = dataset.match_tags("val")
        
        # Evaluate yolov8_predictions against ground_truth
        results = val_view.evaluate_detections(
            "yolov8_predictions",
            gt_field="ground_truth",
            eval_key="yolov8_eval",
            compute_mAP=True
        )
        
        print("\nYOLOv8 Model Evaluation Report (Validation Split):")
        results.print_report()

    # 5. Launch FiftyOne App
    print("\nLaunching FiftyOne App local web server...")
    # This starts the local server on http://localhost:5151 and opens it in your default browser
    session = fo.launch_app(dataset, port=5151)
    
    print("\nFiftyOne App is running. Keep this terminal window open to keep the session alive.")
    print("Press Ctrl+C in this terminal to stop the server.")
    
    # Keep the session running/alive
    session.wait()

if __name__ == "__main__":
    main()
