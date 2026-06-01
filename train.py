import os
import torch
from ultralytics import YOLO

def main():
    # 1. Print system info to confirm CUDA is working
    print("=== System Info ===")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    if cuda_available:
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    else:
        print("WARNING: CUDA is not available! Training will run on CPU, which is very slow.")

    # 2. Paths
    dataset_yaml = os.path.abspath(r"f:\MEET\Technoyuga\Model\dataset_balanced\data_balanced.yaml")
    print(f"Dataset config path: {dataset_yaml}")
    
    # Verify the config exists
    if not os.path.exists(dataset_yaml):
        raise FileNotFoundError(f"Dataset config not found at {dataset_yaml}")

    # 3. Load YOLOv8s model
    # yolov8s.pt is the small model (22.5M params), good balance between speed and accuracy
    print("Loading pretrained YOLOv8s model...")
    model = YOLO("yolov8s.pt")

    # 4. Train the model
    # Optimized parameters for RTX 3050 (4 GB VRAM):
    # - batch=8: Safe batch size to prevent Out of Memory (OOM) errors on 4GB VRAM
    # - imgsz=640: Standard image size for YOLOv8
    # - device=0: Explicitly use the first GPU
    # - amp=True: Automatic Mixed Precision (reduces memory usage and speeds up training)
    # - workers=2: Limit CPU workers to prevent excessive system memory consumption
    # - cache=False: Do not cache images in RAM to save system memory
    print("Starting training...")
    results = model.train(
        data=dataset_yaml,
        epochs=50,
        imgsz=640,
        batch=8,
        device=0 if cuda_available else 'cpu',
        amp=True,
        workers=2,
        cache=False,
        project="runs",
        name="detect/train",
        exist_ok=True
    )
    print("Training completed successfully!")
    print(f"Results saved to: {results.save_dir}")

if __name__ == "__main__":
    main()
