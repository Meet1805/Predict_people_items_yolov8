import os
from ultralytics import YOLO

def main():
    model_path = os.path.abspath(r"f:\MEET\Technoyuga\Model\runs\detect\train\weights\best.pt")
    dataset_yaml = os.path.abspath(r"f:\MEET\Technoyuga\Model\dataset_balanced\data_balanced.yaml")

    print("=== Evaluation ===")
    if not os.path.exists(model_path):
        print(f"ERROR: Trained model checkpoint not found at {model_path}")
        print("Please run train.py first to train the model.")
        return

    # 1. Load the trained model
    print(f"Loading trained model from {model_path}...")
    model = YOLO(model_path)

    # 2. Run validation on the test set
    # By default, val() uses the val split. Passing split='test' tells it to evaluate on the test split.
    print("Evaluating model on test dataset...")
    metrics = model.val(
        data=dataset_yaml,
        split='test',
        device=0,
        workers=2
    )

    # 3. Print main metrics
    print("\n=== Test Evaluation Results ===")
    print(f"mAP@50: {metrics.box.map50:.4f}")
    print(f"mAP@50-95: {metrics.box.map:.4f}")
    print(f"Precision (all classes): {metrics.box.mp:.4f}")
    print(f"Recall (all classes): {metrics.box.mr:.4f}")

    print("\nMetrics per class:")
    for class_id, class_name in metrics.names.items():
        # Get metrics for this class
        # Class-specific values are indexable
        p = metrics.box.class_result(class_id)[0]
        r = metrics.box.class_result(class_id)[1]
        ap50 = metrics.box.class_result(class_id)[2]
        ap = metrics.box.class_result(class_id)[3]
        print(f"  Class {class_id:2d} ({class_name:<10}): Precision={p:.4f}, Recall={r:.4f}, mAP@50={ap50:.4f}, mAP@50-95={ap:.4f}")

if __name__ == "__main__":
    main()
