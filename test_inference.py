import os
import sys
import random
from ultralytics import YOLO

def main():
    model_path = os.path.abspath(r"f:\MEET\Technoyuga\Model\runs\detect\train\weights\best.pt")
    
    if not os.path.exists(model_path):
        print(f"ERROR: Trained model weights not found at: {model_path}")
        print("Please train the model first.")
        return

    print("Loading trained model...")
    model = YOLO(model_path)
    
    print("\nSelect a testing option:")
    print("1. Test on a random image from the test dataset")
    print("2. Test on a specific image or video file")
    print("3. Test on real-time Webcam stream")
    
    choice = input("Enter choice (1, 2, or 3): ").strip()
    
    if choice == '1':
        # Pick a random image from test split
        test_img_dir = os.path.abspath(r"f:\MEET\Technoyuga\Model\dataset_balanced\images\test")
        if not os.path.exists(test_img_dir):
            print(f"Test directory not found at {test_img_dir}")
            return
            
        test_images = [f for f in os.listdir(test_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not test_images:
            print("No images found in the test directory.")
            return
            
        selected_image = random.choice(test_images)
        image_path = os.path.join(test_img_dir, selected_image)
        print(f"\nSelected random test image: {selected_image}")
        
        # Run inference
        print("Running detection...")
        results = model.predict(source=image_path, save=True, conf=0.25, project="runs/detect", name="predict")
        
        # Locate saved results
        saved_dir = results[0].save_dir
        saved_path = os.path.join(saved_dir, os.path.basename(image_path))
        print(f"\nSuccess! Visualized detection result saved to:")
        print(f" -> {saved_path}")

    elif choice == '2':
        file_path = input("Enter path to your image or video file: ").strip()
        # Remove surrounding quotes if dragged-and-dropped into terminal
        file_path = file_path.strip("'\"")
        
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}")
            return
            
        print(f"\nRunning detection on: {file_path}")
        results = model.predict(source=file_path, save=True, conf=0.25, project="runs/detect", name="predict")
        
        saved_dir = results[0].save_dir
        print(f"\nSuccess! Visualized results saved in directory: {saved_dir}")

    elif choice == '3':
        print("\nStarting live webcam detection...")
        print("Press 'q' in the window to stop the webcam stream.")
        # source=0 represents the default system webcam
        model.predict(source=0, show=True, conf=0.25)
        
    else:
        print("Invalid choice.")

if __name__ == "__main__":
    main()
