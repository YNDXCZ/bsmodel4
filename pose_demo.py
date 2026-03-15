import cv2
import time
import argparse
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="YOLO11 Pose Detection Prototype")
    parser.add_argument("--model", type=str, default="best_v4_314_80.onnx", help="Path to the YOLOv11 pose model (e.g., best_v4_314_80.onnx)")
    parser.add_argument("--source", type=str, default="0", help="Camera ID (0, 1) or path to video file")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold for detection")
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"Loading YOLO11 pose model from: {args.model}")
    try:
        model = YOLO(args.model)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure you have ultralytics>=8.3.0 installed for YOLO11 support.")
        return

    # Parse source correctly (integer for webcam, string for file)
    source = int(args.source) if args.source.isdigit() else args.source
    
    # Check if the source is an image file
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
    is_image = isinstance(source, str) and source.lower().endswith(image_extensions)

    if is_image:
        print(f"Processing image: {source}")
        frame = cv2.imread(source)
        if frame is None:
            print(f"Error: Could not read image: {source}")
            return
            
        # Run inference on the image
        results = model.predict(source=frame, conf=args.conf, save=False, verbose=False)
        result = results[0]
        annotated_frame = result.plot()
        
        # Display keypoints info
        if result.keypoints is not None:
            kpts = result.keypoints.data
            num_persons = len(kpts)
            cv2.putText(
                annotated_frame, 
                f"Persons: {num_persons}", 
                (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 255, 0), 
                2
            )
            
        # Show image and wait for user to press any key
        cv2.imshow("Sitting Posture Detection - Image Result", annotated_frame)
        print("Press any key to close the image window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # If not an image, treat as video source (webcam or video file)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open camera or video source: {args.source}")
        return

    print("Starting video processing... Press 'q' to quit.")
    
    prev_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame or reached end of video.")
            break

        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time

        # Run inference
        results = model.predict(source=frame, conf=args.conf, save=False, verbose=False)
        
        # results is a list of Results objects. We process the first one (since batch size is 1 here)
        result = results[0]
        
        # The ultralytics Results object has a handy plot() method 
        # which draws the bboxes and keypoints for us.
        annotated_frame = result.plot()
        
        # Display FPS
        cv2.putText(
            annotated_frame, 
            f"FPS: {fps:.1f}", 
            (10, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (0, 255, 0), 
            2
        )
        
        # Example of how you can extract keypoints for your SVM classifier later
        if result.keypoints is not None:
            # keypoints.data shape is (num_persons, num_keypoints, 3) where 3 is (x, y, confidence)
            # or shape is (num_persons, num_keypoints, 2)
            kpts = result.keypoints.data
            num_persons = len(kpts)
            
            cv2.putText(
                annotated_frame, 
                f"Persons: {num_persons}", 
                (10, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 255, 0), 
                2
            )
            
            # Print keypoints to console for the first person detected (uncomment for debug)
            # if num_persons > 0:
            #     print(f"Person 1 keypoints:\n{kpts[0]}")

        cv2.imshow("Sitting Posture Detection - YOLO11 Pose", annotated_frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
