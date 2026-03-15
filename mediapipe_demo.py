import cv2
import mediapipe as mp
import time
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="MediaPipe Pose Detection Demo")
    parser.add_argument("--source", type=str, default="0", help="Camera ID (0, 1) or path to video file")
    parser.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2], help="Model complexity (0, 1, 2)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Initialize MediaPipe Pose
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=args.complexity,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Parse source correctly
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open source {args.source}")
        return

    print(f"Starting MediaPipe Pose (Complexity: {args.complexity})...")
    print("Press 'q' to quit.")

    prev_time = 0
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        # Convert to RGB as required by MediaPipe
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        start_time = time.time()
        results = pose.process(image_rgb)
        end_time = time.time()
        
        # Calculate FPS
        fps = 1 / (end_time - prev_time) if prev_time > 0 else 0
        prev_time = end_time
        
        # Draw the pose annotations on the image.
        image.flags.writeable = True
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
            )
            
            # Example: Accessing a specific landmark
            # landmarks = results.pose_landmarks.landmark
            # nose = landmarks[mp_pose.PoseLandmark.NOSE]
            # print(f"Nose: x={nose.x}, y={nose.y}, visibility={nose.visibility}")

        # Display FPS and Complexity
        cv2.putText(image, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(image, f"MediaPipe Lvl: {args.complexity}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow('MediaPipe Pose Detection', image)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()

if __name__ == "__main__":
    main()
