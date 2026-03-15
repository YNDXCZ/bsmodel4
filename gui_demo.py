import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import cv2
import threading
from PIL import Image, ImageTk
from ultralytics import YOLO
import time
import os

class PoseDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO11 Sitting Posture Detection")
        self.root.geometry("1000x700")

        # UI Layout
        self.left_panel = tk.Frame(self.root, width=200, bg="#f0f0f0")
        self.left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        self.right_panel = tk.Frame(self.root, bg="black")
        self.right_panel.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=10, pady=10)

        # Video/Image Display Label
        self.display_label = tk.Label(self.right_panel, bg="black")
        self.display_label.pack(expand=True, fill=tk.BOTH)

        # Buttons
        self.btn_camera = tk.Button(self.left_panel, text="Open Camera", command=self.start_camera, width=20, height=2)
        self.btn_camera.pack(pady=10)

        self.btn_droidcam = tk.Button(self.left_panel, text="Open DroidCam", command=self.start_droidcam, width=20, height=2)
        self.btn_droidcam.pack(pady=10)

        self.btn_image = tk.Button(self.left_panel, text="Select Image", command=self.select_image, width=20, height=2)
        self.btn_image.pack(pady=10)

        self.btn_video = tk.Button(self.left_panel, text="Select Video", command=self.select_video, width=20, height=2)
        self.btn_video.pack(pady=10)
        
        self.btn_stop = tk.Button(self.left_panel, text="Stop", command=self.stop_processing, width=20, height=2, state=tk.DISABLED)
        self.btn_stop.pack(pady=10)

        # Status Label
        self.status_label = tk.Label(self.left_panel, text="Status: Ready", bg="#f0f0f0", wraplength=180)
        self.status_label.pack(side=tk.BOTTOM, pady=20)

        # Variables
        self.model = None
        self.cap = None
        self.is_running = False
        self.current_thread = None
        self.model_path = "best_v4_314_80.onnx" # 使用 ONNX 模型以加快推理速度
        self.prev_kpts = None
        self.ema_alpha = 0.2  # 平滑系数，越小越平滑但会有略微延迟
        
        # Load Model Thread
        self.status_label.config(text="Status: Loading Model...")
        threading.Thread(target=self.load_model, daemon=True).start()

    def load_model(self):
        try:
            if not os.path.exists(self.model_path):
                self.root.after(0, self.update_status, f"Error: Model '{self.model_path}' not found!")
                return
            # 强制使用 onnx 模型推理，指定 task="pose" 避免有时 onnx 判定出错
            self.model = YOLO(self.model_path, task="pose")
            self.root.after(0, self.update_status, "Status: Model Loaded. Ready.")
        except Exception as e:
            self.root.after(0, self.update_status, f"Model Error: {str(e)}")

    def process_keypoints_and_draw(self, frame, results):
        annotated_frame = frame.copy()
        result = results[0]
        
        # We only process the first person for EMA (multi-person EMA is complex and not requested yet)
        if result.keypoints is None or result.keypoints.data is None or len(result.keypoints.data) == 0:
            return annotated_frame
            
        kpts_data = result.keypoints.data[0].cpu().numpy() # [17, 3] usually
        
        # If the structure isn't what we expect, fallback to YOLO's native plot
        if kpts_data.shape[0] < 17 or kpts_data.shape[1] < 3:
            return result.plot()
        
        # --- 1. EMA Smoothing (时序平滑) ---
        if self.prev_kpts is None:
            self.prev_kpts = kpts_data.copy()
        else:
            # Smooth coordinates, keeping new confidences
            self.prev_kpts[:, :2] = self.ema_alpha * kpts_data[:, :2] + (1 - self.ema_alpha) * self.prev_kpts[:, :2]
            self.prev_kpts[:, 2] = kpts_data[:, 2]
            
        kpts = self.prev_kpts
        
        # --- 2. 开启所有关键点 (不再隐藏手肘、手腕、脚踝) ---
        # disable_indices = [7, 8, 9, 10, 15, 16]
        # for idx in disable_indices:
        #     try:
        #         kpts[idx, 2] = 0.0
        #     except: pass
            
        # --- 3. 远侧/近侧 躯干分离 ---
        # 5: 左肩, 11: 左髋, 13: 左膝
        # 6: 右肩, 12: 右髋, 14: 右膝
        
        # 优化：采用加权置信度，因为肩膀和髋部比膝盖稳定得多
        # 如果单靠总和，一个错误的高分膝盖会把整条线带偏
        weight_shoulder = 1.2
        weight_hip = 1.0    # 髋部最稳定，且处于中间位置
        weight_knee = 0.5   # 膝盖容易被遮挡或检测错位，降低权重
        
        left_conf = (kpts[5, 2] * weight_shoulder + 
                     kpts[11, 2] * weight_hip + 
                     kpts[13, 2] * weight_knee)
                     
        right_conf = (kpts[6, 2] * weight_shoulder + 
                      kpts[12, 2] * weight_hip + 
                      kpts[14, 2] * weight_knee)
        
        if left_conf > right_conf:
            near_indices = [5, 7, 9, 11, 13, 15] # 左侧为近 (肩, 肘, 腕, 髋, 膝, 踝)
            far_indices = [6, 8, 10, 12, 14, 16]
            far_color = (130, 180, 255) # 远侧颜色 (淡黄/淡橙等)
        else:
            near_indices = [6, 8, 10, 12, 14, 16] # 右侧为近
            far_indices = [5, 7, 9, 11, 13, 15]
            far_color = (130, 180, 255)

        near_color = (0, 215, 255) # 近侧颜色 (亮黄)
        
        # --- 4. 解决膝盖重叠 (可选逻辑，已根据“开启所有”请求暂时禁用) ---
        # dist = ((kpts[13, 0] - kpts[14, 0])**2 + (kpts[13, 1] - kpts[14, 1])**2)**0.5
        # if dist < 40 and kpts[13, 2] > 0.1 and kpts[14, 2] > 0.1:
        #     kpts[far_indices[4], 2] = 0.0 
            
        # --- 5. 绘制自定义平滑骨架 ---
        def draw_line(idx1, idx2, color, thickness=2):
            if kpts[idx1, 2] > 0.1 and kpts[idx2, 2] > 0.1:
                pt1 = (int(kpts[idx1, 0]), int(kpts[idx1, 1]))
                pt2 = (int(kpts[idx2, 0]), int(kpts[idx2, 1]))
                cv2.line(annotated_frame, pt1, pt2, color, thickness)
                
        # 头部轮廓连接
        draw_line(0, 1, (200, 200, 200), 1)
        draw_line(0, 2, (200, 200, 200), 1)
        draw_line(1, 3, (200, 200, 200), 1)
        draw_line(2, 4, (200, 200, 200), 1)
        
        # 近侧连线 (加粗)
        draw_line(near_indices[0], near_indices[1], near_color, 4) # 肩 -> 肘
        draw_line(near_indices[1], near_indices[2], near_color, 4) # 肘 -> 腕
        draw_line(near_indices[0], near_indices[3], near_color, 4) # 肩 -> 髋
        draw_line(near_indices[3], near_indices[4], near_color, 4) # 髋 -> 膝
        draw_line(near_indices[4], near_indices[5], near_color, 4) # 膝 -> 踝
        
        # 远侧连线 (细)
        draw_line(far_indices[0], far_indices[1], far_color, 2)
        draw_line(far_indices[1], far_indices[2], far_color, 2)
        draw_line(far_indices[0], far_indices[3], far_color, 2)
        draw_line(far_indices[3], far_indices[4], far_color, 2)
        draw_line(far_indices[4], far_indices[5], far_color, 2)
        
        # 横向连接 (肩连肩、髋连髋)
        draw_line(near_indices[0], far_indices[0], (0, 255, 0), 2)
        draw_line(near_indices[3], far_indices[3], (0, 255, 0), 2)
        
        # 绘制点和置信度标签
        for i, (x, y, conf) in enumerate(kpts):
            if conf > 0.1:
                pt = (int(x), int(y))
                if i in near_indices:
                    cv2.circle(annotated_frame, pt, 6, near_color, -1)
                elif i in far_indices:
                    cv2.circle(annotated_frame, pt, 4, far_color, -1)
                else:
                    cv2.circle(annotated_frame, pt, 3, (200, 200, 200), -1)
                    
                cv2.putText(annotated_frame, f"{conf:.2f}", (int(x)+5, int(y)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
        # 绘制边界框
        boxes = result.boxes.data.cpu().numpy()
        if len(boxes) > 0:
            box = boxes[0] # first person
            cv2.rectangle(annotated_frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 0, 0), 2)
            cv2.putText(annotated_frame, f"Person: {box[4]:.2f}", (int(box[0]), int(box[1])-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        return annotated_frame

    def update_status(self, msg):
        self.status_label.config(text=msg)

    def set_running_state(self, is_running):
        self.is_running = is_running
        state_run = tk.DISABLED if is_running else tk.NORMAL
        state_stop = tk.NORMAL if is_running else tk.DISABLED
        
        self.btn_camera.config(state=state_run)
        self.btn_droidcam.config(state=state_run)
        self.btn_image.config(state=state_run)
        self.btn_video.config(state=state_run)
        self.btn_stop.config(state=state_stop)

        if not is_running:
            self.display_label.config(image='')

    def stop_processing(self):
        self.is_running = False
        self.prev_kpts = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.set_running_state(False)
        self.update_status("Status: Stopped")

    def start_camera(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Model is not loaded yet!")
            return
        
        self.set_running_state(True)
        self.update_status("Status: Running Camera (Press Stop to end)")
        self.current_thread = threading.Thread(target=self.process_video, args=(0,), daemon=True)
        self.current_thread.start()

    def start_droidcam(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Model is not loaded yet!")
            return
            
        url = simpledialog.askstring(
            "DroidCam Connection", 
            "请输入 DroidCam 的视频流地址或摄像头序号\n"
            "(例如: http://192.168.1.198:4747/video 或 1)\n"
            "如果有密码，请使用格式: http://用户名:密码@IP:端口/video"
        )
        if url:
            # 判断是否是数字（如果是虚拟摄像头序号）
            source = int(url) if url.isdigit() else url
            self.set_running_state(True)
            self.update_status("Status: Running DroidCam")
            self.current_thread = threading.Thread(target=self.process_video, args=(source,), daemon=True)
            self.current_thread.start()

    def select_video(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Model is not loaded yet!")
            return
            
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=(("MP4 files", "*.mp4"), ("AVI files", "*.avi"), ("All files", "*.*"))
        )
        if file_path:
            self.set_running_state(True)
            self.update_status(f"Status: Playing Video:\n{os.path.basename(file_path)}")
            self.current_thread = threading.Thread(target=self.process_video, args=(file_path,), daemon=True)
            self.current_thread.start()

    def select_image(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Model is not loaded yet!")
            return
            
        file_path = filedialog.askopenfilename(
            title="Select Image File",
            filetypes=(("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*"))
        )
        if file_path:
            self.set_running_state(True)
            self.update_status(f"Status: Showing Image:\n{os.path.basename(file_path)}")
            # Handle image in a separate thread so GUI doesn't freeze during inference
            threading.Thread(target=self.process_image, args=(file_path,), daemon=True).start()

    def process_image(self, file_path):
        frame = cv2.imread(file_path)
        if frame is None:
            self.root.after(0, self.update_status, "Error: Could not read image.")
            self.root.after(0, self.set_running_state, False)
            return

        self.prev_kpts = None  # 每张独立的图片不使用之前的平滑状态

        # Inference
        results = self.model.predict(source=frame, conf=0.5, save=False, verbose=False)
        
        annotated_frame = self.process_keypoints_and_draw(frame, results)

        self.root.after(0, self.display_frame, annotated_frame)
        # We don't reset running state here because we want the image to stay on screen until "Stop" is pressed
        # or another source is selected.
        self.root.after(0, lambda: self.btn_stop.config(state=tk.NORMAL))

    def process_video(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.root.after(0, self.update_status, "Error: Could not open video source.")
            self.root.after(0, self.set_running_state, False)
            return

        prev_time = 0
        while self.is_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            current_time = time.time()
            fps = 1 / (current_time - prev_time) if current_time - prev_time > 0 else 0
            prev_time = current_time

            results = self.model.predict(source=frame, conf=0.5, save=False, verbose=False)
            
            annotated_frame = self.process_keypoints_and_draw(frame, results)

            cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Use after() to schedule GUI update from secondary thread
            self.root.after(0, self.display_frame, annotated_frame)
            time.sleep(0.01) # Small sleep to prevent freezing GUI

        if self.cap:
            self.cap.release()
        
        # If thread completes naturally (end of video)
        if self.is_running:
            self.root.after(0, self.stop_processing)

    def display_frame(self, frame):
        # Convert BGR (OpenCV) to RGB (PIL)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to fit the label roughly (maintaining aspect ratio)
        h, w = frame_rgb.shape[:2]
        label_w = self.right_panel.winfo_width()
        label_h = self.right_panel.winfo_height()
        
        if label_w > 10 and label_h > 10: # Only resize if window is drawn
            scale = min(label_w/w, label_h/h)
            new_w, new_h = int(w * scale), int(h * scale)
            if new_w > 0 and new_h > 0:
                frame_rgb = cv2.resize(frame_rgb, (new_w, new_h))

        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        
        self.display_label.imgtk = imgtk # Keep a reference!
        self.display_label.configure(image=imgtk)

    def on_closing(self):
        self.stop_processing()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = PoseDetectionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
