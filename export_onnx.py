import traceback
from ultralytics import YOLO

try:
    print("Loading YOLO model...")
    model = YOLO('best_v4_314_80.pt')
    print("Exporting to ONNX...")
    model.export(format='onnx')
    print("Export successful!")
except Exception as e:
    with open('export_error.txt', 'w') as f:
        traceback.print_exc(file=f)
    print("Export failed, traceback saved to export_error.txt")
