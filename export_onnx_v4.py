from ultralytics import YOLO

def export_v4_optimized():
    # 指定要转换的 PyTorch 模型
    model_path = "best_v4_314_80.pt" 
    
    print(f"正在加载模型: {model_path}")
    model = YOLO(model_path)
    
    # 执行导出：
    # format='onnx' -> 导出为 ONNX 格式
    # simplify=True -> 核心优化！合并算子，大幅提升 Intel CPU 推理速度
    # imgsz=320 -> 分辨率减半，计算量变为 1/4，是达到 29 FPS 的关键
    #但是现在这个之前用640导出的精度和速度都不错
    print(f"开始导出深度优化版 ONNX (imgsz=320, simplify=True)...")
    
    success = model.export(
        format="onnx", 
        imgsz=320, 
        simplify=True,
        opset=12  # 提高在旧版环境或 CPU 上的兼容性
    )
    
    if success:
        print(f"\n✅ 导出成功！")
        print(f"优化后的模型已生成。您现在可以在 gui_demo.py 中加载它。")
        print(f"预期性能：Intel i5-1240P 上约 25-30 FPS")
    else:
        print("\n❌ 导出失败，请检查报错信息。")

if __name__ == "__main__":
    export_v4_optimized()
