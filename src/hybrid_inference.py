
from ultralytics import YOLO
from src.patchcore_loader import load_patchcore

from PIL import Image
import torch
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np
import cv2

# ==========================================
# 1. LOAD TRAINED MODELS
# ==========================================

yolo_model = YOLO("models/yolov8_best.pt")
patchcore_model = load_patchcore()

print("YOLO and PatchCore loaded successfully!")


# ==========================================
# 2. HYBRID INSPECTION FUNCTION
# ==========================================

def inspect_image(image_path):

    # Load original image
    image = Image.open(image_path).convert("RGB")

    # --------------------------------------
    # YOLO: KNOWN DEFECT DETECTION
    # --------------------------------------

    yolo_results = yolo_model.predict(
        source=image_path,
        conf=0.25,
        verbose=False
    )

    detections = []

    for box in yolo_results[0].boxes:

        detections.append({
            "class": yolo_model.names[int(box.cls.item())],
            "confidence": float(box.conf.item()),
            "bbox": box.xyxy[0].tolist()
        })

    # --------------------------------------
    # PATCHCORE: ANOMALY DETECTION
    # --------------------------------------

    transform = T.Compose([
        T.Resize((64, 400)),
        T.ToTensor()
    ])

    image_tensor = transform(image).unsqueeze(0)

    patchcore_model.eval()

    with torch.inference_mode():
        anomaly_prediction = patchcore_model(image_tensor)

    anomaly_score = float(
        anomaly_prediction.pred_score.item()
    )

    anomaly_map = (
        anomaly_prediction.anomaly_map[0, 0]
        .cpu()
        .numpy()
    )

    return {
        "original_image": image,
        "yolo_detections": detections,
        "anomaly_score": anomaly_score,
        "anomaly_map": anomaly_map
    }


# ==========================================
# 3. HYBRID DECISION ENGINE
# ==========================================

def make_decision(yolo_detections, anomaly_score):

    if yolo_detections:
        return "Known Defect"

    elif anomaly_score >= 0.50000054:
        return "Potential Unknown Anomaly"

    else:
        return "Normal"


# ==========================================
# 4. VISUALIZATION
# ==========================================

def visualize_inspection(result, decision):

    image = result["original_image"]
    anomaly_map = result["anomaly_map"]
    detections = result["yolo_detections"]

    # Convert original image to numpy
    image_array = np.array(image)

    # Resize anomaly map to original dimensions
    anomaly_map_resized = cv2.resize(
        anomaly_map,
        (image.width, image.height)
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original image
    axes[0].imshow(image_array)
    axes[0].set_title("Original Steel Image")

    # YOLO detections
    axes[1].imshow(image_array)

    for detection in detections:

        x1, y1, x2, y2 = detection["bbox"]

        rectangle = plt.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            fill=False,
            edgecolor="red",
            linewidth=2
        )

        axes[1].add_patch(rectangle)

        axes[1].text(
            x1,
            max(0, y1 - 5),
            f'{detection["class"]}: {detection["confidence"]:.2f}',
            color="white",
            backgroundcolor="red"
        )

    axes[1].set_title("YOLO Defect Detection")

    # PatchCore heatmap
    axes[2].imshow(image_array)
    axes[2].imshow(
        anomaly_map_resized,
        cmap="jet",
        alpha=0.45
    )

    axes[2].set_title("PatchCore Anomaly Heatmap")

    for ax in axes:
        ax.axis("off")

    plt.suptitle(
        f"Final Inspection Decision: {decision}",
        fontsize=15
    )

    plt.tight_layout()
    plt.show()


# ==========================================
# 5. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    image_path = "data/raw/train_images/1c96b0bbc.jpg"

    result = inspect_image(image_path)

    decision = make_decision(
        result["yolo_detections"],
        result["anomaly_score"]
    )

    print("\n========== INSPECTION REPORT ==========")

    print("\nYOLO DETECTIONS:")

    for detection in result["yolo_detections"]:
        print(detection)

    print("\nPATCHCORE ANOMALY SCORE:")
    print(result["anomaly_score"])

    print("\nFINAL INSPECTION DECISION:")
    print(decision)

    print("\n=======================================")

    visualize_inspection(result, decision)
