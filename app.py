
import streamlit as st
import requests
import numpy as np
import matplotlib.pyplot as plt
import cv2

from PIL import Image
from io import BytesIO
from matplotlib.patches import Rectangle


# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="IntelliInspect",
    page_icon="🔍",
    layout="wide"
)


# =====================================
# CUSTOM STYLING
# =====================================

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.block-container {
    padding-top: 2rem;
}
.metric-card {
    background: #1c2430;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# HEADER
# =====================================

st.title("🔍 IntelliInspect")
st.subheader("AI-Powered Steel Surface Defect Inspection")

st.caption(
    "Hybrid inspection system using YOLOv8 and PatchCore"
)

st.divider()


# =====================================
# IMAGE UPLOAD
# =====================================

uploaded_file = st.file_uploader(
    "Upload Steel Surface Image",
    type=["jpg", "jpeg", "png"]
)


# =====================================
# INSPECTION FUNCTION
# =====================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption=uploaded_file.name,
        width="stretch"
    )

    if st.button("Run Inspection", type="primary"):

        with st.spinner("Running YOLO and PatchCore inspection..."):

            try:
                response = requests.post(
                    "http://127.0.0.1:8000/inspect",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                        )
                    },
                    timeout=120
                )

                response.raise_for_status()
                result = response.json()

                st.success("Inspection completed successfully!")

                # =====================================
                # INSPECTION SUMMARY
                # =====================================

                decision = result["decision"]

                detections = result["yolo"]["detections"]

                anomaly_score = result["patchcore"]["anomaly_score"]

                st.divider()
                st.subheader("Inspection Summary")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "YOLO Detections",
                        result["yolo"]["total_detections"]
                    )

                with col2:
                    st.metric(
                        "Anomaly Score",
                        f"{anomaly_score:.4f}"
                    )

                with col3:
                    st.metric(
                        "Detected Classes",
                        len(set(d["class"] for d in detections))
                    )

                if decision == "Known Defect":
                    st.error(f"Inspection Result: {decision}")

                elif decision == "Potential Unknown Anomaly":
                    st.warning(f"Inspection Result: {decision}")

                else:
                    st.success(f"Inspection Result: {decision}")

                # =====================================
                # VISUALIZATION
                # =====================================

                st.divider()
                st.subheader("Visual Inspection Results")

                original = np.array(image)

                height, width = original.shape[:2]

                anomaly_map = np.array(
                    result["patchcore"]["anomaly_map"]
                )

                anomaly_map = cv2.resize(
                    anomaly_map,
                    (width, height)
                )

                fig, axes = plt.subplots(
                    1, 3,
                    figsize=(18, 5)
                )

                # Original image
                axes[0].imshow(original)
                axes[0].set_title("Original Steel Image")

                # YOLO bounding boxes
                axes[1].imshow(original)

                for detection in detections:

                    x1, y1, x2, y2 = detection["bbox"]

                    rectangle = Rectangle(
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
                        backgroundcolor="red",
                        fontsize=8
                    )

                axes[1].set_title("YOLO Defect Detection")

                # PatchCore heatmap
                axes[2].imshow(original)

                axes[2].imshow(
                    anomaly_map,
                    cmap="jet",
                    alpha=0.45
                )

                axes[2].set_title("PatchCore Anomaly Heatmap")

                for ax in axes:
                    ax.axis("off")

                plt.tight_layout()

                st.pyplot(fig)
                plt.close(fig)

                # =====================================
                # DEFECT DETAILS
                # =====================================

                st.divider()
                st.subheader("YOLO Detection Details")

                if detections:

                    for index, detection in enumerate(detections, 1):

                        st.write(
                            f"**Detection {index}:** "
                            f"{detection['class']} | "
                            f"Confidence: {detection['confidence']:.2%}"
                        )

                else:
                    st.info("YOLO did not detect any known defect.")

                # =====================================
                # PATCHCORE DETAILS
                # =====================================

                st.divider()
                st.subheader("PatchCore Analysis")

                st.write(
                    f"Anomaly Score: **{anomaly_score:.4f}**"
                )

                st.warning(
                    "PatchCore is experimental. Its anomaly score "
                    "should not be treated as a calibrated probability "
                    "or an independently confirmed defect."
                )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Could not connect to IntelliInspect API: {error}"
                )

            except Exception as error:

                st.error(f"Inspection error: {error}")

else:

    st.info("Upload a steel surface image to begin inspection.")

    st.markdown("""
    **Inspection Pipeline**

    - YOLOv8: Known defect detection
    - PatchCore: Experimental anomaly detection
    - Hybrid Engine: Combined inspection decision
    """)
