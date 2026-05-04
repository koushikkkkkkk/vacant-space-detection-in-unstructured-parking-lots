import streamlit as st
import cv2
import tempfile
import os
import shutil
from PIL import Image
import numpy as np
from main_with_video_occlusion import ParkingSystem

st.set_page_config(
    page_title="Parking Vacancy Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Smart Parking Vacancy Detection")
st.markdown("""
Upload a CCTV or drone image/video of a parking lot to detect vacant spots, occupied spots, and get area-based utilization metrics.
""")

st.sidebar.header("Configuration")
model_path = st.sidebar.text_input("YOLO Model Path", value="best.pt")
augment_weather = st.sidebar.checkbox("Enhance Image (Sharpen)", value=False)
interactive_mode = st.sidebar.checkbox(
    "Interactive ROI Mode", 
    value=False, 
    help="When enabled (running locally), an OpenCV window will pop up allowing you to draw a custom polygon ROI and sample car bounds."
)

st.sidebar.markdown("""
---
**Note:** Video processing can be intensive. The built-in Streamlit player may not flawlessly support the exact codec outputted by OpenCV, so a download button is provided for processed videos.
""")

uploaded_file = st.file_uploader("Upload a parking image or video", type=["jpg", "jpeg", "png", "mp4", "avi"])

if uploaded_file is not None:
    is_video = uploaded_file.name.lower().endswith(('.mp4', '.avi'))
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Media")
        if is_video:
            st.video(uploaded_file)
        else:
            st.image(uploaded_file, use_container_width=True)
            
    with col2:
        st.subheader("Detection Result")
        process_button = st.button("Process Media", type="primary", use_container_width=True)
        
        if process_button:
            with st.spinner("Processing with YOLOv8 & DeepSORT... This may take a moment."):
                file_ext = os.path.splitext(uploaded_file.name)[1]
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name

                try:
                    # Make sure output directory is clean/prepared
                    output_dir = "output"
                    os.makedirs(output_dir, exist_ok=True)
                    
                    system = ParkingSystem(
                        model_path=model_path, 
                        output_dir=output_dir, 
                        save_video=is_video, 
                        api_mode=not interactive_mode, 
                        augment_weather=augment_weather
                    )
                    
                    if is_video:
                        # Processing Video
                        st.info("Video inference started... check your terminal for FPS logs if running locally.")
                        system.run_video(tmp_file_path, interactive=interactive_mode)
                        
                        out_v_path = os.path.join(output_dir, "output_video.mp4")
                        if os.path.exists(out_v_path):
                            st.success("Video Processing Complete!")
                            try:
                                with open(out_v_path, 'rb') as v_file:
                                    video_bytes = v_file.read()
                                
                                st.video(video_bytes)
                                
                                st.download_button(
                                    label="📥 Download Processed Video",
                                    data=video_bytes,
                                    file_name="processed_parking_video.mp4",
                                    mime="video/mp4",
                                    use_container_width=True
                                )
                            except Exception as ve:
                                st.warning("Browser playback failed. Please download the video to view it.")
                        else:
                            st.error("Output video was not found!")
                    
                    else:
                        # Processing Image
                        annotated_bgr, stats = system.run_image(tmp_file_path, interactive=interactive_mode)
                        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                        st.image(annotated_rgb, use_container_width=True)
                        st.success("Processing Complete!")
                        
                        st.subheader("Key Metrics")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Available Space", f"{stats['available_pct']}%")
                        m2.metric("Occupied Space", f"{stats['occupied_pct']}%")
                        m3.metric("Total Vehicles", stats['total_vehicles'])
                        m4.metric("Vacant Slots", stats['vacant_slots'])
                        
                        with st.expander("Detailed Statistics"):
                            st.json(stats)
                            
                except Exception as e:
                    st.error(f"Error during processing: {e}")
                
                finally:
                    # Clean up
                    if os.path.exists(tmp_file_path):
                        try:
                            os.remove(tmp_file_path)
                        except Exception:
                            pass
