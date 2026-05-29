# -----------------------------------------------------------------------------
# 🌟 ส่วนซ่อมแซมและดักจับปัญหา OpenCV บน Linux Cloud (ห้ามลบเด็ดขาด)
# -----------------------------------------------------------------------------
import sys
import os
try:
    import cv2
except ImportError:
    # หากระบบ Linux หลักขาดไฟล์แชร์ ให้ทำการสั่งติดตั้งเวอร์ชันไร้หน้าจอสำรองเข้าเฉพาะเซสชันทันที
    os.system(f"{sys.executable} -m pip install opencv-python-headless --upgrade")
    import cv2
# -----------------------------------------------------------------------------

import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import joblib
from collections import Counter

# ตั้งค่าหน้าเว็บให้สวยงามและเป็นหน้ากากแบบกว้าง
st.set_page_config(
    page_title="Child Physical Development AI", 
    layout="wide"
)

st.markdown("<h2 style='text-align: center; color: #1E88E5;'>👶 ระบบวิเคราะห์และประเมินพัฒนาการด้านร่างกายเด็กด้วย AI</h2>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>อัปโหลดไฟล์วิดีโอจากคอมพิวเตอร์หรือสมาร์ทโฟน เพื่อประเมินทักษะพฤติกรรมเคลื่อนไหวอัตโนมัติ</p>", unsafe_allow_html=True)
st.write("---")

# ฟังก์ชันโหลดโมเดลจากไฟล์ที่วางเคียงข้างบนคลาวด์
@st.cache_resource
def load_ai_assets():
    model = tf.keras.models.load_model('best_child_ann_model.h5')
    scaler = joblib.load('pose_scaler.pkl')
    return model, scaler

# ตรวจสอบความพร้อมของไฟล์คู่ใจงานวิจัย
if os.path.exists('best_child_ann_model.h5') and os.path.exists('pose_scaler.pkl'):
    model, scaler = load_ai_assets()
    st.sidebar.success("✅ ระบบเชื่อมต่อ AI และตัวปรับสเกลสำเร็จ")
else:
    st.sidebar.error("❌ ไม่พบไฟล์โมเดลในระบบ กรุณาตรวจสอบการวางไฟล์บน GitHub")
    st.stop()

CLASS_NAMES = ['Cruising', 'Fall', 'Hands_and_knees_crawling', 'Pulling_to_stand', 'Sitting_unsupported', 'Walking_unsupported']

# ส่วนการอัปโหลดไฟล์ (ผู้ใช้สามารถกดจากหน้าจอมือถือเพื่ออัปโหลดคลิปได้)
uploaded_file = st.file_uploader("📥 เลือกไฟล์วิดีโอพฤติกรรมเด็ก (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    temp_video_path = "server_temp_video.mp4"
    with open(temp_video_path, "wb") as f:
        f.write(uploaded_file.read())
        
    cap = cv2.VideoCapture(temp_video_path)
    
    # แบ่งฝั่ง Dashboard หน้าเว็บ
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🎥 หน้าจอแสดงผลพิกัดร่างกาย Real-time")
        frame_placeholder = st.empty()
        
    with col2:
        st.subheader("📊 ผลการวิเคราะห์และสถิติสะสม")
        status_placeholder = st.empty()
        chart_placeholder = st.empty()

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    mp_drawing = mp.solutions.drawing_utils
    
    raw_history_buffer = []
    behavior_history = []
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        frame = cv2.resize(frame, (480, 270))
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        
        current_features = [0] * 132
        if results.pose_landmarks:
            temp_f = []
            for landmark in results.pose_landmarks.landmark:
                temp_f.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
            current_features = temp_f
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
        raw_history_buffer.append(current_features)
        
        if len(raw_history_buffer) >= 30:
            window_data = raw_history_buffer[-30:]
            window_scaled = scaler.transform(window_data)
            input_tensor = np.expand_dims(window_scaled, axis=0)
            
            prediction = model.predict(input_tensor, verbose=0)
            pred_id = np.argmax(prediction[0])
            
            current_behavior = CLASS_NAMES[pred_id]
            behavior_history.append(current_behavior)
            raw_history_buffer.pop(0)
            
            status_placeholder.info(f"🟢 พฤติกรรมปัจจุบัน: **{current_behavior}** (Confidence: {prediction[0][pred_id]*100:.1f}%)")
            
        frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
        
        if len(behavior_history) > 0:
            counts = Counter(behavior_history)
            chart_placeholder.bar_chart(np.array(list(counts.values())), x=np.array(list(counts.keys())))
            
    cap.release()
    st.success("🎉 ประมวลผลวิดีโอเด็กสำเร็จแล้ว!")
    if os.path.exists(temp_video_path):
        os.remove(temp_video_path)