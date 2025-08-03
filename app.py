import streamlit as st
import requests
import cv2
import numpy as np
import base64
from datetime import datetime, date
import pandas as pd
import time
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av
from typing import List, Dict
import json
import threading
import pytz
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Vietnamese timezone
VIETNAM_TZ = pytz.timezone('Asia/Ho_Chi_Minh')

def get_vn_time():
    """Get current Vietnam time"""
    return datetime.now(VIETNAM_TZ)

def format_vn_time(dt=None, format_str='%H:%M:%S %d/%m/%Y'):
    """Format Vietnam time"""
    if dt is None:
        dt = get_vn_time()
    elif isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt.replace('Z', '+00:00'))
            dt = dt.astimezone(VIETNAM_TZ)
        except:
            # Fallback if datetime parsing fails
            return dt
    return dt.strftime(format_str)

def convert_timestamp_to_vn(timestamp_series):
    """Convert timestamp series to Vietnam timezone with proper handling"""
    try:
        # Convert to datetime
        dt_series = pd.to_datetime(timestamp_series)
        
        # Check if already timezone-aware
        if dt_series.dt.tz is None:
            # If tz-naive, assume UTC and localize first
            dt_series = dt_series.dt.tz_localize('UTC')
        
        # Convert to Vietnam timezone
        return dt_series.dt.tz_convert(VIETNAM_TZ).dt.strftime('%d/%m/%Y %H:%M:%S')
    except Exception as e:
        logger.error(f"Error converting timestamp: {e}")
        # Fallback: return original with basic formatting
        try:
            return pd.to_datetime(timestamp_series).dt.strftime('%d/%m/%Y %H:%M:%S')
        except:
            return timestamp_series

# Configure page
st.set_page_config(
    page_title="Hệ thống điểm danh nhận diện khuôn mặt",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API endpoints
API_BASE_URL = "http://localhost:8000"

# Enhanced Video Processor Class - Chỉ hỗ trợ Enhanced Mode
class EnhancedVideoProcessor:
    def __init__(self):
        self.last_frame_time = 0
        self.frame_interval = 0.3
        self.processing_enabled = False
        self.frame_count = 0
        self.latest_attendance_info = None
        self.should_show_success = False
        self.success_display_time = 0
        self.success_display_duration = 5.0  # Hiển thị thành công trong 5 giây
    
    def recv(self, frame):
        try:
            img = frame.to_ndarray(format="bgr24")
            img = cv2.flip(img, 1)
            
            # ============= SUCCESS NOTIFICATION DISPLAY =============
            if self.processing_enabled:
                try:
                    response = requests.get(f"{API_BASE_URL}/api/attendance/realtime/results", timeout=0.5)
                    if response.status_code == 200:
                        results = response.json()
                        
                        # Check for success notification
                        notification = results.get('notification')
                        if notification and notification.get('type') == 'success':
                            self.should_show_success = True
                            self.success_display_time = time.time()
                            st.session_state['latest_success_info'] = {
                                'name': notification.get('employee_name', ''),
                                'employee_id': notification.get('employee_id', ''),
                                'attendance_time': notification.get('attendance_time', ''),
                                'confidence': notification.get('confidence', '0.000')
                            }
                            
                            # Acknowledge notification
                            requests.post(f"{API_BASE_URL}/api/attendance/realtime/acknowledge", timeout=0.5)
                            
                except Exception as e:
                    logger.error(f"Error checking notification: {e}")
            
            # Display success overlay on camera feed
            if self.should_show_success and st.session_state.get('latest_success_info'):
                success_info = st.session_state.get('latest_success_info', {})
                
                # Create success overlay
                overlay = img.copy()
                cv2.rectangle(overlay, (0, 0), (img.shape[1], 150), (0, 255, 0), -1)
                
                # Success message
                cv2.putText(overlay, "DIEM DANH THANH CONG!", (50, 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                cv2.putText(overlay, f"NV: {success_info.get('name', '')}", (50, 75), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(overlay, f"Ma NV: {success_info.get('employee_id', '')}", (50, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(overlay, "Vui long nhan STOP!", (50, 125), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                alpha = 0.85
                img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
                
                # Auto hide success after duration
                if time.time() - self.success_display_time > self.success_display_duration:
                    self.should_show_success = False
                    if 'latest_success_info' in st.session_state:
                        del st.session_state['latest_success_info']
            
            current_time = time.time()
            if self.processing_enabled and current_time - self.last_frame_time > self.frame_interval:
                self.frame_count += 1
                self.send_frame_to_processor(img)
                self.last_frame_time = current_time
            
            if self.processing_enabled:
                status_text = f"Dang xu ly... Frame: {self.frame_count}"
                cv2.putText(img, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                timestamp = time.strftime("%H:%M:%S", time.localtime())
                cv2.putText(img, timestamp, (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            return av.VideoFrame.from_ndarray(img, format="bgr24")
        
        except Exception as e:
            logger.error(f"Error in video processing: {e}")
            # Return original frame if processing fails
            return frame
    
    def send_frame_to_processor(self, img):
        """Gửi frame đến enhanced processor"""
        try:
            _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            img_base64 = base64.b64encode(buffer).decode()
            response = requests.post(
                f"{API_BASE_URL}/api/attendance/realtime/frame",
                data={"image_data": img_base64},
                timeout=1
            )
            if response.status_code != 200:
                st.session_state.realtime_error = f"Frame processing error: {response.status_code}"
        except requests.exceptions.Timeout:
            pass
        except Exception as e:
            st.session_state.realtime_error = str(e)
    
    def reset(self):
        """Reset processor state"""
        self.frame_count = 0
        self.processing_enabled = True
        self.should_show_success = False
        if 'latest_success_info' in st.session_state:
            del st.session_state['latest_success_info']

def main():
    """Main application entry point"""
    try:
        st.title("🎯 Hệ thống điểm danh nhận diện khuôn mặt")
        st.markdown("---")
        
        st.sidebar.title("Trang điều hướng")
        page = st.sidebar.selectbox(
            "Chọn một trang",
            ["🏠 Dashboard", "👥 Employee Management", "📊 Attendance Records", "📹 Real-time Check"]
        )
        
        # Initialize session state
        if 'app_initialized' not in st.session_state:
            st.session_state.app_initialized = True
        
        if page == "🏠 Dashboard":
            dashboard_page()
        elif page == "👥 Employee Management":
            employee_management_page()
        elif page == "📊 Attendance Records":
            attendance_records_page()
        elif page == "📹 Real-time Check":
            realtime_check_page()
    
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        logger.error(f"Main app error: {e}")

def dashboard_page():
    """Dashboard page with error handling"""
    try:
        st.header("📊 Dashboard")
        
        # Display current Vietnam time
        current_vn_time = get_vn_time()
        st.info(f"🕒 Thời gian hiện tại (Việt Nam): **{format_vn_time(current_vn_time, '%H:%M:%S - %d/%m/%Y')}**")
        
        # Health check with error handling
        try:
            health_response = requests.get(f"{API_BASE_URL}/api/health", timeout=5)
            if health_response.status_code == 200:
                health_data = health_response.json()
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    status = "✅ Online" if health_data.get("status") == "healthy" else "❌ Offline"
                    st.metric("Trạng thái hệ thống", status)
                
                with col2:
                    db_employees = health_data.get("database", {}).get("total_employees", 0)
                    st.metric("Số lượng nhân viên", db_employees)
                
                with col3:
                    processor_embeddings = health_data.get("face_processor", {}).get("total_embeddings", 0)
                    st.metric("Face Embeddings", processor_embeddings)
                
                with col4:
                    sync_status = health_data.get("sync_status", "unknown")
                    sync_icon = "✅" if sync_status == "synced" else "⚠️"
                    st.metric("Sync Status", f"{sync_icon} {sync_status}")
                
                with st.expander("🔧 Thống kê"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Trạng thái dữ liệu:**")
                        db_info = health_data.get("database", {})
                        st.write(f"- Healthy: {db_info.get('healthy', False)}")
                        st.write(f"- Tổng số nhân viên: {db_info.get('total_employees', 0)}")
                    
                    with col2:
                        st.write("**Trạng thái bộ xử lý:**")
                        fp_info = health_data.get("face_processor", {})
                        st.write(f"- Healthy: {fp_info.get('healthy', False)}")
                        st.write(f"- Model: {fp_info.get('model_type', 'N/A')}")
                        st.write(f"- Thiết bị: {fp_info.get('device', 'N/A')}")
            else:
                st.error("❌ Backend server is not responding properly")
        
        except requests.exceptions.Timeout:
            st.error("❌ Connection to backend server timed out")
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to backend server. Please ensure the API is running on localhost:8000")
        except Exception as e:
            st.error(f"❌ Error checking system health: {str(e)}")
        
        # Recent attendance
        st.subheader("📋 Điểm danh gần đây")
        try:
            attendance_response = requests.get(f"{API_BASE_URL}/api/attendance/?limit=10", timeout=5)
            if attendance_response.status_code == 200:
                attendance_data = attendance_response.json()
                records = attendance_data.get("records", [])
                
                if records:
                    df = pd.DataFrame(records)
                    # Convert to Vietnam time using the fixed function
                    df['timestamp'] = convert_timestamp_to_vn(df['timestamp'])
                    st.dataframe(
                        df[['employee_name', 'employee_id', 'timestamp', 'confidence_score', 'anti_spoof_score', 'status']],
                        use_container_width=True
                    )
                else:
                    st.info("No attendance records found")
            else:
                st.warning("Could not load recent attendance records")
        
        except Exception as e:
            st.warning(f"Could not load recent attendance: {str(e)}")
        
        # Today's statistics
        st.subheader("📈 Thống kê hôm nay")
        try:
            # Use Vietnam timezone for today's date
            today = get_vn_time().date().isoformat()
            stats_response = requests.get(f"{API_BASE_URL}/api/attendance/stats?date={today}", timeout=5)
            if stats_response.status_code == 200:
                stats = stats_response.json()
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Số lượng bản ghi", stats.get("total_records", 0))
                
                with col2:
                    st.metric("Số lượng nhân viên", stats.get("unique_employees", 0))
                
                with col3:
                    avg_conf = stats.get("average_confidence", 0)
                    st.metric("Avg Confidence", f"{avg_conf:.3f}")
                
                with col4:
                    avg_spoof = stats.get("average_anti_spoof_score", 0)
                    st.metric("Avg Anti-Spoof", f"{avg_spoof:.3f}")
            else:
                st.info("Could not load today's statistics")
        except Exception as e:
            st.info(f"Could not load today's statistics: {str(e)}")
        
    except Exception as e:
        st.error(f"Error loading dashboard: {str(e)}")
        logger.error(f"Dashboard error: {e}")

def employee_management_page():
    """Employee management page with error handling"""
    try:
        st.header("👥 Employee Management")
        
        tab1, tab2 = st.tabs(["➕ Add Employee", "📋 View Employees"])
        
        with tab1:
            st.subheader("Add New Employee")
            
            col1, col2 = st.columns(2)
            
            with col1:
                name = st.text_input("Employee Name")
                employee_id = st.text_input("Employee ID")
                uploaded_file = st.file_uploader(
                    "Upload Employee Photo", 
                    type=['jpg', 'jpeg', 'png'],
                    help="Upload a clear photo with only one face visible"
                )
            
            with col2:
                if uploaded_file is not None:
                    st.image(uploaded_file, caption="Uploaded Photo", width=300)
            
            if st.button("➕ Add Employee", type="primary"):
                if name and employee_id and uploaded_file:
                    try:
                        files = {"image": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                        data = {"name": name, "employee_id": employee_id}
                        
                        with st.spinner("Processing... Please wait"):
                            response = requests.post(
                                f"{API_BASE_URL}/api/employees/",
                                files=files,
                                data=data,
                                timeout=30
                            )
                        
                        if response.status_code == 200:
                            result = response.json()
                            st.success(f"✅ Employee {name} added successfully!")
                            
                            with st.expander("📊 Processing Details"):
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    st.write("**Anti-Spoofing Results:**")
                                    st.write(f"- Confidence: {result['anti_spoof_confidence']:.3f}")
                                    st.write(f"- Detection Score: {result['detection_score']:.3f}")
                                
                                with col2:
                                    spoof_details = result.get('spoof_details', {})
                                    st.write("**Detailed Scores:**")
                                    st.write(f"- Neural Score: {spoof_details.get('neural_score', 0):.3f}")
                                    st.write(f"- Texture Score: {spoof_details.get('texture_score', 0):.3f}")
                                    if spoof_details.get('recommendation'):
                                        st.write(f"- Recommendation: {spoof_details['recommendation']}")
                            
                        else:
                            error_msg = response.json().get("detail", "Unknown error")
                            st.error(f"❌ Error: {error_msg}")
                            
                    except requests.RequestException as e:
                        st.error(f"❌ Connection error: {str(e)}")
                    except Exception as e:
                        st.error(f"❌ Unexpected error: {str(e)}")
                else:
                    st.warning("⚠️ Please fill all fields and upload a photo")
        
        with tab2:
            st.subheader("Current Employees")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                search_term = st.text_input("🔍 Search employees", placeholder="Name or Employee ID")
            
            with col2:
                limit = st.selectbox("Records per page", [10, 25, 50, 100], index=1)
            
            with col3:
                if st.button("🔄 Refresh"):
                    st.rerun()
            
            try:
                params = {"limit": limit, "offset": 0}
                if search_term:
                    params["search"] = search_term
                
                response = requests.get(f"{API_BASE_URL}/api/employees/", params=params, timeout=10)
                
                if response.status_code == 200:
                    emp_data = response.json()
                    employees = emp_data.get("employees", [])
                    total = emp_data.get("total", 0)
                    
                    st.info(f"📊 Showing {len(employees)} of {total} employees")
                    
                    if employees:
                        for emp in employees:
                            with st.container():
                                col1, col2, col3, col4, col5 = st.columns([2, 2, 2, 1, 1])
                                
                                with col1:
                                    st.write(f"**{emp['name']}**")
                                
                                with col2:
                                    st.write(f"ID: {emp['employee_id']}")
                                
                                with col3:
                                    # Convert to Vietnam time using the fixed function
                                    try:
                                        created_date = convert_timestamp_to_vn(pd.Series([emp['created_at']])).iloc[0]
                                        # Remove seconds for cleaner display
                                        created_date = created_date.rsplit(':', 1)[0]  # Remove seconds part
                                    except:
                                        created_date = emp['created_at']
                                    st.write(f"Created: {created_date}")
                                
                                with col4:
                                    face_status = "✅" if emp['has_face_encoding'] else "❌"
                                    st.write(f"Face: {face_status}")
                                
                                with col5:
                                    if st.button("🗑️", key=f"delete_{emp['employee_id']}", help="Delete employee"):
                                        if st.session_state.get(f"confirm_delete_{emp['employee_id']}", False):
                                            try:
                                                delete_response = requests.delete(
                                                    f"{API_BASE_URL}/api/employees/{emp['employee_id']}",
                                                    timeout=10
                                                )
                                                if delete_response.status_code == 200:
                                                    st.success(f"Employee {emp['name']} deleted")
                                                    time.sleep(1)
                                                    st.rerun()
                                                else:
                                                    error_msg = delete_response.json().get("detail", "Unknown error")
                                                    st.error(f"Error deleting employee: {error_msg}")
                                            except Exception as e:
                                                st.error(f"Error: {str(e)}")
                                        else:
                                            st.session_state[f"confirm_delete_{emp['employee_id']}"] = True
                                            st.warning(f"Click again to confirm deletion of {emp['name']}")
                                
                                st.divider()
                    else:
                        st.info("No employees found")
                else:
                    st.error(f"Error loading employees: {response.status_code}")
                    
            except requests.RequestException as e:
                st.error(f"❌ Cannot connect to server: {str(e)}")
            except Exception as e:
                st.error(f"❌ Error loading employees: {str(e)}")
    
    except Exception as e:
        st.error(f"Error in employee management: {str(e)}")
        logger.error(f"Employee management error: {e}")

def attendance_records_page():
    """Attendance records page with error handling"""
    try:
        st.header("📊 Attendance Records")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            # Use Vietnam timezone for default date
            selected_date = st.date_input("Select Date", value=get_vn_time().date())
        
        with col2:
            try:
                emp_response = requests.get(f"{API_BASE_URL}/api/employees/", timeout=5)
                if emp_response.status_code == 200:
                    emp_data = emp_response.json()
                    employees = emp_data.get("employees", [])
                    emp_options = ["All"] + [emp['employee_id'] for emp in employees]
                    selected_employee = st.selectbox("Employee", emp_options)
                else:
                    selected_employee = "All"
            except:
                selected_employee = "All"
        
        with col3:
            record_limit = st.selectbox("Records Limit", [25, 50, 100, 200, 500], index=1)
        
        with col4:
            status_filter = st.selectbox("Status", ["All", "present", "absent"])
        
        if st.button("🔍 Load Records", type="primary"):
            try:
                params = {"limit": record_limit, "offset": 0}
                
                if selected_employee != "All":
                    params["employee_id"] = selected_employee
                
                if selected_date:
                    params["date"] = selected_date.isoformat()
                
                response = requests.get(f"{API_BASE_URL}/api/attendance/", params=params, timeout=10)
                
                if response.status_code == 200:
                    att_data = response.json()
                    records = att_data.get("records", [])
                    total = att_data.get("total", 0)
                    
                    st.info(f"📊 Showing {len(records)} of {total} records")
                    
                    if records:
                        df = pd.DataFrame(records)
                        # Convert to Vietnam time using the fixed function
                        df['timestamp'] = convert_timestamp_to_vn(df['timestamp'])
                        df['confidence_score'] = df['confidence_score'].round(3)
                        df['anti_spoof_score'] = df['anti_spoof_score'].round(3)
                        
                        if status_filter != "All":
                            df = df[df['status'] == status_filter]
                        
                        st.dataframe(
                            df[['employee_name', 'employee_id', 'timestamp', 'confidence_score', 'anti_spoof_score', 'status']],
                            use_container_width=True
                        )
                        
                        csv = df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download CSV",
                            data=csv,
                            file_name=f"attendance_{selected_date}.csv",
                            mime="text/csv"
                        )
                        
                        st.subheader("📈 Statistics")
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Records", len(df))
                        
                        with col2:
                            unique_employees = df['employee_id'].nunique()
                            st.metric("Unique Employees", unique_employees)
                        
                        with col3:
                            avg_confidence = df['confidence_score'].mean()
                            st.metric("Avg Recognition Confidence", f"{avg_confidence:.3f}")
                        
                        with col4:
                            avg_spoof = df['anti_spoof_score'].mean()
                            st.metric("Avg Anti-Spoof Score", f"{avg_spoof:.3f}")
                        
                        if len(df) > 0:
                            st.subheader("⏰ Hourly Distribution")
                            try:
                                # Parse the formatted timestamp back to datetime for hour extraction
                                df['hour'] = pd.to_datetime(df['timestamp'], format='%d/%m/%Y %H:%M:%S').dt.hour
                                hourly_counts = df['hour'].value_counts().sort_index()
                                st.bar_chart(hourly_counts)
                            except Exception as e:
                                st.warning(f"Could not generate hourly chart: {e}")
                    
                    else:
                        st.info("No records found for the selected criteria")
                
                else:
                    error_msg = response.json().get("detail", "Error loading attendance records")
                    st.error(f"❌ {error_msg}")
                    
            except requests.RequestException as e:
                st.error(f"❌ Cannot connect to server: {str(e)}")
            except Exception as e:
                st.error(f"❌ Error loading records: {str(e)}")
    
    except Exception as e:
        st.error(f"Error in attendance records: {str(e)}")
        logger.error(f"Attendance records error: {e}")

def realtime_check_page():
    """Real-time check page - Chỉ Enhanced Mode"""
    try:
        st.header("📹 Real-time Attendance Check (Vietnam Timezone)")
        
        current_vn_time = get_vn_time()
        st.info(f"🕒 Thời gian hiện tại: **{format_vn_time(current_vn_time, '%H:%M:%S - %d/%m/%Y')}**")
        
        st.subheader("🎛️ Enhanced Processor Controls")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("▶️ Start Processing", type="primary"):
                try:
                    response = requests.post(f"{API_BASE_URL}/api/attendance/realtime/start", timeout=10)
                    if response.status_code == 200:
                        st.success("✅ Enhanced processing started!")
                        st.session_state.enhanced_processing = True
                        st.session_state.start_realtime_display = True
                    else:
                        st.error("❌ Failed to start processing")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
        
        with col2:
            if st.button("⏹️ Stop Processing"):
                try:
                    response = requests.post(f"{API_BASE_URL}/api/attendance/realtime/stop", timeout=10)
                    if response.status_code == 200:
                        st.success("✅ Processing stopped!")
                        st.session_state.enhanced_processing = False
                        st.session_state.start_realtime_display = False
                        # Get final session results
                        try:
                            session_response = requests.get(f"{API_BASE_URL}/api/attendance/realtime/session", timeout=5)
                            if session_response.status_code == 200:
                                session_data = session_response.json()
                                st.session_state.final_session_results = session_data
                        except:
                            pass
                    else:
                        st.error("❌ Failed to stop processing")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
        
        with col3:
            if st.button("🔄 Reset for Next Person"):
                try:
                    response = requests.post(f"{API_BASE_URL}/api/attendance/realtime/reset", timeout=10)
                    if response.status_code == 200:
                        st.success("✅ Ready for next person!")
                        # Clear frontend state
                        for key in ['latest_success_info', 'final_session_results']:
                            if key in st.session_state:
                                del st.session_state[key]
                    else:
                        st.error("❌ Failed to reset")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
        
        st.info("🚀 **Enhanced Mode**: Sử dụng hệ thống voting và debouncing để đảm bảo độ chính xác cao")
        
        # WebRTC Camera Stream
        st.subheader("📷 Camera Stream")
        
        # Initialize video processor in session state
        if 'video_processor' not in st.session_state:
            st.session_state.video_processor = EnhancedVideoProcessor()
        
        processor = st.session_state.video_processor
        
        # RTC Configuration for better connection
        rtc_configuration = RTCConfiguration({
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        })
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            try:
                webrtc_ctx = webrtc_streamer(
                    key="attendance-camera",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=rtc_configuration,
                    video_processor_factory=lambda: processor,
                    media_stream_constraints={"video": True, "audio": False},
                    async_processing=True,
                )
                
                # Control processing based on WebRTC state and session state
                if webrtc_ctx.state.playing:
                    processor.processing_enabled = st.session_state.get('enhanced_processing', False)
                else:
                    processor.processing_enabled = False
                
            except Exception as e:
                st.error(f"❌ Camera error: {str(e)}")
                st.info("📝 Camera troubleshooting tips:")
                st.write("- Make sure camera is not being used by other applications")
                st.write("- Try refreshing the page")
                st.write("- Check browser permissions for camera access")
        
        with col2:
            # Enhanced mode status and results
            st.subheader("🎯 Status & Results")
            
            # Display processing status
            is_processing = st.session_state.get('enhanced_processing', False)
            if is_processing:
                st.success("🟢 Processing Active")
                
                # Real-time results display
                if st.session_state.get('start_realtime_display', False):
                    with st.container():
                        results_placeholder = st.empty()
                        
                        # Auto-refresh results every 2 seconds
                        try:
                            response = requests.get(f"{API_BASE_URL}/api/attendance/realtime/results", timeout=2)
                            if response.status_code == 200:
                                results = response.json()
                                
                                with results_placeholder.container():
                                    # Display active faces
                                    active_faces = results.get('active_faces', [])
                                    if active_faces:
                                        st.write("👤 **Detected Faces:**")
                                        for face in active_faces:
                                            voting_status = face.get('voting_status', {})
                                            st.write(f"- {face.get('name', 'Unknown')}")
                                            st.write(f"  Status: {voting_status.get('message', 'Processing...')}")
                                    
                                    # Display success notification
                                    notification = results.get('notification')
                                    if notification and notification.get('type') == 'success':
                                        st.success(f"🎉 {notification.get('title', 'Success!')}")
                                        st.write(f"**{notification.get('employee_name', '')}**")
                                        st.write(f"Time: {notification.get('attendance_time', '')}")
                                        st.write(notification.get('message', ''))
                                        
                                        # Show reset button for next person
                                        if st.button("✅ READY FOR NEXT PERSON", type="primary", key="next_person_btn"):
                                            requests.post(f"{API_BASE_URL}/api/attendance/realtime/reset", timeout=5)
                                            for key in ['latest_success_info']:
                                                if key in st.session_state:
                                                    del st.session_state[key]
                                            st.rerun()
                                    
                                    # Display session history
                                    # session_history = results.get('session_attendance_history', [])
                                    # if session_history:
                                    #     st.write("📋 **Session History:**")
                                    #     for record in session_history[-3:]:  # Show last 3
                                    #         st.write(f"- {record.get('name', '')} at {record.get('formatted_time', '')}")
                        
                        except requests.exceptions.Timeout:
                            st.warning("⏱️ Results timeout")
                        except Exception as e:
                            st.error(f"Results error: {str(e)}")
            
            else:
                st.info("⚪ Processing Stopped")
                
                # Show final results when stopped
                if st.session_state.get('final_session_results'):
                    st.subheader("📊 Session Summary")
                    final_results = st.session_state.final_session_results
                    session_info = final_results.get('session_info', {})
                    
                    st.write(f"**Total Attendances:** {session_info.get('total_attendances', 0)}")
                    
                    history = session_info.get('session_history', [])
                    if history:
                        st.write("**Attendance Records:**")
                        for record in history:
                            st.write(f"- {record.get('name', '')} at {record.get('formatted_time', '')}")
        
        # Instructions
        with st.expander("📖 Instructions"):
            st.write("""
            **Enhanced Mode Instructions:**
            1. Click "Start Processing" to begin attendance recognition
            2. Look directly at the camera and stay still
            3. Wait for the system to recognize and verify you through voting mechanism
            4. When successful, the system will show success notification
            5. Click "Ready for Next Person" to allow the next person to check in
            6. Use "Stop Processing" to end the session
            7. Use "Reset for Next Person" if you need to clear the system state
            
            **Tips for Best Results:**
            - Ensure good lighting
            - Look directly at the camera
            - Stay still during recognition
            - One person at a time for best accuracy
            - Wait for the success notification before moving away
            
            **System Features:**
            - Voting mechanism for high accuracy
            - Anti-spoofing protection
            - Automatic debouncing to prevent duplicate entries
            - Real-time feedback and notifications
            """)
    
    except Exception as e:
        st.error(f"Error in real-time check: {str(e)}")
        logger.error(f"Real-time check error: {e}")

# Run the application
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"Critical application error: {str(e)}")
        logger.error(f"Critical error: {e}")
        
        # Show basic error recovery options
        st.subheader("🔧 Error Recovery")
        if st.button("🔄 Reload Application"):
            st.rerun()
        
        st.info("If the problem persists:")
        st.write("1. Check if the backend server is running on localhost:8000")
        st.write("2. Refresh the browser page")
        st.write("3. Check the console logs for more details")