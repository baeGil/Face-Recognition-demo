import asyncio
import threading
import time
from collections import deque
from datetime import datetime, timedelta
import pytz
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
import base64
import logging
from config import FRAME_MAX_SIZE, WINDOW_SIZE, SUCCESS_THRESHOLD, DEBOUNCE_DURATION, MINIMUM_SAMPLES, CONFIDENCE_THRESHOLD, CHECK_DUP_TIME

logger = logging.getLogger(__name__)

# Vietnam timezone
VIETNAM_TZ = pytz.timezone('Asia/Ho_Chi_Minh')

class FrameBuffer:
    """LIFO Stack for frame processing"""
    def __init__(self, max_size: int = FRAME_MAX_SIZE):
        self.stack = []
        self.max_size = max_size
        self.lock = threading.Lock()
    
    def push(self, frame: np.ndarray, timestamp: float):
        """Add frame to stack"""
        with self.lock:
            if len(self.stack) >= self.max_size:
                self.stack.pop(0)  # Remove oldest frame
            self.stack.append((frame, timestamp))
    
    def pop(self) -> Optional[Tuple[np.ndarray, float]]:
        """Get latest frame from stack"""
        with self.lock:
            if self.stack:
                return self.stack.pop()  # Get newest frame
            return None
    
    def clear(self):
        """Clear all frames"""
        with self.lock:
            self.stack.clear()
    
    def size(self) -> int:
        with self.lock:
            return len(self.stack)

class VotingSystem:
    """Voting mechanism for attendance decision"""
    def __init__(self, window_size: int = WINDOW_SIZE, success_threshold: float = SUCCESS_THRESHOLD):
        self.window_size = window_size
        self.success_threshold = success_threshold
        self.results_queue = deque(maxlen=window_size)
        self.last_attendance_time = {}
        self.debounce_duration = DEBOUNCE_DURATION  # 5 giây debounce cho cùng một người
        self.global_cooldown = {}  # Global cooldown để tránh xung đột
    
    def add_result(self, employee_id: str, is_real: bool, confidence: float) -> Dict:
        """Add voting result and check for attendance success"""
        timestamp = time.time()
        
        self.results_queue.append({
            'employee_id': employee_id,
            'is_real': is_real,
            'confidence': confidence,
            'timestamp': timestamp
        })
        
        # Check voting results
        return self._evaluate_voting(employee_id)
    
    def _evaluate_voting(self, target_employee_id: str) -> Dict:
        """Evaluate voting results for specific employee"""
        if len(self.results_queue) < MINIMUM_SAMPLES:  # Minimum samples required
            return {
                'status': 'insufficient_data',
                'should_record': False,
                'avg_confidence': 0.0,
                'status_data': {
                    'status': 'insufficient_data',
                    'vote_ratio': 0.0,
                    'required_ratio': self.success_threshold,
                    'total_votes': len(self.results_queue),
                    'real_votes': 0,
                    'message': '🔄 Đang thu thập dữ liệu (cần ít nhất 2 mẫu)...'
                }
            }
        
        # Filter results for target employee
        employee_results = [
            r for r in self.results_queue 
            if r['employee_id'] == target_employee_id
        ]
        
        if len(employee_results) < MINIMUM_SAMPLES:
            return {
                'status': 'insufficient_samples',
                'should_record': False,
                'avg_confidence': 0.0,
                'status_data': {
                    'status': 'insufficient_samples',
                    'vote_ratio': 0.0,
                    'required_ratio': self.success_threshold,
                    'total_votes': len(employee_results),
                    'real_votes': 0,
                    'message': '👤 Cần ít nhất 2 mẫu cho nhân viên này'
                }
            }
        
        # Calculate voting score
        real_votes = sum(1 for r in employee_results if r['is_real'])
        total_votes = len(employee_results)
        vote_ratio = real_votes / total_votes if total_votes > 0 else 0.0
        
        # Calculate confidence score
        real_confidences = [r['confidence'] for r in employee_results if r['is_real']]
        avg_confidence = np.mean(real_confidences) if real_confidences else 0.0
        
        # Check debouncing - chỉ cho cùng một employee
        last_time = self.last_attendance_time.get(target_employee_id, 0)
        time_since_last = time.time() - last_time
        
        if time_since_last < self.debounce_duration:
            return {
                'status': 'debounced',
                'should_record': False,
                'avg_confidence': avg_confidence,
                'status_data': {
                    'status': 'debounced',
                    'message': f'⏳ {target_employee_id} vừa điểm danh, vui lòng chờ {self.debounce_duration - time_since_last:.1f}s',
                    'vote_ratio': vote_ratio,
                    'required_ratio': self.success_threshold,
                    'total_votes': total_votes,
                    'real_votes': real_votes,
                    'time_remaining': self.debounce_duration - time_since_last
                }
            }
        
        # Decision making
        confidence_threshold = CONFIDENCE_THRESHOLD
        
        if vote_ratio >= self.success_threshold and avg_confidence > confidence_threshold:
            # Cập nhật thời gian điểm danh cho employee này
            self.last_attendance_time[target_employee_id] = time.time()
            
            # Chỉ xóa results của employee này, giữ lại cho những người khác
            current_time = time.time()
            self.results_queue = deque([
                r for r in self.results_queue 
                if not (r['employee_id'] == target_employee_id and current_time - r['timestamp'] < 2.0)
            ], maxlen=self.window_size)
            
            return {
                'status': 'success',
                'should_record': True,
                'avg_confidence': avg_confidence,
                'status_data': {
                    'status': 'success',
                    'vote_ratio': vote_ratio,
                    'required_ratio': self.success_threshold,
                    'total_votes': total_votes,
                    'real_votes': real_votes,
                    'message': f'✅ Điểm danh thành công! (Độ tin cậy: {avg_confidence:.3f})'
                }
            }
        
        # Not enough votes or confidence
        status_msg = 'insufficient_votes'
        if vote_ratio < self.success_threshold:
            message = f'📊 Cần nhiều dữ liệu hơn ({vote_ratio:.1%} < {self.success_threshold:.1%}) - Vui lòng đứng yên trước camera'
        else:
            message = f'⚠️ Độ tin cậy thấp ({avg_confidence:.3f} < {confidence_threshold:.3f}) - Vui lòng điều chỉnh ánh sáng'
        
        return {
            'status': status_msg,
            'should_record': False,
            'avg_confidence': avg_confidence,
            'status_data': {
                'status': status_msg,
                'vote_ratio': vote_ratio,
                'required_ratio': self.success_threshold,
                'total_votes': total_votes,
                'real_votes': real_votes,
                'message': message
            }
        }
    
    def reset_employee(self, employee_id: str):
        """Reset voting for specific employee"""
        self.results_queue = deque([
            r for r in self.results_queue 
            if r['employee_id'] != employee_id
        ], maxlen=self.window_size)
        
        # Xóa debounce time của employee này để họ có thể điểm danh lại ngay
        if employee_id in self.last_attendance_time:
            del self.last_attendance_time[employee_id]
    
    def clear_all(self):
        """Clear all voting history"""
        self.results_queue.clear()
        self.last_attendance_time.clear()
        self.global_cooldown.clear()
    
    def reset_for_next_person(self):
        """Reset một phần để chuẩn bị cho người tiếp theo - không xóa hoàn toàn"""
        # Chỉ xóa các results cũ hơn 3 giây
        current_time = time.time()
        self.results_queue = deque([
            r for r in self.results_queue 
            if current_time - r['timestamp'] < 3.0
        ], maxlen=self.window_size)
        
        # Không reset last_attendance_time để tránh duplicate attendance

class RealtimeAttendanceProcessor:
    """Enhanced real-time attendance processor with continuous flow"""
    def __init__(self, face_processor, db_session_factory):
        self.face_processor = face_processor
        self.db_session_factory = db_session_factory
        
        # Frame processing components
        self.frame_buffer = FrameBuffer(max_size=5)
        self.voting_system = VotingSystem(window_size=7, success_threshold=0.4)
        
        # Processing control
        self.is_processing = False
        self.processing_thread = None
        self.stop_event = threading.Event()
        
        # Results tracking
        self.current_results = {}
        self.processing_stats = {
            'frames_processed': 0,
            'faces_detected': 0,
            'attendance_recorded': 0,
            'start_time': None,
            'last_frame_time': 0
        }
        
        # Attendance history - Lưu tất cả các lần điểm danh trong phiên này
        self.session_attendance_history = []  # Lịch sử toàn bộ phiên
        
        # ============= TRẠNG THÁI THÔNG BÁO - KHÔNG BLOCK XỬ LÝ =============
        self.current_attendance_notifications = {}  # Dict để lưu thông báo cho từng employee
        self.notification_queue = deque(maxlen=5)  # Queue thông báo cho frontend
        self.last_successful_attendances = {}  # Lưu thông tin điểm danh thành công gần nhất
        
        # ============= LOẠI BỎ CÁC BIẾN GÂY BLOCK XỬ LÝ =============
        # Không dùng current_attendance_info, should_notify_frontend, etc. 
        # vì chúng có thể gây block việc xử lý người tiếp theo
    
    def start_processing(self):
        """Start background frame processing"""
        if self.is_processing:
            logger.info("Processing already active")
            return
        
        self.is_processing = True
        self.stop_event.clear()
        self.processing_stats['start_time'] = time.time()
        
        # ============= CHỈ RESET CÁC TRẠNG THÁI CẦN THIẾT =============
        self.current_results.clear()
        self.current_attendance_notifications.clear()
        self.notification_queue.clear()
        
        # Không reset session_attendance_history và voting_system hoàn toàn
        # để hệ thống có thể tiếp tục xử lý cho người tiếp theo
        
        self.processing_thread = threading.Thread(
            target=self._process_frames_background,
            daemon=True
        )
        self.processing_thread.start()
        logger.info("Real-time processing started - Ready for continuous attendance")
    
    def stop_processing(self):
        """Stop background frame processing"""
        if not self.is_processing:
            return
        
        self.is_processing = False
        self.stop_event.set()
        
        if self.processing_thread:
            self.processing_thread.join(timeout=2.0)
        
        self.frame_buffer.clear()
        self.current_results = {}
        
        logger.info("Real-time processing stopped")
    
    def add_frame(self, frame_data: str):
        """Add frame to processing buffer - Luôn cho phép nhận frame"""
        if not self.is_processing:
            logger.warning("Processor not active, frame ignored")
            return False
        
        try:
            # Decode base64 frame
            if ',' in frame_data:
                frame_data = frame_data.split(',')[1]
            
            image_bytes = base64.b64decode(frame_data)
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self.frame_buffer.push(img_rgb, time.time())
                return True
        
        except Exception as e:
            logger.error(f"Error adding frame: {e}")
        
        return False
    
    def _process_frames_background(self):
        """Background thread for frame processing - Continuous processing"""
        logger.info("Background processing thread started")
        
        while not self.stop_event.is_set():
            try:
                # Get latest frame
                frame_data = self.frame_buffer.pop()
                if frame_data is None:
                    time.sleep(0.1)
                    continue
                
                frame, timestamp = frame_data
                
                # Skip old frames
                if time.time() - timestamp > 2.0:
                    continue
                
                # Process frame - LUÔN XỬ LÝ, KHÔNG BLOCK
                self._process_single_frame(frame)
                self.processing_stats['frames_processed'] += 1
                self.processing_stats['last_frame_time'] = time.time()
                
                # Adaptive sleep
                buffer_size = self.frame_buffer.size()
                sleep_time = 0.3 if buffer_size == 0 else 0.1
                time.sleep(sleep_time)
                
            except Exception as e:
                logger.error(f"Error in background processing: {e}")
                time.sleep(0.5)
        
        logger.info("Background processing thread stopped")
    
    def _process_single_frame(self, frame: np.ndarray):
        """Process single frame for face detection and recognition - Continuous flow"""
        try:
            # Analyze frame
            frame_result = self.face_processor.process_video_frame(frame)
            
            faces_in_frame = len(frame_result['faces'])
            self.processing_stats['faces_detected'] += faces_in_frame
            
            if faces_in_frame == 0:
                # Clean up old results
                current_time = time.time()
                for emp_id in list(self.current_results.keys()):
                    if current_time - self.current_results[emp_id]['last_seen'] > 5.0:
                        del self.current_results[emp_id]
                return
            
            for face_result in frame_result['faces']:
                spoof_result = face_result['anti_spoofing']
                recognition_result = face_result['recognition']
                
                if recognition_result and spoof_result and spoof_result['is_real']:
                    employee_id = recognition_result['employee_id']
                    
                    # ============= XỬ LÝ LIÊN TỤC - KHÔNG BLOCK =============
                    voting_result = self.voting_system.add_result(
                        employee_id=employee_id,
                        is_real=spoof_result['is_real'],
                        confidence=spoof_result['confidence']
                    )
                    
                    # Cập nhật current results
                    self.current_results[employee_id] = {
                        'employee_id': employee_id,
                        'name': recognition_result['name'],
                        'last_seen': time.time(),
                        'anti_spoofing': spoof_result,
                        'recognition': recognition_result,
                        'voting_status': voting_result.get('status_data', {}),
                        'attendance_recorded': False,
                        'recorded_at': None,
                        'processing_status': voting_result.get('status', 'unknown')
                    }
                    
                    # Nếu đủ điều kiện để record attendance
                    if voting_result.get('should_record', False):
                        success, message = self._record_attendance(
                            employee_id, recognition_result, spoof_result, voting_result
                        )
                        
                        if success:
                            vn_time = datetime.now(VIETNAM_TZ)
                            
                            # Update current result
                            self.current_results[employee_id].update({
                                'attendance_recorded': True,
                                'recorded_at': time.time(),
                                'processing_status': 'recorded',
                                'attendance_time': vn_time.strftime('%H:%M:%S %d/%m/%Y')
                            })
                            
                            # ============= TẠO THÔNG BÁO THÀNH CÔNG =============
                            attendance_info = {
                                'employee_id': employee_id,
                                'name': recognition_result['name'],
                                'timestamp': time.time(),
                                'confidence': voting_result.get('avg_confidence', 0),
                                'status': 'success',
                                'message': '🎉 Điểm danh thành công!',
                                'attendance_time': vn_time.strftime('%H:%M:%S %d/%m/%Y'),
                                'formatted_time': vn_time.strftime('%H:%M:%S - %d/%m/%Y')
                            }
                            
                            # Add to notification queue cho frontend
                            self.notification_queue.append({
                                'type': 'success',
                                'employee_id': employee_id,
                                'employee_name': recognition_result['name'],
                                'attendance_time': attendance_info['formatted_time'],
                                'confidence': f"{attendance_info['confidence']:.3f}",
                                'message': f"Chào {recognition_result['name']}! Điểm danh thành công.",
                                'timestamp': time.time()
                            })
                            
                            # Add to session history
                            self.session_attendance_history.append(attendance_info.copy())
                            self.session_attendance_history = self.session_attendance_history[-10:]  # Keep last 10
                            
                            # Lưu thông tin điểm danh thành công
                            self.last_successful_attendances[employee_id] = attendance_info
                            
                            logger.info(f"🎯 SUCCESS: {recognition_result['name']} ({employee_id}) at {vn_time.strftime('%H:%M:%S')} - System ready for next person")
                            
        except Exception as e:
            logger.error(f"Error processing frame: {e}")
    
    def _record_attendance(self, employee_id: str, recognition_result: Dict, 
                          spoof_result: Dict, voting_result: Dict) -> Tuple[bool, str]:
        """Record attendance to database with Vietnam timezone"""
        try:
            from models import AttendanceRecord
            
            with self.db_session_factory() as db:
                # Get Vietnam time
                vn_time = datetime.now(VIETNAM_TZ)
                
                # Check for duplicates (within 30 seconds in Vietnam time) - Giảm thời gian để tăng tính linh hoạt
                recent_record = db.query(AttendanceRecord).filter(
                    AttendanceRecord.employee_id == employee_id,
                    AttendanceRecord.timestamp >= vn_time - timedelta(seconds=CHECK_DUP_TIME)
                ).first()
                
                if recent_record:
                    logger.info(f"Duplicate attendance blocked for {employee_id} (within 30s)")
                    return False, "Bạn đã điểm danh trong vòng 30 giây qua"
                
                # Get confidence
                avg_confidence = voting_result.get('avg_confidence', spoof_result.get('confidence', 0))
                
                # Create record with Vietnam time
                attendance_record = AttendanceRecord(
                    employee_id=employee_id,
                    employee_name=recognition_result['name'],
                    confidence_score=avg_confidence,
                    anti_spoof_score=spoof_result['confidence'],
                    timestamp=vn_time,  # Store Vietnam time
                    status="present"
                )
                
                db.add(attendance_record)
                db.commit()
            
            self.processing_stats['attendance_recorded'] += 1
            
            logger.info(f"✅ Attendance recorded for {recognition_result['name']} ({employee_id}) at {vn_time.strftime('%H:%M:%S %d/%m/%Y')} - Confidence: {avg_confidence:.3f}")
            return True, "Điểm danh thành công"
            
        except Exception as e:
            logger.error(f"❌ Error recording attendance: {str(e)}")
            return False, f"Lỗi cơ sở dữ liệu: {str(e)}"
    
    def get_current_results(self) -> Dict:
        """Get current real-time results with notification system"""
        current_time = time.time()
        
        # Clean up old results
        active_results = {}
        for emp_id, result in self.current_results.items():
            if current_time - result['last_seen'] <= 10.0:
                active_results[emp_id] = result
        self.current_results = active_results
        
        # ============= PREPARE RESULT DATA =============
        result_data = {
            'active_faces': list(self.current_results.values()),
            'stats': self.get_stats(),
            'buffer_size': self.frame_buffer.size(),
            'is_processing': self.is_processing,
            'session_attendance_history': self.session_attendance_history,
            'last_update': current_time,
            'last_successful_attendances': self.last_successful_attendances
        }
        
        # ============= THÔNG BÁO CHO FRONTEND =============
        if self.notification_queue:
            # Get latest notification
            latest_notification = self.notification_queue[-1]
            
            # Check if notification is recent (within 10 seconds)
            if current_time - latest_notification['timestamp'] <= 10.0:
                result_data['notification'] = {
                    'type': 'success',
                    'title': '🎉 Điểm danh thành công!',
                    'employee_name': latest_notification['employee_name'],
                    'employee_id': latest_notification['employee_id'],
                    'attendance_time': latest_notification['attendance_time'],
                    'confidence': latest_notification['confidence'],
                    'message': latest_notification['message'],
                    'show_immediately': True
                }
        
        elif not self.current_results:
            result_data['notification'] = {
                'type': 'info',
                'title': '👁️ Đang chờ phát hiện khuôn mặt',
                'message': 'Vui lòng đứng trước camera để hệ thống nhận diện'
            }
        
        return result_data
    
    def get_stats(self) -> Dict:
        """Get processing statistics"""
        stats = self.processing_stats.copy()
        if stats['start_time']:
            stats['uptime'] = time.time() - stats['start_time']
            if stats['uptime'] > 0:
                stats['fps'] = stats['frames_processed'] / stats['uptime']
        return stats
    
    def reset_for_next_person(self):
        """Reset cho người tiếp theo - KHÔNG BLOCK hệ thống"""
        logger.info("🔄 Preparing for next person...")
        
        # Chỉ clear các thông báo và trạng thái UI, KHÔNG clear voting system
        self.notification_queue.clear()
        self.current_attendance_notifications.clear()
        
        # Reset voting system một phần để chuẩn bị cho người tiếp theo
        self.voting_system.reset_for_next_person()
        
        # Clean up old current_results (older than 5 seconds)
        current_time = time.time()
        self.current_results = {
            emp_id: result for emp_id, result in self.current_results.items()
            if current_time - result['last_seen'] <= 5.0
        }
        
        logger.info("✅ System ready for next person - Continuous processing active")
    
    def reset_session(self):
        """Reset toàn bộ session để bắt đầu lại hoàn toàn"""
        logger.info("🔄 Resetting entire session...")
        
        # Clear all session data
        self.session_attendance_history = []
        self.current_results.clear()
        self.current_attendance_notifications.clear()
        self.notification_queue.clear()
        self.last_successful_attendances.clear()
        
        # Reset voting system completely
        self.voting_system.clear_all()
        
        # Reset stats
        self.processing_stats.update({
            'frames_processed': 0,
            'faces_detected': 0,
            'attendance_recorded': 0,
            'start_time': time.time() if self.is_processing else None,
            'last_frame_time': 0
        })
        
        logger.info("✅ Complete session reset - Fresh start")

# Global processor instance
realtime_processor = None

def get_realtime_processor():
    """Get global realtime processor instance"""
    return realtime_processor

def init_realtime_processor(face_processor, db_session_factory):
    """Initialize global realtime processor"""
    global realtime_processor
    realtime_processor = RealtimeAttendanceProcessor(face_processor, db_session_factory)
    return realtime_processor