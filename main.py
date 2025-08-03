from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import func
import cv2
import numpy as np
from datetime import datetime, timedelta
import pytz
import base64
import json
from typing import List, Optional
import os
import pickle
import logging
from contextlib import asynccontextmanager
import time

from models import Employee, AttendanceRecord, get_db, get_db_iterator, init_db
from face_processor import FaceProcessor
from realtime_processor import init_realtime_processor, get_realtime_processor

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Vietnam timezone
VIETNAM_TZ = pytz.timezone('Asia/Ho_Chi_Minh')

# Path for face database
FACE_DB_PATH = os.path.join("data", "face_database.pkl")
os.makedirs(os.path.dirname(FACE_DB_PATH), exist_ok=True)

# Global face processor instance
face_processor = None

def convert_numpy_types(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_types(item) for item in obj]
    return obj

def get_vn_time():
    """Get current Vietnam time"""
    return datetime.now(VIETNAM_TZ)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    global face_processor
    
    # Startup
    logger.info("Starting Face Recognition Attendance System...")
    
    # Initialize face processor
    face_processor = FaceProcessor(model_type='feathernet')
    
    # Initialize database
    init_db()
    
    # Initialize realtime processor
    realtime_processor = init_realtime_processor(face_processor, get_db)
    logger.info("Realtime processor initialized with continuous flow support")
    
    # Load face database from employees
    db = next(get_db_iterator())
    try:
        employees = db.query(Employee).filter(Employee.is_active == True).all()
        logger.info(f"Found {len(employees)} active employees in database")
        
        # Check if face database exists
        face_db_exists = os.path.exists(FACE_DB_PATH)
        
        if face_db_exists:
            try:
                face_processor.load_database(FACE_DB_PATH)
                logger.info("Loaded existing face database from file")
                
                # Verify sync
                db_count = len(employees)
                processor_count = len(face_processor.face_embeddings)
                
                if db_count == processor_count:
                    logger.info(f"✅ Face database is in sync: {db_count} employees, {processor_count} embeddings")
                else:
                    logger.warning(f"⚠️ Face database out of sync: {db_count} employees vs {processor_count} embeddings")
                    logger.info("Rebuilding face database from employee records...")
                    face_processor.face_embeddings = []
                    face_processor.face_labels = []
                    face_processor.faiss_index = None
                    face_db_exists = False
                    
            except Exception as e:
                logger.error(f"Error loading face database: {e}")
                logger.info("Will rebuild face database from employee records")
                face_db_exists = False
        
        if not face_db_exists:
            logger.info("Building face database from employee records...")
            loaded_count = 0
            
            for emp in employees:
                if emp.face_encoding:
                    try:
                        face_embedding = pickle.loads(emp.face_encoding)
                        face_processor.add_person(emp.name, emp.employee_id, face_embedding)
                        loaded_count += 1
                    except Exception as e:
                        logger.error(f"Error loading face embedding for {emp.name}: {e}")
            
            logger.info(f"✅ Loaded {loaded_count} employees into face database")
            
            try:
                face_processor.save_database(FACE_DB_PATH)
                logger.info("Face database saved successfully")
            except Exception as e:
                logger.error(f"Error saving face database: {e}")
        
    except Exception as e:
        logger.error(f"Error during startup face database setup: {e}")
    finally:
        db.close()
    
    yield
    
    # Shutdown
    logger.info("Shutting down Face Recognition Attendance System...")
    if realtime_processor:
        realtime_processor.stop_processing()
        
    if face_processor:
        try:
            face_processor.save_database(FACE_DB_PATH)
            logger.info("Face database saved successfully on shutdown")
        except Exception as e:
            logger.error(f"Error saving face database on shutdown: {e}")

# Initialize FastAPI app with lifespan
app = FastAPI(
    title="Face Recognition Attendance System", 
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_face_processor():
    """Get face processor instance"""
    if face_processor is None:
        raise HTTPException(status_code=500, detail="Face processor not initialized")
    return face_processor

def get_db_session():
    with get_db() as db:
        yield db

### Enhanced Realtime API with Continuous Flow
@app.post("/api/attendance/realtime/start")
async def start_realtime_processing(
    processor = Depends(get_realtime_processor)
):
    """Start real-time attendance processing with continuous flow"""
    try:
        if processor is None:
            raise HTTPException(status_code=500, detail="Realtime processor not initialized")
        
        processor.start_processing()
        
        return {
            "status": "started",
            "message": "Bắt đầu xử lý điểm danh liên tục - Hệ thống sẵn sàng cho nhiều người",
            "timestamp": get_vn_time().isoformat(),
            "mode": "continuous_flow"
        }
    except Exception as e:
        logger.error(f"Error starting realtime processing: {e}")
        raise HTTPException(status_code=500, detail=f"Error starting processing: {str(e)}")

@app.post("/api/attendance/realtime/reset")
async def reset_for_next_person(
    reset_type: str = Form("next_person"),  # "next_person" or "full_session"
    processor = Depends(get_realtime_processor)
):
    """Reset for next person or full session reset"""
    try:
        if processor is None:
            raise HTTPException(status_code=500, detail="Realtime processor not initialized")
        
        if reset_type == "full_session":
            processor.reset_session()
            message = "Đã reset toàn bộ phiên, bắt đầu lại từ đầu"
        else:
            processor.reset_for_next_person()
            message = "Sẵn sàng cho người tiếp theo - Hệ thống tiếp tục hoạt động"
        
        return {
            "status": "reset",
            "reset_type": reset_type,
            "message": message,
            "timestamp": get_vn_time().isoformat()
        }
    except Exception as e:
        logger.error(f"Error resetting: {e}")
        raise HTTPException(status_code=500, detail=f"Error resetting: {str(e)}")

@app.post("/api/attendance/realtime/stop")
async def stop_realtime_processing(
    processor = Depends(get_realtime_processor)
):
    """Stop real-time attendance processing"""
    try:
        if processor is None:
            raise HTTPException(status_code=500, detail="Realtime processor not initialized")
        
        processor.stop_processing()
        
        return {
            "status": "stopped",
            "message": "Đã dừng xử lý điểm danh thời gian thực",
            "timestamp": get_vn_time().isoformat()
        }
    except Exception as e:
        logger.error(f"Error stopping realtime processing: {e}")
        raise HTTPException(status_code=500, detail=f"Error stopping processing: {str(e)}")

@app.post("/api/attendance/realtime/frame")
async def add_realtime_frame(
    image_data: str = Form(...),
    processor = Depends(get_realtime_processor)
):
    """Add frame to real-time processing buffer - Continuous processing"""
    try:
        if processor is None:
            raise HTTPException(status_code=500, detail="Realtime processor not initialized")
        
        success = processor.add_frame(image_data)
        
        return {
            "status": "success" if success else "failed",
            "message": "Frame processed" if success else "Failed to process frame",
            "continuous_mode": True
        }
    
    except Exception as e:
        logger.error(f"Error adding realtime frame: {e}")
        raise HTTPException(status_code=400, detail=f"Error processing frame: {str(e)}")

@app.get("/api/attendance/realtime/results")
async def get_realtime_results(
    processor = Depends(get_realtime_processor)
):
    """Get current real-time processing results with continuous flow support"""
    try:
        if processor is None:
            raise HTTPException(status_code=500, detail="Realtime processor not initialized")
        
        results = processor.get_current_results()
        
        # Enhanced results for frontend
        enhanced_results = {
            # Core processing data
            'active_faces': results.get('active_faces', []),
            'stats': results.get('stats', {}),
            'buffer_size': results.get('buffer_size', 0),
            'is_processing': results.get('is_processing', False),
            
            # Session data
            'session_attendance_history': results.get('session_attendance_history', []),
            'last_successful_attendances': results.get('last_successful_attendances', {}),
            
            # Notification system
            'notification': results.get('notification'),
            
            # System status
            'last_update': results.get('last_update', time.time()),
            'timestamp': get_vn_time().isoformat(),
            'mode': 'continuous_flow',
            'ready_for_next_person': True  # Always ready in continuous mode
        }
        
        return convert_numpy_types(enhanced_results)
    
    except Exception as e:
        logger.error(f"Error getting realtime results: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting results: {str(e)}")

@app.get("/api/attendance/realtime/session")
async def get_session_info(
    processor = Depends(get_realtime_processor)
):
    """Get comprehensive session information"""
    try:
        if processor is None:
            raise HTTPException(status_code=500, detail="Realtime processor not initialized")
        
        results = processor.get_current_results()
        
        return convert_numpy_types({
            "session_info": {
                "is_processing": results.get('is_processing', False),
                "session_history": results.get('session_attendance_history', []),
                "total_attendances": len(results.get('session_attendance_history', [])),
                "stats": results.get('stats', {}),
                "last_successful_attendances": results.get('last_successful_attendances', {}),
                "mode": "continuous_flow"
            },
            "timestamp": get_vn_time().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error getting session info: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/api/attendance/realtime/stats")
async def get_realtime_stats(
    processor = Depends(get_realtime_processor)
):
    """Get real-time processing statistics"""
    try:
        if processor is None:
            raise HTTPException(status_code=500, detail="Realtime processor not initialized")
        
        stats = processor.get_stats()
        return convert_numpy_types(stats)
    
    except Exception as e:
        logger.error(f"Error getting realtime stats: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting stats: {str(e)}")
    
@app.post("/api/attendance/realtime/acknowledge")
async def acknowledge_notification(
    processor = Depends(get_realtime_processor)
):
    """Acknowledge frontend notification - No longer blocks processing"""
    try:
        if processor is None:
            raise HTTPException(status_code=500, detail="Realtime processor not initialized")
        
        return {
            "status": "acknowledged",
            "message": "Notification acknowledged - System continues processing",
            "timestamp": get_vn_time().isoformat(),
            "continuous_mode": True
        }
    
    except Exception as e:
        logger.error(f"Error acknowledging notification: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/api/employees/")
async def create_employee(
    name: str = Form(...),
    employee_id: str = Form(...),
    image: UploadFile = File(...),
    db: Session = Depends(get_db_session),
    processor: FaceProcessor = Depends(get_face_processor)
):
    """Create new employee with face registration"""
    
    try:
        # Check if employee already exists
        existing_emp = db.query(Employee).filter(Employee.employee_id == employee_id).first()
        if existing_emp:
            raise HTTPException(status_code=400, detail="Employee ID already exists")
        
        # Validate image file
        if not image.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Read and process image
        image_data = await image.read()
        if len(image_data) == 0:
            raise HTTPException(status_code=400, detail="Empty image file")
            
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Cannot decode image")
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        faces = processor.detect_faces(img_rgb)
        if len(faces) == 0:
            raise HTTPException(status_code=400, detail="No face detected in image")
        if len(faces) > 1:
            raise HTTPException(status_code=400, detail="Multiple faces detected. Please use image with single face")
        
        face = faces[0]
        
        # Check if face embedding is available
        if face['embedding'] is None:
            raise HTTPException(status_code=400, detail="Cannot extract face features. Please use a clearer image")
        
        # Extract face region for anti-spoofing check
        bbox = face['bbox']
        x1, y1, x2, y2 = bbox
        
        # Ensure bbox is within image bounds
        h, w = img_rgb.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            raise HTTPException(status_code=400, detail="Invalid face region detected")
            
        face_img = img_rgb[y1:y2, x1:x2]
        
        # Anti-spoofing check
        spoof_result = processor.anti_spoofing_check(face_img, employee_id)
        
        if not spoof_result['is_real']:
            raise HTTPException(
                status_code=400, 
                detail=f"Spoofing detected, {spoof_result.get('confidence')}, {spoof_result.get('is_real')}. {spoof_result.get('recommendation', 'Please use a real face')}"
            )
        
        # Additional validation for low confidence
        if spoof_result['confidence'] < 0.1:
            raise HTTPException(
                status_code=400,
                detail=f"Low quality image detected. Confidence: {spoof_result['confidence']:.2f}. Please use a clearer image"
            )
        
        # Create employee record with Vietnam time
        face_encoding_bytes = pickle.dumps(face['embedding'])
        
        new_employee = Employee(
            name=name,
            employee_id=employee_id,
            face_encoding=face_encoding_bytes,
            created_at=get_vn_time()  # Vietnam time
        )
        
        db.add(new_employee)
        db.commit()
        db.refresh(new_employee)
        
        # Add to face processor
        processor.add_person(name, employee_id, face['embedding'])
        
        # Save face database
        processor.save_database(FACE_DB_PATH)
        
        logger.info(f"Employee {name} ({employee_id}) registered successfully")
        
        response = {
            "message": "Employee created successfully",
            "employee_id": employee_id,
            "name": name,
            "anti_spoof_confidence": spoof_result['confidence'],
            "detection_score": face['det_score'],
            "spoof_details": {
                "neural_score": spoof_result.get('neural_score', 0),
                "texture_score": spoof_result.get('texture_score', 0),
                "recommendation": spoof_result.get('recommendation', '')
            }
        }
        return convert_numpy_types(response)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating employee: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/api/employees/")
async def get_employees(
    limit: int = 100,
    offset: int = 0,
    search: Optional[str] = None,
    db: Session = Depends(get_db_session)
):
    """Get all employees with pagination and search"""
    query = db.query(Employee).filter(Employee.is_active == True)
    
    if search:
        query = query.filter(
            (Employee.name.ilike(f"%{search}%")) | 
            (Employee.employee_id.ilike(f"%{search}%"))
        )
    
    total = query.count()
    employees = query.offset(offset).limit(limit).all()
    
    response = {
        "employees": [
            {
                "id": emp.id,
                "name": emp.name,
                "employee_id": emp.employee_id,
                "created_at": emp.created_at.isoformat(),
                "has_face_encoding": emp.face_encoding is not None
            }
            for emp in employees
        ],
        "total": total,
        "limit": limit,
        "offset": offset
    }
    return convert_numpy_types(response)

@app.get("/api/attendance/")
async def get_attendance_records(
    limit: int = 50,
    offset: int = 0,
    employee_id: Optional[str] = None,
    date: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    db: Session = Depends(get_db_session)
):
    """Get attendance records with enhanced filters"""
    query = db.query(AttendanceRecord)
    
    if employee_id:
        query = query.filter(AttendanceRecord.employee_id == employee_id)
    
    # Date filtering with Vietnam timezone
    if date:
        try:
            # Parse date and convert to Vietnam timezone
            date_obj = datetime.fromisoformat(date)
            if date_obj.tzinfo is None:
                date_obj = VIETNAM_TZ.localize(date_obj)
            else:
                date_obj = date_obj.astimezone(VIETNAM_TZ)
            
            start_date_obj = date_obj.replace(hour=0, minute=0, second=0, microsecond=0)
            end_date_obj = start_date_obj + timedelta(days=1)
            query = query.filter(
                AttendanceRecord.timestamp >= start_date_obj,
                AttendanceRecord.timestamp < end_date_obj
            )
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date format")
    elif start_date and end_date:
        try:
            start_date_obj = datetime.fromisoformat(start_date)
            end_date_obj = datetime.fromisoformat(end_date)
            
            # Convert to Vietnam timezone if no timezone info
            if start_date_obj.tzinfo is None:
                start_date_obj = VIETNAM_TZ.localize(start_date_obj)
            if end_date_obj.tzinfo is None:
                end_date_obj = VIETNAM_TZ.localize(end_date_obj)
                
            query = query.filter(
                AttendanceRecord.timestamp >= start_date_obj,
                AttendanceRecord.timestamp <= end_date_obj
            )
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date format")
    
    total = query.count()
    records = query.order_by(AttendanceRecord.timestamp.desc()).offset(offset).limit(limit).all()
    
    response = {
        "records": [
            {
                "id": record.id,
                "employee_id": record.employee_id,
                "employee_name": record.employee_name,
                "timestamp": record.timestamp.astimezone(VIETNAM_TZ).isoformat(),
                "confidence_score": record.confidence_score,
                "anti_spoof_score": record.anti_spoof_score,
                "status": record.status
            }
            for record in records
        ],
        "total": total,
        "limit": limit,
        "offset": offset
    }
    return convert_numpy_types(response)

@app.get("/api/attendance/stats")
async def get_attendance_stats(
    date: Optional[str] = None,
    employee_id: Optional[str] = None,
    db: Session = Depends(get_db_session)
):
    """Get attendance statistics"""
    query = db.query(AttendanceRecord)
    
    if date:
        try:
            # Parse date and convert to Vietnam timezone
            date_obj = datetime.fromisoformat(date)
            if date_obj.tzinfo is None:
                date_obj = VIETNAM_TZ.localize(date_obj)
            else:
                date_obj = date_obj.astimezone(VIETNAM_TZ)
                
            start_date = date_obj.replace(hour=0, minute=0, second=0, microsecond=0)
            end_date = start_date + timedelta(days=1)
            query = query.filter(
                AttendanceRecord.timestamp >= start_date,
                AttendanceRecord.timestamp < end_date
            )
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date format")
    
    if employee_id:
        query = query.filter(AttendanceRecord.employee_id == employee_id)
    
    total_records = query.count()
    
    # Get unique employees for the period
    unique_employees = query.distinct(AttendanceRecord.employee_id).count()
    
    # Average confidence scores
    avg_confidence = db.query(
        func.avg(AttendanceRecord.confidence_score)
    ).filter(query.whereclause).scalar() or 0
    
    avg_anti_spoof = db.query(
        func.avg(AttendanceRecord.anti_spoof_score)
    ).filter(query.whereclause).scalar() or 0
    
    response = {
        "total_records": total_records,
        "unique_employees": unique_employees,
        "average_confidence": round(float(avg_confidence), 3),
        "average_anti_spoof_score": round(float(avg_anti_spoof), 3),
        "date_filter": date,
        "employee_filter": employee_id
    }
    return convert_numpy_types(response)

@app.delete("/api/employees/{employee_id}")
async def delete_employee(
    employee_id: str, 
    db: Session = Depends(get_db_session),
    processor: FaceProcessor = Depends(get_face_processor)
):
    """Delete employee (soft delete)"""
    employee = db.query(Employee).filter(Employee.employee_id == employee_id).first()
    if not employee:
        raise HTTPException(status_code=404, detail="Employee not found")
    
    try:
        employee.is_active = False
        db.commit()
        
        # Rebuild face database without this employee
        employees = db.query(Employee).filter(Employee.is_active == True).all()
        processor.face_embeddings = []
        processor.face_labels = []
        processor.faiss_index = None
        
        for emp in employees:
            if emp.face_encoding:
                try:
                    face_embedding = pickle.loads(emp.face_encoding)
                    processor.add_person(emp.name, emp.employee_id, face_embedding)
                except Exception as e:
                    logger.error(f"Error reloading face embedding for {emp.name}: {e}")
        
        processor.save_database(FACE_DB_PATH)
        
        logger.info(f"Employee {employee.name} ({employee_id}) deleted successfully")
        
        response = {
            "message": "Employee deleted successfully",
            "employee_id": employee_id,
            "name": employee.name
        }
        return convert_numpy_types(response)
        
    except Exception as e:
        db.rollback()
        logger.error(f"Error deleting employee: {e}")
        raise HTTPException(status_code=500, detail="Error deleting employee")

@app.get("/api/health")
async def health_check(
    db: Session = Depends(get_db_session),
    processor: FaceProcessor = Depends(get_face_processor)
):
    """Enhanced health check endpoint"""
    try:
        # Check database connection
        db_healthy = True
        total_employees_db = 0
        try:
            total_employees_db = db.query(Employee).filter(Employee.is_active == True).count()
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            db_healthy = False
        
        # Check face processor
        processor_healthy = processor is not None
        total_employees_processor = len(processor.face_embeddings) if processor else 0
        
        response = {
            "status": "healthy" if db_healthy and processor_healthy else "unhealthy",
            "timestamp": get_vn_time().isoformat(),
            "database": {
                "healthy": db_healthy,
                "total_employees": total_employees_db
            },
            "face_processor": {
                "healthy": processor_healthy,
                "total_embeddings": total_employees_processor,
                "model_type": processor.model_type if processor else None,
                "device": processor.device if processor else None
            },
            "sync_status": "synced" if total_employees_db == total_employees_processor else "out_of_sync"
        }
        return convert_numpy_types(response)
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": get_vn_time().isoformat()
        } 

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)