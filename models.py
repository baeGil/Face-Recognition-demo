from sqlalchemy import Column, Integer, String, DateTime, Float, LargeBinary, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine
from datetime import datetime
from contextlib import contextmanager
import sqlite3
import pytz

VIETNAM_TZ = pytz.timezone('Asia/Ho_Chi_Minh')

def get_vn_time_now():
    return datetime.now(VIETNAM_TZ)

Base = declarative_base()

class Employee(Base):
    __tablename__ = "employees"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    employee_id = Column(String, unique=True, index=True)
    face_encoding = Column(LargeBinary)  # Store face embedding as bytes
    created_at = Column(DateTime, default=get_vn_time_now)
    is_active = Column(Boolean, default=True)

class AttendanceRecord(Base):
    __tablename__ = "attendance_records"
    
    id = Column(Integer, primary_key=True, index=True)
    employee_id = Column(String, index=True)
    employee_name = Column(String)
    timestamp = Column(DateTime, default=get_vn_time_now)
    confidence_score = Column(Float)
    anti_spoof_score = Column(Float)
    image_path = Column(String, nullable=True)
    status = Column(String, default="present")  # present, absent, suspicious

# Database setup
DATABASE_URL = "sqlite:///./data/attendance.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@contextmanager
def get_db():
    """Context manager for database session (used in realtime_processor.py)"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_db_iterator():
    """Generator for FastAPI lifespan (used in main.py)"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    Base.metadata.create_all(bind=engine)