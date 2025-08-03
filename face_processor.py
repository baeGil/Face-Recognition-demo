import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from insightface.app import FaceAnalysis
import timm
from typing import List, Tuple, Optional, Dict
import pickle
import faiss
from sklearn.preprocessing import normalize
import os
import requests
from tqdm import tqdm
import gdown
from config import ANTI_SPOOF_THRESHOLD, RECOGNITION_THRESHOLD, RGB_WEIGHT, DEPTH_WEIGHT, MOTION_WEIGHT, NEURAL_WEIGHT, TEXTURE_WEIGHT, EYE_BLINK_WEIGHT

class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution for FeatherNet"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class FeatherNetA(nn.Module):
    """
    FeatherNet-A: Lightweight anti-spoofing model
    Only 0.35M parameters, 1.88ms inference time
    Based on CVPR2019 3rd place solution
    """
    def __init__(self, num_classes=2, width_mult=1.0):
        super().__init__()
        
        # Initial convolution
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, int(32 * width_mult), 3, 2, 1, bias=False),
            nn.BatchNorm2d(int(32 * width_mult)),
            nn.ReLU6(inplace=True)
        )
        
        # FeatherNet blocks configuration
        # [in_channels, out_channels, stride]
        self.block_configs = [
            [32, 64, 1],   # Block 1
            [64, 128, 2],  # Block 2  
            [128, 128, 1], # Block 3
            [128, 256, 2], # Block 4
            [256, 256, 1], # Block 5
            [256, 512, 2], # Block 6
            [512, 512, 1], # Block 7
        ]
        
        # Build FeatherNet blocks
        self.blocks = nn.ModuleList()
        for i, (in_ch, out_ch, stride) in enumerate(self.block_configs):
            in_ch = int(in_ch * width_mult)
            out_ch = int(out_ch * width_mult)
            
            self.blocks.append(
                DepthwiseSeparableConv(in_ch, out_ch, stride=stride)
            )
        
        # Global average pooling and classifier
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(int(512 * width_mult), num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        features = x  # For feature extraction
        x = self.classifier(x)
        
        return x, features

class EnhancedAntiSpoofingModel(nn.Module):
    """
    Enhanced multi-modal anti-spoofing model using FeatherNet backbone
    """
    def __init__(self, use_feathernet=True):
        super().__init__()
        
        if use_feathernet:
            self.backbone = FeatherNetA(num_classes=2)
            backbone_dim = 512
        else:
            # Fallback to EfficientNet
            self.backbone = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
            backbone_dim = self.backbone.num_features
            
        self.use_feathernet = use_feathernet
        
        # Multi-scale feature extraction
        self.multiscale_conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 5, 1, 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # Enhanced RGB analysis with attention
        self.rgb_attention = nn.Sequential(
            nn.Linear(backbone_dim, 128),
            nn.ReLU(),
            nn.Linear(128, backbone_dim),
            nn.Sigmoid()
        )
        
        self.rgb_head = nn.Sequential(
            nn.Linear(backbone_dim + 64, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )
        
        # Depth estimation branch
        self.depth_head = nn.Sequential(
            nn.Linear(backbone_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Motion analysis with improved LSTM
        self.motion_analyzer = nn.LSTM(backbone_dim, 128, batch_first=True, dropout=0.2)
        self.motion_attention = nn.Linear(128, 1)
        self.motion_head = nn.Linear(128, 2)
        
    def forward(self, x, previous_features=None):
        if self.use_feathernet:
            backbone_out, features = self.backbone(x)
            # For FeatherNet, we already have classification output
            rgb_score = backbone_out
        else:
            features = self.backbone(x)
            rgb_score = None
        
        # Multi-scale features
        multiscale_features = self.multiscale_conv(x)
        multiscale_features = multiscale_features.view(multiscale_features.size(0), -1)
        
        # Enhanced RGB analysis if not using FeatherNet direct output
        if not self.use_feathernet or rgb_score is None:
            attention_weights = self.rgb_attention(features)
            attended_features = features * attention_weights
            combined_features = torch.cat([attended_features, multiscale_features], dim=1)
            rgb_score = self.rgb_head(combined_features)
        
        # Depth estimation
        depth_score = self.depth_head(features)
        
        # Motion analysis
        if previous_features is not None:
            sequence_features = torch.stack([previous_features, features], dim=1)
            lstm_out, _ = self.motion_analyzer(sequence_features)
            
            # Attention mechanism for temporal features
            attention_scores = self.motion_attention(lstm_out)
            attention_weights = F.softmax(attention_scores, dim=1)
            attended_lstm = torch.sum(lstm_out * attention_weights, dim=1)
            
            motion_score = self.motion_head(attended_lstm)
        else:
            motion_score = torch.zeros_like(rgb_score)
        
        return rgb_score, depth_score, motion_score, features

class FaceProcessor:
    def __init__(self, device='auto', model_type='feathernet'):
        # Auto-detect best device
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'
        else:
            self.device = device
            
        print(f"Using device: {self.device}")
        
        # Configuration
        self.config = {
            'anti_spoof_threshold': ANTI_SPOOF_THRESHOLD,
            'recognition_threshold': RECOGNITION_THRESHOLD,
            'rgb_weight': RGB_WEIGHT,
            'depth_weight': DEPTH_WEIGHT,
            'motion_weight': MOTION_WEIGHT,
            'neural_weight': NEURAL_WEIGHT,
            'texture_weight': TEXTURE_WEIGHT,
            'eye_blink_weight': EYE_BLINK_WEIGHT
        }
        
        # Initialize InsightFace
        try:
            self.face_app = FaceAnalysis(providers=['CPUExecutionProvider'])
            self.face_app.prepare(ctx_id=0, det_size=(640, 640))
            print("InsightFace initialized successfully")
        except Exception as e:
            print(f"Warning: InsightFace initialization failed: {e}")
            self.face_app = None
        
        # Initialize anti-spoofing model
        self.model_type = model_type
        self.anti_spoof_model = EnhancedAntiSpoofingModel(
            use_feathernet=(model_type == 'feathernet')
        ).to(self.device)
        
        # Load pre-trained weights
        self.load_anti_spoof_weights()
        
        # Face database
        self.face_embeddings = []
        self.face_labels = []
        self.faiss_index = None
        self.previous_features = {}
        
        # Preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def download_model_weights(self, model_type='feathernet'):
        """Download pre-trained model weights"""
        os.makedirs('models', exist_ok=True)
        
        if model_type == 'feathernet':
            model_path = 'models/feathernet_a.pth'
            if not os.path.exists(model_path):
                print("Downloading FeatherNet weights...")
                # Google Drive file ID for FeatherNet weights
                file_id = "1Fa5bZdWovHzJVw1FiHtQUf7Nq_hOkxu3"  # Example ID
                try:
                    gdown.download(f'https://drive.google.com/uc?id={file_id}', 
                                 model_path, quiet=False)
                    print("FeatherNet weights downloaded successfully")
                except Exception as e:
                    print(f"Failed to download FeatherNet weights: {e}")
                    print("Creating dummy weights for demo...")
                    self._create_dummy_weights(model_path)
        
        return model_path
    
    def _create_dummy_weights(self, model_path):
        """Create dummy weights for demonstration"""
        print("Creating dummy weights for demonstration...")
        # Initialize model and save dummy weights
        dummy_model = FeatherNetA(num_classes=2)
        torch.save({
            'state_dict': dummy_model.state_dict(),
            'model_type': 'feathernet_a'
        }, model_path)
    
    def load_anti_spoof_weights(self):
        """Load pre-trained anti-spoofing weights"""
        try:
            model_path = self.download_model_weights(self.model_type)
            
            if os.path.exists(model_path):
                print(f"Loading {self.model_type} weights from {model_path}")
                checkpoint = torch.load(model_path, map_location=self.device)
                
                if 'state_dict' in checkpoint:
                    if self.model_type == 'feathernet':
                        # Load only backbone weights for FeatherNet
                        backbone_dict = {}
                        for k, v in checkpoint['state_dict'].items():
                            if k.startswith('backbone.'):
                                backbone_dict[k] = v
                        
                        missing_keys, unexpected_keys = self.anti_spoof_model.load_state_dict(
                            backbone_dict, strict=False
                        )
                        print(f"Loaded FeatherNet backbone weights")
                        if missing_keys:
                            print(f"Missing keys: {len(missing_keys)} (normal for enhanced model)")
                else:
                    self.anti_spoof_model.load_state_dict(checkpoint, strict=False)
                
                print("Anti-spoofing model weights loaded successfully")
            else:
                print("No pre-trained weights found, using random initialization")
                
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Using randomly initialized model")
    
    def detect_faces(self, image: np.ndarray) -> List[Dict]:
        """Detect faces using InsightFace"""
        if self.face_app is None:
            print("InsightFace not available, using OpenCV cascade")
            return self._detect_faces_opencv(image)
        
        try:
            faces = self.face_app.get(image)
            results = []
            
            for face in faces:
                bbox = face.bbox.astype(int)
                embedding = face.embedding
                
                results.append({
                    'bbox': bbox,
                    'embedding': embedding,
                    'kps': face.kps if hasattr(face, 'kps') else None,
                    'det_score': face.det_score
                })
            
            return results
        
        except Exception as e:
            print(f"Face detection error: {e}")
            return []
    
    def _detect_faces_opencv(self, image: np.ndarray) -> List[Dict]:
        """Fallback face detection using OpenCV"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        results = []
        for (x, y, w, h) in faces:
            results.append({
                'bbox': np.array([x, y, x+w, y+h]),
                'embedding': None,
                'kps': None,
                'det_score': 1.0
            })
        
        return results
    
    def anti_spoofing_check(self, face_image: np.ndarray, person_id: str = None) -> Dict:
        """Enhanced anti-spoofing check"""
        try:
            print(f"Current anti_spoof_threshold: {self.config['anti_spoof_threshold']}")
            # Preprocess image
            face_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
            
            # Get previous features for motion analysis
            prev_features = self.previous_features.get(person_id) if person_id else None
            
            # Ensure prev_features is on the same device as face_tensor
            if prev_features is not None:
                prev_features = prev_features.to(self.device)
            
            with torch.no_grad():
                rgb_score, depth_score, motion_score, current_features = \
                    self.anti_spoof_model(face_tensor, prev_features)
                
                # Store current features
                if person_id:
                    self.previous_features[person_id] = current_features.cpu()
                
                # Apply softmax to get probabilities
                rgb_prob = torch.softmax(rgb_score, dim=1)
                motion_prob = torch.softmax(motion_score, dim=1) if motion_score.sum() != 0 else rgb_prob
                
                # Combine neural network scores
                neural_score = (
                    self.config['rgb_weight'] * rgb_prob[0, 1].item() +
                    self.config['depth_weight'] * torch.sigmoid(depth_score[0]).item() +
                    self.config['motion_weight'] * motion_prob[0, 1].item()
                )
                
                # Additional heuristic checks
                texture_score = self._analyze_texture(face_image)
                eye_blink_score = self._detect_eye_blink(face_image)
                
                # Final combined score
                final_score = (
                    self.config['neural_weight'] * neural_score +
                    self.config['texture_weight'] * texture_score +
                    self.config['eye_blink_weight'] * eye_blink_score
                )
                # print just for checking
                print(f"RGB Score: {rgb_prob[0, 1].item()}")
                print(f"Depth Score: {torch.sigmoid(depth_score[0]).item()}")
                print(f"Motion Score: {motion_prob[0, 1].item() if motion_score.sum() != 0 else 0.5}")
                print(f"Texture Score: {texture_score}")
                print(f"Eye Blink Score: {eye_blink_score}")
                print(f"Neural Score: {neural_score}")
                print(f"Final Score: {final_score}, is_real: {final_score > self.config['anti_spoof_threshold']}")

            return {
                'is_real': final_score > self.config['anti_spoof_threshold'],
                'confidence': final_score,
                'neural_score': neural_score,
                'rgb_score': rgb_prob[0, 1].item(),
                'depth_score': torch.sigmoid(depth_score[0]).item(),
                'motion_score': motion_prob[0, 1].item() if motion_score.sum() != 0 else 0.5,
                'texture_score': texture_score,
                'eye_blink_score': eye_blink_score,
                'recommendation': self._get_recommendation(final_score)
            }
        
        except Exception as e:
            print(f"Anti-spoofing check error: {e}")
            return {
                'is_real': False,
                'confidence': 0.0,
                'error': str(e)
            }
    
    def _get_recommendation(self, score: float) -> str:
        """Get recommendation based on score"""
        if score > 0.9:
            return "High confidence - Real face"
        elif score > 0.8:
            return "Good confidence - Likely real"
        elif score > 0.6:
            return "Medium confidence - Use with caution"
        elif score > 0.4:
            return "Low confidence - Likely fake"
        else:
            return "Very low confidence - Definitely fake"
    
    def _analyze_texture(self, face_image: np.ndarray) -> float:
        """Enhanced texture analysis"""
        gray = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
        
        # Multiple texture measures
        # 1. Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 2. Sobel gradients
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobelx**2 + sobely**2)
        sobel_score = np.mean(sobel_magnitude)
        
        # 3. Local Binary Pattern variance
        def improved_lbp(image, radius=1, n_points=8):
            h, w = image.shape
            lbp = np.zeros((h-2*radius, w-2*radius), dtype=np.uint8)
            
            for i in range(radius, h-radius):
                for j in range(radius, w-radius):
                    center = image[i, j]
                    pattern = 0
                    for p in range(n_points):
                        angle = 2 * np.pi * p / n_points
                        x = int(round(i + radius * np.cos(angle)))
                        y = int(round(j - radius * np.sin(angle)))
                        if 0 <= x < h and 0 <= y < w:
                            pattern += (image[x, y] > center) << p
                    lbp[i-radius, j-radius] = pattern
            return lbp
        
        lbp_image = improved_lbp(gray)
        lbp_variance = np.var(lbp_image)
        
        # Combine scores
        texture_score = min(1.0, (
            0.4 * min(1.0, laplacian_var / 500.0) +
            0.4 * min(1.0, sobel_score / 50.0) +
            0.2 * min(1.0, lbp_variance / 5000.0)
        ))
        
        return texture_score
    
    def _detect_eye_blink(self, face_image: np.ndarray) -> float:
        """Improved eye blink detection"""
        try:
            gray = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
            
            # Use eye cascade
            eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            eyes = eye_cascade.detectMultiScale(gray, 1.1, 4, minSize=(20, 20))
            
            if len(eyes) >= 2:
                # Analyze eye regions for openness
                eye_scores = []
                for (ex, ey, ew, eh) in eyes[:2]:  # Take first 2 eyes
                    eye_region = gray[ey:ey+eh, ex:ex+ew]
                    if eye_region.size > 0:
                        # Eye aspect ratio approximation
                        eye_score = np.std(eye_region) / (np.mean(eye_region) + 1e-6)
                        eye_scores.append(min(1.0, eye_score / 0.5))
                
                return np.mean(eye_scores) if eye_scores else 0.5
            else:
                return 0.3
        
        except Exception as e:
            print(f"Eye blink detection error: {e}")
            return 0.5
    
    def update_config(self, **kwargs):
        """Update configuration parameters"""
        for key, value in kwargs.items():
            if key in self.config:
                self.config[key] = value
                print(f"Updated {key}: {value}")
            else:
                print(f"Unknown config key: {key}")
    
    def add_person(self, name: str, employee_id: str, face_embedding: np.ndarray):
        """Add person to database"""
        if face_embedding is not None:
            self.face_embeddings.append(face_embedding)
            self.face_labels.append({'name': name, 'employee_id': employee_id})
            self._build_faiss_index()
            print(f"Added {name} to database")
        else:
            print("Cannot add person: no face embedding provided")
    
    def _build_faiss_index(self):
        """Build FAISS index for fast search"""
        if len(self.face_embeddings) == 0:
            return
        
        embeddings_array = np.array(self.face_embeddings).astype('float32')
        embeddings_array = normalize(embeddings_array, norm='l2')
        
        dimension = embeddings_array.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dimension)
        self.faiss_index.add(embeddings_array)
        print(f"Built FAISS index with {len(self.face_embeddings)} faces")
    
    def recognize_face(self, face_embedding: np.ndarray) -> Optional[Dict]:
        """Recognize face using FAISS"""
        if self.faiss_index is None or face_embedding is None:
            return None
        
        query_embedding = normalize(face_embedding.reshape(1, -1), norm='l2').astype('float32')
        distances, indices = self.faiss_index.search(query_embedding, k=1)
        
        if distances[0][0] > self.config['recognition_threshold']:
            idx = indices[0][0]
            return {
                **self.face_labels[idx],
                'confidence': float(distances[0][0])
            }
        
        return None
    
    def save_database(self, path: str):
        """Save face database"""
        database = {
            'embeddings': self.face_embeddings,
            'labels': self.face_labels,
            # 'config': self.config
        }
        with open(path, 'wb') as f:
            pickle.dump(database, f)
        print(f"Database saved to {path}")
    
    def load_database(self, path: str):
        """Load face database"""
        try:
            with open(path, 'rb') as f:
                database = pickle.load(f)
            
            self.face_embeddings = database.get('embeddings', [])
            self.face_labels = database.get('labels', [])
            # if 'config' in database:
            #     self.config.update(database['config'])
            
            self._build_faiss_index()
            print(f"Database loaded from {path}")
            return True
        except Exception as e:
            print(f"Failed to load database: {e}")
            return False
    
    def process_video_frame(self, frame: np.ndarray) -> Dict:
        """Process single video frame"""
        results = {
            'faces': [],
            'total_faces': 0,
            'real_faces': 0,
            'fake_faces': 0
        }
        
        # Detect faces
        faces = self.detect_faces(frame)
        results['total_faces'] = len(faces)
        
        for i, face_info in enumerate(faces):
            bbox = face_info['bbox']
            x1, y1, x2, y2 = bbox
            
            # Extract face region
            face_region = frame[y1:y2, x1:x2]
            if face_region.size == 0:
                continue
            
            # Anti-spoofing check
            person_id = f"person_{i}"  # Temporary ID for motion analysis
            spoof_result = self.anti_spoofing_check(face_region, person_id)
            
            # Face recognition
            recognition_result = None
            if face_info['embedding'] is not None:
                recognition_result = self.recognize_face(face_info['embedding'])
            
            face_result = {
                'bbox': bbox.tolist(),
                'detection_score': face_info['det_score'],
                'anti_spoofing': spoof_result,
                'recognition': recognition_result
            }
            
            results['faces'].append(face_result)
            
            if spoof_result['is_real']:
                results['real_faces'] += 1
            else:
                results['fake_faces'] += 1
        
        return results

# Usage example and testing
if __name__ == "__main__":
    # Initialize processor
    processor = FaceProcessor(model_type='feathernet')
    
    # Test with sample image
    print("Face processor initialized successfully!")
    print("Available methods:")
    print("- detect_faces(image)")
    print("- anti_spoofing_check(face_image)")
    print("- add_person(name, employee_id, embedding)")
    print("- recognize_face(embedding)")
    print("- process_video_frame(frame)")