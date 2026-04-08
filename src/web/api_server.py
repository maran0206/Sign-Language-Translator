"""FastAPI backend server for ISL Translator web dashboard"""

import asyncio
import json
import uuid
from typing import Dict, Optional, List
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import cv2
import numpy as np
import base64

from src.interfaces import (
    VideoCaptureInterface, 
    LandmarkExtractorInterface, 
    SequenceModelInterface, 
    OutputInterface
)
from src.models.data_models import TranslationResult, SignType
from src.utils.offline_processor import OfflineProcessor, NetworkStatus, OperationType

import logging
logger = logging.getLogger(__name__)


class SessionConfig(BaseModel):
    """Configuration for a translation session"""
    confidence_threshold: float = 0.7
    enable_audio: bool = True
    font_size: int = 24
    high_contrast: bool = False


class TranslationResponse(BaseModel):
    """Response model for translation results"""
    text: str
    confidence: float
    sign_type: str
    processing_time: float
    session_id: str


class SessionManager:
    """Manages concurrent user sessions"""
    
    def __init__(self):
        self.sessions: Dict[str, Dict] = {}
        self.websockets: Dict[str, WebSocket] = {}
    
    def create_session(self, websocket: WebSocket) -> str:
        """Create a new translation session"""
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = {
            'config': SessionConfig(),
            'active': False,
            'translation_history': []
        }
        self.websockets[session_id] = websocket
        return session_id
    
    def get_session(self, session_id: str) -> Optional[Dict]:
        """Get session data by ID"""
        return self.sessions.get(session_id)
    
    def update_session_config(self, session_id: str, config: SessionConfig) -> bool:
        """Update session configuration"""
        if session_id in self.sessions:
            self.sessions[session_id]['config'] = config
            return True
        return False
    
    def remove_session(self, session_id: str) -> None:
        """Remove session and cleanup resources"""
        self.sessions.pop(session_id, None)
        self.websockets.pop(session_id, None)
    
    def get_websocket(self, session_id: str) -> Optional[WebSocket]:
        """Get WebSocket connection for session"""
        return self.websockets.get(session_id)


class ISLTranslatorAPI:
    """Main API class for ISL Translator backend"""
    
    def __init__(self, 
                 video_capture: VideoCaptureInterface,
                 landmark_extractor: LandmarkExtractorInterface,
                 sequence_model: SequenceModelInterface,
                 output_handler: OutputInterface,
                 offline_processor: Optional[OfflineProcessor] = None):
        self.app = FastAPI(title="ISL Translator API", version="1.0.0")
        self.session_manager = SessionManager()
        
        # Inject dependencies
        self.video_capture = video_capture
        self.landmark_extractor = landmark_extractor
        self.sequence_model = sequence_model
        self.output_handler = output_handler
        
        # Initialize offline processor
        self.offline_processor = offline_processor or OfflineProcessor()
        self.offline_processor.register_status_callback(self._on_network_status_change)
        self.offline_processor.start()
        
        # Configure CORS
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # Mount static files
        import os
        static_dir = os.path.join(os.path.dirname(__file__), "static")
        self.app.mount("/static", StaticFiles(directory=static_dir), name="static")
        
        # Setup routes
        self._setup_routes()
        
    def _on_network_status_change(self, status: NetworkStatus):
        """Handle network status changes"""
        # Notify all active sessions about network status
        for session_id, websocket in self.session_manager.websockets.items():
            try:
                asyncio.create_task(websocket.send_json({
                    "type": "network_status",
                    "status": status.value,
                    "queued_operations": self.offline_processor.get_queue_size()
                }))
            except Exception:
                pass  # WebSocket might be closed
    
    def _setup_routes(self):
        """Setup API routes and WebSocket endpoints"""
        
        @self.app.get("/")
        async def root():
            """Serve the main dashboard HTML"""
            import os
            html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
            with open(html_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            return HTMLResponse(content=html_content)
        
        @self.app.get("/health")
        async def health_check():
            """Health check endpoint"""
            return {
                "message": "ISL Translator API is running", 
                "status": "healthy",
                "network_status": self.offline_processor.get_network_status().value,
                "queued_operations": self.offline_processor.get_queue_size()
            }
        
        @self.app.get("/network_status")
        async def get_network_status():
            """Get current network status and queue information"""
            return {
                "status": self.offline_processor.get_network_status().value,
                "is_online": self.offline_processor.is_online(),
                "queued_operations": self.offline_processor.get_queue_size()
            }
        
        @self.app.get("/sessions", response_model=List[str])
        async def list_sessions():
            """List active session IDs"""
            return list(self.session_manager.sessions.keys())
        
        @self.app.post("/sessions/{session_id}/config")
        async def update_session_config(session_id: str, config: SessionConfig):
            """Update session configuration"""
            if not self.session_manager.update_session_config(session_id, config):
                raise HTTPException(status_code=404, detail="Session not found")
            return {"message": "Configuration updated successfully"}
        
        @self.app.get("/sessions/{session_id}/history")
        async def get_translation_history(session_id: str):
            """Get translation history for a session"""
            session = self.session_manager.get_session(session_id)
            if not session:
                raise HTTPException(status_code=404, detail="Session not found")
            return session['translation_history']
        
        @self.app.websocket("/ws/{session_id}")
        async def websocket_endpoint(websocket: WebSocket, session_id: str = None):
            """WebSocket endpoint for real-time communication"""
            await websocket.accept()
            
            # Create or get session
            if session_id == "new":
                session_id = self.session_manager.create_session(websocket)
                await websocket.send_json({"type": "session_created", "session_id": session_id})
            else:
                if session_id not in self.session_manager.sessions:
                    await websocket.close(code=4004, reason="Session not found")
                    return
                self.session_manager.websockets[session_id] = websocket
            
            try:
                await self._handle_websocket_session(websocket, session_id)
            except WebSocketDisconnect:
                self.session_manager.remove_session(session_id)
        
        @self.app.post("/process_frame/{session_id}")
        async def process_frame(session_id: str, frame_data: dict):
            """Process a single frame for translation"""
            session = self.session_manager.get_session(session_id)
            if not session:
                raise HTTPException(status_code=404, detail="Session not found")
            
            try:
                # Decode base64 frame data
                frame_bytes = base64.b64decode(frame_data['frame'])
                frame = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR)
                
                # Process frame through pipeline
                landmarks = self.landmark_extractor.extract_landmarks(frame)
                if landmarks and self.landmark_extractor.validate_landmarks(landmarks):
                    normalized_landmarks = self.landmark_extractor.normalize_coordinates(landmarks)
                    self.sequence_model.add_frame(normalized_landmarks)
                    
                    # Check for complete sequence
                    prediction = self.sequence_model.predict_sequence()
                    if prediction:
                        formatted_text = self.output_handler.format_translation(prediction)
                        
                        # Add to session history
                        session['translation_history'].append({
                            'text': formatted_text,
                            'confidence': prediction.confidence_score,
                            'timestamp': prediction.processing_time
                        })
                        
                        return TranslationResponse(
                            text=formatted_text,
                            confidence=prediction.confidence_score,
                            sign_type=prediction.sign_type.value,
                            processing_time=prediction.processing_time,
                            session_id=session_id
                        )
                
                return {"message": "Frame processed, no translation ready"}
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Frame processing error: {str(e)}")
    
    async def _handle_websocket_session(self, websocket: WebSocket, session_id: str):
        """Handle WebSocket communication for a session"""
        session = self.session_manager.get_session(session_id)
        
        while True:
            try:
                # Receive message from client
                data = await websocket.receive_json()
                message_type = data.get('type')
                
                if message_type == 'start_session':
                    session['active'] = True
                    await websocket.send_json({
                        "type": "session_started",
                        "message": "Translation session started"
                    })
                
                elif message_type == 'stop_session':
                    session['active'] = False
                    await websocket.send_json({
                        "type": "session_stopped",
                        "message": "Translation session stopped"
                    })
                
                elif message_type == 'process_frame':
                    if session['active']:
                        await self._process_websocket_frame(websocket, session_id, data)
                
                elif message_type == 'update_config':
                    config = SessionConfig(**data.get('config', {}))
                    self.session_manager.update_session_config(session_id, config)
                    await websocket.send_json({
                        "type": "config_updated",
                        "message": "Configuration updated successfully"
                    })
                
                elif message_type == 'ping':
                    await websocket.send_json({"type": "pong"})
                
            except WebSocketDisconnect:
                break
            except Exception as e:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Error processing message: {str(e)}"
                })
    
    async def _process_websocket_frame(self, websocket: WebSocket, session_id: str, data: dict):
        """Process frame data received via WebSocket"""
        try:
            # Decode frame data
            frame_bytes = base64.b64decode(data['frame'])
            frame = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR)
            
            # Extract landmarks
            landmarks = self.landmark_extractor.extract_landmarks(frame)
            
            # Send landmark data for visualization
            if landmarks:
                logger.info(f"Landmarks detected: hand={len(landmarks.hand_landmarks)}, pose={len(landmarks.pose_landmarks)}, face={len(landmarks.face_landmarks)}")
                landmark_data = {
                    "type": "landmarks_detected",
                    "landmarks": {
                        "hand_landmarks": [[p.x, p.y, p.z] for p in landmarks.hand_landmarks],
                        "pose_landmarks": [[p.x, p.y, p.z] for p in landmarks.pose_landmarks],
                        "confidence_scores": landmarks.confidence_scores
                    }
                }
                await websocket.send_json(landmark_data)
                
                # Process for translation
                if self.landmark_extractor.validate_landmarks(landmarks):
                    normalized_landmarks = self.landmark_extractor.normalize_coordinates(landmarks)
                    self.sequence_model.add_frame(normalized_landmarks)
                    
                    # Check for translation
                    prediction = self.sequence_model.predict_sequence()
                    if prediction:
                        logger.info(f"Prediction: '{prediction.predicted_text}' confidence={prediction.confidence_score:.3f}")
                        session = self.session_manager.get_session(session_id)
                        config = session['config']
                        
                        formatted_text = self.output_handler.format_translation(prediction)
                        
                        # Only speak when text changes to avoid TTS spam
                        audio_generated = False
                        if config.enable_audio and prediction.confidence_score >= config.confidence_threshold:
                            if not hasattr(self, '_last_spoken_text') or self._last_spoken_text != formatted_text:
                                audio_generated = self.output_handler.generate_speech(formatted_text)
                                self._last_spoken_text = formatted_text
                        
                        # Always send translation result so user sees output
                        translation_data = {
                            "type": "translation_result",
                            "text": formatted_text,
                            "confidence": prediction.confidence_score,
                            "sign_type": prediction.sign_type.value,
                            "audio_generated": audio_generated,
                            "processing_time": prediction.processing_time
                        }
                        await websocket.send_json(translation_data)
                        
                        # Only add to history when prediction changes
                        last = session['translation_history'][-1] if session['translation_history'] else None
                        if not last or last['text'] != formatted_text:
                            session['translation_history'].append({
                                'text': formatted_text,
                                'confidence': prediction.confidence_score,
                                'timestamp': prediction.processing_time
                            })
            else:
                # Send detection lost message
                await websocket.send_json({
                    "type": "detection_lost",
                    "message": "Landmark detection lost"
                })
                
        except Exception as e:
            await websocket.send_json({
                "type": "error",
                "message": f"Frame processing error: {str(e)}"
            })


def create_app(video_capture: VideoCaptureInterface,
               landmark_extractor: LandmarkExtractorInterface,
               sequence_model: SequenceModelInterface,
               output_handler: OutputInterface,
               offline_processor: Optional[OfflineProcessor] = None) -> FastAPI:
    """Factory function to create FastAPI app with dependencies"""
    api = ISLTranslatorAPI(
        video_capture, 
        landmark_extractor, 
        sequence_model, 
        output_handler,
        offline_processor
    )
    return api.app
