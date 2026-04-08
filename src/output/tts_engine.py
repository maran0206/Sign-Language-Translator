"""Text-to-Speech engine for ISL Translator"""

import pyttsx3
import threading
import logging
from typing import Optional, Dict, Any
import time


class TTSEngine:
    """Text-to-Speech engine using pyttsx3"""
    
    def __init__(self):
        """Initialize TTS engine with error handling"""
        self.engine: Optional[pyttsx3.Engine] = None
        self.is_initialized = False
        self.is_speaking = False
        self.logger = logging.getLogger(__name__)
        self._lock = threading.Lock()
        
        # Initialize engine
        self._initialize_engine()
    
    def _initialize_engine(self) -> bool:
        """Initialize pyttsx3 engine with error handling
        
        Returns:
            bool: True if initialization successful, False otherwise
        """
        try:
            self.engine = pyttsx3.init()
            
            # Configure engine properties
            self._configure_engine()
            
            self.is_initialized = True
            self.logger.info("TTS engine initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize TTS engine: {e}")
            self.is_initialized = False
            return False
    
    def _configure_engine(self) -> None:
        """Configure TTS engine properties"""
        if not self.engine:
            return
        
        try:
            # Set speech rate (words per minute)
            self.engine.setProperty('rate', 180)  # Slightly slower for clarity
            
            # Set volume (0.0 to 1.0)
            self.engine.setProperty('volume', 0.9)
            
            # Try to set a clear voice
            voices = self.engine.getProperty('voices')
            if voices:
                # Prefer female voice if available, otherwise use first available
                for voice in voices:
                    if 'female' in voice.name.lower() or 'woman' in voice.name.lower():
                        self.engine.setProperty('voice', voice.id)
                        break
                else:
                    # Use first available voice
                    self.engine.setProperty('voice', voices[0].id)
            
            self.logger.info("TTS engine configured successfully")
            
        except Exception as e:
            self.logger.warning(f"Failed to configure TTS engine: {e}")
    
    def generate_speech(self, text: str) -> bool:
        """Convert text to speech audio with error handling
        
        Args:
            text: Text to convert to speech
            
        Returns:
            bool: True if speech generation successful, False otherwise
        """
        if not text or not text.strip():
            self.logger.warning("Empty text provided for TTS")
            return False
        
        if not self.is_initialized:
            self.logger.error("TTS engine not initialized")
            return False
        
        with self._lock:
            try:
                # Stop any current speech
                if self.is_speaking:
                    self.engine.stop()
                
                self.is_speaking = True
                
                # Generate speech
                self.engine.say(text)
                self.engine.runAndWait()
                
                self.is_speaking = False
                self.logger.info(f"Successfully generated speech for: '{text}'")
                return True
                
            except Exception as e:
                self.logger.error(f"Failed to generate speech for '{text}': {e}")
                self.is_speaking = False
                return False
    
    def generate_speech_async(self, text: str) -> bool:
        """Generate speech asynchronously without blocking
        
        Args:
            text: Text to convert to speech
            
        Returns:
            bool: True if speech generation started successfully, False otherwise
        """
        if not text or not text.strip():
            return False
        
        if not self.is_initialized:
            return False
        
        try:
            # Start speech generation in separate thread
            speech_thread = threading.Thread(
                target=self.generate_speech,
                args=(text,),
                daemon=True
            )
            speech_thread.start()
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start async speech generation: {e}")
            return False
    
    def stop_speech(self) -> None:
        """Stop current speech output"""
        if self.engine and self.is_speaking:
            try:
                self.engine.stop()
                self.is_speaking = False
                self.logger.info("Speech stopped")
            except Exception as e:
                self.logger.error(f"Failed to stop speech: {e}")
    
    def is_available(self) -> bool:
        """Check if TTS engine is available and initialized
        
        Returns:
            bool: True if TTS is available, False otherwise
        """
        return self.is_initialized and self.engine is not None
    
    def get_engine_info(self) -> Dict[str, Any]:
        """Get information about the TTS engine
        
        Returns:
            Dict[str, Any]: Engine information including voices and properties
        """
        if not self.is_initialized or not self.engine:
            return {"available": False}
        
        try:
            voices = self.engine.getProperty('voices')
            voice_info = []
            if voices:
                for voice in voices:
                    voice_info.append({
                        "id": voice.id,
                        "name": voice.name,
                        "languages": getattr(voice, 'languages', [])
                    })
            
            return {
                "available": True,
                "rate": self.engine.getProperty('rate'),
                "volume": self.engine.getProperty('volume'),
                "current_voice": self.engine.getProperty('voice'),
                "available_voices": voice_info
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get engine info: {e}")
            return {"available": False, "error": str(e)}
    
    def cleanup(self) -> None:
        """Cleanup TTS engine resources"""
        if self.engine:
            try:
                self.stop_speech()
                # Note: pyttsx3 doesn't have explicit cleanup method
                self.engine = None
                self.is_initialized = False
                self.logger.info("TTS engine cleaned up")
            except Exception as e:
                self.logger.error(f"Error during TTS cleanup: {e}")


# Global TTS engine instance
_tts_engine: Optional[TTSEngine] = None


def get_tts_engine() -> TTSEngine:
    """Get global TTS engine instance (singleton pattern)
    
    Returns:
        TTSEngine: Global TTS engine instance
    """
    global _tts_engine
    if _tts_engine is None:
        _tts_engine = TTSEngine()
    return _tts_engine