"""Translation output module for formatting and displaying ISL translations"""

from typing import List, Optional
import logging
from src.interfaces import OutputInterface
from src.models.data_models import TranslationResult
from .tts_engine import get_tts_engine


class TranslationOutputModule(OutputInterface):
    """Module for formatting translation output and managing translation history"""
    
    def __init__(self):
        """Initialize translation output module"""
        self.translation_history: List[str] = []
        self.current_session_translations: List[TranslationResult] = []
        self.logger = logging.getLogger(__name__)
        self.tts_engine = get_tts_engine()
    
    def format_translation(self, prediction: TranslationResult) -> str:
        """Format prediction into readable text with confidence-based uncertainty indication
        
        Args:
            prediction: Model prediction result
            
        Returns:
            str: Formatted translation text with uncertainty indication if needed
        """
        if prediction is None:
            return ""
        
        # Use the built-in uncertainty formatting from TranslationResult
        formatted_text = prediction.format_with_uncertainty()
        
        # Log the translation for debugging
        self.logger.info(f"Formatted translation: '{formatted_text}' (confidence: {prediction.confidence_score:.2f})")
        
        return formatted_text
    
    def concatenate_translations(self, translations: List[TranslationResult]) -> str:
        """Concatenate multiple translations into coherent sentences
        
        Args:
            translations: List of translation results in temporal order
            
        Returns:
            str: Concatenated translation text preserving temporal order
        """
        if not translations:
            return ""
        
        # Format each translation and join with spaces
        formatted_translations = []
        for translation in translations:
            formatted_text = self.format_translation(translation)
            if formatted_text:  # Only add non-empty translations
                formatted_translations.append(formatted_text)
        
        # Join translations with spaces to form sentences
        concatenated = " ".join(formatted_translations)
        
        self.logger.info(f"Concatenated {len(translations)} translations: '{concatenated}'")
        
        return concatenated
    
    def add_translation(self, prediction: TranslationResult) -> str:
        """Add a new translation to the session and return formatted text
        
        Args:
            prediction: New translation result
            
        Returns:
            str: Formatted translation text
        """
        # Add to current session
        self.current_session_translations.append(prediction)
        
        # Format the translation
        formatted_text = self.format_translation(prediction)
        
        # Add to history if not empty
        if formatted_text:
            self.translation_history.append(formatted_text)
        
        return formatted_text
    
    def get_session_concatenation(self) -> str:
        """Get concatenated text for current session
        
        Returns:
            str: All translations from current session concatenated
        """
        return self.concatenate_translations(self.current_session_translations)
    
    def clear_session(self) -> None:
        """Clear current session translations"""
        self.current_session_translations.clear()
        self.logger.info("Cleared current translation session")
    
    def get_translation_history(self) -> List[str]:
        """Get complete translation history
        
        Returns:
            List[str]: All formatted translations from history
        """
        return self.translation_history.copy()
    
    def generate_speech(self, text: str) -> bool:
        """Convert text to speech audio with error handling
        
        Args:
            text: Text to convert to speech
            
        Returns:
            bool: True if speech generation successful, False otherwise
        """
        if not text or not text.strip():
            self.logger.warning("Empty text provided for speech generation")
            return False
        
        try:
            # Use TTS engine to generate speech
            success = self.tts_engine.generate_speech(text)
            
            if success:
                self.logger.info(f"Successfully generated speech for: '{text}'")
            else:
                self.logger.error(f"Failed to generate speech for: '{text}'")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Exception during speech generation: {e}")
            return False
    
    def generate_speech_async(self, text: str) -> bool:
        """Generate speech asynchronously without blocking display updates
        
        Args:
            text: Text to convert to speech
            
        Returns:
            bool: True if speech generation started successfully, False otherwise
        """
        if not text or not text.strip():
            return False
        
        try:
            return self.tts_engine.generate_speech_async(text)
        except Exception as e:
            self.logger.error(f"Exception during async speech generation: {e}")
            return False
    
    def update_display(self, text: str) -> None:
        """Update the display with new translation text (placeholder implementation)
        
        Args:
            text: Translation text to display
        """
        # This is a placeholder - actual display update will be handled by web interface
        self.logger.info(f"Display update: '{text}'")
        print(f"Translation: {text}")  # Simple console output for now