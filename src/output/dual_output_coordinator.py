"""Dual output coordinator for simultaneous text and audio generation"""

import logging
import threading
import time
from typing import Optional, Callable, Dict, Any
from src.models.data_models import TranslationResult
from .translation_output import TranslationOutputModule
from src.utils.offline_processor import OfflineProcessor, OperationType


class DualOutputCoordinator:
    """Coordinates simultaneous text display and audio output generation"""
    
    def __init__(self, 
                 translation_module: Optional[TranslationOutputModule] = None,
                 offline_processor: Optional[OfflineProcessor] = None):
        """Initialize dual output coordinator
        
        Args:
            translation_module: Translation output module to use
            offline_processor: Offline processor for network-dependent operations
        """
        self.translation_module = translation_module or TranslationOutputModule()
        self.offline_processor = offline_processor
        self.logger = logging.getLogger(__name__)
        self._lock = threading.Lock()
        
        # Callbacks for external systems (e.g., web interface)
        self.text_display_callback: Optional[Callable[[str], None]] = None
        self.success_feedback_callback: Optional[Callable[[bool, str], None]] = None
        
        # Statistics
        self.stats = {
            "total_translations": 0,
            "successful_text_outputs": 0,
            "successful_audio_outputs": 0,
            "failed_outputs": 0,
            "queued_cloud_operations": 0
        }
    
    def set_text_display_callback(self, callback: Callable[[str], None]) -> None:
        """Set callback for text display updates
        
        Args:
            callback: Function to call when text should be displayed
        """
        self.text_display_callback = callback
    
    def set_success_feedback_callback(self, callback: Callable[[bool, str], None]) -> None:
        """Set callback for success/failure feedback
        
        Args:
            callback: Function to call with success status and message
        """
        self.success_feedback_callback = callback
    
    def generate_dual_output(self, prediction: TranslationResult) -> Dict[str, bool]:
        """Generate both text and audio output simultaneously
        
        Args:
            prediction: Translation result to output
            
        Returns:
            Dict[str, bool]: Status of text and audio generation
        """
        with self._lock:
            self.stats["total_translations"] += 1
            
            # Format the translation text
            formatted_text = self.translation_module.format_translation(prediction)
            
            if not formatted_text:
                self.logger.warning("No text to output from prediction")
                return {"text": False, "audio": False}
            
            # Track results
            results = {"text": False, "audio": False}
            
            # Generate text output
            try:
                self._display_text(formatted_text)
                results["text"] = True
                self.stats["successful_text_outputs"] += 1
                self.logger.info(f"Text output successful: '{formatted_text}'")
            except Exception as e:
                self.logger.error(f"Text output failed: {e}")
                self.stats["failed_outputs"] += 1
            
            # Generate audio output (asynchronously to avoid blocking text)
            try:
                # Check if we should use cloud TTS or local TTS
                if self.offline_processor and not self.offline_processor.is_online():
                    # Queue cloud TTS for later if needed, use local TTS now
                    self.logger.info("Network offline, using local TTS only")
                    audio_success = self.translation_module.generate_speech_async(formatted_text)
                else:
                    # Online or no offline processor - use normal TTS
                    audio_success = self.translation_module.generate_speech_async(formatted_text)
                
                results["audio"] = audio_success
                
                if audio_success:
                    self.stats["successful_audio_outputs"] += 1
                    self.logger.info(f"Audio output started successfully: '{formatted_text}'")
                else:
                    self.logger.error(f"Audio output failed to start: '{formatted_text}'")
                    self.stats["failed_outputs"] += 1
                    
            except Exception as e:
                self.logger.error(f"Audio output exception: {e}")
                self.stats["failed_outputs"] += 1
            
            # Provide user feedback
            self._provide_feedback(results, formatted_text)
            
            return results
    
    def _display_text(self, text: str) -> None:
        """Display text using callback or fallback method
        
        Args:
            text: Text to display
        """
        # Use callback if available
        if self.text_display_callback:
            self.text_display_callback(text)
        else:
            # Fallback to translation module's display method
            self.translation_module.update_display(text)
    
    def _provide_feedback(self, results: Dict[str, bool], text: str) -> None:
        """Provide user feedback about translation success
        
        Args:
            results: Results of text and audio generation
            text: The translated text
        """
        # Determine overall success
        text_success = results.get("text", False)
        audio_success = results.get("audio", False)
        
        if text_success and audio_success:
            message = f"Translation successful: '{text}'"
            success = True
        elif text_success:
            message = f"Translation displayed (audio failed): '{text}'"
            success = True  # Text is primary output
        elif audio_success:
            message = f"Audio generated (display failed): '{text}'"
            success = False  # Text display is critical
        else:
            message = f"Translation failed: '{text}'"
            success = False
        
        # Use callback if available
        if self.success_feedback_callback:
            self.success_feedback_callback(success, message)
        else:
            # Log the feedback
            if success:
                self.logger.info(message)
            else:
                self.logger.error(message)
    
    def process_translation_sequence(self, predictions: list[TranslationResult]) -> Dict[str, Any]:
        """Process a sequence of translations with concatenation
        
        Args:
            predictions: List of translation results in temporal order
            
        Returns:
            Dict[str, Any]: Overall results and concatenated output
        """
        if not predictions:
            return {"success": False, "message": "No predictions to process"}
        
        # Add all translations to session
        for prediction in predictions:
            self.translation_module.add_translation(prediction)
        
        # Get concatenated text
        concatenated_text = self.translation_module.get_session_concatenation()
        
        if not concatenated_text:
            return {"success": False, "message": "No valid translations in sequence"}
        
        # Generate dual output for concatenated result
        results = {
            "text": False,
            "audio": False
        }
        
        try:
            # Display concatenated text
            self._display_text(concatenated_text)
            results["text"] = True
            
            # Generate speech for concatenated text
            audio_success = self.translation_module.generate_speech_async(concatenated_text)
            results["audio"] = audio_success
            
            # Provide feedback
            self._provide_feedback(results, concatenated_text)
            
            return {
                "success": results["text"] or results["audio"],
                "concatenated_text": concatenated_text,
                "individual_count": len(predictions),
                "text_success": results["text"],
                "audio_success": results["audio"]
            }
            
        except Exception as e:
            self.logger.error(f"Error processing translation sequence: {e}")
            return {"success": False, "error": str(e)}
    
    def validate_output_system(self) -> Dict[str, bool]:
        """Validate that both text and audio output systems are working
        
        Returns:
            Dict[str, bool]: Status of text and audio systems
        """
        validation_results = {
            "text_system": False,
            "audio_system": False,
            "overall": False
        }
        
        try:
            # Test text system
            test_text = "System validation test"
            self._display_text(test_text)
            validation_results["text_system"] = True
            self.logger.info("Text system validation passed")
            
        except Exception as e:
            self.logger.error(f"Text system validation failed: {e}")
        
        try:
            # Test audio system
            audio_available = self.translation_module.tts_engine.is_available()
            validation_results["audio_system"] = audio_available
            
            if audio_available:
                self.logger.info("Audio system validation passed")
            else:
                self.logger.warning("Audio system not available")
                
        except Exception as e:
            self.logger.error(f"Audio system validation failed: {e}")
        
        # Overall system is valid if at least text works (audio is secondary)
        validation_results["overall"] = validation_results["text_system"]
        
        return validation_results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get output coordination statistics
        
        Returns:
            Dict[str, Any]: Statistics about output operations
        """
        stats = self.stats.copy()
        
        # Calculate success rates
        total = stats["total_translations"]
        if total > 0:
            stats["text_success_rate"] = stats["successful_text_outputs"] / total
            stats["audio_success_rate"] = stats["successful_audio_outputs"] / total
            stats["dual_success_rate"] = min(stats["text_success_rate"], stats["audio_success_rate"])
        else:
            stats["text_success_rate"] = 0.0
            stats["audio_success_rate"] = 0.0
            stats["dual_success_rate"] = 0.0
        
        return stats
    
    def reset_statistics(self) -> None:
        """Reset all statistics counters"""
        self.stats = {
            "total_translations": 0,
            "successful_text_outputs": 0,
            "successful_audio_outputs": 0,
            "failed_outputs": 0,
            "queued_cloud_operations": 0
        }
        self.logger.info("Statistics reset")
    
    def send_analytics(self, event_data: Dict[str, Any]) -> bool:
        """Send analytics data, queuing if offline
        
        Args:
            event_data: Analytics event data to send
            
        Returns:
            bool: True if sent or queued successfully
        """
        if not self.offline_processor:
            # No offline processor, skip analytics
            return False
        
        def _send_analytics():
            """Internal function to send analytics"""
            try:
                # Placeholder for actual analytics sending
                self.logger.info(f"Sending analytics: {event_data}")
                # In real implementation, this would call an analytics API
                return True
            except Exception as e:
                self.logger.error(f"Failed to send analytics: {e}")
                return False
        
        # Execute or queue the analytics operation
        success, _ = self.offline_processor.execute_or_queue(
            OperationType.ANALYTICS,
            _send_analytics
        )
        
        if not success:
            self.stats["queued_cloud_operations"] += 1
        
        return True
    
    def cleanup(self) -> None:
        """Cleanup coordinator resources"""
        try:
            if hasattr(self.translation_module, 'tts_engine'):
                self.translation_module.tts_engine.cleanup()
            self.logger.info("Dual output coordinator cleaned up")
        except Exception as e:
            self.logger.error(f"Error during coordinator cleanup: {e}")