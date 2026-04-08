"""Comprehensive error handling module for ISL Translator"""

import logging
import traceback
import sys
from typing import Optional, Dict, Any, Callable
from enum import Enum
from datetime import datetime


class ErrorSeverity(Enum):
    """Error severity levels"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class ErrorCategory(Enum):
    """Error categories for classification"""
    CAMERA_ACCESS = "camera_access"
    LANDMARK_EXTRACTION = "landmark_extraction"
    MODEL_PREDICTION = "model_prediction"
    AUDIO_OUTPUT = "audio_output"
    NETWORK = "network"
    SYSTEM = "system"
    VALIDATION = "validation"


class ISLError(Exception):
    """Base exception class for ISL Translator errors"""
    
    def __init__(self, 
                 message: str, 
                 category: ErrorCategory,
                 severity: ErrorSeverity = ErrorSeverity.ERROR,
                 technical_details: Optional[str] = None,
                 user_message: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.category = category
        self.severity = severity
        self.technical_details = technical_details or message
        self.user_message = user_message or self._generate_user_message()
        self.timestamp = datetime.now()
    
    def _generate_user_message(self) -> str:
        """Generate user-friendly error message"""
        return f"An error occurred: {self.message}"


class CameraAccessError(ISLError):
    """Error related to camera access"""
    
    def __init__(self, message: str, technical_details: Optional[str] = None):
        user_message = (
            "Unable to access camera. Please check:\n"
            "• Camera is connected and not in use by another application\n"
            "• Browser/application has camera permissions\n"
            "• Camera drivers are installed correctly"
        )
        super().__init__(
            message=message,
            category=ErrorCategory.CAMERA_ACCESS,
            severity=ErrorSeverity.CRITICAL,
            technical_details=technical_details,
            user_message=user_message
        )


class LandmarkExtractionError(ISLError):
    """Error related to landmark extraction"""
    
    def __init__(self, message: str, technical_details: Optional[str] = None):
        user_message = (
            "Unable to detect sign language gestures. Please ensure:\n"
            "• You are clearly visible in the camera frame\n"
            "• Lighting conditions are adequate\n"
            "• Your hands and face are not occluded"
        )
        super().__init__(
            message=message,
            category=ErrorCategory.LANDMARK_EXTRACTION,
            severity=ErrorSeverity.WARNING,
            technical_details=technical_details,
            user_message=user_message
        )


class ModelPredictionError(ISLError):
    """Error related to model prediction"""
    
    def __init__(self, message: str, technical_details: Optional[str] = None):
        user_message = (
            "Translation model encountered an error. "
            "The system will continue attempting to process your signs."
        )
        super().__init__(
            message=message,
            category=ErrorCategory.MODEL_PREDICTION,
            severity=ErrorSeverity.ERROR,
            technical_details=technical_details,
            user_message=user_message
        )


class AudioOutputError(ISLError):
    """Error related to audio output"""
    
    def __init__(self, message: str, technical_details: Optional[str] = None):
        user_message = (
            "Audio output is unavailable. Text translation will continue to work. "
            "Please check your audio settings and speakers."
        )
        super().__init__(
            message=message,
            category=ErrorCategory.AUDIO_OUTPUT,
            severity=ErrorSeverity.WARNING,
            technical_details=technical_details,
            user_message=user_message
        )


class NetworkError(ISLError):
    """Error related to network connectivity"""
    
    def __init__(self, message: str, technical_details: Optional[str] = None):
        user_message = (
            "Network connection issue detected. "
            "Local processing will continue, but some features may be unavailable."
        )
        super().__init__(
            message=message,
            category=ErrorCategory.NETWORK,
            severity=ErrorSeverity.WARNING,
            technical_details=technical_details,
            user_message=user_message
        )


class ErrorHandler:
    """Centralized error handling and logging system"""
    
    def __init__(self, log_file: Optional[str] = None):
        """Initialize error handler
        
        Args:
            log_file: Path to log file (optional)
        """
        self.logger = self._setup_logger(log_file)
        self.error_callbacks: Dict[ErrorCategory, list[Callable]] = {}
        self.error_history: list[Dict[str, Any]] = []
        self.max_history_size = 100
        
        # Statistics
        self.error_counts = {category: 0 for category in ErrorCategory}
        self.severity_counts = {severity: 0 for severity in ErrorSeverity}
    
    def _setup_logger(self, log_file: Optional[str]) -> logging.Logger:
        """Setup logging configuration
        
        Args:
            log_file: Path to log file
            
        Returns:
            logging.Logger: Configured logger
        """
        logger = logging.getLogger("ISLTranslator")
        logger.setLevel(logging.DEBUG)
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(console_format)
        logger.addHandler(console_handler)
        
        # File handler (if log file specified)
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.DEBUG)
            file_format = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
            )
            file_handler.setFormatter(file_format)
            logger.addHandler(file_handler)
        
        return logger
    
    def handle_error(self, error: Exception, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Handle an error with logging and user messaging
        
        Args:
            error: Exception to handle
            context: Additional context information
            
        Returns:
            Dict[str, Any]: Error information for display/processing
        """
        # Convert to ISLError if not already
        if isinstance(error, ISLError):
            isl_error = error
        else:
            isl_error = ISLError(
                message=str(error),
                category=ErrorCategory.SYSTEM,
                severity=ErrorSeverity.ERROR,
                technical_details=traceback.format_exc()
            )
        
        # Log error with appropriate level
        self._log_error(isl_error, context)
        
        # Update statistics
        self.error_counts[isl_error.category] += 1
        self.severity_counts[isl_error.severity] += 1
        
        # Add to history
        error_record = {
            "timestamp": isl_error.timestamp.isoformat(),
            "category": isl_error.category.value,
            "severity": isl_error.severity.value,
            "message": isl_error.message,
            "user_message": isl_error.user_message,
            "technical_details": isl_error.technical_details,
            "context": context or {}
        }
        self._add_to_history(error_record)
        
        # Trigger callbacks
        self._trigger_callbacks(isl_error)
        
        return {
            "success": False,
            "error": {
                "category": isl_error.category.value,
                "severity": isl_error.severity.value,
                "user_message": isl_error.user_message,
                "timestamp": isl_error.timestamp.isoformat()
            }
        }
    
    def _log_error(self, error: ISLError, context: Optional[Dict[str, Any]]):
        """Log error with appropriate level
        
        Args:
            error: ISL error to log
            context: Additional context
        """
        log_message = f"[{error.category.value}] {error.message}"
        if context:
            log_message += f" | Context: {context}"
        
        if error.severity == ErrorSeverity.CRITICAL:
            self.logger.critical(log_message)
            self.logger.critical(f"Technical details: {error.technical_details}")
        elif error.severity == ErrorSeverity.ERROR:
            self.logger.error(log_message)
            self.logger.debug(f"Technical details: {error.technical_details}")
        elif error.severity == ErrorSeverity.WARNING:
            self.logger.warning(log_message)
            self.logger.debug(f"Technical details: {error.technical_details}")
        else:
            self.logger.info(log_message)
    
    def _add_to_history(self, error_record: Dict[str, Any]):
        """Add error to history with size limit
        
        Args:
            error_record: Error record to add
        """
        self.error_history.append(error_record)
        
        # Maintain max history size
        if len(self.error_history) > self.max_history_size:
            self.error_history = self.error_history[-self.max_history_size:]
    
    def register_callback(self, category: ErrorCategory, callback: Callable[[ISLError], None]):
        """Register callback for specific error category
        
        Args:
            category: Error category to listen for
            callback: Function to call when error occurs
        """
        if category not in self.error_callbacks:
            self.error_callbacks[category] = []
        self.error_callbacks[category].append(callback)
    
    def _trigger_callbacks(self, error: ISLError):
        """Trigger registered callbacks for error category
        
        Args:
            error: Error that occurred
        """
        callbacks = self.error_callbacks.get(error.category, [])
        for callback in callbacks:
            try:
                callback(error)
            except Exception as e:
                self.logger.error(f"Error in callback: {e}")
    
    def get_error_history(self, category: Optional[ErrorCategory] = None, 
                         limit: int = 10) -> list[Dict[str, Any]]:
        """Get recent error history
        
        Args:
            category: Filter by category (optional)
            limit: Maximum number of errors to return
            
        Returns:
            list[Dict[str, Any]]: Recent errors
        """
        history = self.error_history
        
        if category:
            history = [e for e in history if e["category"] == category.value]
        
        return history[-limit:]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get error statistics
        
        Returns:
            Dict[str, Any]: Error statistics
        """
        return {
            "total_errors": sum(self.error_counts.values()),
            "by_category": {cat.value: count for cat, count in self.error_counts.items()},
            "by_severity": {sev.value: count for sev, count in self.severity_counts.items()},
            "history_size": len(self.error_history)
        }
    
    def clear_history(self):
        """Clear error history"""
        self.error_history.clear()
        self.logger.info("Error history cleared")
    
    def reset_statistics(self):
        """Reset error statistics"""
        self.error_counts = {category: 0 for category in ErrorCategory}
        self.severity_counts = {severity: 0 for severity in ErrorSeverity}
        self.logger.info("Error statistics reset")


# Global error handler instance
_global_error_handler: Optional[ErrorHandler] = None


def get_error_handler(log_file: Optional[str] = None) -> ErrorHandler:
    """Get or create global error handler instance
    
    Args:
        log_file: Path to log file (only used on first call)
        
    Returns:
        ErrorHandler: Global error handler
    """
    global _global_error_handler
    if _global_error_handler is None:
        _global_error_handler = ErrorHandler(log_file)
    return _global_error_handler


def handle_error(error: Exception, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Convenience function to handle errors using global handler
    
    Args:
        error: Exception to handle
        context: Additional context
        
    Returns:
        Dict[str, Any]: Error information
    """
    handler = get_error_handler()
    return handler.handle_error(error, context)
