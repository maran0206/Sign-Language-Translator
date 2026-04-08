"""Offline processing capabilities and network connectivity management"""

import time
import threading
import queue
from typing import Optional, Callable, Dict, Any, List
from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime
import logging


class NetworkStatus(Enum):
    """Network connectivity status"""
    ONLINE = "online"
    OFFLINE = "offline"
    DEGRADED = "degraded"
    UNKNOWN = "unknown"


class OperationType(Enum):
    """Types of operations that may require network"""
    MODEL_UPDATE = "model_update"
    CLOUD_TTS = "cloud_tts"
    ANALYTICS = "analytics"
    TELEMETRY = "telemetry"


@dataclass
class QueuedOperation:
    """Represents a queued cloud-dependent operation"""
    operation_type: OperationType
    operation_func: Callable
    args: tuple = field(default_factory=tuple)
    kwargs: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    retry_count: int = 0
    max_retries: int = 3



class OfflineProcessor:
    """Manages offline processing and network connectivity monitoring"""
    
    def __init__(self, check_interval: float = 5.0):
        """
        Initialize offline processor
        
        Args:
            check_interval: Interval in seconds between network checks
        """
        self._network_status = NetworkStatus.UNKNOWN
        self._operation_queue: queue.Queue = queue.Queue()
        self._check_interval = check_interval
        self._monitoring_thread: Optional[threading.Thread] = None
        self._processing_thread: Optional[threading.Thread] = None
        self._running = False
        self._logger = logging.getLogger(__name__)
        self._status_callbacks: List[Callable[[NetworkStatus], None]] = []
        
    def start(self):
        """Start network monitoring and queue processing"""
        if self._running:
            return
            
        self._running = True
        
        # Start network monitoring thread
        self._monitoring_thread = threading.Thread(
            target=self._monitor_network,
            daemon=True
        )
        self._monitoring_thread.start()
        
        # Start queue processing thread
        self._processing_thread = threading.Thread(
            target=self._process_queue,
            daemon=True
        )
        self._processing_thread.start()
        
        self._logger.info("Offline processor started")
        
    def stop(self):
        """Stop network monitoring and queue processing"""
        self._running = False
        
        if self._monitoring_thread:
            self._monitoring_thread.join(timeout=2.0)
        if self._processing_thread:
            self._processing_thread.join(timeout=2.0)
            
        self._logger.info("Offline processor stopped")
        
    def get_network_status(self) -> NetworkStatus:
        """Get current network status"""
        return self._network_status
        
    def is_online(self) -> bool:
        """Check if network is available"""
        return self._network_status == NetworkStatus.ONLINE
        
    def queue_operation(
        self,
        operation_type: OperationType,
        operation_func: Callable,
        *args,
        **kwargs
    ) -> bool:
        """
        Queue a cloud-dependent operation for later execution
        
        Args:
            operation_type: Type of operation
            operation_func: Function to execute when online
            *args: Positional arguments for the function
            **kwargs: Keyword arguments for the function
            
        Returns:
            True if queued successfully, False otherwise
        """
        try:
            queued_op = QueuedOperation(
                operation_type=operation_type,
                operation_func=operation_func,
                args=args,
                kwargs=kwargs
            )
            self._operation_queue.put(queued_op)
            self._logger.info(
                f"Queued {operation_type.value} operation (queue size: {self._operation_queue.qsize()})"
            )
            return True
        except Exception as e:
            self._logger.error(f"Failed to queue operation: {e}")
            return False

            
    def execute_or_queue(
        self,
        operation_type: OperationType,
        operation_func: Callable,
        *args,
        **kwargs
    ) -> tuple[bool, Any]:
        """
        Execute operation immediately if online, otherwise queue it
        
        Args:
            operation_type: Type of operation
            operation_func: Function to execute
            *args: Positional arguments for the function
            **kwargs: Keyword arguments for the function
            
        Returns:
            Tuple of (success, result). If queued, result is None
        """
        if self.is_online():
            try:
                result = operation_func(*args, **kwargs)
                return True, result
            except Exception as e:
                self._logger.error(f"Operation failed: {e}")
                # Queue for retry
                self.queue_operation(operation_type, operation_func, *args, **kwargs)
                return False, None
        else:
            self.queue_operation(operation_type, operation_func, *args, **kwargs)
            return False, None
            
    def register_status_callback(self, callback: Callable[[NetworkStatus], None]):
        """Register a callback for network status changes"""
        self._status_callbacks.append(callback)
        
    def get_queue_size(self) -> int:
        """Get number of queued operations"""
        return self._operation_queue.qsize()
        
    def _monitor_network(self):
        """Monitor network connectivity in background thread"""
        while self._running:
            try:
                new_status = self._check_network_connectivity()
                
                if new_status != self._network_status:
                    old_status = self._network_status
                    self._network_status = new_status
                    self._logger.info(f"Network status changed: {old_status.value} -> {new_status.value}")
                    
                    # Notify callbacks
                    for callback in self._status_callbacks:
                        try:
                            callback(new_status)
                        except Exception as e:
                            self._logger.error(f"Status callback failed: {e}")
                            
            except Exception as e:
                self._logger.error(f"Network monitoring error: {e}")
                
            time.sleep(self._check_interval)

            
    def _check_network_connectivity(self) -> NetworkStatus:
        """
        Check network connectivity
        
        Returns:
            Current network status
        """
        try:
            import socket
            
            # Try to connect to a reliable host
            socket.create_connection(("8.8.8.8", 53), timeout=3)
            return NetworkStatus.ONLINE
        except OSError:
            return NetworkStatus.OFFLINE
        except Exception as e:
            self._logger.warning(f"Network check failed: {e}")
            return NetworkStatus.UNKNOWN
            
    def _process_queue(self):
        """Process queued operations when network is available"""
        while self._running:
            try:
                if self.is_online() and not self._operation_queue.empty():
                    # Get operation from queue
                    try:
                        queued_op = self._operation_queue.get(timeout=1.0)
                    except queue.Empty:
                        continue
                        
                    # Execute the operation
                    try:
                        self._logger.info(f"Executing queued {queued_op.operation_type.value} operation")
                        queued_op.operation_func(*queued_op.args, **queued_op.kwargs)
                        self._logger.info(f"Successfully executed {queued_op.operation_type.value}")
                    except Exception as e:
                        self._logger.error(f"Queued operation failed: {e}")
                        
                        # Retry if under max retries
                        queued_op.retry_count += 1
                        if queued_op.retry_count < queued_op.max_retries:
                            self._logger.info(
                                f"Requeuing operation (retry {queued_op.retry_count}/{queued_op.max_retries})"
                            )
                            self._operation_queue.put(queued_op)
                        else:
                            self._logger.error(
                                f"Operation failed after {queued_op.max_retries} retries, discarding"
                            )
                    finally:
                        self._operation_queue.task_done()
                else:
                    # Wait a bit before checking again
                    time.sleep(1.0)
                    
            except Exception as e:
                self._logger.error(f"Queue processing error: {e}")
                time.sleep(1.0)
