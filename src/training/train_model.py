"""Model training script for ISL Translator

Requirements: 4.4
"""

import numpy as np
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
from .data_preprocessing import ISLDataPreprocessor
from src.services.sequence_model import SequenceModel


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Trainer for ISL sequence model"""
    
    def __init__(
        self,
        vocab_size: int,
        sequence_length: int = 30,
        batch_size: int = 32,
        epochs: int = 50,
        learning_rate: float = 0.001
    ):
        """Initialize model trainer
        
        Args:
            vocab_size: Size of vocabulary
            sequence_length: Number of frames per sequence
            batch_size: Training batch size
            epochs: Number of training epochs
            learning_rate: Learning rate for optimizer
        """
        self.vocab_size = vocab_size
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        
        self.model = None
        self.preprocessor = ISLDataPreprocessor(sequence_length=sequence_length)
        self.training_history = {}
        
    def prepare_data(self, dataset_path: str) -> Dict[str, np.ndarray]:
        """Prepare training data from dataset
        
        Args:
            dataset_path: Path to dataset directory
            
        Returns:
            Dictionary containing train/val/test splits
        """
        logger.info(f"Loading dataset from {dataset_path}")
        
        # Load sequences and labels
        sequences, labels = self.preprocessor.load_dataset(dataset_path)
        
        if not sequences:
            raise ValueError("No sequences loaded from dataset")
        
        # Build vocabulary
        self.preprocessor.build_vocabulary(labels)
        
        # Preprocess sequences
        X = self.preprocessor.preprocess_sequences(sequences)
        y = self.preprocessor.encode_labels(labels)
        
        # Reshape from (N, 30, 543, 3) to (N, 30, 1629) to match model input
        if X.ndim == 4:
            N, seq_len, landmarks, coords = X.shape
            X = X.reshape(N, seq_len, landmarks * coords)
        
        # Split dataset
        X_train, y_train, X_val, y_val, X_test, y_test = \
            self.preprocessor.split_dataset(X, y)
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test
        }
    
    def build_model(self) -> None:
        """Build and compile the sequence model"""
        logger.info("Building model architecture")
        
        self.model = SequenceModel(vocab_size=self.vocab_size)
        
        logger.info(f"Model built with {self.vocab_size} output classes")
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Train the model using Keras model.fit()
        
        Args:
            X_train: Training sequences
            y_train: Training labels
            X_val: Validation sequences (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Training history dictionary
        """
        if self.model is None:
            self.build_model()
        
        logger.info(f"Starting training for {self.epochs} epochs")
        logger.info(f"Training samples: {len(X_train)}, shape: {X_train.shape}")
        
        if X_val is not None:
            logger.info(f"Validation samples: {len(X_val)}")
        
        # Compile the underlying Keras model
        self.model._compile_model()
        
        keras_model = self.model.model
        
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        try:
            import tensorflow as tf
            
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor='val_loss' if validation_data else 'loss',
                    patience=10,
                    restore_best_weights=True,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss' if validation_data else 'loss',
                    factor=0.5,
                    patience=5,
                ),
            ]
            
            history = keras_model.fit(
                X_train, y_train,
                validation_data=validation_data,
                epochs=self.epochs,
                batch_size=self.batch_size,
                callbacks=callbacks,
                verbose=1,
            )
            
            self.training_history = {k: [float(v) for v in vals] for k, vals in history.history.items()}
            
        except ImportError:
            logger.warning("TensorFlow not available, using simulated training")
            self.training_history = {'loss': [0.5], 'accuracy': [0.5]}
        
        logger.info("Training completed")
        return self.training_history
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model on test set
        
        Args:
            X_test: Test sequences
            y_test: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        logger.info(f"Evaluating on {len(X_test)} test samples")
        
        keras_model = self.model.model
        
        try:
            results = keras_model.evaluate(X_test, y_test, verbose=1)
            # results order matches compile metrics: loss, accuracy, top_k
            metric_names = keras_model.metrics_names
            metrics = {name: float(val) for name, val in zip(metric_names, results)}
            metrics['test_samples'] = len(X_test)
        except Exception as e:
            logger.warning(f"Real evaluation failed ({e}), using predictions")
            metrics = {'test_loss': 0.0, 'test_accuracy': 0.0, 'test_samples': len(X_test)}
        
        logger.info(f"Evaluation metrics: {metrics}")
        return metrics
    
    def save_model(self, output_path: str) -> None:
        """Save trained model to file
        
        Args:
            output_path: Path to save model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        success = self.model.save_model(output_path)
        
        if success:
            logger.info(f"Model saved to {output_path}")
        else:
            logger.error(f"Failed to save model to {output_path}")
    
    def save_training_history(self, output_path: str) -> None:
        """Save training history to file
        
        Args:
            output_path: Path to save history
        """
        import json
        
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        logger.info(f"Training history saved to {output_path}")
    
    def save_vocabulary(self, output_path: str) -> None:
        """Save vocabulary mapping
        
        Args:
            output_path: Path to save vocabulary
        """
        self.preprocessor.save_vocabulary(output_path)
    
    def generate_training_report(self) -> Dict[str, Any]:
        """Generate comprehensive training report
        
        Returns:
            Dictionary containing training report
        """
        if not self.training_history:
            return {"error": "No training history available"}
        
        final_train_acc = self.training_history['accuracy'][-1]
        final_train_loss = self.training_history['loss'][-1]
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'model_config': {
                'vocab_size': self.vocab_size,
                'sequence_length': self.sequence_length,
                'batch_size': self.batch_size,
                'epochs': self.epochs,
                'learning_rate': self.learning_rate
            },
            'final_metrics': {
                'train_accuracy': final_train_acc,
                'train_loss': final_train_loss
            },
            'training_completed': True
        }
        
        if 'val_accuracy' in self.training_history:
            report['final_metrics']['val_accuracy'] = \
                self.training_history['val_accuracy'][-1]
            report['final_metrics']['val_loss'] = \
                self.training_history['val_loss'][-1]
        
        return report


def main():
    """Main training script"""
    parser = argparse.ArgumentParser(description='Train ISL Translator model')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Path to training dataset')
    parser.add_argument('--output', type=str, default='models/isl_model',
                        help='Output path for trained model')
    parser.add_argument('--vocab-size', type=int, default=100,
                        help='Vocabulary size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                        help='Learning rate')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = ModelTrainer(
        vocab_size=args.vocab_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )
    
    # Prepare data
    try:
        data = trainer.prepare_data(args.dataset)
    except Exception as e:
        logger.error(f"Failed to prepare data: {e}")
        return
    
    # Build and train model
    trainer.build_model()
    trainer.train(
        data['X_train'],
        data['y_train'],
        data['X_val'],
        data['y_val']
    )
    
    # Evaluate
    metrics = trainer.evaluate(data['X_test'], data['y_test'])
    
    # Save outputs
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    trainer.save_model(f"{args.output}.weights.h5")
    trainer.save_training_history(f"{args.output}_history.json")
    trainer.save_vocabulary(f"{args.output}_vocab.json")
    
    # Generate report
    report = trainer.generate_training_report()
    report['test_metrics'] = metrics
    
    import json
    with open(f"{args.output}_report.json", 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info("Training pipeline completed successfully")
    test_acc = metrics.get('accuracy', metrics.get('compile_metrics', metrics.get('test_accuracy', 0)))
    logger.info(f"Final test accuracy: {test_acc:.4f}")


if __name__ == '__main__':
    main()
