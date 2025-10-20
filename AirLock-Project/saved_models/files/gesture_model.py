import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

class AdvancedGestureModel:
    def __init__(self, input_shape, num_classes):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.models = {}
        self.ensemble_model = None
        
    def create_models(self):
        """Create multiple machine learning models for ensemble"""
        print("Creating ensemble models...")
        
        # Random Forest
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        # Support Vector Machine
        svm = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,
            random_state=42
        )
        
        # K-Nearest Neighbors
        knn = KNeighborsClassifier(
            n_neighbors=5,
            weights='distance',
            n_jobs=-1
        )
        
        self.models = {
            'random_forest': rf,
            'svm': svm,
            'knn': knn
        }
        
        # Create ensemble
        self.ensemble_model = VotingClassifier(
            estimators=[
                ('rf', rf),
                ('svm', svm),
                ('knn', knn)
            ],
            voting='soft',
            n_jobs=-1
        )
        
        print("Models created successfully!")
    
    def train_models(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """Train all models"""
        print("Training individual models...")
        
        # Train individual models
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            
            # Calculate training accuracy
            train_acc = model.score(X_train, y_train)
            val_acc = model.score(X_val, y_val)
            print(f"{name} - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        
        print("Training ensemble model...")
        # Train ensemble model
        self.ensemble_model.fit(X_train, y_train)
        ensemble_train_acc = self.ensemble_model.score(X_train, y_train)
        ensemble_val_acc = self.ensemble_model.score(X_val, y_val)
        print(f"Ensemble - Train Acc: {ensemble_train_acc:.4f}, Val Acc: {ensemble_val_acc:.4f}")
        
        return {
            'random_forest': self.models['random_forest'].score(X_val, y_val),
            'svm': self.models['svm'].score(X_val, y_val),
            'knn': self.models['knn'].score(X_val, y_val),
            'ensemble': ensemble_val_acc
        }
    
    def predict_ensemble(self, X):
        """Make prediction using ensemble voting"""
        if self.ensemble_model is None:
            raise ValueError("Model not trained yet. Call train_models() first.")
        return self.ensemble_model.predict_proba(X)
    
    def save_models(self, directory='saved_models'):
        """Save all trained models"""
        if not os.path.exists(directory):
            os.makedirs(directory)
        
        # Save individual models
        for name, model in self.models.items():
            joblib.dump(model, f'{directory}/{name}_model.pkl')
        
        # Save ensemble model
        joblib.dump(self.ensemble_model, f'{directory}/ensemble_model.pkl')
        
        # Save model info
        model_info = {
            'input_shape': self.input_shape,
            'num_classes': self.num_classes
        }
        with open(f'{directory}/model_info.pkl', 'wb') as f:
            pickle.dump(model_info, f)
        
        print("All models saved successfully!")
    
    def load_models(self, directory='saved_models'):
        """Load pre-trained models"""
        self.models = {}
        
        # Load individual models
        for name in ['random_forest', 'svm', 'knn']:
            model_path = f'{directory}/{name}_model.pkl'
            if os.path.exists(model_path):
                self.models[name] = joblib.load(model_path)
                print(f"Loaded {name} model")
            else:
                print(f"Warning: {model_path} not found")
        
        # Load ensemble model
        ensemble_path = f'{directory}/ensemble_model.pkl'
        if os.path.exists(ensemble_path):
            self.ensemble_model = joblib.load(ensemble_path)
            print("Loaded ensemble model")
        else:
            print("Warning: ensemble_model.pkl not found")
        
        # Load model info
        info_path = f'{directory}/model_info.pkl'
        if os.path.exists(info_path):
            with open(info_path, 'rb') as f:
                model_info = pickle.load(f)
                self.input_shape = model_info['input_shape']
                self.num_classes = model_info['num_classes']
        
        print("All models loaded successfully!")

def evaluate_model(model, X_test, y_test, class_names):
    """Comprehensive model evaluation"""
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    if model.ensemble_model is None:
        print("Error: Model not trained yet!")
        return 0.0
    
    # Predictions
    y_pred = model.ensemble_model.predict(X_test)
    y_true_classes = y_test
    
    # Convert numeric labels to gesture names for better readability
    gesture_names = {
        0: "fist",
        1: "open_palm", 
        2: "peace",
        3: "thumbs_up",
        4: "thumbs_down"
    }
    
    # Map class indices to names
    target_names = [gesture_names.get(i, f"gesture_{i}") for i in range(len(class_names))]
    
    # Classification report
    print("📊 Classification Report:")
    print(classification_report(y_true_classes, y_pred, target_names=target_names))
    
    # Confusion matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_true_classes, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names,
                yticklabels=target_names)
    plt.title('Confusion Matrix - Gesture Recognition')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Calculate accuracy
    accuracy = np.mean(y_pred == y_true_classes)
    print(f"🎯 Overall Test Accuracy: {accuracy:.4f}")
    
    # Per-class accuracy
    print("\n📈 Per-class Accuracy:")
    for i, class_name in enumerate(target_names):
        class_mask = y_true_classes == i
        if np.sum(class_mask) > 0:
            class_accuracy = np.mean(y_pred[class_mask] == y_true_classes[class_mask])
            print(f"  {class_name}: {class_accuracy:.4f}")
    
    return accuracy

def train_complete_model():
    """Complete training pipeline"""
    from data_preprocessing import GesturePreprocessor
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    preprocessor = GesturePreprocessor()
    result = preprocessor.prepare_data("gesture_data")
    
    if result[0] is None:
        print("❌ Data loading failed!")
        return None, None
    
    X_train, X_val, X_test, y_train, y_val, y_test, classes = result
    
    print(f"Dataset loaded: {len(X_train)} training samples")
    print(f"Number of classes: {len(classes)}")
    print(f"Feature shape: {X_train.shape[1]}")
    print(f"Classes: {classes}")
    
    # Create and train model
    print("Creating model...")
    model = AdvancedGestureModel(input_shape=X_train.shape[1], num_classes=len(classes))
    model.create_models()
    
    print("Training models...")
    accuracies = model.train_models(X_train, y_train, X_val, y_val)
    
    # Evaluate models
    print("Evaluating models...")
    accuracy = evaluate_model(model, X_test, y_test, classes)
    
    # Save models
    print("Saving models...")
    model.save_models()
    
    print(f"\n🎉 Training completed!")
    print(f"Final ensemble test accuracy: {accuracy:.4f}")
    print(f"Validation accuracies: {accuracies}")
    
    # Show performance summary
    print("\n" + "="*50)
    print("🏆 PERFORMANCE SUMMARY")
    print("="*50)
    print(f"Training Samples: {len(X_train)}")
    print(f"Validation Samples: {len(X_val)}")
    print(f"Test Samples: {len(X_test)}")
    print(f"Number of Gestures: {len(classes)}")
    print(f"Final Test Accuracy: {accuracy:.4f}")
    
    if accuracy >= 0.85:
        print("✅ Excellent! Model is ready for use.")
    elif accuracy >= 0.70:
        print("⚠️  Good! Model should work but consider collecting more data.")
    else:
        print("❌ Poor accuracy. Please collect more balanced data.")
    
    return model, preprocessor

if __name__ == "__main__":
    print("🚀 Starting Gesture Recognition Model Training...")
    model, preprocessor = train_complete_model()
    
    if model is not None:
        print("\n✅ Training completed successfully!")
        print("You can now run: python modules/gesture_recognizer.py")
    else:
        print("\n❌ Training failed. Please check your data.")