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

class BandGestureModel:
    def __init__(self, input_shape, num_classes):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.models = {}
        self.ensemble_model = None
        
    def create_band_models(self):
        """Create models optimized for band gesture recognition"""
        print("🎸 Creating band gesture models...")
        
        # Random Forest - good for gesture classification
        rf = RandomForestClassifier(
            n_estimators=300,  # More trees for complex gestures
            max_depth=25,
            min_samples_split=3,  # More sensitive to small variations
            min_samples_leaf=1,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'  # Handle class imbalance
        )
        
        # Support Vector Machine - good for clear decision boundaries
        svm = SVC(
            kernel='rbf',
            C=2.0,  # Higher complexity for detailed gestures
            gamma='scale',
            probability=True,
            random_state=42,
            class_weight='balanced'
        )
        
        # K-Nearest Neighbors - good for similar gesture patterns
        knn = KNeighborsClassifier(
            n_neighbors=7,  # More neighbors for stability
            weights='distance',
            metric='manhattan',  # Good for gesture data
            n_jobs=-1
        )
        
        # Gradient Boosting as additional model
        from sklearn.ensemble import GradientBoostingClassifier
        gb = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=10,
            random_state=42
        )
        
        self.models = {
            'random_forest': rf,
            'svm': svm,
            'knn': knn,
            'gradient_boosting': gb
        }
        
        # Create ensemble with weighted voting
        self.ensemble_model = VotingClassifier(
            estimators=[
                ('rf', rf),
                ('svm', svm),
                ('knn', knn),
                ('gb', gb)
            ],
            voting='soft',
            weights=[2, 1.5, 1, 1.5],  # Weight based on expected performance
            n_jobs=-1
        )
        
        print("✅ Band gesture models created successfully!")
    
    def train_band_models(self, X_train, y_train, X_val, y_val):
        """Train band gesture models with detailed monitoring"""
        print("🎵 Training band gesture models...")
        
        train_accuracies = {}
        val_accuracies = {}
        
        # Train individual models
        for name, model in self.models.items():
            print(f"\n🔥 Training {name}...")
            model.fit(X_train, y_train)
            
            # Calculate accuracies - FIXED: Use correct validation labels
            train_acc = model.score(X_train, y_train)
            val_acc = model.score(X_val, y_val)  # Fixed: use y_val instead of y_train
            
            train_accuracies[name] = train_acc
            val_accuracies[name] = val_acc
            
            print(f"   {name} - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        
        print(f"\n🎯 Training ensemble model...")
        self.ensemble_model.fit(X_train, y_train)
        ensemble_train_acc = self.ensemble_model.score(X_train, y_train)
        ensemble_val_acc = self.ensemble_model.score(X_val, y_val)  # Fixed: use y_val
        
        train_accuracies['ensemble'] = ensemble_train_acc
        val_accuracies['ensemble'] = ensemble_val_acc
        
        print(f"   Ensemble - Train Acc: {ensemble_train_acc:.4f}, Val Acc: {ensemble_val_acc:.4f}")
        
        # Print training summary
        print("\n" + "="*50)
        print("🏆 TRAINING SUMMARY")
        print("="*50)
        for name in train_accuracies:
            print(f"  {name:20}: Train {train_accuracies[name]:.4f} | Val {val_accuracies[name]:.4f}")
        
        return val_accuracies
    
    def predict_band_gesture(self, X):
        """Predict band gesture using ensemble"""
        if self.ensemble_model is None:
            raise ValueError("Model not trained yet. Call train_band_models() first.")
        return self.ensemble_model.predict_proba(X)
    
    def evaluate_band_model(self, X_test, y_test, class_names):
        """Comprehensive evaluation for band gestures"""
        if self.ensemble_model is None:
            print("❌ Model not trained yet!")
            return 0.0
        
        # Predictions
        y_pred = self.ensemble_model.predict(X_test)
        y_pred_proba = self.ensemble_model.predict_proba(X_test)
        
        # Gesture names mapping
        gesture_names = {
            0: "fist", 1: "open_palm", 2: "peace", 3: "thumbs_up", 4: "thumbs_down",
            5: "ok_sign", 6: "rock", 7: "call_me", 8: "fist_fist", 9: "fist_palm",
            10: "palm_fist", 11: "peace_peace", 12: "fist_peace", 13: "peace_fist",
            14: "thumbs_fist", 15: "fist_thumbs"
        }
        
        # Map class indices to names
        target_names = [gesture_names.get(i, f"gesture_{i}") for i in range(len(class_names))]
        
        # Classification report
        print("\n" + "="*60)
        print("📊 BAND GESTURE CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(y_test, y_pred, target_names=target_names, digits=4))
        
        # Confusion matrix
        self.plot_band_confusion_matrix(y_test, y_pred, target_names)
        
        # Calculate overall accuracy
        accuracy = np.mean(y_pred == y_test)
        print(f"🎯 Overall Test Accuracy: {accuracy:.4f}")
        
        # Per-class accuracy
        print("\n📈 PER-CLASS ACCURACY:")
        for i, class_name in enumerate(target_names):
            class_mask = y_test == i
            if np.sum(class_mask) > 0:
                class_accuracy = np.mean(y_pred[class_mask] == y_test[class_mask])
                samples_count = np.sum(class_mask)
                print(f"  {class_name:15}: {class_accuracy:.4f} ({samples_count} samples)")
        
        # Confidence analysis
        print(f"\n🎭 CONFIDENCE ANALYSIS:")
        max_probs = np.max(y_pred_proba, axis=1)
        print(f"  Average confidence: {np.mean(max_probs):.4f}")
        print(f"  High confidence (>0.9): {np.mean(max_probs > 0.9):.2%}")
        print(f"  Low confidence (<0.7): {np.mean(max_probs < 0.7):.2%}")
        
        return accuracy
    
    def plot_band_confusion_matrix(self, y_true, y_pred, target_names):
        """Plot confusion matrix for band gestures"""
        plt.figure(figsize=(14, 12))
        cm = confusion_matrix(y_true, y_pred)
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=target_names, yticklabels=target_names,
                    cbar_kws={'label': 'Accuracy'})
        
        plt.title('Band Gesture Confusion Matrix (Normalized)', fontsize=16, pad=20)
        plt.ylabel('True Gesture', fontsize=12)
        plt.xlabel('Predicted Gesture', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('band_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Also show raw counts
        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=target_names, yticklabels=target_names)
        
        plt.title('Band Gesture Confusion Matrix (Raw Counts)', fontsize=16, pad=20)
        plt.ylabel('True Gesture', fontsize=12)
        plt.xlabel('Predicted Gesture', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('band_confusion_matrix_raw.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_band_models(self, directory='band_models'):
        """Save all band models"""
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
            'num_classes': self.num_classes,
            'feature_names': ['extension_ratios', 'openness', 'thumb_angle', 'index_middle_sep', 
                            'orientation', 'compactness', 'hand_distance', 'size_ratio']
        }
        with open(f'{directory}/model_info.pkl', 'wb') as f:
            pickle.dump(model_info, f)
        
        print(f"✅ All band models saved to {directory}/")
    
    def load_band_models(self, directory='band_models'):
        """Load pre-trained band models"""
        self.models = {}
        
        # Load individual models
        model_files = ['random_forest', 'svm', 'knn', 'gradient_boosting']
        for name in model_files:
            model_path = f'{directory}/{name}_model.pkl'
            if os.path.exists(model_path):
                self.models[name] = joblib.load(model_path)
                print(f"✅ Loaded {name} model")
            else:
                print(f"⚠️  {model_path} not found")
        
        # Load ensemble model
        ensemble_path = f'{directory}/ensemble_model.pkl'
        if os.path.exists(ensemble_path):
            self.ensemble_model = joblib.load(ensemble_path)
            print("✅ Loaded ensemble model")
        else:
            print("⚠️  ensemble_model.pkl not found")
        
        # Load model info
        info_path = f'{directory}/model_info.pkl'
        if os.path.exists(info_path):
            with open(info_path, 'rb') as f:
                model_info = pickle.load(f)
                self.input_shape = model_info['input_shape']
                self.num_classes = model_info['num_classes']
        
        print("✅ All band models loaded successfully!")

def train_band_complete():
    """Complete training pipeline for band gestures"""
    from band_preprocessing import BandDataPreprocessor
    
    print("🚀 STARTING BAND GESTURE MODEL TRAINING")
    print("="*60)
    
    # Load and preprocess data
    preprocessor = BandDataPreprocessor()
    result = preprocessor.prepare_band_data("band_gesture_data")
    
    if result[0] is None:
        print("❌ Band data loading failed!")
        return None, None
    
    X_train, X_val, X_test, y_train, y_val, y_test, classes = result
    
    print(f"\n📊 Dataset Info:")
    print(f"   Training samples: {len(X_train)}")
    print(f"   Validation samples: {len(X_val)}")
    print(f"   Test samples: {len(X_test)}")
    print(f"   Number of gestures: {len(classes)}")
    print(f"   Feature shape: {X_train.shape[1]}")
    
    # Create and train model
    model = BandGestureModel(input_shape=X_train.shape[1], num_classes=len(classes))
    model.create_band_models()
    
    # Train models
    accuracies = model.train_band_models(X_train, y_train, X_val, y_val)
    
    # Evaluate models
    print("\n" + "="*60)
    print("🧪 MODEL EVALUATION")
    print("="*60)
    test_accuracy = model.evaluate_band_model(X_test, y_test, classes)
    
    # Save models
    print("\n💾 Saving models...")
    model.save_band_models()
    preprocessor.save_preprocessor("band_preprocessor.pkl")
    
    # Final summary
    print("\n" + "="*60)
    print("🎉 BAND MODEL TRAINING COMPLETE!")
    print("="*60)
    print(f"🏆 Final Test Accuracy: {test_accuracy:.4f}")
    print(f"📈 Best Validation Accuracy: {max(accuracies.values()):.4f}")
    
    if test_accuracy >= 0.90:
        print("✅ Excellent! Band model is ready for performance!")
    elif test_accuracy >= 0.80:
        print("⚠️  Good! Model should work well for band control.")
    elif test_accuracy >= 0.70:
        print("🔧 Fair. Consider collecting more varied data.")
    else:
        print("❌ Poor. Please collect more balanced training data.")
    
    print(f"\n🎸 You can now run: python modules/band_music_composer.py")
    
    return model, preprocessor

if __name__ == "__main__":
    model, preprocessor = train_band_complete()