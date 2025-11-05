"""
Helper script to load the Keras model with compatibility handling
"""
import os
import warnings
warnings.filterwarnings('ignore')

def load_model_safe(model_path):
    """
    Safely load a Keras model with fallback options for version compatibility
    """
    try:
        # Try loading with TensorFlow/Keras 2.x
        from tensorflow import keras
        
        # Try standard loading first
        try:
            model = keras.models.load_model(model_path, compile=False)
            print(f"✓ Model loaded successfully (standard method)")
            return model
        except Exception as e1:
            print(f"⚠ Standard loading failed: {str(e1)}")
            
            # Try with custom objects
            try:
                import tensorflow as tf
                custom_objects = {
                    'InputLayer': tf.keras.layers.InputLayer
                }
                model = keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)
                print(f"✓ Model loaded successfully (with custom objects)")
                return model
            except Exception as e2:
                print(f"⚠ Custom objects loading failed: {str(e2)}")
                
                # Try loading with h5py directly and rebuilding
                try:
                    import h5py
                    with h5py.File(model_path, 'r') as f:
                        # Get model config
                        if 'model_config' in f.attrs:
                            import json
                            config = json.loads(f.attrs['model_config'].decode('utf-8'))
                            print(f"Model config: {config['class_name']}")
                            
                    # Last resort: load weights only if we can reconstruct architecture
                    print("⚠ Could not load complete model. Consider retraining with current TensorFlow version.")
                    return None
                except Exception as e3:
                    print(f"⚠ H5 inspection failed: {str(e3)}")
                    return None
                    
    except ImportError:
        print("⚠ TensorFlow/Keras not installed")
        return None

if __name__ == "__main__":
    # Test loading
    model_path = os.path.join(os.path.dirname(__file__), '..', 'flight_delay_model.h5')
    model = load_model_safe(model_path)
    if model:
        print(f"\nModel Summary:")
        model.summary()
