try:
    import tensorflow as tf
    from tensorflow.keras.applications import VGG16
    from tensorflow.keras.preprocessing import image
    import numpy as np
except ImportError:
    tf = None


def run_transfer_learning_demo():
    """Simple transfer learning demo using VGG16."""
    if tf is None:
        print('TensorFlow not installed; skip demo')
        return None
    
    # Load pretrained VGG16 (features only, no top classification layer)
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    
    # Create a small model on top
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Dummy data for demo
    X = np.random.randn(10, 224, 224, 3).astype('float32')
    y = np.random.randn(10, 10).astype('float32')
    model.fit(X, y, epochs=1, batch_size=2, verbose=0)
    return model.count_params()


if __name__ == '__main__':
    params = run_transfer_learning_demo()
    if params is not None:
        print(f'Transfer learning model total params: {params:,}')
