try:
    import tensorflow as tf
except ImportError:
    tf = None


def run_cnn_fashion():
    """Simple CNN on Fashion MNIST (subset)."""
    if tf is None:
        print('TensorFlow not installed; skip demo')
        return None
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train[:1000], y_train[:1000], epochs=2, batch_size=128, verbose=0)
    loss, acc = model.evaluate(x_test[:500], y_test[:500], verbose=0)
    return float(acc)


if __name__ == '__main__':
    acc = run_cnn_fashion()
    if acc is not None:
        print(f'Fashion MNIST CNN accuracy (subset): {acc:.3f}')
