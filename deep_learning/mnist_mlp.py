try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
except Exception:
    tf = None


def run_mnist_demo():
    if tf is None:
        print('TensorFlow not installed; skip demo')
        return None
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.reshape(-1, 28*28).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28*28).astype('float32') / 255.0
    model = models.Sequential([
        layers.Dense(128, activation='relu', input_shape=(28*28,)),
        layers.Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train[:2000], y_train[:2000], epochs=3, batch_size=128, verbose=0)
    loss, acc = model.evaluate(x_test[:1000], y_test[:1000], verbose=0)
    return float(acc)


if __name__ == '__main__':
    acc = run_mnist_demo()
    if acc is not None:
        print(f'MNIST demo accuracy (subset): {acc:.3f}')
