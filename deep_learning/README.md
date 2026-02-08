# Deep Learning

CNNs, RNNs, transfer learning (basic → advanced).

## Public datasets

- **MNIST**: [yann.lecun.com/exdb/mnist](http://yann.lecun.com/exdb/mnist/) — digits (via `tensorflow.keras.datasets`)
- **Fashion-MNIST**: [github.com/zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist) — same API as MNIST
- **CIFAR-10**: via `tf.keras.datasets.cifar10`

## Projects

| Level | Notebook | Description |
|-------|----------|-------------|
| Basic | [01_mnist_mlp.ipynb](01_mnist_mlp.ipynb) | MLP on MNIST (load from Keras) |
| Intermediate | [02_cnn_fashion_mnist.ipynb](02_cnn_fashion_mnist.ipynb) | Simple CNN on Fashion-MNIST |
| Advanced | [03_transfer_learning.ipynb](03_transfer_learning.ipynb) | Pretrained backbone + classifier on small dataset |
