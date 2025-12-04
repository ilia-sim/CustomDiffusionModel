import tensorflow as tf
import keras
from keras.datasets import cifar10, mnist
from keras import layers
from keras.layers import (
    Dense, Flatten, Input, BatchNormalization,
    Dropout, Conv2D, Embedding, Add, Conv2DTranspose, Reshape,
    MaxPool2D
)
import numpy as np
import matplotlib.pyplot as plt
import keras.ops as K
from matplotlib.widgets import Slider
import math
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'


def dropout_and_normalization(x, percent=0.4):
    return Dropout(percent)(BatchNormalization()(x))


class CrissCross(keras.Layer):
    def __init__(self, input_shape, act1, act2, **kwargs):
        super().__init__(**kwargs)

        self.height, self.width = input_shape

        self.conv1 = Conv2D(self.width, (self.height, 1), activation=act1)
        self.conv2 = Conv2D(self.height, (self.width, 1), activation=act2)

    def call(self, t):
        t = tf.expand_dims(t, axis=-1)
        t = self.conv1(t)
        t = tf.reshape(t, (-1, *[self.width]*2))
        t = tf.transpose(t)
        t = tf.expand_dims(t, axis=-1)
        t = self.conv2(t)
        return tf.reshape(t, (-1, self.height, self.width))


class TimeEmbedding(keras.Layer):
    def __init__(self, max_time, **kwargs):
        super().__init__(**kwargs)

        self.max_time = max_time

    def call(self, time):
        time = 2 * math.pi * time / self.max_time
        return tf.concat([tf.sin(time), tf.cos(time)], 1)


class DiffusionModel(keras.Model):
    def __init__(self, time_steps, **kwargs):
        super().__init__(**kwargs)

        self.time_steps = time_steps

        beta_start = 1e-4
        beta_end = 0.02

        self.betas = np.linspace(beta_start, beta_end, time_steps, dtype=np.float32)
        self.alphas = 1.0 - self.betas

        self.alphas_cum_prod = np.cumprod(self.alphas, 0)
        self.sqrt_alphas_cum_prod = self.alphas_cum_prod**0.5
        self.sqrt_one_minus_alphas_cum_prod = (1. - self.alphas_cum_prod)**0.5

        input_time_step = Input([1])
        t = TimeEmbedding(self.time_steps)(input_time_step)
        t = Dense(32*32*3, activation='tanh')(t)

        input_img = Input((32, 32, 3))

        cl1 = Conv2D(40, 4, padding='same')(input_img)
        cl1a = layers.ReLU()(cl1)

        cl2 = Conv2D(40, 4, padding='same')(cl1a)
        cl2a = layers.ReLU()(cl2)

        cl3 = Conv2D(40, 4, padding='same')(cl2a)
        cl3a = layers.ReLU()(cl3)

        cl4 = Conv2D(40, 4, padding='same')(cl3a)
        cl4a = layers.ReLU()(cl4)

        cl5 = Conv2D(40, 4, padding='same')(cl4a)
        cl5a = layers.ReLU()(cl5)

        cl6 = Conv2D(3, 4, padding='same')(cl5a)
        cl6a = layers.ReLU()(cl6)

        x = Flatten()(cl6a)
        x = Dense(32*32*3, 'relu')(x)
        x = Dense(32*32*3)(x) * t

        cr6 = Reshape((32, 32, 3))(x)
        cr6 = layers.ReLU()(cl6 + cr6)

        cr5 = Conv2DTranspose(40, 4, padding='same')(cr6)
        cr5 = layers.ReLU()(cl5 + cr5)

        cr4 = Conv2DTranspose(40, 4, padding='same')(cr5)
        cr4 = layers.ReLU()(cl4 + cr4)

        cr3 = Conv2DTranspose(40, 4, padding='same')(cr4)
        cr3 = layers.ReLU()(cl3 + cr3)

        cr2 = Conv2DTranspose(40, 4, padding='same')(cr3)
        cr2 = layers.ReLU()(cl2 + cr2)

        cr1 = Conv2DTranspose(40, 4, padding='same')(cr2)
        cr1 = layers.ReLU()(cl1 + cr1)

        output_noise = Conv2DTranspose(3, 4, padding='same')(cr1)
        output_noise = output_noise + input_img

        self.noise_predictor = keras.Model(
            [input_img, input_time_step], output_noise
        )

        self.mse_loss_tracker = keras.metrics.Mean(name="mse_loss")

    @property
    def metrics(self):
        return [
            self.mse_loss_tracker
        ]

    def train_step(self, data):
        (imgs,), = data

        imgs_shape = tf.shape(imgs)

        noise = tf.random.normal(imgs_shape)

        steps = tf.random.uniform([imgs_shape[0]], 0, self.time_steps, tf.int32)

        cur_sqrt_alphas_cum_prod = tf.gather(self.sqrt_alphas_cum_prod, steps)
        cur_sqrt_one_minus_alphas_cum_prod = tf.gather(self.sqrt_one_minus_alphas_cum_prod, steps)

        noised_imgs = (
                imgs * tf.reshape(cur_sqrt_alphas_cum_prod, [-1, 1, 1, 1]) +
                noise * tf.reshape(cur_sqrt_one_minus_alphas_cum_prod, [-1, 1, 1, 1])
        )

        with tf.GradientTape() as tape:
            predicted_noise = self.noise_predictor([noised_imgs, steps])

            loss = tf.reduce_mean((noise - predicted_noise)**2, (1, 2, 3))

        grads = tape.gradient(loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))

        self.mse_loss_tracker.update_state(loss)

        return {
            "mse_loss": self.mse_loss_tracker.result()
        }

    def generate_images(self, num_images=16, noise_scale=1.):
        imgs_shape = (num_images, 32, 32, 3)
        imgs = tf.random.normal(imgs_shape)

        for t in reversed(range(self.time_steps)):
            steps = tf.fill([num_images], t)

            predicted_noise = self.noise_predictor([imgs, steps])

            alpha = self.alphas[t]
            alpha_cum_prod = self.alphas_cum_prod[t]
            beta = self.betas[t]

            noise = 0 if beta == 0 else tf.random.normal(imgs_shape)

            imgs = (1. / alpha**0.5) * (
                imgs - (beta / (1. - alpha_cum_prod)**0.5) * predicted_noise
            ) + (beta ** 0.5) * noise * noise_scale

        return imgs


def main():
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()

    x_train = tf.concat([
        x_train.astype(np.float32),
        x_test.astype(np.float32)
    ], axis=0) / 255. * 2 - 1

    image_size = 28
    batch_size = 32

    m = DiffusionModel(1000)

    m.compile(optimizer=keras.optimizers.Adam(1e-3))
    m.fit([x_train], batch_size=batch_size, epochs=0)

    fig, axes = plt.subplots(4, 4)
    img_place = [
        [axes[y][x].imshow(np.zeros((32, 32, 3))) for x in range(4)] for y in range(4)
    ]

    scalor = {"value": 1.}

    def on_key_update(event):
        if event.key == 'left':
            scalor["value"] = max(0., scalor["value"] - 0.1)
            print(scalor["value"])
        elif event.key == 'right':
            scalor["value"] = scalor["value"] + 0.1
            print(scalor["value"])
        if event.key in ['left', 'right', 'n']:
            imgs = m.generate_images(16, scalor["value"])
            for y in range(4):
                for x in range(4):
                    img = imgs[y*4+x]
                    img_place[y][x].set_data((img+1.)/2.)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()

    fig.canvas.mpl_connect('key_press_event', on_key_update)

    plt.show()

    m.save("diffusion.keras")


if __name__ == '__main__':
    main()
