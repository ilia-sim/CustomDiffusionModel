# import tensorflow as tf
# import keras
# from keras.datasets import cifar10
# from keras import layers
# from keras.layers import (
#     Dense, Flatten, Input, BatchNormalization,
#     Dropout, Conv2D, Embedding, Add, Conv2DTranspose, Reshape,
#     MaxPool2D
# )
# import numpy as np
# import matplotlib.pyplot as plt
# import keras.ops as K
# from matplotlib.widgets import Slider
#
#
# def dropout_and_normalization(x, percent=0.4):
#     return Dropout(percent)(BatchNormalization()(x))
#
#
# class Sampling(layers.Layer):
#     def __init__(self, **kwargs):
#         super().__init__(**kwargs)
#
#     def call(self, inputs):
#         z_mean, z_log_var = inputs
#         n = tf.random.normal(tf.shape(z_mean))
#         return tf.exp(z_log_var / 2) * n + z_mean
#
#
# class CVAE(keras.Model):
#     def __init__(self, hidden_dim, input_size, classes_count, channels_count, **kwargs):
#         super().__init__(**kwargs)
#
#         self.input_img = Input((input_size, input_size, channels_count))
#         x = Conv2D(64, 4, activation='relu')(self.input_img)
#         x = Conv2D(32, 4, activation='relu')(x)
#         x = Conv2D(16, 4, activation='relu')(x)
#         x = Conv2D(1, 4, activation='relu')(x)
#         x = Flatten()(x)
#
#         self.input_label1 = Input((1,))
#         embedding1 = Embedding(classes_count, 400)(self.input_label1)
#         embedding1 = Flatten()(embedding1)
#
#         x = Add()([x, embedding1])
#         x = layers.ReLU()(x)
#         x = dropout_and_normalization(x)
#         x = Dense(128, activation='relu')(x)
#         x = dropout_and_normalization(x)
#         x = Dense(128, activation='relu')(x)
#         x = dropout_and_normalization(x)
#         x = Dense(128, activation='relu')(x)
#         x = dropout_and_normalization(x)
#         x = Dense(128, activation='relu')(x)
#         x = dropout_and_normalization(x)
#
#         z_mean = Dense(hidden_dim)(x)
#         z_log_var = Dense(hidden_dim)(x)
#
#         z = Sampling()([z_mean, z_log_var])
#
#         self.input_label2 = Input((1,))
#         embedding2 = Embedding(classes_count, 128)(self.input_label2)
#         embedding2 = Flatten()(embedding2)
#
#         x = Dense(128)(z)
#         x = Add()([x, embedding2])
#         x = layers.ReLU()(x)
#         x = dropout_and_normalization(x)
#         x = Dense(128, activation='relu')(x)
#         x = dropout_and_normalization(x)
#         x = Dense(128, activation='relu')(x)
#         x = dropout_and_normalization(x)
#         x = Dense(128, activation='relu')(x)
#         x = dropout_and_normalization(x)
#         x = Dense(20*20*1, activation='relu')(x)
#         x = dropout_and_normalization(x)
#
#         x = Reshape((20, 20, 1))(x)
#         x = Conv2DTranspose(16, 4, activation='relu')(x)
#         x = Conv2DTranspose(32, 4, activation='relu')(x)
#         x = Conv2DTranspose(64, 4, activation='relu')(x)
#         self.output_img = Conv2DTranspose(channels_count, 4, activation='sigmoid')(x)
#
#         self.encoder = keras.Model(
#             [self.input_img, self.input_label1], [z, z_mean, z_log_var])
#         self.decoder = keras.Model([z, self.input_label2], self.output_img)
#
#         self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
#         self.reconstruction_loss_tracker = keras.metrics.Mean(
#             name="reconstruction_loss"
#         )
#         self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
#
#     @property
#     def metrics(self):
#         return [
#             self.total_loss_tracker,
#             self.reconstruction_loss_tracker,
#             self.kl_loss_tracker,
#         ]
#
#     def train_step(self, data):
#         (img, labels), = data
#
#         with tf.GradientTape() as tape:
#             z, z_mean, z_log_var = self.encoder([img, labels])
#             reconstruction = self.decoder([z, labels])
#
#             loss = tf.reduce_sum(
#                 keras.losses.binary_crossentropy(img, reconstruction), (1, 2)
#             )
#             kl_loss = -0.5 * tf.reduce_sum(1 + z_log_var - z_mean**2 - tf.exp(z_log_var), -1)
#
#             total_loss = loss / (32 * 32 * 3) + kl_loss
#
#         grads = tape.gradient(total_loss, self.trainable_weights)
#         self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
#
#         self.total_loss_tracker.update_state(total_loss)
#         self.reconstruction_loss_tracker.update_state(loss)
#         self.kl_loss_tracker.update_state(kl_loss)
#
#         return {
#             "loss": self.total_loss_tracker.result(),
#             "reconstruction_loss": self.reconstruction_loss_tracker.result(),
#             "kl_loss": self.kl_loss_tracker.result()
#         }
#
#
# def main():
#     (x_train, y_train), (x_test, y_test) = cifar10.load_data()
#
#     image_size = 32
#     batch_size = 16
#     hidden_dim = 128
#
#     x_train = x_train.astype(np.float32) / 255
#     x_test = x_test.astype(np.float32) / 255
#
#     x_train = tf.concat([x_train, x_test], axis=0)
#     y_train = tf.concat([y_train, y_test], axis=0)
#
#     vae = CVAE(hidden_dim, image_size, 10, channels_count=3)
#
#     vae.compile(
#         optimizer=keras.optimizers.Adam(1e-3)
#     )
#     vae.fit([x_train, y_train], epochs=15, batch_size=batch_size)
#
#     # ans = vae.encoder([x_train, y_train])
#     # xs = ans[:, 0]
#     # ys = ans[:, 1]
#     # plt.scatter(xs, ys)
#     # plt.show()
#
#     fig, (ax_left, ax_right) = plt.subplots(1, 2)
#
#     img_left = ax_left.imshow(x_train[0])
#     img_right = ax_right.imshow(np.zeros((32, 32, 3)))
#
#     class OnKeyUpdater:
#         index = 0
#         label = 0
#
#         def __call__(self, event):
#             if event.key == 'left':
#                 self.index = max(self.index - 1, 0)
#             elif event.key == 'right':
#                 self.index = min(self.index + 1, len(x_train) - 1)
#             elif event.key.isdigit():
#                 self.label = int(event.key)
#
#             z, z_mean, z_log_var = vae.encoder(
#                 [x_train[self.index:self.index+1],
#                  y_train[self.index:self.index+1]]
#             )
#
#             res_img = vae.decoder([
#                 z_mean, tf.constant([[self.label]])
#             ])[0]
#
#             img_left.set_data(x_train[self.index])
#             img_right.set_data(res_img)
#
#             fig.canvas.draw_idle()
#             fig.canvas.flush_events()
#
#     fig.canvas.mpl_connect('key_press_event', OnKeyUpdater())
#
#     plt.show()
#
#
# if __name__ == '__main__':
#     main()
