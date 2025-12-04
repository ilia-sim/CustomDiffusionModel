# import tensorflow as tf
# import keras
# from keras.datasets import mnist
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
# from PIL import Image
# import time
#
#
# def main():
#     img = Image.open("download.jpg")
#
#     pixels = np.array(img) / 255
#
#     height, width = pixels.shape[0], pixels.shape[1]
#
#     pixels = np.reshape(pixels, (-1, 3))
#
#     x_space = np.linspace(0, width - 1, width) / width
#     y_space = np.linspace(0, height - 1, height) / height
#     x_space = np.array([x_space]*height)
#     y_space = np.transpose([y_space]*width)
#     x_space = np.expand_dims(x_space, -1)
#     y_space = np.expand_dims(y_space, -1)
#     xy_space = np.concat([x_space, y_space], -1)
#     xy_space = np.reshape(xy_space, (-1, 2))
#
#     model = keras.Sequential([
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(128),
#         layers.LeakyReLU(),
#         Dense(3, activation='sigmoid')
#     ])
#     model.compile(
#         loss='mean_squared_error',
#         optimizer=keras.optimizers.Adam(1e-3/5)
#     )
#
#     fig, ax = plt.subplots()
#
#     img = ax.imshow(np.zeros((height, width, 3)))
#
#     plt.show(block=False)
#
#     model.fit(xy_space, pixels, batch_size=16, epochs=100)
#
#     gen_pixels = model.predict(xy_space, verbose=0)
#
#     img.set_data(np.reshape(gen_pixels, (height, width, 3)))
#     fig.canvas.draw_idle()
#     fig.canvas.flush_events()
#
#     input()
#
#
# if __name__ == '__main__':
#     main()
