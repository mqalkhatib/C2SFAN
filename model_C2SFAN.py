import tensorflow as tf
from tensorflow.keras import layers, Model
import cvnn
from cvnn.layers import ComplexConv2D
from cvnn.activations import cart_relu
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Reshape, Multiply
from tensorflow.keras.layers import Lambda
from cvnn.layers import ComplexDense
from cvnn.activations import cart_sigmoid
from CoordAttention import cmplx_CA

def fft2d_rgb(x):
    x = tf.cast(x, tf.complex64)

    x = tf.transpose(x, [0, 3, 1, 2])
    x = tf.signal.fft2d(x)
    x = tf.signal.fftshift(x, axes=(-2, -1))
    x = tf.transpose(x, [0, 2, 3, 1])

    mag = tf.abs(x)
    max_mag = tf.reduce_max(mag, axis=[1, 2, 3], keepdims=True)
    max_mag = tf.cast(max_mag, tf.complex64)

    x = x / (max_mag + tf.constant(1e-8, dtype=tf.complex64))

    return x

def complex_gap(x):
    return tf.reduce_mean(x, axis=[1, 2])



def SE(input_tensor, ratio=8):

    channels = input_tensor.shape[-1]
    se = GlobalAveragePooling2D()(input_tensor)
    se = Dense(channels // ratio, activation="relu", use_bias=False)(se)
    se = Dense(channels, activation="sigmoid", use_bias=False)(se)
    #se = Reshape(1, 1, channels)(se)
    output = Multiply()([input_tensor, se])

    return output



def cmplx_SE(input_tensor, ratio=8):

    channels = input_tensor.shape[-1]
    se = Lambda(complex_gap)(input_tensor)
    se = ComplexDense(channels // ratio, activation=cart_relu, use_bias=False)(se)
    se = ComplexDense(channels, activation=cart_sigmoid, use_bias=False)(se)
    #se = Reshape((1, 1, channels))(se)
    output = Multiply()([input_tensor, se])

    return output

def C2SFAN(input_shape=(64, 64, 3), num_classes=10, dropout_rate=0.3):
    inputs = layers.Input(shape=input_shape)

    # =====================================================
    # Stream 1: Real-valued RGB spatial branch
    # =====================================================
    r = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    r = layers.BatchNormalization()(r)
    r = layers.MaxPooling2D(pool_size=2)(r)
        
    r = layers.Conv2D(64, 3, padding="same", activation="relu")(r)
    r = layers.BatchNormalization()(r)
    
    for _ in range(4):
        r = SE(r, ratio=4) 
        

    r = cvnn.layers.ComplexDense(128, activation="cart_relu")(tf.dtypes.cast(r, tf.complex64))

    # =====================================================
    # Stream 2: FFT + complex-valued branch
    # =====================================================
    c = layers.Lambda(fft2d_rgb, name="fft2d_rgb")(inputs)

    c = ComplexConv2D(filters=32, kernel_size=3, padding="same", activation=cart_relu)(c)
    c =  cvnn.layers.ComplexMaxPooling2D(pool_size=2)(c)

    c = ComplexConv2D(filters=64, kernel_size=3, padding="same", activation=cart_relu)(c)
    for _ in range(4):
        c = cmplx_SE(c, ratio=4)


    # =====================================================
    # Fusion
    # =====================================================
    x = layers.Concatenate()([r, c])
    
    x = cmplx_CA(x, reduction=8)         
    x = layers.Lambda(complex_gap, name="complex_gap")(x)         
    x = cvnn.layers.ComplexDense(128, activation="cart_relu")(x)
    x = cvnn.layers.ComplexDropout(dropout_rate)(x)
    x = cvnn.layers.ComplexDense(64, activation="cart_relu")(x)
    x = cvnn.layers.ComplexDropout(dropout_rate)(x)

    outputs = cvnn.layers.ComplexDense(num_classes, activation='softmax_real_with_abs')(x)

    model = Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
