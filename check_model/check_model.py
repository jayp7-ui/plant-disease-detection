import tensorflow as tf

model = tf.keras.models.load_model("best_model_stage2.keras")

model.summary()