import tensorflow as tf, os
os.makedirs("tflite_models", exist_ok=True)
for name in ["fundus_model", "oct_model"]:
    src = f"models/{name}.h5"
    if os.path.exists(src):
        model = tf.keras.models.load_model(src, compile=False)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite = converter.convert()
        open(f"tflite_models/{name}.tflite", "wb").write(tflite)
        print("Converted", src)
    else:
        print("Not found:", src)
