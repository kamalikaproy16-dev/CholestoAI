
def preprocess_image(image: Image.Image) -> np.ndarray:
    if image is None:
        raise ValueError("No image was supplied.")

    image = image.convert("RGB").resize(
        (INPUT_SIZE[1], INPUT_SIZE[0]),
        Image.Resampling.BILINEAR,
    )

    array = np.asarray(image, dtype=np.float32)

    if PREPROCESSING == "mobilenet_v2_internal":
        pass
    elif PREPROCESSING == "zero_to_255":
        pass
    elif PREPROCESSING == "zero_to_one":
        array = array / 255.0
    elif PREPROCESSING == "mobilenet_v2":
        array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    else:
        raise ValueError(
            f"Unsupported preprocessing: {PREPROCESSING}"
        )

    return np.expand_dims(array, axis=0)
