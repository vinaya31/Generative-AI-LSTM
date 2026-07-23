import tensorflow as tf
import numpy as np

# Load Model
model = tf.keras.models.load_model("lstm_text_generator.keras")

# Download Dataset (same vocabulary)
path = tf.keras.utils.get_file(
    "shakespeare.txt",
    "https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt"
)

text = open(path, "rb").read().decode("utf-8")

vocab = sorted(set(text))
char2idx = {u: i for i, u in enumerate(vocab)}
idx2char = np.array(vocab)

seed = "To be "
input_eval = [char2idx[s] for s in seed]
input_eval = tf.expand_dims(input_eval, 0)

generated = []

temperature = 1.0

model.reset_states = lambda: None

for i in range(300):
    predictions = model(input_eval)
    predictions = predictions[:, -1, :] / temperature

    predicted_id = tf.random.categorical(predictions, num_samples=1)[-1, 0].numpy()

    input_eval = tf.expand_dims([predicted_id], 0)

    generated.append(idx2char[predicted_id])

print("\nGenerated Text:\n")
print(seed + "".join(generated))