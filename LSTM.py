
# CHARACTER LEVEL TEXT GENERATION USING LSTM

# IMPORT LIBRARIES

import tensorflow as tf
import numpy as np
import pandas as pd
import random
import os
import json

# REPRODUCIBILITY AND CONFIGURATION

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

SEQ_LENGTH = 100
BATCH_SIZE = 64
BUFFER_SIZE = 10000

EMBEDDING_DIM = 64
RNN_UNITS = 128
EPOCHS = 20

DATASET_PATH = r"C:\Users\Aryan Negi\Downloads\train.csv"
OUTPUT_DIR = r"C:\VM-SOVEREIGN\outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("CHARACTER LEVEL TEXT GENERATION USING LSTM")
print("=" * 60)
print("TensorFlow Version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))


# LOADING THE DATASET

print("\n[1] Loading Dataset...")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

if 'text' not in df.columns:
    raise ValueError(
        "CSV must contain a column named 'text'."
    )

text = " ".join(
    df['text'].dropna().astype(str)
).lower()

if len(text) == 0:
    raise ValueError("Dataset contains no valid text.")

print("Dataset Loaded Successfully!")
print("Total Rows:", len(df))
print("Total Characters:", len(text))

# CREATING VOCABULARY AND CHARACTER MAPPINGS

print("\n[2] Creating Vocabulary...")

vocab = sorted(set(text))

vocab_size = len(vocab)

char2idx = {
    character: index
    for index, character in enumerate(vocab)
}

idx2char = np.array(vocab)

text_as_int = np.fromiter(
    (char2idx[c] for c in text),
    dtype=np.int32,
    count=len(text)
)

print("Vocabulary Size:", vocab_size)


# Save vocabulary

vocab_path = os.path.join(
    OUTPUT_DIR,
    "vocabulary.json"
)

with open(vocab_path, "w", encoding="utf-8") as file:
    json.dump(vocab, file, ensure_ascii=False)

print("Vocabulary Saved Successfully!")


# PREPROCESSING THE DATA
print("\n[3] Preprocessing Dataset...")

char_dataset = tf.data.Dataset.from_tensor_slices(
    text_as_int
)

sequences = char_dataset.batch(
    SEQ_LENGTH + 1,
    drop_remainder=True
)

# Split input and target

def split_input_target(chunk):

    input_text = chunk[:-1]

    target_text = chunk[1:]

    return input_text, target_text


dataset = sequences.map(
    split_input_target,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.shuffle(
    BUFFER_SIZE,
    seed=SEED
).batch(
    BATCH_SIZE,
    drop_remainder=True
).prefetch(
    tf.data.AUTOTUNE
)

print("Dataset Preprocessing Completed!")


# BUILDING THE LSTM MODEL
print("\n[4] Building LSTM Model...")

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(None,)),

    tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=EMBEDDING_DIM
    ),

    tf.keras.layers.LSTM(
        RNN_UNITS,
        return_sequences=True,
        recurrent_initializer="glorot_uniform"
    ),

    tf.keras.layers.Dense(vocab_size)

])


# Compile model

loss = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True
)

model.compile(
    optimizer="adam",
    loss=loss
)

model.summary()

# TRAINING THE LSTM MODEL

print("\n[5] Starting Model Training...")
history = model.fit(
    dataset,
    epochs=EPOCHS
)

print("\nTraining Completed Successfully!")


#  SAVING THE TRAINED MODEL

print("\n[6] Saving Model...")

model_path = os.path.join(
    OUTPUT_DIR,
    "lstm_text_model.keras"
)

model.save(model_path)

print("Model Saved Successfully!")
print("Location:", model_path)

# GENERATING NEW RANDOM TEXT

def generate_text(
    model,
    start_string,
    num_generate=200,
    temperature=0.8
):

    if temperature <= 0:
        raise ValueError(
            "Temperature must be greater than zero."
        )

    start_string = start_string.lower()

    # Encode starting text

    input_eval = [
        char2idx.get(character, char2idx.get(" ", 0))
        for character in start_string
    ]

    if not input_eval:
        input_eval = [char2idx.get(" ", 0)]

    text_generated = []

    # Generate characters

    for _ in range(num_generate):

        context = input_eval[-SEQ_LENGTH:]

        input_tensor = tf.expand_dims(
            context,
            axis=0
        )

        predictions = model(
            input_tensor,
            training=False
        )

        predictions = (
            predictions[:, -1, :] / temperature
        )

        predicted_id = tf.random.categorical(
            predictions,
            num_samples=1
        )[0, 0].numpy()

        input_eval.append(
            int(predicted_id)
        )

        text_generated.append(
            idx2char[predicted_id]
        )

    return start_string + "".join(text_generated)


# INITIAL TEXT GENERATION

print("\n" + "=" * 60)
print("[7] GENERATED TEXT")
print("=" * 60)

generated_text = generate_text(
    model=model,
    start_string="The ",
    num_generate=200,
    temperature=0.8
)

print(generated_text)


#  INTERACTIVE TEXT GENERATION
print("\n" + "=" * 60)
print("INTERACTIVE LSTM TEXT GENERATOR")
print("=" * 60)

print("Enter starting text to generate new text.")
print("Type 'exit' to stop the program.")

while True:

    user_input = input(
        "\nEnter starting text: "
    )

    if user_input.lower() == "exit":

        print("\nProgram Terminated Successfully!")

        break

    if not user_input.strip():

        print("Please enter some starting text.")

        continue

    generated = generate_text(
        model=model,
        start_string=user_input,
        num_generate=200,
        temperature=0.8
    )

    print("\nGenerated Text:")
    print("-" * 60)
    print(generated)
    print("-" * 60)

