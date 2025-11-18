import gradio as gr
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, GRU, Dense, Bidirectional, Input
from io import BytesIO
import base64
import traceback

# -----------------------------
# 1) Data preparation
# -----------------------------
def prepare_data(text, seq_length=5):
    text = str(text)
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    char_to_index = {c: i for i, c in enumerate(chars)}
    index_to_char = {i: c for i, c in enumerate(chars)}

    sequences = []
    labels = []
    for i in range(len(text) - seq_length):
        seq = text[i : i + seq_length]
        label = text[i + seq_length]
        sequences.append([char_to_index[ch] for ch in seq])
        labels.append(char_to_index[label])

    if len(sequences) == 0:
        # fallback: create minimal dataset to avoid crashes
        sequences = [[char_to_index[c] for c in text[:seq_length]]]
        labels = [char_to_index[text[seq_length]] if len(text) > seq_length else char_to_index[text[0]]]

    X = np.array(sequences, dtype=np.int32)
    y = np.array(labels, dtype=np.int32)

    # one-hot encode
    X_one_hot = tf.one_hot(X, vocab_size)        # shape (N, seq_length, vocab_size)
    y_one_hot = tf.one_hot(y, vocab_size)        # shape (N, vocab_size)

    return X_one_hot, y_one_hot, vocab_size, char_to_index, index_to_char


# -----------------------------
# 2) Build model (variants)
# -----------------------------
def build_model(model_type, seq_length, vocab_size):
    model = Sequential()
    if model_type == "Vanilla RNN":
        model.add(Input(shape=(seq_length, vocab_size)))
        model.add(SimpleRNN(64, activation="tanh"))

    elif model_type == "Bidirectional RNN":
        model.add(Input(shape=(seq_length, vocab_size)))
        model.add(Bidirectional(SimpleRNN(48, activation="tanh")))

    elif model_type == "LSTM":
        model.add(Input(shape=(seq_length, vocab_size)))
        model.add(LSTM(64, return_sequences=True))
        model.add(LSTM(32))

    elif model_type == "GRU":
        model.add(Input(shape=(seq_length, vocab_size)))
        model.add(GRU(80))

    model.add(Dense(vocab_size, activation="softmax"))
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


# -----------------------------
# 3) Sampling util (temperature)
# -----------------------------
def sample_from_probs(probs, temperature=1.0):
    probs = np.asarray(probs, dtype=np.float64)
    if temperature <= 0:
        return int(np.argmax(probs))
    # numerical stability
    probs = np.clip(probs, 1e-12, 1.0)
    logits = np.log(probs)
    scaled = logits / float(temperature)
    exp = np.exp(scaled - np.max(scaled))
    p = exp / np.sum(exp)
    return int(np.random.choice(len(p), p=p))


# -----------------------------
# 4) Training + Generate + Plot
# -----------------------------
def generate_text_with_plot(input_text, model_choice, seed_text, gen_length, epochs, temperature):
    try:
        # sanitize / convert
        gen_length = int(gen_length)
        epochs = int(epochs)
        temperature = float(temperature)

        if model_choice is None:
            return "⚠️ Silakan pilih model terlebih dahulu.", ""
        if len(str(seed_text).strip()) == 0:
            return "⚠️ Silakan masukkan Seed Text (tidak boleh kosong).", ""
        if len(str(input_text).strip()) < 10:
            return "⚠️ Masukkan teks pelatihan minimal 10 karakter.", ""


        # prepare
        seq_length = 5
        X_one_hot, y_one_hot, vocab_size, char_to_index, index_to_char = prepare_data(input_text, seq_length=seq_length)

        # ensure seq_length matches prepared data
        seq_length = int(X_one_hot.shape[1])

        model = build_model(model_choice, seq_length, vocab_size)

        # train (quiet)
        history = model.fit(X_one_hot, y_one_hot, epochs=epochs, batch_size=32, verbose=0)

        # prepare seed
        generated = str(seed_text)
        if len(generated) < seq_length:
            # pad from start of training text to reach seq_length
            pad = str(input_text)[: max(0, seq_length - len(generated))]
            generated = pad + generated

        # generate with sampling
        for _ in range(gen_length):
            seq = generated[-seq_length:]
            x = np.array([[char_to_index.get(c, 0) for c in seq]])
            x_one_hot = tf.one_hot(x, vocab_size)
            pred = model.predict(x_one_hot, verbose=0)[0].ravel()
            next_idx = sample_from_probs(pred, temperature=temperature)
            next_char = index_to_char[next_idx]
            generated += next_char

        # plot accuracy
        fig, ax = plt.subplots(figsize=(5, 4))
        acc = history.history.get("accuracy", [])
        if len(acc) == 0:
            ax.text(0.5, 0.5, "No training history", ha="center", va="center")
        else:
            ax.plot(acc, label="Akurasi Training", color="green")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Akurasi")
            ax.set_title("Performa Model Selama Training")
            ax.legend()
            ax.grid(False)

        buf = BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        image_base64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        image_html = f"<img src='data:image/png;base64,{image_base64}'/>"

        return generated, image_html

    except Exception as e:
        # return human readable error and stacktrace for debugging in UI
        err = f"Terjadi error saat menjalankan model: {str(e)}"
        tb = traceback.format_exc()
        detail = f"{err}\n\n{tb}"
        # keep visible message concise, but return full detail in the HTML plot area if needed
        return err, f"<pre style='color:#f88; white-space:pre-wrap'>{tb}</pre>"


# -----------------------------
# 5) Gradio UI
# -----------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🧠 Generator Teks dengan Varian RNN  
        Perbandingan model: **RNN, LSTM, GRU, Bidirectional RNN**  
        _By Dimas Arya — Algoritma Deep Learning_
        """
    )

    with gr.Row():
        input_text = gr.Textbox(
            lines=6,
            label="📝 Masukkan Teks untuk Pelatihan (user-provided)",
            value=""     
        )

    with gr.Row():
        model_choice = gr.Dropdown(
            choices=["Vanilla RNN", "Bidirectional RNN", "LSTM", "GRU"],
            label="Pilih Model (kosong = belum pilih)",
            value=None  
        )

        seed_text = gr.Textbox(
            label="Seed Text (mulai generasi) — minimal panjang = seq_length",
            value=""     
        )

        gen_length = gr.Slider(
            50, 300, value=100, step=10,
            label="Jumlah Karakter yang Dihasilkan"
        )

        epochs = gr.Slider(
            5, 120, value=30, step=5,
            label="Jumlah Epoch (disarankan 20–40)"
        )

    with gr.Row():
        temperature = gr.Slider(
            0.2, 1.5, value=0.6, step=0.1,
            label="Temperature (0.2 = konservatif, >1 = kreatif)"
        )

    btn = gr.Button("🚀 Jalankan Model & Generate Teks")

    with gr.Row():
        output_text = gr.Textbox(
            label="Hasil Teks",
            lines=8,
            value=""
        )
        plot_output = gr.HTML(
            label="Grafik / Log",
            value=""
        )

    btn.click(
        fn=generate_text_with_plot,
        inputs=[input_text, model_choice, seed_text, gen_length, epochs, temperature],
        outputs=[output_text, plot_output],
    )

# allow HF to run
if __name__ == "__main__":
    demo.launch()