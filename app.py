import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

## Load the LSTM model
# lstm_model = load_model('./models/next_word_lstm.keras')
# gru_model = load_model('./models/next_word_gru.keras')
lstm_model = load_model('./models/next_word_lstm.h5')
gru_model = load_model('./models/next_word_gru.h5')

## load tokenizer
with open('./models/tokenizer.pickle', 'rb') as file:
    tokenizer = pickle.load(file)

## Function to predictr next word
def predict_next_word(model, tokenizer, text):
    max_sequence_len = model.input_shape[1]
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-max_sequence_len:]
    token_list = pad_sequences([token_list], maxlen = max_sequence_len, padding = 'pre')
    predicted = lstm_model.predict(token_list, verbose = 0)
    predicted_word_index = np.argmax(predicted, axis =1)
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

# Streamlit app
st.title("Next Word Prediction with LSTM & GRU-70 epochs")
input_text = st.text_input("Enter the Sequence of words", "Here's the")
if st.button("Predict Next Word"):
    next_word = predict_next_word(lstm_model, tokenizer, input_text)
    next_word_2 = predict_next_word(gru_model, tokenizer, input_text)
    st.write(f'Next word for LSTM: {next_word}')
    st.write(f'Next word for GRU: {next_word_2}')
    