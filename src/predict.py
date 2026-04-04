import torch
import pickle
from model import LSTMModel

# load vocab
with open("models/vocab.pkl", "rb") as f:
    vocab = pickle.load(f)

idx_to_word = {i: w for w, i in vocab.items()}

# load model
model = LSTMModel(len(vocab))
model.load_state_dict(torch.load("models/lstm.pth"))
model.eval()


def predict_next_word(text):
    tokens = text.lower().split()

    indices = []
    for token in tokens:
        indices.append(vocab.get(token, vocab["<unk>"]))

    # padding (same as training)
    max_len = 62
    padded = [0] * (max_len - len(indices)) + indices
    x = torch.tensor([padded], dtype=torch.long)

    with torch.no_grad():
        output = model(x)
        _, predicted = torch.max(output, dim=1)

    return idx_to_word[predicted.item()]


# test loop
input_text = "Hermione was sorted by the Sorting Hat "
for _ in range(10):
    next_word = predict_next_word(input_text)
    input_text += " " + next_word
    print(input_text)
