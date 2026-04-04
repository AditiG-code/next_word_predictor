
import torch
import pickle
import torch.nn as nn
import torch.optim as optim
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from nltk.tokenize import word_tokenize

from model import LSTMModel

#dataset
document= """Upon arriving at Hogwarts, she, alongside Harry and Ron, was led to the Great Hall, where she and all the other newcomer students would be sorted into the four Houses of Hogwarts: Gryffindor, Slytherin, Ravenclaw, and Hufflepuff. Hermione was sorted by the Sorting Hat into the Gryffindor House, along with both Harry and Ron, and she was excited to welcomed by everyone who was a member of the House. The Sorting Hat believed that Hermione would've been a great addition to Ravenclaw House instead.
When she attended her first class, everyone was surprised at how much Hermione knew of mostly everything, always raising her hand to answer every question asked. Even the professors were amazed by how knowledgeable the young Muggle-born witch was with the wizarding world. On her first day, though, Ron was corrected by her, after he said a spell incantation wrong, and after class, Ron insulted her by mimicking her and saying that there was no wonder in her not having friends, upsetting her. She ran away to a bathroom and cried in a stall, but a Troll had followed her into the bathroom and she was attacked by it, though was saved by Harry and Ron, becoming friends immediately after that.
Hermione was helpful towards her fellow classmates who struggled with their magic, including Neville Longbottom, who had high self-doubt in his abilities to achieve in school, though she eagerly helped him to overcome the doubt he had for himself. An academically brilliant, responsible, and hardworking student, Hermione became best friends with fellow Gryffindors  harry and ron.in her first year of school. When they first met on the Hogwarts Express, Harry and Ron thought of her as obnoxious and bossy, a belief that she only furthered as the school year went on, besting them in every class. However, when Ron and Harry saved her from a troll, she took the blame for them and became their friend.
In her second year, Hermione was one of the victims of the basilisk that was unleashed upon Hogwarts with the opening of the Chamber of Secrets, but recovered from being petrified. She is also being called Mudblood by Draco Malfoy causing Hermione to hate Draco. The next year, Hermione was given permission to use a Time-Turner to facilitate her attending more classes than other students, and which she and Harry later used to save Sirius Black from receiving the Dementor's Kiss, and Buckbeak the Hippogriff from execution. Hermione became an advocate for the better treatment of house-elves, forming the association S.P.E.W., in her fourth year.
She was the driving force behind the creation of Dumbledore's Army, and fought in the Battle of the Department of Mysteries and in the Battle of the Astronomy Tower and the Battle of the Seven Potters. Hermione, as well as Ron, decided to forgo their last year of school in order to accompany Harry on his quest to find and destroy Lord Voldemort's Horcruxes, and later fought in the Battle of Hogwarts and survived the war.
"""
#Tokenization
tokens = word_tokenize(document.lower())

#creating vocab
vocab = {"<unk>": 0}
for token in Counter(tokens).keys():
    if token not in vocab:
        vocab[token] = len(vocab)

#making sentences 
input_sentences = document.split("\n")

#text to indices
def text_to_indices(sentence, vocab):
    result = []
    for token in sentence:
        if token in vocab:
            result.append(vocab[token])
        else:
            result.append(vocab["<unk>"])
    return result

input_numerical_sentences = []
for sentence in input_sentences:
    input_numerical_sentences.append(
        text_to_indices(word_tokenize(sentence.lower()), vocab)
    )
#creating training sequences
training_sequence = []
for sentence in input_numerical_sentences:
    for i in range(1, len(sentence)):
        training_sequence.append(sentence[:i+1])
#padding to make sentences suitable for batch
max_len = max(len(seq) for seq in training_sequence)

padded_training_sequence = []
for seq in training_sequence:
    padded_training_sequence.append([0] * (max_len - len(seq)) + seq)

padded_training_sequence = torch.tensor(padded_training_sequence)

#splitting x and y
X = padded_training_sequence[:, :-1]
y = padded_training_sequence[:, -1]

#builing dataset class
class CustomDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = CustomDataset(X, y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

#model 
vocab_size = len(vocab)

model = LSTMModel(vocab_size)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

#training 
epochs = 50
learning_rate = 0.001

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

def calculate_accuracy(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            outputs = model(batch_x)
            _, predicted = torch.max(outputs, dim=1)

            correct += (predicted == batch_y).sum().item()
            total += batch_y.size(0)

    accuracy = correct / total * 100
    return accuracy



#training loops
for epoch in range(epochs):
    total_loss = 0

    for batch_x, batch_y in dataloader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()

        output = model(batch_x)
        loss = criterion(output, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

#accuracy
accuracy = calculate_accuracy(model, dataloader, device)
print(f"Model Accuracy: {accuracy:.2f}%")

#saving model

torch.save(model.state_dict(), "models/lstm.pth")

# save vocab
with open("models/vocab.pkl", "wb") as f:
    pickle.dump(vocab, f)
