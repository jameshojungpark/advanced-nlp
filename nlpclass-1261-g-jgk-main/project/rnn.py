from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import preprocessing

df = preprocessing.clean_df(preprocessing.df).dropna(subset=["CleanComment", "Label"]).copy()
train_df, val_df, test_df = preprocessing.split_data(df)

PAD_TOKEN, UNK_TOKEN = "<PAD>", "<UNK>"
counts = Counter()
for text in train_df["CleanComment"]:
    counts.update(str(text).lower().split())

vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
for word, freq in counts.items():
    if freq >= 2:
        vocab[word] = len(vocab)

MAX_LEN = 256


def encode_text(text, vocab, max_len=MAX_LEN):
    tokens = str(text).lower().split()[:max_len]
    ids = [vocab.get(tok, vocab[UNK_TOKEN]) for tok in tokens]
    if len(ids) < max_len:
        ids += [vocab[PAD_TOKEN]] * (max_len - len(ids))
    return ids


class CommentDataset(Dataset):
    def __init__(self, dataframe, vocab, max_len=MAX_LEN):
        self.texts = dataframe["CleanComment"].tolist()
        self.labels = dataframe["Label"].astype(int).tolist()
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = torch.tensor(encode_text(self.texts[idx], self.vocab, self.max_len), dtype=torch.long)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


train_loader = DataLoader(CommentDataset(train_df, vocab), batch_size=128, shuffle=True)
val_loader = DataLoader(CommentDataset(val_df, vocab), batch_size=128, shuffle=False)


class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_classes=3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        emb = self.drop(self.embedding(x))
        _, (h_n, _) = self.lstm(emb)
        feat = torch.cat((h_n[-2], h_n[-1]), dim=1)
        return self.fc(self.drop(feat))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SentimentLSTM(vocab_size=len(vocab)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(1, 8):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item() * y.size(0)

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    print(
        f"Epoch {epoch}/7 | "
        f"Train Loss: {train_loss / len(train_df):.4f} | "
        f"Val Acc: {correct / total:.4f}"
    )
