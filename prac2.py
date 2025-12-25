import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

url = "https://gist.githubusercontent.com/tijptjik/9408623/raw/wine.csv"
data = pd.read_csv(url)
X = data[["Alcohol", "Malic.acid", "Ash", "Acl", "Mg", "Phenols", "Flavanoids", "Nonflavanoid.phenols", "Proanth", "Color.int", "Hue", "OD", "Proline"]].values
y = data[["Wine"]].values - 1

scaler = StandardScaler()
X = scaler.fit_transform(X)

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long).squeeze()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = nn.Sequential(
    nn.Linear(13, 16),
    nn.ReLU(),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 3)
)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr = 0.01)

epochs = 1000

for epoch in range(epochs):
    output = model(X_train)
    loss = criterion(output, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"EPOCH : {epoch} | LOSS : {loss}")


with torch.no_grad():
    train_pred = torch.argmax(model(X_train), dim=1)
    train_acc = (train_pred == y_train).float().mean()

    test_pred = torch.argmax(model(X_test), dim=1)
    test_acc = (test_pred == y_test).float().mean()

    print(f"Train Acc: {train_acc*100:.2f}%")
    print(f"Test  Acc: {test_acc*100:.2f}%")
