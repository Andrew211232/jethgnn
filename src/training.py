import numpy as np
from torch_geometric.loader import DataLoader
from sklearn.metrics import confusion_matrix, auc, roc_curve
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import random
import models

gpu_or_cpu = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
normalization = torch.load("data/processed/normalization.pt", weights_only=True)
mean = normalization["mean"]
std = normalization["std"]

# Use quick mode for finding good hyperparameters, then switch to full dataset for final training
quick_mode = True
if quick_mode:
    training_files = "data/processed/quick_processed_training"
    validation_files = "data/processed/quick_processed_validation"
    checkpoint = "data/processed/quick_best_model.pt"
else:
    training_files = "data/processed/processed_training"
    validation_files = "data/processed/processed_validation"
    checkpoint = "data/processed/best_model.pt"

test_mode = False

random.seed(12345)
np.random.seed(12345)
torch.manual_seed(12345)
EPOCHS = 14
model = models.JetClassHGNN(mean, std)
model = model.to(gpu_or_cpu)
best_model = models.EarlyStopping(patience=5, delta_min=1e-4)

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
loss_function = nn.CrossEntropyLoss()

train_losses = []
train_accuracies = []
validation_losses = []
validation_accuracies = []

for epoch in range(EPOCHS):
    # Training Phase
    model.train()
    train_loss = 0
    train_graphs = 0
    train_correct = 0
    train_total = 0
    training_graph_list = models.load_random_chunks(training_files)
    for graph in training_graph_list:
        if not graph:
            continue
        loader = DataLoader(graph, batch_size = 8, shuffle=True)
        for batch in loader:
            batch = batch.to(gpu_or_cpu)
            optimizer.zero_grad()
            output = model(batch)
            prediction = output.argmax(dim=1)
            targets = batch.y.view(-1)
            loss = loss_function(output, targets)
            loss.backward()
            optimizer.step()
            train_graphs += batch.num_graphs
            train_loss += loss.item() * batch.num_graphs
            train_correct += (prediction == targets).sum().item()
            train_total += len(targets)
    train_loss /= train_graphs
    train_accuracies.append(train_correct / train_total)

    # Validation Stage
    model.eval()
    validation_loss = 0
    correct = 0
    total = 0
    validation_graphs = 0
    validation_graph_list = models.load_random_chunks(validation_files)
    with torch.no_grad():
        for graph in validation_graph_list:
            if not graph:
                continue
            loader = DataLoader(graph, batch_size = 8, shuffle=False)
            for batch in loader:
                batch = batch.to(gpu_or_cpu)
                output = model(batch)
                targets = batch.y.view(-1)
                validation_loss += loss_function(output, targets).item() * batch.num_graphs
                validation_graphs += batch.num_graphs
                prediction = output.argmax(dim=1)
                correct += (prediction == targets).sum().item()
                total += len(targets)
        validation_loss /= validation_graphs
        if validation_loss < best_model.best_model - best_model.delta_min:
            torch.save(model.state_dict(), checkpoint)
        best_model(validation_loss)
    print(f"Epoch {epoch}   ", f"training loss: {train_loss:.4f}   ", f"training accuracy: {train_correct/train_total:.4f}   ",f"validation loss: {validation_loss:.4f}   ", f"validation accuracy: {correct/total:.4f}")
    train_losses.append(train_loss)
    validation_losses.append(validation_loss)
    validation_accuracies.append(correct / total)
    if best_model.early_stop:
        print(f"Early Stopping at {EPOCHS}")
        break
# Testing Phase
if test_mode:
    model.load_state_dict(torch.load(checkpoint, map_location=gpu_or_cpu, weights_only=True))
    model.eval()
    testing_loss = 0
    test_correct = 0
    test_total = 0
    test_graphs = 0
    test_probabilities = []
    test_predictions = []
    test_targets = []
    testing_graph_list = models.load_random_chunks("data/processed/processed_testing")
    with torch.no_grad():
        for graph in testing_graph_list:
            if not graph:
                continue
            loader = DataLoader(graph, batch_size = 8, shuffle=False)
            for batch in loader:
                batch = batch.to(gpu_or_cpu)
                output = model(batch)
                targets = batch.y.view(-1)
                testing_loss += loss_function(output, targets).item() * batch.num_graphs
                test_graphs += batch.num_graphs
                test_probabilities.append(nn.Softmax(dim=1)(output).detach().cpu().numpy())
                prediction = output.argmax(dim=1)
                test_predictions.extend(prediction.detach().cpu().numpy())
                test_targets.extend(targets.detach().cpu().numpy())
                test_correct += (prediction == targets).sum().item()
                test_total += len(targets)
    testing_loss /= test_graphs
    test_probabilities = np.concatenate(test_probabilities, axis=0)
    test_targets = np.array(test_targets)
    tpr = {}
    fpr = {}
    roc_auc = {}
    for i in range(10):
        targets_binary = (test_targets == i).astype(int)
        fpr[i], tpr[i], _ = roc_curve(targets_binary, test_probabilities[:,i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    for i, target in enumerate(normalization["class_names"]):
        print (f"{target:15s}: AUC = {roc_auc[i]:.4f}")
    print(
        f"Test loss: {testing_loss:.4f}    "
        f"Test accuracy: {test_correct/test_total:.4f}"
    )

# Training Loss vs Validation Loss
plt.figure(figsize=(8,5))
plt.plot(train_losses, label="Training Loss")
plt.plot(validation_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss vs Validation Loss")
plt.legend()
plt.grid()
plt.savefig('outputs/loss.png', dpi=300)

# Training and Validation Accuracy
plt.figure(figsize=(8,5))
plt.plot(validation_accuracies, label='Validation')
plt.plot(train_accuracies, label='Training')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid()
plt.savefig('outputs/accuracy.png', dpi=300)

if test_mode:
    # Confusion Matrix
    classes = normalization["class_names"]
    cm = confusion_matrix(test_targets, test_predictions, labels = range(len(classes)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(8,8))
    plt.imshow(cm_norm, vmin=0, vmax=1)
    plt.colorbar()
    plt.xticks(range(10), classes, rotation=45)
    plt.yticks(range(10), classes)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig('outputs/confusion_matrix.png', dpi=300)

    # Per-Class Accuracy
    per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
    for name, acc in zip(classes, per_class_accuracy):
        print(f"{name:15s}: {acc:.3f}")
    plt.figure(figsize=(10,5))
    plt.bar(classes, per_class_accuracy)
    plt.xticks(rotation=45)
    plt.ylabel("Accuracy")
    plt.ylim(0,1)
    plt.title("Per Class Accuracy")
    plt.grid(axis="y")
    plt.savefig('outputs/per_class_accuracy.png', dpi=300)

    # ROC and AUC metrics
    plt.figure(figsize=(10,8))
    for i, target in enumerate(normalization["class_names"]):
        plt.plot(fpr[i], tpr[i], label=f"{target} (AUC = {roc_auc[i]:.3f})")
    plt.plot([0,1],[0,1], linestyle="--", label="Random Classifier")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.xlim([0, 1])
    plt.ylim([0,1])
    plt.tight_layout()
    plt.savefig('outputs/ROC.png', dpi=300)

    # Predicted Score Histogram
    plt.figure(figsize=(10,8))
    for i, target in enumerate(normalization["class_names"]):
        class_scores = test_probabilities[test_targets == i, i]
        plt.hist(class_scores, bins=50, range=(0,1), alpha=0.4, density=True, label=target)
    plt.title("Predicted Scores")
    plt.ylabel("Probability Density")
    plt.xlabel("Predicted Probability")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('outputs/score_histogram.png', dpi=300)
