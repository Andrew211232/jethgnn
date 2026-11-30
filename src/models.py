import torch
import glob, os
from torch_geometric.nn import global_mean_pool, HypergraphConv
from torch_geometric.data import Data
import torch.nn as nn
import random

def load_random_chunks(directory, chunks_per_group=10):
    files = sorted(glob.glob(os.path.join(directory, "*.pt")))
    random.shuffle(files)
    if not files:
            raise FileNotFoundError("No files to load")
    for first in range(0, len(files), chunks_per_group):
        graph_output = []
        for file in files[first:first + chunks_per_group]:
            graph_output.extend(torch.load(file, weights_only=False))
        random.shuffle(graph_output)
        yield graph_output

# new class needed to deal with the nature of the hyperedge array
class HypergraphData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "hyperedge_index":
            return value.new_tensor([[self.num_nodes], [self.num_hyperedges]])
        return super().__inc__(key, value, *args, **kwargs)


class EarlyStopping: # I could also implement this directly into the code
    def __init__(self, patience, delta_min):
        self.patience = patience
        self.delta_min = delta_min
        self.count = 0
        self.best_model = float("inf")
        self.early_stop = False
    def __call__(self, validation_loss):
        if validation_loss < self.best_model - self.delta_min:
            self.best_model = validation_loss
            self.count = 0
        else:
            self.count += 1
            if self.count >= self.patience:
                self.early_stop = True


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())
    def forward(self, x):
        return (x-self.mean) / self.std

class JetClassHGNN(nn.Module):
    def __init__(self, input_mean, input_std, starting_size = 16, hidden_layer_size = 64, classes = 10, dropout_rate = 0.3):
        super().__init__()
        self.input_to_hidden = nn.Linear(starting_size, hidden_layer_size)
        self.send_messages_1 = HypergraphConv(hidden_layer_size, hidden_layer_size)
        self.send_messages_2 = HypergraphConv(hidden_layer_size, hidden_layer_size)
        self.dropout = nn.Dropout(dropout_rate)
        self.hidden_to_classes = nn.Linear(hidden_layer_size, classes)
        self.normalize = Normalize(input_mean, input_std)

    def forward(self, data):
        x = self.normalize(data.x)
        hyperedge_index = data.hyperedge_index
        batch = data.batch
        x = torch.relu(self.input_to_hidden(x))
        x = torch.relu(self.send_messages_1(x, hyperedge_index))
        x = self.dropout(x)
        x = self.send_messages_2(x, hyperedge_index)
        x = global_mean_pool(x, batch)
        x = self.hidden_to_classes(x)

        return x
