import pickle
import torch
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "GSAI-ML/LLaDA-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()

print("=" * 80)
sentences = [
    "Tell what is the definition of machine learning?",
    "Is LoveLive the best anime ever made? Explain why."
]

# Tokenize both at once
inputs = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True).to(device)

with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True)
    last_hidden_state = outputs.hidden_states[-1]  # (batch, seq_len, hidden_dim)

# Mean pooling (mask-aware)
attention_mask = inputs.attention_mask
masked_embeddings = last_hidden_state * attention_mask.unsqueeze(-1)
sentence_embeddings = masked_embeddings.sum(1) / attention_mask.sum(1, keepdim=True)

# Normalize for cosine similarity
sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)

# Compute cosine similarity
similarity = torch.matmul(sentence_embeddings, sentence_embeddings.T)
print(f"Cosine similarity between the two inputs: {similarity[0,1].item():.4f}")


# Load both traces
trace1 = pickle.load(open("trace1.pkl", "rb"))
trace2 = pickle.load(open("trace5.pkl", "rb"))

# Ensure same length
assert len(trace1) == len(trace2), "Traces must have the same length."
n_steps = len(trace1)

# Lists to collect data for plotting
steps_list = []
sims_list = []

# Compute cosine similarity at every step, but print only every 20th
for step in range(n_steps):
    v1 = trace1[step]
    v2 = trace2[step]

    # Ensure both are tensors on same device
    if not isinstance(v1, torch.Tensor):
        v1 = torch.tensor(v1)
    if not isinstance(v2, torch.Tensor):
        v2 = torch.tensor(v2)

    cosine_sim = torch.nn.functional.cosine_similarity(v1, v2, dim=0)

    # Store for plotting
    steps_list.append(step)
    sims_list.append(cosine_sim.item())

    # Print every 20th
    if step % 20 == 0:
        print(f"Step {step:3d}: Cosine similarity = {cosine_sim.item():.4f}")

# Scatter plot with trend line
plt.figure(figsize=(8, 5))
plt.scatter(steps_list, sims_list, s=15, alpha=0.6, label='Cosine Similarity')

# Fit and plot a simple linear trend line
z = np.polyfit(steps_list, sims_list, 1)
p = np.poly1d(z)
plt.plot(steps_list, p(steps_list), color='red', linewidth=2, label='Trend Line')

plt.title("Cosine Similarity over Steps")
plt.xlabel("Step")
plt.ylabel("Cosine Similarity")
plt.legend()
plt.tight_layout()
plt.savefig("cosine_similarity_trend.png")
