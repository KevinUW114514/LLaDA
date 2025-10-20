import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "GSAI-ML/LLaDA-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()

sentences = [
    "Tell what is the definition of machine learning?",
    "Machine learning is an exciting and rapidly evolving field that has the potential to revolutionize many aspects of our lives. It enables computers to learn from data, speak from experience, and make decisions based on that knowledge. This capability can lead to significant advancements in various industries, including healthcare, finance, transportation, and more. It can help us solve complex problems, improve efficiency, and drive innovation. However, it also comes with challenges and ethical considerations, such as data privacy, bias, and accountability. Therefore, it's important to approach machine learning with a critical and responsible mindset, ensuring that it benefits society while minimizing potential negative impacts."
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
print(f"Cosine similarity between the two sentences: {similarity[0,1].item():.4f}")
