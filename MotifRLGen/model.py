import torch
import torch.nn as nn

class ActorCritic(nn.Module):
    def __init__(self, vocab_size=20, emb_dim=32, hidden_dim=64, seq_len=10):
        super(ActorCritic, self).__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        # Amino Acid Insertion
        self.embedding = nn.Embedding(vocab_size, emb_dim)

        # LSTM Networks for Encoded Sequences
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)

        # Actor outputs action logits (one per slot × vocab_size)
        self.actor = nn.Linear(hidden_dim, seq_len * vocab_size)

        # Critic Outputs State Values
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.embedding(x)
        _, (h_n, _) = self.lstm(x)
        h_n = h_n.squeeze(0)

        policy_logits = self.actor(h_n)
        value = self.critic(h_n)

        return policy_logits, value


class ActorCriticAdvanced(nn.Module):
    def __init__(
        self,
        vocab_size=20,
        emb_dim=64,
        hidden_dim=128,
        seq_len=10,
        num_layers=2,
        num_heads=4,
        dropout=0.1
    ):
        super(ActorCriticAdvanced, self).__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        # Amino Acid Embedding Layer
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.emb_norm = nn.LayerNorm(emb_dim)

        # Bidirectional LSTM Encoder Sequence
        # A multi-layer structure designed to capture long sequence dependencies
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # BiLSTM Output Dimensions
        lstm_out_dim = hidden_dim * 2

        # Self-Attention 
        # Used to model global relationships between different sites in a sequence
        self.attn = nn.MultiheadAttention(
            embed_dim=lstm_out_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.attn_norm = nn.LayerNorm(lstm_out_dim)

        # Shared Feature Mapping Layer
        # Shared by Actor and Critic
        self.feature_proj = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )

        # Actor
        # Output the logits for each position × vocab_size
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, seq_len * vocab_size)
        )

        # Critic
        # Output the estimated value of the current state
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        """
        x: (batch_size, seq_len)
        return:
            policy_logits: (batch_size, seq_len * vocab_size)
            value: (batch_size, 1)
        """

        # amino acids embedding
        x = self.embedding(x)            # (B, T, emb_dim)
        x = self.emb_norm(x)

        # LSTM Encoding of Sequence Information
        lstm_out, _ = self.lstm(x)       # (B, T, 2 * hidden_dim)

        # Self-Attention Models Global Dependencies
        attn_out, _ = self.attn(lstm_out, lstm_out, lstm_out)
        attn_out = self.attn_norm(attn_out + lstm_out)

        # Sequence Pooling (Average Pooling)
        # Compressing Sequence Features into a Global Representation
        pooled = attn_out.mean(dim=1)    # (B, 2 * hidden_dim)

        # Shared feature extraction
        features = self.feature_proj(pooled)  # (B, hidden_dim)

        # Actor outputs policy logits
        policy_logits = self.actor(features)

        # Critic outputs state values
        value = self.critic(features)

        return policy_logits, value