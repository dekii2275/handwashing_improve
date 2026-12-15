"""Bước 3 - Ba kiến trúc đúng theo Bảng 1-3 và Mục 3.6 bài báo."""

from torch import nn

from reproduction.common import NUM_CLASSES

DROPOUT = 0.2


class PaperLSTM(nn.Module):
    """Bảng 1: 2-3 lớp LSTM, hidden 64/128, dropout 0.2 -> FC(7) trên trạng thái ẩn cuối."""

    def __init__(self, input_dim, hidden=64, layers=2):
        super().__init__()
        self.rnn = nn.LSTM(
            input_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=DROPOUT if layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(hidden, NUM_CLASSES)

    def forward(self, x):
        _, (h, _) = self.rnn(x)
        return self.fc(self.drop(h[-1]))


class PaperGRU(nn.Module):
    """Bảng 2: 1-2 lớp GRU, hidden 128/256 -> Linear(128)+ReLU+Dropout(0.2)+Linear(7)."""

    def __init__(self, input_dim, hidden=128, layers=2):
        super().__init__()
        self.rnn = nn.GRU(
            input_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=DROPOUT if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, 128), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):
        _, h = self.rnn(x)
        return self.head(h[-1])


class PaperCNN(nn.Module):
    """Bảng 3 + Mục 3.6: Conv1D(filters, kernel) + ReLU + Dropout(0.2) mỗi lớp,
    gộp thời gian bằng adaptive average pooling (Bảng 3 ghi "max pooling" -> tùy chọn),
    đầu phân loại Linear(64)+ReLU+Dropout+Linear(7). Không có BatchNorm."""

    def __init__(self, input_dim, filters=64, kernel=3, layers=2, pooling="avg"):
        super().__init__()
        blocks, c = [], input_dim
        for _ in range(layers):
            blocks += [
                nn.Conv1d(c, filters, kernel, padding=kernel // 2),
                nn.ReLU(),
                nn.Dropout(DROPOUT),
            ]
            c = filters
        self.conv = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1) if pooling == "avg" else nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(filters, 64), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(64, NUM_CLASSES)
        )

    def forward(self, x):  # x: (B, T, D) -> chuyển chiều đặc trưng thành kênh
        return self.head(self.pool(self.conv(x.transpose(1, 2))).squeeze(-1))


def build_model(cfg: dict, input_dim: int) -> nn.Module:
    arch = cfg["arch"]
    if arch == "lstm":
        return PaperLSTM(input_dim, cfg["hidden"], cfg["layers"])
    if arch == "gru":
        return PaperGRU(input_dim, cfg["hidden"], cfg["layers"])
    if arch == "cnn":
        return PaperCNN(
            input_dim, cfg["filters"], cfg["kernel"], cfg["layers"], cfg.get("pooling", "avg")
        )
    raise ValueError(arch)
