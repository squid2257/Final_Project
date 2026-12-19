"""학습과 예측 함수"""
import numpy as np
import torch
import torch.nn as nn

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEEDS = [42, 123, 2024, 1, 2, 3, 4, 5, 6, 7]
torch.set_num_threads(2)     # 스레드 수에 따라 LSTM 결과가 달라져서 고정


def train(make_model, X, y, seed, epochs=EPOCHS, clip=None):
    torch.manual_seed(seed)
    X, y = torch.from_numpy(X).float(), torch.from_numpy(y).long()
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(X)).split(BATCH_SIZE):
            opt.zero_grad()
            loss_fn(model(X[idx]), y[idx]).backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
    return model.eval()


def predict_clip(model, pieces):
    # 조각이 여러 개면 확률을 평균
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(pieces).float()), 1).mean(0).numpy()


def train_and_save(dataset_dir, checkpoint_dir, name, make_model):
    checkpoint_dir.mkdir(exist_ok=True)
    for path in sorted(dataset_dir.glob(f"{name}_seed*.npz")):
        seed = int(path.stem.split("seed")[1])
        d = np.load(path)
        model = train(lambda: make_model(d["X"].shape), d["X"], d["y"], seed)
        with torch.no_grad():
            acc = (model(torch.from_numpy(d["X"]).float()).argmax(1).numpy() == d["y"]).mean()
        out = checkpoint_dir / f"{name}_seed{seed}.pth"
        torch.save(model.state_dict(), out)
        print(f"저장: {out.name}  입력 {d['X'].shape}  학습 정확도 {acc:.3f}")
