"""Generate the original, Colab-ready C3 notebook."""

from pathlib import Path
import sys

import nbformat as nbf


def md(source):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source):
    return nbf.v4.new_code_cell(source.strip())


cells = [
    md(r"""
# C3 — Image Captioning with a CNN Encoder and an LSTM Decoder

**AI-101 Introduction to Artificial Intelligence | Fall 2026**  
**Student:** Talha Sajjad · **Roll number:** 70175964 · **Section:** B

This notebook uses Flickr8k and splits by image into exactly **6,000 train / 1,000 validation / 1,091 test images**. All five captions for an image remain in its one split. Model 1 uses a frozen ImageNet ResNet-50 and a merge decoder; Model 2 adds attention over the ResNet-50 spatial feature map. Both models are compared with greedy decoding and beam search (k=3 and k=5), using corpus BLEU-1 to BLEU-4 against all five references.

## Run this notebook in Google Colab (GPU required)

1. Upload this notebook to Colab (or clone the assignment repository) and choose **Runtime → Change runtime type → T4 GPU**.
2. Mount Drive when prompted so extracted CNN features and checkpoints can survive a disconnected runtime.
3. Add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab Secrets, or attach the dataset in a Kaggle Notebook. Do not paste credentials into notebook cells or commit them.
4. Run cells from top to bottom. The Kaggle dataset is about 1.12 GB; the ResNet-50 spatial feature cache is also large. Keep both in Drive or Colab storage, never in Git.
5. After training, download the executed notebook and copy the generated figures/results to `C3_Image_Captioning/figures/`. Training time and device are printed from the actual run.

The current local machine has CPU-only PyTorch and no CUDA device. In that environment, the data preparation cells execute, but the notebook intentionally skips feature extraction and training and prints that those results are pending. No model result is fabricated.
"""),
    code(r"""
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from IPython.display import display
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50
import nltk
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction
import sklearn

SEED = 42
MIN_WORD_FREQUENCY = 5
EMBEDDING_DIM = 256
HIDDEN_DIM = 512
BATCH_SIZE = 64
MAX_EPOCHS = 20
EARLY_STOPPING_PATIENCE = 3
LEARNING_RATE = 1e-3
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

IS_COLAB = "google.colab" in sys.modules
if IS_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

cwd = Path.cwd()
TASK_DIR = cwd / "C3_Image_Captioning" if (cwd / "C3_Image_Captioning").is_dir() else cwd
if IS_COLAB:
    OUTPUT_ROOT = Path("/content/drive/MyDrive/AI101_C3")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
else:
    OUTPUT_ROOT = Path(tempfile.gettempdir()) / "AI101_C3_outputs"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURES = TASK_DIR / "figures" if (TASK_DIR / "figures").exists() else OUTPUT_ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
CACHE_DIR = OUTPUT_ROOT / "feature_cache"
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

def locate_data():
    roots = [
        TASK_DIR / "data" / "raw",
        Path("/content/data/flickr8k"),
        Path("/content/data"),
        Path("/kaggle/input/flickr8k"),
        Path("/kaggle/input/flickr8k-dataset"),
    ]
    for root in roots:
        if not root.exists():
            continue
        caption_files = list(root.rglob("captions.txt"))
        image_dirs = [p for p in [root / "Images", *root.glob("**/Images")] if p.is_dir()]
        if caption_files:
            return caption_files[0], (image_dirs[0] if image_dirs else None)
    return None, None

CAPTION_PATH, IMAGES_DIR = locate_data()
if IS_COLAB and (CAPTION_PATH is None or IMAGES_DIR is None):
    try:
        from google.colab import userdata
        kaggle_username = userdata.get("KAGGLE_USERNAME")
        kaggle_key = userdata.get("KAGGLE_KEY")
        if kaggle_username and kaggle_key:
            kaggle_dir = Path.home() / ".kaggle"
            kaggle_dir.mkdir(parents=True, exist_ok=True)
            kaggle_file = kaggle_dir / "kaggle.json"
            kaggle_file.write_text(json.dumps({"username": kaggle_username, "key": kaggle_key}), encoding="utf-8")
            os.chmod(kaggle_file, 0o600)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)
            download_dir = Path("/content/data/flickr8k")
            download_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, "-m", "kaggle", "datasets", "download", "-d", "adityajn105/flickr8k", "-p", str(download_dir), "--unzip"], check=True)
            CAPTION_PATH, IMAGES_DIR = locate_data()
        else:
            print("Colab Kaggle secrets not found. Add KAGGLE_USERNAME and KAGGLE_KEY in Colab Secrets or attach the dataset in Kaggle Notebook.")
    except Exception as exc:
        print(f"Automatic Kaggle download could not finish: {type(exc).__name__}: {exc}. Attach/download the dataset and rerun this cell.")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | torchvision {torchvision.__version__} | scikit-learn {sklearn.__version__}")
print(f"Platform: {platform.platform()} | seed={SEED} | device={DEVICE}")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Caption file:", CAPTION_PATH)
print("Image directory:", IMAGES_DIR)
print("Output root:", OUTPUT_ROOT)
"""),
    md("## 1. Dataset Used, Split, and Caption Preprocessing\n\nFlickr8k pairs each image with five human-written captions. We clean captions by lowercasing and replacing punctuation with spaces, then add `<start>` and `<end>`. The image split is made before any model fitting; vocabulary counts are fitted on training captions only. `<pad>` is index 0, `<unk>` is index 1, and unknown words map to `<unk>`."),
    code(r"""
if CAPTION_PATH is None:
    print("Caption file is unavailable. Follow C3_Image_Captioning/data/README.md before running data preparation.")
    captions_df = None
else:
    captions_df = pd.read_csv(CAPTION_PATH)
    if not {"image", "caption"}.issubset(captions_df.columns):
        raise ValueError(f"Expected columns 'image' and 'caption'; found {captions_df.columns.tolist()}")
    captions_df = captions_df[["image", "caption"]].dropna().copy()
    captions_df["image"] = captions_df["image"].astype(str)
    captions_df["caption"] = captions_df["caption"].astype(str)
    caption_groups_raw = captions_df.groupby("image")["caption"].apply(list).to_dict()
    image_ids = sorted(caption_groups_raw)
    per_image = captions_df.groupby("image").size()
    assert len(image_ids) == 8091, f"Expected 8,091 images, got {len(image_ids)}"
    assert (per_image == 5).all(), "Every image must have exactly five captions."
    assert len(captions_df) == 40455, f"Expected 40,455 captions, got {len(captions_df)}"

    rng = np.random.default_rng(SEED)
    shuffled_ids = np.array(image_ids, dtype=object)
    rng.shuffle(shuffled_ids)
    train_ids = shuffled_ids[:6000].tolist()
    val_ids = shuffled_ids[6000:7000].tolist()
    test_ids = shuffled_ids[7000:].tolist()
    assert (len(train_ids), len(val_ids), len(test_ids)) == (6000, 1000, 1091)
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)
    split_ids = {"train": train_ids, "validation": val_ids, "test": test_ids}
    split_path = OUTPUT_ROOT / "image_split_seed42.json"
    split_path.write_text(json.dumps(split_ids, indent=2), encoding="utf-8")
    print(f"Images: {len(image_ids):,} | captions: {len(captions_df):,} | captions per image: {per_image.min()}–{per_image.max()}")
    print(f"Image-level split: train={len(train_ids):,}, validation={len(val_ids):,}, test={len(test_ids):,}")
    if IMAGES_DIR is not None:
        found_images = {p.name for p in IMAGES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        assert set(image_ids) == found_images, f"caption/image filename mismatch: captions-only={len(set(image_ids) - found_images)}, images-only={len(found_images - set(image_ids))}"
        print(f"Image files found and verified: {len(found_images):,}")

def clean_caption(text):
    text = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()

SPECIAL_TOKENS = ["<pad>", "<unk>", "<start>", "<end>"]
if captions_df is not None:
    caption_groups = {
        image: [clean_caption(c) for c in caption_groups_raw[image]]
        for image in image_ids
    }
    train_caption_texts = [c for image in train_ids for c in caption_groups[image]]
    all_caption_lengths = np.array([len(clean_caption(c).split()) for c in captions_df["caption"]])
    train_tokens = [word for text in train_caption_texts for word in text.split()]
    token_counts = Counter(train_tokens)
    vocab_before = len(token_counts)
    kept_words = sorted([word for word, count in token_counts.items() if count >= MIN_WORD_FREQUENCY])
    itos = SPECIAL_TOKENS + kept_words
    stoi = {word: i for i, word in enumerate(itos)}
    vocab_after_lexical = len(kept_words)
    MAX_CAPTION_LENGTH = max(len(text.split()) for text in train_caption_texts) + 2
    print(f"Vocabulary before min-frequency cutoff: {vocab_before:,} lexical tokens")
    print(f"Vocabulary after min-frequency cutoff {MIN_WORD_FREQUENCY}: {vocab_after_lexical:,} lexical tokens ({len(itos):,} indices including four special tokens)")
    print(f"Maximum caption length used: {MAX_CAPTION_LENGTH} tokens including <start>/<end>")
    print("Most frequent training words:")
    display(pd.DataFrame(token_counts.most_common(20), columns=["word", "count"]))

    split_stats = pd.DataFrame({
        "split": ["train", "validation", "test"],
        "images": [len(train_ids), len(val_ids), len(test_ids)],
        "captions": [5 * len(train_ids), 5 * len(val_ids), 5 * len(test_ids)],
    })
    display(split_stats)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(all_caption_lengths, bins=range(0, int(all_caption_lengths.max()) + 2),
            color="#4C78A8", edgecolor="white", align="left")
    ax.set(title="Flickr8k caption-length distribution", xlabel="Words per cleaned caption", ylabel="Number of captions")
    fig.tight_layout()
    fig.savefig(FIGURES / "c3_caption_length_distribution.png", dpi=180, bbox_inches="tight")
    plt.show()

    def encode_caption(text):
        words = clean_caption(text).split()[:MAX_CAPTION_LENGTH - 2]
        sequence = [stoi["<start>"]] + [stoi.get(w, stoi["<unk>"]) for w in words] + [stoi["<end>"]]
        sequence += [stoi["<pad>"]] * (MAX_CAPTION_LENGTH - len(sequence))
        return np.asarray(sequence, dtype=np.int64)

    references_tokenized = {
        image: [clean_caption(c).split() for c in caption_groups[image]]
        for image in image_ids
    }
    print("Vocabulary and captions are prepared. Tokens from validation/test captions never add vocabulary entries.")
"""),
    md(r"""
## 2. Model Architectures and Training Settings

**Frozen encoder:** ImageNet-pretrained ResNet-50, with convolutional layers frozen. Its layer-4 map has 2,048 channels and 7×7 locations. The feature map is cached once per image as float16 to avoid repeating CNN extraction; Model 1 uses its spatial mean, while Model 2 attends over its 49 spatial locations.

**Model 1 — merge decoder:** map mean → dense image vector; caption prefix → learned embedding → LSTM; concatenate the image vector with each LSTM output → vocabulary logits.

**Model 2 — spatial attention variation:** the same frozen CNN map is projected to attention keys; an LSTMCell decoder uses its current hidden state to weight the 7×7 image locations, then combines the attended context with the decoder state to predict the next word.

Both use `<pad>/<unk>/<start>/<end>`, the training-only minimum-frequency-5 vocabulary, maximum caption length from the training split, Adam (`lr=0.001`), batch size 64, up to 20 epochs, and early stopping after 3 epochs without validation-loss improvement. Checkpoints and the feature cache are stored outside the repository.
"""),
    code(r"""
class MergeCaptioner(nn.Module):
    def __init__(self, vocab_size, cnn_dim=2048, embedding_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_DIM, pad_idx=0):
        super().__init__()
        self.image_projection = nn.Linear(cnn_dim, hidden_dim)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, spatial_map, decoder_input):
        image_vector = spatial_map.mean(dim=(-1, -2))
        image_embedding = torch.relu(self.image_projection(image_vector))
        caption_embedding = self.embedding(decoder_input)
        sequence, _ = self.lstm(caption_embedding)
        image_repeated = image_embedding.unsqueeze(1).expand(-1, sequence.size(1), -1)
        return self.output(self.dropout(torch.cat([sequence, image_repeated], dim=-1)))

class AttentionCaptioner(nn.Module):
    def __init__(self, vocab_size, cnn_dim=2048, embedding_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_DIM, attention_dim=256, pad_idx=0):
        super().__init__()
        self.key = nn.Linear(cnn_dim, attention_dim)
        self.query = nn.Linear(hidden_dim, attention_dim)
        self.attention_score = nn.Linear(attention_dim, 1)
        self.image_to_hidden = nn.Linear(cnn_dim, hidden_dim)
        self.image_to_cell = nn.Linear(cnn_dim, hidden_dim)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm_cell = nn.LSTMCell(embedding_dim, hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(hidden_dim + cnn_dim, vocab_size)

    def forward(self, spatial_map, decoder_input):
        batch, channels, height, width = spatial_map.shape
        spatial = spatial_map.flatten(2).transpose(1, 2)
        keys = self.key(spatial)
        pooled = spatial.mean(dim=1)
        hidden = torch.tanh(self.image_to_hidden(pooled))
        cell = torch.tanh(self.image_to_cell(pooled))
        logits = []
        for t in range(decoder_input.size(1)):
            token_embedding = self.embedding(decoder_input[:, t])
            hidden, cell = self.lstm_cell(token_embedding, (hidden, cell))
            query = self.query(hidden).unsqueeze(1)
            weights = torch.softmax(self.attention_score(torch.tanh(keys + query)).squeeze(-1), dim=1)
            context = torch.sum(weights.unsqueeze(-1) * spatial, dim=1)
            logits.append(self.output(self.dropout(torch.cat([hidden, context], dim=-1))))
        return torch.stack(logits, dim=1)

print("Model 1:", MergeCaptioner.__name__, "| Model 2 variation: attention over frozen ResNet-50 spatial feature map")
"""),
    code(r"""
# Architecture sanity check: tensor dimensions and finite logits before any real training.
sample_map = torch.zeros((2, 2048, 7, 7), dtype=torch.float32, device=DEVICE)
sample_vocab_size = len(itos) if captions_df is not None else 16
sample_prefix = torch.full((2, 4), 1, dtype=torch.long, device=DEVICE)
sample_prefix[:, 0] = 2
model1_smoke = MergeCaptioner(sample_vocab_size).to(DEVICE).eval()
model2_smoke = AttentionCaptioner(sample_vocab_size).to(DEVICE).eval()
with torch.inference_mode():
    logits1 = model1_smoke(sample_map, sample_prefix)
    logits2 = model2_smoke(sample_map, sample_prefix)
assert logits1.shape == (2, 4, sample_vocab_size)
assert logits2.shape == (2, 4, sample_vocab_size)
assert torch.isfinite(logits1).all() and torch.isfinite(logits2).all()
print("Model output sanity check passed:", tuple(logits1.shape), tuple(logits2.shape))
del sample_map, sample_prefix, model1_smoke, model2_smoke, logits1, logits2
"""),
    code(r"""
class ImagePathDataset(Dataset):
    def __init__(self, ids, image_dir, transform):
        self.ids = ids
        self.image_dir = Path(image_dir)
        self.transform = transform
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, idx):
        image_id = self.ids[idx]
        with Image.open(self.image_dir / image_id) as image:
            image = image.convert("RGB")
            return self.transform(image), idx

class FeatureCaptionDataset(Dataset):
    def __init__(self, pairs, ids, feature_path):
        self.pairs = pairs
        self.id_to_row = {image: i for i, image in enumerate(ids)}
        self.features = np.load(feature_path, mmap_mode="r")
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, index):
        image_id, caption = self.pairs[index]
        feature = np.asarray(self.features[self.id_to_row[image_id]], dtype=np.float32)
        tokens = encode_caption(caption)
        return torch.from_numpy(feature), torch.from_numpy(tokens[:-1].copy()), torch.from_numpy(tokens[1:].copy())

def build_resnet_feature_extractor():
    weights = ResNet50_Weights.DEFAULT
    backbone = resnet50(weights=weights)
    cnn = nn.Sequential(
        backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
        backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
    )
    cnn.eval()
    for parameter in cnn.parameters():
        parameter.requires_grad = False
    return cnn.to(DEVICE), weights.transforms()

def extract_and_cache_features(ids, image_dir):
    feature_path = CACHE_DIR / "resnet50_layer4_spatial_float16.npy"
    meta_path = CACHE_DIR / "resnet50_layer4_spatial_meta.json"
    if feature_path.exists() and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata.get("image_ids") == ids and tuple(metadata.get("shape", [])) == (len(ids), 2048, 7, 7):
            print("Using cached frozen-CNN features:", feature_path)
            return feature_path
    cnn, image_transform = build_resnet_feature_extractor()
    image_loader = DataLoader(
        ImagePathDataset(ids, image_dir, image_transform), batch_size=64,
        shuffle=False, num_workers=2, pin_memory=(DEVICE.type == "cuda"),
    )
    features = np.lib.format.open_memmap(
        feature_path, mode="w+", dtype=np.float16, shape=(len(ids), 2048, 7, 7)
    )
    cnn.eval()
    started = time.perf_counter()
    with torch.inference_mode():
        for batch_images, rows in image_loader:
            batch_images = batch_images.to(DEVICE, non_blocking=True)
            spatial = cnn(batch_images)
            assert tuple(spatial.shape[1:]) == (2048, 7, 7)
            features[rows.numpy()] = spatial.cpu().numpy().astype(np.float16)
    features.flush()
    del features, cnn
    metadata = {"image_ids": ids, "shape": [len(ids), 2048, 7, 7], "dtype": "float16", "seed": SEED}
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    print(f"Cached spatial features for {len(ids):,} images in {time.perf_counter()-started:.1f}s: {feature_path}")
    return feature_path

def make_caption_pairs(ids):
    return [(image, caption) for image in ids for caption in caption_groups[image]]

def make_loader(ids, feature_path, shuffle):
    dataset = FeatureCaptionDataset(make_caption_pairs(ids), image_ids, feature_path)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0,
                      pin_memory=(DEVICE.type == "cuda"))

def train_caption_model(model, model_name, train_loader, val_loader):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=stoi["<pad>"])
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    patience_left = EARLY_STOPPING_PATIENCE
    history = {"train_loss": [], "val_loss": []}
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        train_tokens = 0
        for spatial, decoder_input, target in train_loader:
            spatial = spatial.to(DEVICE, non_blocking=True)
            decoder_input = decoder_input.to(DEVICE, non_blocking=True)
            target = target.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(spatial, decoder_input)
            loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            valid_tokens = int((target != stoi["<pad>"]).sum().item())
            train_loss_sum += float(loss.item()) * valid_tokens
            train_tokens += valid_tokens
        train_loss = train_loss_sum / max(train_tokens, 1)

        model.eval()
        val_loss_sum = 0.0
        val_tokens = 0
        with torch.inference_mode():
            for spatial, decoder_input, target in val_loader:
                spatial = spatial.to(DEVICE, non_blocking=True)
                decoder_input = decoder_input.to(DEVICE, non_blocking=True)
                target = target.to(DEVICE, non_blocking=True)
                logits = model(spatial, decoder_input)
                loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
                valid_tokens = int((target != stoi["<pad>"]).sum().item())
                val_loss_sum += float(loss.item()) * valid_tokens
                val_tokens += valid_tokens
        val_loss = val_loss_sum / max(val_tokens, 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(f"{model_name} epoch {epoch:02d}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            patience_left = EARLY_STOPPING_PATIENCE
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model_state": best_state, "epoch": epoch, "val_loss": best_val}, CHECKPOINT_DIR / f"{model_name}_best.pt")
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"Early stopping {model_name} at epoch {epoch}; best epoch={best_epoch}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    print(f"{model_name}: best epoch={best_epoch}, best validation loss={best_val:.4f}, training seconds={elapsed:.1f}")
    return model, history, elapsed

print("Training/data loader functions defined. Frozen-CNN feature cache will be created once and reused by both decoders.")
"""),
    md(r"""
## 3. Feature Extraction and Model Training

When run with all images and a CUDA GPU, the next cell caches one frozen ResNet-50 layer-4 spatial map per image, trains both decoders with validation-loss early stopping, records device and actual training time, and saves checkpoints outside the Git repository. The local CPU-only preparation run skips this block.
"""),
    code(r"""
training_ran = False
if captions_df is None or IMAGES_DIR is None:
    print("Training pending: the complete Flickr8k image directory is unavailable. The captions-only file was sufficient for split and text statistics.")
elif not torch.cuda.is_available():
    print("Training pending: no CUDA GPU is available. Run this notebook in Google Colab with a T4 GPU; CPU training is not reported as complete.")
else:
    feature_path = extract_and_cache_features(image_ids, IMAGES_DIR)
    train_loader = make_loader(train_ids, feature_path, shuffle=True)
    val_loader = make_loader(val_ids, feature_path, shuffle=False)

    model1, history1, time1 = train_caption_model(
        MergeCaptioner(len(itos)), "model1_merge", train_loader, val_loader
    )
    model2, history2, time2 = train_caption_model(
        AttentionCaptioner(len(itos)), "model2_attention", train_loader, val_loader
    )
    training_ran = True
    training_record = {
        "device": torch.cuda.get_device_name(0),
        "model1_seconds": time1,
        "model2_seconds": time2,
        "model1_best_epoch": int(np.argmin(history1["val_loss"]) + 1),
        "model2_best_epoch": int(np.argmin(history2["val_loss"]) + 1),
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
    }
    (OUTPUT_ROOT / "training_record.json").write_text(json.dumps(training_record, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(history1["train_loss"]) + 1), history1["train_loss"], label="Model 1 train")
    ax.plot(range(1, len(history1["val_loss"]) + 1), history1["val_loss"], label="Model 1 validation")
    ax.plot(range(1, len(history2["train_loss"]) + 1), history2["train_loss"], label="Model 2 train")
    ax.plot(range(1, len(history2["val_loss"]) + 1), history2["val_loss"], label="Model 2 validation")
    ax.set_xticks(range(1, max(len(history1["train_loss"]), len(history2["train_loss"])) + 1))
    ax.set(xlabel="Epoch", ylabel="Token cross-entropy loss", title="Caption decoder learning curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "c3_training_loss_curves.png", dpi=180, bbox_inches="tight")
    plt.show()
"""),
    md("## 4. Greedy/Beam Decoding and Test Evaluation\n\nWe compute corpus BLEU-1 through BLEU-4 against all five references for each test image, separately for greedy decoding, beam width 3, and beam width 5. The same test image set and vocabulary are used for both models. Distinct-word counts are calculated over the generated test captions."),
    code(r"""
def ids_to_words(sequence):
    words = []
    for idx in sequence:
        word = itos[int(idx)]
        if word == "<end>":
            break
        if word not in SPECIAL_TOKENS:
            words.append(word)
    return words

def next_logits(model, model_type, spatial, prefixes):
    if model_type == "merge":
        decoder_input = torch.tensor(prefixes, dtype=torch.long, device=DEVICE)
        repeated = spatial.expand(len(prefixes), -1, -1, -1)
        return model(repeated, decoder_input)[:, -1, :]
    decoder_input = torch.tensor(prefixes, dtype=torch.long, device=DEVICE)
    repeated = spatial.expand(len(prefixes), -1, -1, -1)
    return model(repeated, decoder_input)[:, -1, :]

def decode_greedy(model, model_type, spatial):
    sequence = [stoi["<start>"]]
    model.eval()
    with torch.inference_mode():
        for _ in range(MAX_CAPTION_LENGTH - 1):
            logits = next_logits(model, model_type, spatial, [sequence])
            token = int(torch.argmax(logits[0]).item())
            if token == stoi["<end>"]:
                break
            sequence.append(token)
    return ids_to_words(sequence)

def decode_beam(model, model_type, spatial, beam_width):
    beams = [([stoi["<start>"]], 0.0, False)]
    model.eval()
    with torch.inference_mode():
        for _ in range(MAX_CAPTION_LENGTH - 1):
            active = [b for b in beams if not b[2]]
            if not active:
                break
            logits = next_logits(model, model_type, spatial, [b[0] for b in active])
            log_probs = torch.log_softmax(logits, dim=-1)
            candidates = [b for b in beams if b[2]]
            for i, (sequence, score, _) in enumerate(active):
                values, indices = torch.topk(log_probs[i], beam_width)
                for value, token_tensor in zip(values.tolist(), indices.tolist()):
                    token = int(token_tensor)
                    new_sequence = sequence + [token]
                    candidates.append((new_sequence, score + float(value), token == stoi["<end>"]))
            def normalized_score(beam):
                length = max(1, len(beam[0]) - 1)
                return beam[1] / (length ** 0.7)
            beams = sorted(candidates, key=normalized_score, reverse=True)[:beam_width]
            if all(b[2] for b in beams):
                break
    best = max(beams, key=lambda b: b[1] / (max(1, len(b[0])-1) ** 0.7))[0]
    return ids_to_words(best)

def corpus_bleu_table(prediction_groups, reference_groups):
    rows = []
    smoothing = SmoothingFunction().method1
    weights_by_n = {
        1: (1.0, 0, 0, 0),
        2: (0.5, 0.5, 0, 0),
        3: (1/3, 1/3, 1/3, 0),
        4: (0.25, 0.25, 0.25, 0.25),
    }
    for name, hypotheses in prediction_groups.items():
        row = {"Decoder": name}
        for n, weights in weights_by_n.items():
            row[f"BLEU-{n}"] = corpus_bleu(reference_groups, hypotheses, weights=weights, smoothing_function=smoothing)
        words = [word for hyp in hypotheses for word in hyp]
        row["Distinct words"] = len(set(words))
        row["Generated tokens"] = len(words)
        row["Distinct-word ratio"] = len(set(words)) / max(1, len(words))
        rows.append(row)
    return pd.DataFrame(rows)

if training_ran:
    feature_array = np.load(feature_path, mmap_mode="r")
    image_to_row = {image: i for i, image in enumerate(image_ids)}
    test_references = [references_tokenized[image] for image in test_ids]
    all_predictions = {}
    model_specs = [("Model 1 merge", model1, "merge"), ("Model 2 attention", model2, "attention")]
    for model_label, model, model_type in model_specs:
        for decoder_name, width in [("greedy", None), ("beam-3", 3), ("beam-5", 5)]:
            outputs = []
            started = time.perf_counter()
            for image in test_ids:
                spatial_np = np.asarray(feature_array[image_to_row[image]], dtype=np.float32)
                spatial = torch.from_numpy(spatial_np).unsqueeze(0).to(DEVICE)
                if width is None:
                    words = decode_greedy(model, model_type, spatial)
                else:
                    words = decode_beam(model, model_type, spatial, width)
                outputs.append(words)
            key = f"{model_label} {decoder_name}"
            all_predictions[key] = outputs
            print(f"Decoded {len(test_ids):,} test images with {key} in {time.perf_counter()-started:.1f}s")
    bleu_table = corpus_bleu_table(all_predictions, test_references)
    display(bleu_table.round(4))
    bleu_table.to_csv(OUTPUT_ROOT / "test_bleu_and_diversity.csv", index=False)
    display(bleu_table[["Decoder", "Distinct words", "Generated tokens", "Distinct-word ratio"]].round(4))
    bleu_lookup = bleu_table.set_index("Decoder")
    for model_name in ["Model 1 merge", "Model 2 attention"]:
        for n in range(1, 5):
            greedy_score = bleu_lookup.loc[f"{model_name} greedy", f"BLEU-{n}"]
            for beam_name in ["beam-3", "beam-5"]:
                beam_score = bleu_lookup.loc[f"{model_name} {beam_name}", f"BLEU-{n}"]
                print(f"{model_name}: {beam_name} vs greedy BLEU-{n} change = {beam_score-greedy_score:+.4f}")
        print(f"{model_name}: distinct words greedy={bleu_lookup.loc[f'{model_name} greedy','Distinct words']}, beam-3={bleu_lookup.loc[f'{model_name} beam-3','Distinct words']}, beam-5={bleu_lookup.loc[f'{model_name} beam-5','Distinct words']}")

    # Six visual examples: three with high and three with low sentence BLEU-4 for Model 1 greedy.
    baseline = all_predictions["Model 1 merge greedy"]
    sentence_scores = [sentence_bleu(refs, hyp, weights=(.25, .25, .25, .25),
                                     smoothing_function=SmoothingFunction().method1)
                       for refs, hyp in zip(test_references, baseline)]
    ranked = np.argsort(sentence_scores)
    chosen = list(ranked[-3:][::-1]) + list(ranked[:3])
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for panel, idx in enumerate(chosen):
        ax = axes.flat[panel]
        image_id = test_ids[idx]
        with Image.open(IMAGES_DIR / image_id) as image:
            ax.imshow(image.convert("RGB"))
        ax.axis("off")
        kind = "Good" if panel < 3 else "Poor"
        ref = " / ".join(references_tokenized[image_id][:2])
        hyp = " ".join(baseline[idx])
        ax.set_title(f"{kind} example | sentence BLEU-4={sentence_scores[idx]:.3f}\nReference: {ref[:110]}\nGenerated: {hyp[:110]}", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "c3_six_caption_examples.png", dpi=180, bbox_inches="tight")
    plt.show()

    # Simple vocabulary cues flag possible errors for human inspection; they do not prove a caption is wrong.
    cue_groups = {
        "counting": {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"},
        "colours": {"red", "blue", "green", "yellow", "black", "white", "brown", "orange", "pink", "purple"},
        "actions": {"run", "runs", "running", "walk", "walks", "walking", "sit", "sits", "sitting", "jump", "jumps", "jumping", "ride", "rides", "riding", "hold", "holds", "holding", "play", "plays", "playing"},
        "gender assumptions": {"man", "men", "woman", "women", "boy", "girl", "he", "she", "his", "her"},
    }
    cue_counts = {}
    for label, hypotheses in all_predictions.items():
        tokens = [word for hyp in hypotheses for word in hyp]
        cue_counts[label] = {name: sum(w in words for w in tokens) for name, words in cue_groups.items()}
    print("Potential caption error cues across generated test text (counts of cue words, not verified errors):")
    display(pd.DataFrame(cue_counts).T)
    print("Inspect the six image examples and their five references to decide whether the model miscounts objects, misstates colour/action, or makes unsupported gender assumptions.")
"""),
    md(r"""
## 5. Analysis and Limitations

When training has run, compare beam-3/beam-5 BLEU with greedy for each model. Beam search may improve n-gram overlap yet favor safe, generic phrases; compare its distinct-word count and ratio to greedy. The six highest/lowest sentence-BLEU examples include images and references for qualitative review. The final cue table counts words associated with quantities, colours, actions, and gender; these are only prompts for inspection, not verified errors. Record observed mistakes after checking the images and all five references.

**Local execution status:** if the training cell printed “Training pending,” then there are no BLEU scores, training times, loss curves, or image examples yet. Run the notebook in Colab with GPU and the full Kaggle dataset before writing those results into the report. This local environment is CPU-only and does not satisfy the full C3 training requirement.

## References

1. Kaggle contributor adityajn105, “Flickr 8k Dataset,” Kaggle, https://www.kaggle.com/datasets/adityajn105/flickr8k. The dataset page lists `Images/`, `captions.txt`, 8,091 images, and a CC0 public-domain license.
2. K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” *Proceedings of CVPR*, 2016.
3. S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.
4. K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, “BLEU: a method for automatic evaluation of machine translation,” *Proceedings of ACL*, 2002.

## AI Use Disclosure

OpenAI Codex assisted with this notebook's Markdown and code cells, including preprocessing, split logic, model architecture/training functions, decoding, metrics, and analysis prompts. The student must run the full GPU workflow, inspect all results and images, verify the code and explain the model behavior before submission. No training result is included unless generated by an executed training cell.
"""),
]

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": sys.version.split()[0]},
}
target = Path(__file__).with_name("C3_notebook.ipynb")
nbf.write(notebook, target)
print(f"Wrote {target}")
