import hashlib
from pathlib import Path
import subprocess

import numpy as np
from tokenizers import Tokenizer

MODEL = "Xenova/bge-small-zh-v1.5"
REVISION = "fcecc3c"
WEIGHTS_SHA256 = "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
DIMENSIONS = 512
MAX_LENGTH = 256


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download_model(directory, source):
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "onnx/model_quantized.onnx"):
        target = directory / Path(name).name
        if not target.exists():
            partial = target.with_suffix(".part")
            url = f"{source.rstrip('/')}/{MODEL}/resolve/{REVISION}/{name}"
            subprocess.run(
                ["curl", "-fL", "--retry", "1", "--connect-timeout", "15",
                 "--max-time", "360", "-o", str(partial), url],
                check=True,
            )
            partial.replace(target)
    if sha256(directory / "model_quantized.onnx") != WEIGHTS_SHA256:
        raise ValueError("Model weights SHA-256 mismatch")


class Encoder:
    def __init__(self, directory, threads):
        import onnxruntime as ort
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(directory / "model_quantized.onnx"), options,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {item.name for item in self.session.get_inputs()}

    def encode(self, texts):
        batch = self.tokenizer.encode_batch(texts)
        available = {
            "input_ids": [e.ids for e in batch],
            "attention_mask": [e.attention_mask for e in batch],
            "token_type_ids": [e.type_ids for e in batch],
        }
        inputs = {name: np.array(available[name], dtype=np.int64) for name in self.inputs}
        result = self.session.run(["last_hidden_state"], inputs)[0][:, 0, :]
        result = np.ascontiguousarray(result / np.linalg.norm(result, axis=1, keepdims=True))
        if result.shape != (len(texts), DIMENSIONS) or not np.isfinite(result).all():
            raise ValueError("Invalid embedding output")
        return result


def load_or_encode(path, texts, encoder, batch_size, label):
    if path.exists():
        vectors = np.load(path, mmap_mode="r")
        if vectors.shape != (len(texts), DIMENSIONS):
            raise ValueError(f"Unexpected shape in {path}")
        print(f"{label}: reused {len(texts)} embeddings", flush=True)
        return vectors

    partial = path.with_suffix(".part")
    vectors = np.lib.format.open_memmap(
        partial, mode="w+", dtype=np.float32, shape=(len(texts), DIMENSIONS)
    )
    for start in range(0, len(texts), batch_size):
        stop = min(start + batch_size, len(texts))
        vectors[start:stop] = encoder.encode(texts[start:stop])
        if start % (batch_size * 20) == 0 or stop == len(texts):
            print(f"{label}: encoded {stop}/{len(texts)}", flush=True)
    vectors.flush()
    del vectors
    partial.replace(path)
    return np.load(path, mmap_mode="r")
