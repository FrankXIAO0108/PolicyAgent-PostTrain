"""Offline CPU sentence-transformer process. Only JSON lines on stdout."""
import argparse
import json
import sys


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    import torch
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(2)
    model = SentenceTransformer(args.model, local_files_only=True, device="cpu")
    print(json.dumps({"ready": True, "model_path": args.model, "dimension": model.get_sentence_embedding_dimension(),
                      "sentence_transformers": sentence_transformers.__version__, "device": "cpu", "max_sequence_length": model.max_seq_length}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("close"):
            return
        try:
            vectors = model.encode(request["texts"], normalize_embeddings=True, show_progress_bar=False)
            encoded = model.tokenizer(request["texts"], truncation=False)
            lengths = [len(ids) for ids in encoded["input_ids"]]
            response = {"vectors": vectors.tolist(), "input_tokens": lengths,
                        "embedding_truncated": [n > model.max_seq_length for n in lengths]}
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            response = {"error_type": type(exc).__name__}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
