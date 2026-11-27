"""Offline Transformers worker. Runs in a separate interpreter, without tau2."""
import argparse
import json
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from contracts.tokenizer import load_tokenizer
    from contracts.model_loading import load_model_config

    torch.set_num_threads(args.threads)
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA with bfloat16 support is required; no silent CPU fallback")
    started = time.perf_counter()
    tokenizer = load_tokenizer(args.checkpoint, AutoTokenizer, local_files_only=True, trust_remote_code=False)
    model_config, config_receipt = load_model_config(args.checkpoint, AutoConfig)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, config=model_config, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    ).to(args.device).eval()
    if config_receipt["saved_rope_parameters"] is not None:
        rotary = model.model.rotary_emb
        expected = 1.0 / (config_receipt["effective_rope_theta"] ** (
            torch.arange(0, model.config.head_dim, 2, dtype=torch.float32, device=args.device) / model.config.head_dim))
        torch.testing.assert_close(rotary.inv_freq.float(), expected, rtol=1e-5, atol=1e-8)
        config_receipt["rotary_buffer_verified"] = True
    print(json.dumps({"ready": True, "load_seconds": time.perf_counter() - started,
                      "torch": torch.__version__, "dtype": str(model.dtype), "device": args.device,
                      "model_config_binding": config_receipt}), flush=True)
    constraint = None
    for line in sys.stdin:
        started = time.perf_counter()
        format_receipt = None
        try:
            request = json.loads(line)
            if request.get("command") == "close":
                return
            prompt = tokenizer.apply_chat_template(request["messages"], tools=request["tools"],
                                                   tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(prompt, return_tensors="pt").to(args.device)
            prompt_tokens = encoded["input_ids"].shape[1]
            if prompt_tokens + request["max_tokens"] > request["context_limit"]:
                raise ValueError("Context budget exceeded; no truncation allowed")
            from agent.format_constraints import FORMAT, ToolFormatConstraint, check_output_format, validate_completion
            output_format = check_output_format(request.get("output_format", "unconstrained"))
            generation_options = {}
            if output_format == FORMAT:
                if constraint is None:
                    constraint = ToolFormatConstraint(tokenizer)
                callback, schema, format_receipt = constraint.prepare(request["tools"])
                generation_options = {"prefix_allowed_tokens_fn": callback,
                                      "eos_token_id": tokenizer.eos_token_id,
                                      "forced_eos_token_id": None}
            torch.manual_seed(request["seed"])
            with torch.inference_mode():
                output = model.generate(**encoded, max_new_tokens=request["max_tokens"], do_sample=False,
                                        pad_token_id=tokenizer.eos_token_id, use_cache=True,
                                        **generation_options)
            generated = output[0, prompt_tokens:]
            eos = generation_options.get("eos_token_id") or model.generation_config.eos_token_id or tokenizer.eos_token_id
            eos = eos if isinstance(eos, list) else [eos]
            completed = bool(len(generated) and int(generated[-1]) in eos)
            response = {"text": tokenizer.decode(generated, skip_special_tokens=True),
                        "finish_reason": "stop" if completed else "length",
                        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(generated),
                                  "total_tokens": prompt_tokens + len(generated)},
                        "elapsed_seconds": time.perf_counter() - started}
            if format_receipt is not None:
                response["format_constraint"] = format_receipt
                format_receipt["validated"] = False
                if completed:
                    from jsonschema import ValidationError
                    try:
                        validate_completion(response["text"], schema)
                    except (ValueError, TypeError, ValidationError) as exc:
                        response["error_type"] = type(exc).__name__
                    else:
                        format_receipt["validated"] = True
        except Exception as exc:
            response = {"error_type": type(exc).__name__, "elapsed_seconds": time.perf_counter() - started}
            if format_receipt is not None:
                response["format_constraint"] = format_receipt
        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
