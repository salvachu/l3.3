
from pathlib import Path

import torch

from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer



LOCAL_MODEL_DIR = Path("/home/salvador.cordova/models/Qwen3-8B")

REMOTE_MODEL_ID = "Qwen/Qwen3-8B"



_tokenizer = None

_model = None

_model_source = None





def _resolve_model_source():

    if LOCAL_MODEL_DIR.exists():

        return str(LOCAL_MODEL_DIR)

    return REMOTE_MODEL_ID





def _load():

    global _tokenizer, _model, _model_source

    if _tokenizer is not None and _model is not None:

        return _tokenizer, _model



    _model_source = _resolve_model_source()



    use_cuda = torch.cuda.is_available()

    dtype = torch.bfloat16 if use_cuda else torch.float32



    _tokenizer = AutoTokenizer.from_pretrained(

        _model_source,

        use_fast=True,

        trust_remote_code=True,

        local_files_only=LOCAL_MODEL_DIR.exists(),

    )



    model_kwargs = dict(

        trust_remote_code=True,

        local_files_only=LOCAL_MODEL_DIR.exists(),

        low_cpu_mem_usage=True,

    )



    if use_cuda:

        model_kwargs["torch_dtype"] = dtype

        model_kwargs["device_map"] = "auto"

    else:

        model_kwargs["torch_dtype"] = dtype



    _model = AutoModelForCausalLM.from_pretrained(

        _model_source,

        **model_kwargs,

    )

    _model.eval()



    return _tokenizer, _model





def qwen(

    prompt: str,

    system: str | None = None,

    max_new_tokens: int = 128,

    temperature: float = 0.0,

    top_p: float = 1.0,

    enable_thinking: bool = False,

    do_sample: bool = False,

    stream: bool = False,

) -> str:

    tokenizer, model = _load()



    messages = []

    if system:

        messages.append({"role": "system", "content": system})

    messages.append({"role": "user", "content": prompt})



    text = tokenizer.apply_chat_template(

        messages,

        add_generation_prompt=True,

        tokenize=False,

        enable_thinking=enable_thinking,

    )



    model_device = next(model.parameters()).device

    inputs = tokenizer([text], return_tensors="pt")

    inputs = {k: v.to(model_device) for k, v in inputs.items()}



    gen_kwargs = dict(

        max_new_tokens=max_new_tokens,

        do_sample=do_sample,

        eos_token_id=tokenizer.eos_token_id,

        pad_token_id=tokenizer.eos_token_id,

    )

    if do_sample:

        gen_kwargs["temperature"] = temperature

        gen_kwargs["top_p"] = top_p



    if stream:

        streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        _ = model.generate(**inputs, streamer=streamer, **gen_kwargs)

        return ""



    with torch.no_grad():

        out = model.generate(**inputs, **gen_kwargs)



    gen_ids = out[0, inputs["input_ids"].shape[1]:]

    return tokenizer.decode(gen_ids, skip_special_tokens=True)

