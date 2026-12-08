"""Reference values for tests/index_tts2/sampling_parity_test.cpp.

Prints the literals checked by the C++ test. Not run by CTest.

Requirements (CPU only, no checkpoint):
  - index-tts source at commit bc78ffb (passed with --index-tts); its vendored
    generate loop lives in indextts/gpt/transformers_generation_utils.py
  - transformers==4.52.1, torch (any recent CPU build)

Usage:
  CUDA_VISIBLE_DEVICES= python tests/index_tts2/sampling_reference.py --index-tts <path to index-tts checkout>

Cases:
  repetition_penalty  next-token scores of one beam row as the reference
                      `_beam_search` (log_softmax, then the logits processors)
                      and `_sample` (raw logits, then the logits processors)
                      compute them, using the processors built by the vendored
                      `_get_logits_processor`.
  target_mel_frames   `int(frames * 1.72 * duration_factor)` from infer_v2_5.py.
  cuda_offsets        Philox counter increments of one CUDA multinomial draw over
                      `num_beams * vocab` float32 probabilities, transcribed from
                      `calc_execution_policy` in ATen/native/cuda/DistributionTemplates.h
                      (block 256, unroll 4 for float, 4 offsets per curand call) and
                      `CUDAGeneratorImpl::philox_cuda_state` (rounds up to 4).
"""

import argparse
import sys

import torch

VOCAB = 8194
STOP_TEXT = 1
START_MEL = 8192
STOP_MEL = 8193


def logits_processor(index_tts: str, num_beams: int):
    sys.path.insert(0, index_tts)
    from transformers import GenerationConfig, LogitsProcessorList
    from indextts.gpt.transformers_generation_utils import GenerationMixin

    config = GenerationConfig(
        do_sample=True,
        num_beams=num_beams,
        top_k=30,
        top_p=0.8,
        temperature=0.8,
        repetition_penalty=10.0,
        eos_token_id=STOP_MEL,
        pad_token_id=STOP_MEL,
        bos_token_id=START_MEL,
    )
    config._eos_token_tensor = torch.tensor([STOP_MEL])
    config._pad_token_tensor = torch.tensor(STOP_MEL)
    config._bos_token_tensor = torch.tensor(START_MEL)
    config._decoder_start_token_tensor = None

    class Owner(GenerationMixin):
        pass

    owner = Owner.__new__(Owner)
    return GenerationMixin._get_logits_processor(
        owner,
        generation_config=config,
        input_ids_seq_length=4,
        encoder_input_ids=torch.zeros((1, 4), dtype=torch.long),
        prefix_allowed_tokens_fn=None,
        logits_processor=LogitsProcessorList(),
        device="cpu",
        model_kwargs={},
    )


def print_row(name: str, scores: torch.Tensor) -> None:
    scores = scores[0]
    finite = torch.isfinite(scores)
    indices = torch.nonzero(finite).flatten().tolist()
    values = scores[finite].tolist()
    print(f"{name}: kept={len(indices)} argmax={int(torch.argmax(scores))}")
    for index, value in zip(indices, values):
        print(f"  {{{index}, {value:.9g}F}},")


def repetition_penalty_cases(index_tts: str) -> None:
    # The prompt ids of the reference generate call are all STOP_TEXT followed by START_MEL.
    input_ids = torch.tensor([[STOP_TEXT, STOP_TEXT, STOP_TEXT, START_MEL, 10]])

    logits = torch.full((1, VOCAB), -100.0)
    logits[0, 10] = 0.0
    logits[0, 11] = -1.0
    logits[0, 12] = -2.0
    beam = logits_processor(index_tts, 3)
    print("beam processors:", [type(p).__name__ for p in beam])
    print_row("beam_penalty", beam(input_ids, torch.log_softmax(logits, dim=-1)))

    peaked = torch.full((1, VOCAB), -100.0)
    peaked[0, 20] = 5.0
    peaked[0, 21] = 0.0
    single = logits_processor(index_tts, 1)
    print("single processors:", [type(p).__name__ for p in single])
    print_row("single_min_keep", single(input_ids[:, :4], peaked.clone()))
    print_row("beam_min_keep", beam(input_ids[:, :4], torch.log_softmax(peaked, dim=-1)))


def target_mel_frames() -> None:
    for frames, factor in ((110, 1.0 / 1.10), (110, 1.0), (57, 1.0 / 0.9), (200, 0.75)):
        print(f"target_mel_frames({frames}, {factor!r}) = {int(frames * 1.72 * factor)}")


def cuda_offsets() -> None:
    block_size = 256
    unroll_factor = 4
    offsets_per_call = 4
    for sm_count, threads_per_sm in ((1, 256), (82, 1536), (128, 1536), (108, 2048)):
        for num_beams in (1, 3):
            numel = num_beams * VOCAB
            grid = (numel + block_size - 1) // block_size
            grid = min(sm_count * (threads_per_sm // block_size), grid)
            counter_offset = ((numel - 1) // (block_size * grid * unroll_factor) + 1) * offsets_per_call
            counter_offset = ((counter_offset + 3) // 4) * 4
            print(f"sm={sm_count} threads={threads_per_sm} beams={num_beams} philox_increment={counter_offset}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-tts", required=True, help="index-tts checkout at bc78ffb")
    args = parser.parse_args()
    repetition_penalty_cases(args.index_tts)
    target_mel_frames()
    cuda_offsets()


if __name__ == "__main__":
    main()
