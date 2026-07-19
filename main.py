from typing import *
from pathlib import *
import torch
import torch.nn as nn
import math
import numpy as np
import soundfile as sf
import librosa
import os
import random
from settings import *

# Module imports
from model import load_model_from_checkpoint
from rhythm_parser import (
    match,
    get_tokens,
    trim_to_last_eoc,
    parse_beats,
    normalize_beats_to_derbake,
    build_tempo_lines,
    build_variations_line,
    fmt_delay,
    build_skeleton_line_silence,
)
from audio_synthesis import regenerate

SKELETON_HIT = "HIT_S"
SKELETON_DEV = 0

DERBAKE_FILE_CONTENT = ""

with open("input.txt", "r") as f:
    content = f.read()

def play_from_dotderbake(path):
    global DERBAKE_FILE_CONTENT

    data = DERBAKE_FILE_CONTENT
    lines = data.splitlines()
    while lines and lines[-1].strip() == "":
        lines.pop()

    if len(lines) != 4:
        print("Wrong format")
        return

    initial_tempo = float(lines[0])
    tempos = [float(i) for i in lines[1].split(" ")]
    skeleton_tokens = lines[2].split(" ")
    var_tokens = lines[3].split(" ")

    regenerate(initial_tempo, tempos, skeleton_tokens, var_tokens, path)


def main(tokens):
    global DERBAKE_FILE_CONTENT
    stop_line, tokens_till_last_eoc = trim_to_last_eoc(tokens)

    raw_beats, skipped_incomplete = parse_beats(tokens_till_last_eoc)
    beats, skipped_mismatch, skipped_lines = normalize_beats_to_derbake(raw_beats)

    line1, line2 = build_tempo_lines(len(beats), TEMPO)

    skeleton_line = build_skeleton_line_silence(
        num_beats=len(beats),
        hit=SKELETON_HIT,
        dev=SKELETON_DEV,
    )

    variations_line = build_variations_line(beats, VOLUME)

    DERBAKE_FILE_CONTENT = "\n".join([line1, line2, skeleton_line, variations_line]) + "\n",

    print(f"[STOPPED] Sopped at line: {stop_line}")
    print(f"[ok] beats: {len(beats)}")
    print(f"[NO] skipped {skipped_incomplete} incomplete beats")
    print(f"[NO] skipped {skipped_mismatch} shape mismatch beats")
    for skipped in skipped_lines:
        print(f"    [Skipped] line {skipped} because of shape mismatch")
    print("\n")


# load model + vocab
model, vocab, _, config, context_size, _, device = load_model_from_checkpoint(
    CHECKPOINT
)

# string tokens
tokens = get_tokens(content)
# vocab mapping
stoi = {tok: i for i, tok in enumerate(vocab)}
itos = {i: tok for i, tok in enumerate(vocab)}

# string -> ids
ids = [stoi[t] for t in tokens]

input_ids = ids + []
output_ids = []

outputted_cycles = 0
# Generation loop with temperature, Top-K, and Top-P (nucleus) sampling
while outputted_cycles < NUMBER_OF_OUTPUT_CYCLES:
    x = torch.tensor(ids[-context_size:], dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)

    next_logits = logits[0, -1, :].clone()

    if DO_SAMPLE:
        # Apply temperature scaling
        if TEMPERATURE is not None and TEMPERATURE > 0.0:
            next_logits = next_logits / TEMPERATURE

        # Apply Top-K filtering
        if TOP_K is not None and TOP_K > 0:
            top_k = min(TOP_K, next_logits.size(-1))
            v, _ = torch.topk(next_logits, top_k)
            next_logits[next_logits < v[-1]] = -float("Inf")

        # Apply Top-P (Nucleus) filtering
        if TOP_P is not None and 0.0 < TOP_P < 1.0:
            sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

            sorted_indices_to_remove = cumulative_probs > TOP_P
            sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
            sorted_indices_to_remove[0] = False

            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            next_logits[indices_to_remove] = -float("Inf")

        probs = torch.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1).item()
    else:
        next_id = torch.argmax(next_logits, dim=-1).item()

    ids.append(next_id)
    output_ids.append(next_id)
    if itos[next_id] == "<EOC>":
        outputted_cycles += 1 

input_and_output_tokens = [itos[i] for i in ids]
output_tokens = [itos[i] for i in output_ids]
input_tokens = [itos[i] for i in input_ids]
 
main(input_and_output_tokens)

DERBAKE_FILE_CONTENT = DERBAKE_FILE_CONTENT[0]
play_from_dotderbake("inputoutput.wav")

main(output_tokens)
DERBAKE_FILE_CONTENT = DERBAKE_FILE_CONTENT[0]
play_from_dotderbake("output.wav")

main(input_tokens)
DERBAKE_FILE_CONTENT = DERBAKE_FILE_CONTENT[0]
play_from_dotderbake("input.wav")
