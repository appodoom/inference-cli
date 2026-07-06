# Large Percussion Model (LPM) Inference CLI

An autoregressive rhythm generation and synthesis engine. This repository loads a pre-trained custom Generative Pre-trained Transformer (GPT) model designed for musical structure, generates rhythm continuations from a user-provided seed pattern, and synthesizes the generated notation into high-quality `.wav` audio files using recorded percussion samples.

---

# Features

* **Custom GPT Architecture** incorporating specialized musical embeddings, including sinusoidal positional embeddings, beat-local subdivision embeddings, and beat-index embeddings to preserve periodic rhythmic structure.
* **Autoregressive Rhythm Generation** with configurable Temperature, Top-K, and Top-P (Nucleus) sampling.
* **Text-Based Rhythm Notation**, providing a simple domain-specific language (DSL) for writing percussion rhythms using cycles, beats, and subdivisions.
* **Sample-Based Audio Synthesis Engine**, which preloads WAV samples, performs cosine cross-fading to remove clicks and transients, and renders realistic percussion performances.

---

# Repository Structure

```text
inference-cli/
├── README.md
├── SETUP.md
├── requirements.txt
├── settings.py
├── input.txt
├── main.py
├── model.py
├── rhythm_parser.py
├── audio_synthesis.py
└── sounds/
```

| File                 | Description                             |
| -------------------- | --------------------------------------- |
| `README.md`          | Technical documentation.                |
| `SETUP.md`           | Environment setup guide.                |
| `requirements.txt`   | Python dependencies.                    |
| `settings.py`        | Generation and synthesis configuration. |
| `input.txt`          | User-provided seed rhythm.              |
| `main.py`            | Main inference and synthesis pipeline.  |
| `model.py`           | GPT architecture and checkpoint loader. |
| `rhythm_parser.py`   | Rhythm parser and tokenizer.            |
| `audio_synthesis.py` | Sample-based synthesis engine.          |
| `sounds/`            | Recorded percussion sample library.     |

---

# Rhythmic Script Notation

The CLI reads rhythmic patterns from `input.txt`.

## Hit Symbols

| Symbol | Meaning             |
| ------ | ------------------- |
| `D`    | Doum (bass hit)     |
| `T`    | Tak / OTA (rim hit) |
| `P`    | Pa2 (slap hit)      |
| `S`    | Silence (rest)      |

---

## Time Hierarchy

The notation is organized into three hierarchical levels.

### Hits

Hits are separated by spaces.

Example:

```text
D T P
```

This contains three hits.

---

### Beats

Each line represents one beat.

The number of hits on a line determines its subdivision.

Examples:

```text
D T
```

This represents a beat divided into two equal subdivisions.

```text
D T T
```

This represents a triplet beat.

---

### Cycles

Cycles are separated by one or more empty lines.

Each completed cycle corresponds to an End-of-Cycle token during tokenization.

Example:

```text
D T
S T
D T

D T T T
```

The first three beats belong to the first cycle, while the final beat belongs to the second cycle.

---

# System Pipeline

The inference pipeline consists of three stages.

---

## Stage 1 — Tokenization and Model Loading

At startup, the program reads `input.txt` and converts the notation into model tokens.

For example:

```text
D T
```

becomes:

```text
<SOB>
SUBD_2
HIT_D
HIT_OTA
<EOB>
```

where:

* `<SOB>` denotes the start of a beat.
* `SUBD_2` specifies that the beat contains two subdivisions.
* `HIT_D` and `HIT_OTA` encode the percussion hits.
* `<EOB>` marks the end of the beat.

Empty lines generate cycle boundary markers:

```text
<EOC>
<SOC>
```

where:

* `<EOC>` means End of Cycle.
* `<SOC>` means Start of Cycle.

The pretrained checkpoint, `best.pt`, is then loaded into the custom decoder-only GPT architecture.

---

## Stage 2 — Autoregressive Generation

The token sequence is fed into the GPT model.

For each token, the model builds an input representation by combining several embedding sources:

* the learned token embedding,
* the token-type embedding,
* the fixed sinusoidal positional embedding,
* the beat-local subdivision-position embedding,
* the cycle-level beat-index embedding.

The learned token embedding represents the identity of the current token, such as `HIT_D`, `SUBD_2`, `<SOB>`, or `<EOC>`.

The token-type embedding helps the model distinguish between different categories of tokens, such as structural markers, subdivision tokens, and hit tokens.

The sinusoidal positional embedding gives the model information about the absolute position of the token in the full sequence.

The beat-local subdivision-position embedding tells the model where a hit occurs inside its beat. For example, in a beat with three subdivisions, it helps distinguish the first hit from the second and third hits.

This beat-local embedding is applied only to hit tokens, not to structural tokens such as `<SOB>`, `<EOB>`, `<SOC>`, or `<EOC>`.

The cycle-level beat-index embedding tells the model which beat of the cycle it is currently processing. This helps the model preserve larger rhythmic structure across repeating cycles.

After building this combined representation, the transformer predicts the probability distribution of the next token.

Sampling is controlled by the configuration parameters in `settings.py`.

### Temperature

Temperature controls prediction randomness.

* Higher values produce more diverse rhythms.
* Lower values produce more deterministic outputs.

### Top-K

Top-K sampling keeps only the K most likely next-token predictions and samples from that reduced set.

### Top-P

Top-P, also called nucleus sampling, keeps the smallest group of likely tokens whose combined probability passes the chosen threshold.

Each sampled token is appended to the input sequence, and generation continues until the requested number of output cycles has been produced.

---

## Stage 3 — Audio Synthesis

The generated token stream is first validated.

Every subdivision declaration must be consistent.

For example:

```text
SUBD_3
```

must always be followed by exactly three hit tokens.

The validated sequence is then compiled into an intermediate `.derbake` representation consisting of:

1. overall tempo in BPM,
2. beat-wise tempo array,
3. skeleton percussion track,
4. subdivision variation track.

The synthesis engine preloads all recorded percussion samples into memory.

For every subdivision, the engine computes the duration of one subdivision slice using the sample rate, the tempo, and the subdivision value.

In simple terms:

```text
slice length in samples = one minute of audio samples / number of subdivision slices per minute
```

This means the slice becomes shorter when the tempo is faster or when the beat has more subdivisions.

Each sample is then:

* scaled according to its amplitude,
* smoothly faded using a cosine window,
* mixed into the output waveform.

Finally, three audio files are generated:

| File              | Description                                         |
| ----------------- | --------------------------------------------------- |
| `input.wav`       | Synthesized seed rhythm.                            |
| `output.wav`      | Generated continuation only.                        |
| `inputoutput.wav` | Seed rhythm followed by the generated continuation. |

---

# Configuration (`settings.py`)

The behavior of both generation and synthesis can be modified by editing `settings.py`.

```python
# Generation Parameters
TEMPERATURE = 1.0
TOP_K = 3
TOP_P = None
DO_SAMPLE = True
NUMBER_OF_OUTPUT_CYCLES = 20
CHECKPOINT = "./best.pt"

# Audio Parameters
AMP = 1.5
TEMPO = 120.0
```

### Generation Parameters

| Parameter                 | Description                                                        |
| ------------------------- | ------------------------------------------------------------------ |
| `TEMPERATURE`             | Controls sampling randomness.                                      |
| `TOP_K`                   | Restricts sampling to the top K predictions.                       |
| `TOP_P`                   | Enables nucleus sampling.                                          |
| `DO_SAMPLE`               | Enables stochastic decoding. If disabled, greedy decoding is used. |
| `NUMBER_OF_OUTPUT_CYCLES` | Number of rhythm cycles to generate.                               |
| `CHECKPOINT`              | Path to the pretrained model weights.                              |

### Audio Parameters

| Parameter | Description                         |
| --------- | ----------------------------------- |
| `AMP`     | Global output amplitude multiplier. |
| `TEMPO`   | Output tempo in beats per minute.   |

---

# Setup

Create and activate a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies.

```bash
pip install -r requirements.txt
```

Copy the pretrained checkpoint, `best.pt`, into the project root directory.

Finally, execute:

```bash
python3 main.py
```

The program will:

1. parse the rhythm in `input.txt`,
2. tokenize the notation,
3. generate new rhythmic continuations,
4. synthesize the generated rhythm,
5. produce the following output files:

* `input.wav`
* `output.wav`
* `inputoutput.wav`
