# Large Derbake Model (LDM) Inference CLI

An autoregressive derbake rhythm generation and synthesis engine. This repository loads a pre-trained custom Generative Pre-trained Transformer (GPT) model designed for derbake rhythmic structure, generates rhythm continuations from a user-provided seed pattern, and synthesizes the generated notation into high-quality `.wav` audio files using recorded derbake samples.

---

# Features

* **Custom GPT Architecture** incorporating specialized musical embeddings, including sinusoidal positional embeddings, beat-local subdivision embeddings, and beat-index embeddings to preserve periodic rhythmic structure.
* **Autoregressive Rhythm Generation** with configurable Temperature, Top-K, and Top-P (Nucleus) sampling.
* **Text-Based Rhythm Notation**, providing a simple domain-specific language (DSL) for writing derbake rhythms using cycles, beats, and subdivisions.
* **Sample-Based Audio Synthesis Engine**, which preloads WAV samples, performs cosine cross-fading to remove clicks and transients, and renders realistic derbake performances.

---

# Repository Structure

```text
inference-cli/
├── README.md
├── SETUP.md
├── requirements-cpu.txt
├── settings.py
├── input.txt
├── main.py
├── model.py
├── rhythm_parser.py
├── audio_synthesis.py
└── sounds/
```

| File | Description |
|------|-------------|
| `README.md` | Technical documentation. |
| `SETUP.md` | Environment setup guide. |
| `requirements-cpu.txt` | Windows and Linux CPU-only Python dependencies. |
| `settings.py` | Generation and synthesis configuration. |
| `input.txt` | User-provided seed rhythm. |
| `main.py` | Main inference and synthesis pipeline. |
| `model.py` | GPT architecture and checkpoint loader. |
| `rhythm_parser.py` | Rhythm parser and tokenizer. |
| `audio_synthesis.py` | Sample-based synthesis engine. |
| `sounds/` | Recorded derbake sample library. |

---

# Rhythmic Script Notation

The CLI reads rhythmic patterns from `input.txt`.

## Hit Symbols

| Symbol | Meaning |
|------|---------|
| `D` | Doum bass hit |
| `T` | Tak / OTA rim hit |
| `P` | Pa2 slap hit |
| `S` | Silence / rest |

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

### Beats

Each line represents one beat.

The number of hits on a line determines its subdivision.

```text
D T
```

represents a beat divided into two equal subdivisions.

```text
D T T
```

represents a triplet beat.

### Cycles

Cycles are separated by one or more empty lines.

Each completed cycle corresponds to an End-of-Cycle token during tokenization.

```text
D T
S T
D T

D T T T
```

The first three beats belong to the first cycle, while the final beat belongs to the second cycle.

---

# System Pipeline

## Stage 1 — Tokenization and Model Loading

The program reads `input.txt`, tokenizes the rhythm, inserts structural tokens (`<SOB>`, `<EOB>`, `<SOC>`, `<EOC>`), and loads the pretrained checkpoint `best.pt` into the custom decoder-only GPT architecture.

## Stage 2 — Autoregressive Generation

Each token representation is built by summing:

- Learned token embedding
- Token-type embedding
- Fixed sinusoidal positional embedding
- Beat-local subdivision-position embedding
- Cycle-level beat-index embedding

The transformer predicts the next token, using Temperature, Top-K, and Top-P sampling if enabled, until the requested number of cycles has been generated.

## Stage 3 — Audio Synthesis

The generated token stream is validated and compiled into a `.derbake` representation containing:

1. Overall tempo
2. Beat-wise tempo array
3. Skeleton derbake track
4. Subdivision variation track

The synthesis engine preloads all recorded derbake samples, computes subdivision durations, applies amplitude scaling and cosine fades, mixes all samples together, and produces:

- `input.wav`
- `output.wav`
- `inputoutput.wav`

---

# Configuration (`settings.py`)

```python
TEMPERATURE = 1.0
TOP_K = 3
TOP_P = None
DO_SAMPLE = True
NUMBER_OF_OUTPUT_CYCLES = 20
CHECKPOINT = "./best.pt"

VOLUME = 1.5
TEMPO = 120.0
```

---

# Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-cpu.txt
python3 main.py
```

The program will:

1. Parse the rhythm in `input.txt`
2. Tokenize the notation
3. Generate new rhythmic continuations
4. Synthesize the generated rhythm
5. Produce:
   - `input.wav`
   - `output.wav`
   - `inputoutput.wav`
