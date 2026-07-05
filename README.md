# Large Percussion Model (LPM) Inference CLI

An autoregressive rhythm generation and synthesis engine. This repository loads a pre-trained custom Generative Pre-trained Transformer (GPT) model tailored for musical structure, generates rhythm continuations based on a seed pattern, and synthesizes the resulting notation into high-quality `.wav` audio files using recorded sample libraries.

---

## Features

* **Custom GPT Architecture**: Designed with specialized musical embeddings (sinusoidal position, beat-level subdivision position, and cycle-level beat index) to preserve periodic rhythmic structures.
* **Autoregressive Generation**: Seeded continuation using Temperature, Top-K, and Top-P (Nucleus) sampling configurations.
* **Text-Based Rhythm Notation**: Simple, intuitive Domain-Specific Language (DSL) for writing percussion patterns, utilizing cycles, beats, and subdivisions.
* **Sample-Based Audio Synthesis Engine**: Pre-loads WAV sound samples, performs cosine cross-fades to prevent transients/clicks, and overlays skeleton and subdivision variation layers to render output tracks.

---

## Repository Structure

```
inference-cli/
├── README.md              # Technical overview and documentation (this file).
├── SETUP.md               # Quickstart guide for setting up virtual environments.
├── requirements.txt       # Python package dependencies (PyTorch, librosa, soundfile).
├── settings.py            # Hyperparameters for generation and synthesis.
├── input.txt              # Text input containing the seed rhythm.
├── main.py                # Pipeline orchestrator (generation loop -> synthesis).
├── model.py               # GPT model architecture definition and checkpoint loading.
├── rhythm_parser.py       # Syntax tokenization and normalization into .derbake representation.
├── audio_synthesis.py     # Multi-track audio synthesis and sample overlay engine.
└── sounds/                # Raw audio directories (doums, taks, tiks, pa2s, silence).
```

---

## Rhythmic Script Notation

The CLI parses input from `input.txt` using a simple syntax representing Middle Eastern percussion rhythms:

### 1. Hit Mappings
* `D` $\rightarrow$ Doum (low-pitched bass hit)
* `T` $\rightarrow$ Tak / OTA (high-pitched rim hit)
* `S` $\rightarrow$ Silence / Rest
* `P` $\rightarrow$ Pa2 (slap/choke hit)

### 2. Time Division Hierarchy
* **Hits**: Mapped characters separated by spaces (e.g. `D T` represents two hits).
* **Beats**: Represented by a single line of text. The number of hits on a line determines its subdivision (`SUBD_x`). For example, `D T T` is a triplet beat.
* **Cycles**: Groups of beats separated by one or more empty lines. Each cycle ends with an `<EOC>` (End of Cycle) token.

#### Example Notation (`input.txt`):
```text
D T       
S T       
D T       
          
D T T T   
```

---

## System Mechanics

The generation and synthesis pipeline follows three main phases:

### 1. Tokenization & Loading
* On startup, the CLI reads `input.txt` and tokenizes it. Characters are translated into structural tokens:
  `D T` $\rightarrow$ `['<SOB>', 'SUBD_2', 'HIT_D', 'HIT_OTA', '<EOB>']`.
* Cycle boundaries (empty lines) add `<EOC>` and `<SOC>` markers.
* The pre-trained weights from `best.pt` are loaded into a customized decoder-only GPT model.

### 2. Autoregressive Inference Loop
* The tokenized input is passed into the model.
* The GPT model maps token IDs to several embedding layers:
  $$\mathbf{x} = \mathbf{E}_{\text{token}} + \mathbf{E}_{\text{type}} + \mathbf{PE}_{\text{sinusoidal}} + (\mathbf{E}_{\text{beat\_pos}} \cdot \mathbb{I}_{\text{hit}}) + \mathbf{E}_{\text{beat\_idx}}$$
  * $\mathbf{E}_{\text{beat\_pos}}$ tracks the subdivision index (e.g., first hit, second hit, or third hit in the beat).
  * $\mathbf{E}_{\text{beat\_idx}}$ tracks the absolute beat index in the cycle (e.g., first beat, twelfth beat).
* The model predicts the next token distribution. Sampling configurations (`settings.py`) are applied:
  * **Temperature**: Controls prediction randomness.
  * **Top-K**: Restricts next-token choices to the top $K$ logits.
  * **Top-P**: Restricts choices to the smallest set whose cumulative probability exceeds $P$.
* The generated tokens are appended back to the input, and the loop repeats until the requested number of cycles (`NUMBER_OF_OUTPUT_CYCLES`) have terminated with `<EOC>`.

### 3. Audio Synthesis
* The token streams are validated for syntax matching (each `SUBD_x` must have exactly $x$ subsequent hits).
* Tokens are compiled into an intermediate `.derbake` representation consisting of:
  * **Line 1**: Base tempo (BPM).
  * **Line 2**: Array of tempo values per beat.
  * **Line 3**: Skeleton track containing delays and cue markers (silence-filled by default).
  * **Line 4**: Variations track containing subdivision hits, amplitudes, and durations.
* The synthesis module pre-loads sample clips from the `sounds/` subdirectories into memory.
* It computes the sample length for each subdivision slice:
  $$\text{slice\_samples} = \frac{60 \times \text{sample\_rate}}{\text{tempo} \times \text{subdivision}}$$
* Sound samples are faded with a cosine window to remove clicking artifacts, scaled by amplitude, and added to the output array.
* The outputs are exported as three `.wav` files:
  * `input.wav`: The original seed rhythm.
  * `output.wav`: The generated continuation only.
  * `inputoutput.wav`: The combined seed and continuation.

---

## Configuration (`settings.py`)

Modify `settings.py` to tune the generation behavior and audio parameters:

```python
# Generation Parameters
TEMPERATURE = 1.0               # Higher values increase creativity; lower values force predictability.
TOP_K = 3                       # Restrict next-token choices to top K logits.
TOP_P = None                    # Restrict choices to a cumulative probability threshold (e.g., 0.9).
DO_SAMPLE = True                # Enable sampling (if False, uses greedy decoding/ArgMax).
NUMBER_OF_OUTPUT_CYCLES = 20    # Number of cycles to generate.
CHECKPOINT = "./best.pt"        # Checkpoint path of the trained model.

# Audio Parameters
AMP = 1.5                       # Amplitude gain multiplier for synthesis.
TEMPO = 120.0                   # Output beats-per-minute (BPM).
```

---

## Setup and Execution

Quickstart commands:

```bash
# Create and activate environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Place the model checkpoint named "best.pt" in the root directory, then run:
python3 main.py
```
