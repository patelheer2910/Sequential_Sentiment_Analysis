# Emotion Propagation in YouTube Transcripts 🧠🎥

This project explores how **emotions evolve and propagate over time in spoken content**, using YouTube video transcripts as a testbed.
Given a video, the system:

1. Extracts the transcript
2. Assigns an initial emotion to each utterance using a transformer-based classifier
3. Propagates emotions across neighboring utterances using probabilistic / dynamical models
4. Visualizes emotion timelines, distributions, and drift

The result is an interactive tool for studying **temporal emotion dynamics** rather than treating sentiment as isolated text snippets.

---

## Why this project exists

Most sentiment analysis pipelines assume independence between sentences. Humans don’t work that way.

Emotion has inertia. It leaks. It competes. It decays.

This project treats emotion as a **sequence-level phenomenon**, borrowing ideas from belief propagation and cognitive modeling to see how emotional context reshapes local predictions.

---

## Features

* 📺 YouTube transcript ingestion (URLs, Shorts, embeds, or raw IDs)
* 🤖 Transformer-based emotion classification (Hugging Face)
* 🔄 Emotion propagation algorithms:

  * **Leaky Competing Accumulators**
    Models emotion persistence, decay, and inhibition
  * **Loopy Belief Propagation**
    Models local contextual smoothing over a sliding window
* 📈 Visual analytics:

  * Emotion timeline
  * Emotion distribution (before vs after propagation)
* 📊 Quantitative metrics:

  * BLEU score (stability comparison)
  * Emotion drift score
* 🧪 Interactive Streamlit UI with tunable parameters

---

## Architecture Overview

```
Emotion_prop/
├── main.py              # Streamlit application
├── preprocess.py        # Transcript cleaning & normalization
├── propagation.py       # Emotion propagation algorithms
├── visualization.py     # Charts and plots
├── load_model.py        # Model loading utilities
├── requirements.txt
├── emotion_distribution.png
├── line_chart.png
```

---

## Models & Methods

### Emotion Classification

* **Model**: `michellejieli/emotion_text_classifier`
* **Framework**: Hugging Face `transformers`
* Output: One emotion label per transcript line

### Propagation Algorithms

**Leaky Competing Accumulators**

* Emotions compete over time
* Supports decay, inhibition, and cross-line influence
* Useful for short-term emotional dynamics

**Loopy Belief Propagation**

* Smooths emotion labels over local context windows
* Useful for long-range emotional consistency

Both should be understood as **working models**, not ground truth. They are lenses, not oracles.

---

## Installation

```bash
git clone https://github.com/your-username/Emotion_prop.git
cd Emotion_prop
pip install -r requirements.txt
```

Python 3.10+ is recommended.

---

## Running the App

```bash
streamlit run main.py
```

Then open the local URL shown in your terminal.

---

## How to Use

1. Paste a YouTube URL or video ID
2. Click **Fetch transcript**
3. Choose a propagation algorithm
4. Tune parameters (decay, influence, window size, iterations)
5. Run propagation
6. Explore:

   * Emotion timelines
   * Distribution shifts
   * Color-coded transcript output

Longer videos will take more time. That’s the price of context.

---

## Metrics Explained

* **BLEU Score**
  Measures how much propagated emotions diverge from original predictions

* **Emotion Drift Score**
  Quantifies cumulative emotional change across the transcript

Neither metric claims objectivity. They’re diagnostics, not verdicts.

---

## Limitations & Notes

* Relies on YouTube transcripts (quality varies wildly)
* Emotion labels are discrete, not dimensional
* Propagation models are heuristic, not neuroscientific truths
* Proxy configuration may be required for transcript fetching

This is an exploration tool, not a production sentiment engine.

---

## Future Directions

* Continuous emotion representations (valence–arousal)
* Multimodal fusion (audio + text)
* Learned propagation via graph neural networks
* Cross-video emotional motif analysis

Emotion is structure. This project is a first pass at mapping it.

---

## License

MIT License
