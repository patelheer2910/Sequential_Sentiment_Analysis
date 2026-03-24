# Emotion Propagation in YouTube Transcripts 🧠🎥

This project explores how **emotions evolve and propagate over time in spoken content**, using YouTube video transcripts as a testbed.

Given a video, the system extracts the transcript, assigns an initial emotion to each utterance using a transformer-based classifier, propagates emotions across neighboring utterances using probabilistic/dynamical models, and visualizes emotion timelines, distributions, and drift.

---

## Why This Exists

Most sentiment analysis pipelines assume independence between sentences. Humans don't work that way.

Emotion has inertia. It leaks. It competes. It decays. This project treats emotion as a **sequence-level phenomenon**, borrowing ideas from belief propagation and cognitive modeling to see how emotional context reshapes local predictions.

---

## Engineering Decisions & Changelog

This section documents what was tried, what broke, and why the current implementation looks the way it does. Each entry follows: **what changed, what it fixed, why not the obvious alternative**.

### 1. Classifier: Why a Pre-trained HuggingFace Model, Not Fine-Tuned

**Decision:** Use `michellejieli/emotion_text_classifier` off the shelf via `transformers.pipeline`.

**What was considered first:** Fine-tuning a BERT variant on a labeled emotion dataset (GoEmotions, SemEval). This would have given us a model tailored to conversational transcript language, which differs significantly from the training data of most off-the-shelf models.

**Why we didn't:** The core research question here is *propagation*, not classification. Sinking time into dataset curation, training loops, and hyperparameter search would have been scope creep. The pre-trained model outputs 7 discrete emotion labels (anger, disgust, fear, joy, neutral, sadness, surprise), which is enough granularity for the propagation algorithms to operate on. The model serves as a "good enough" signal source; the propagation layer is where the real work happens.

**What broke without this:** Earlier iterations had commented-out pickle-based model loading (`model.pkl`), suggesting an attempt to serialize a trained model for faster startup. This was abandoned because HuggingFace caching already handles this, and Streamlit's `@st.cache_resource` ensures the model loads exactly once per session.

---

### 2. Neutral Penalty (0.955) in LCA: Why Suppress the Default Label

**Decision:** In `leaky_competing_accumulators`, the `neutral` emotion is scaled down by a 0.955 factor at initialization AND during accumulation, and is excluded from neighbor-to-neighbor influence propagation entirely.

**What problem this solved:** Without the penalty, the classifier's most common output, `neutral`, dominates the propagation. When roughly 40 to 60 percent of transcript lines start as neutral, the LCA model converges to an almost entirely neutral sequence. The propagation becomes meaningless.

**Why not just remove neutral from the label set:** Neutral is a legitimate emotion. Some transcript segments genuinely carry no strong sentiment. Removing it entirely forces every line to be "emotional," which introduces its own bias. The penalty is a compromise: neutral can still win, but it has to earn it against competing emotions that get neighbor influence.

**Why 0.955 specifically:** Empirically tuned. Values below 0.9 caused neutral to nearly vanish. Values above 0.97 had negligible effect. 0.955 keeps neutral as a plausible outcome without letting it steamroll everything else.

---

### 3. Two Propagation Algorithms, Not One

**Decision:** Implement both Leaky Competing Accumulators (LCA) and Loopy Belief Propagation (LBP) as separate options.

**What each does differently:**

- **LCA** models emotions as competing signals with decay and mutual inhibition. Each utterance's emotion accumulator loses energy over time (decay), suppresses other emotions at the same position (inhibition), and receives signal from immediate neighbors (influence). This is better for **short-range dynamics**, such as an angry sentence making the next one slightly less neutral.

- **LBP** smooths emotion distributions over a sliding window using additive neighbor influence. It initializes beliefs in log-space (to prevent underflow), then iterates in probability space. This is better for **long-range consistency**, ensuring a 10-minute rant doesn't flip to joy mid-way because of one ambiguous line.

**Why not just one:** They answer different questions. LCA shows how emotions *compete*. LBP shows how emotions *spread*. The Streamlit UI lets the user toggle between them and tune parameters, making the difference observable.

**What broke in early LBP:** The first version used pure multiplicative message passing (standard BP). This caused numerical underflow: probabilities multiplied to zero after a few iterations on long transcripts. The fix was initializing beliefs in `math.log` space, then converting to probability space for the iteration loop. The current version uses additive influence (`+= neighbor * 0.3`) instead of multiplicative, which is technically not standard BP but is numerically stable and produces usable results.

---

### 4. Transcript Preprocessing: Why Group by Minute

**Decision:** In `preprocess.py`, within `normalize_yt()`, transcript entries are grouped by minute (`floor(start / 60)`) and concatenated into single text blocks.

**What this solved:** YouTube transcripts arrive as hundreds of tiny fragments, sometimes just two or three words each, timestamped to fractions of a second. Running the emotion classifier on "you know" or "um" produces garbage labels. Grouping by minute creates paragraph-length chunks that the classifier can meaningfully score.

**Why not sentence-level splitting instead:** YouTube auto-generated transcripts have no punctuation. Sentence boundary detection (e.g., spaCy's sentencizer) would need punctuation to work reliably. Minute-based grouping is a brute-force alternative that doesn't require any NLP preprocessing. It uses the timing metadata YouTube already provides.

**Trade-off:** This means the system's temporal resolution is roughly one minute. Sub-minute emotional shifts (a single punchline, a sudden tonal change) get averaged into the surrounding text. This is an acceptable loss for an exploration tool.

---

### 5. Stopword Removal: Commented Out, and Why

**Decision:** `preprocess.py` imports and then comments out stopword removal. The `remove_stop_words` function exists but is never called.

**What happened:** The emotion classifier's performance *degraded* with stopword removal. Words like "not," "no," "but," and "very" are critical sentiment signals. Standard NLTK stopword lists include these. Removing them turned "I'm not happy" into "happy," flipping the predicted emotion entirely.

**Why the code is still there:** It was an intentional experiment. Leaving it commented out documents the decision for anyone reading the code: "yes, we tried this, and it made things worse."

---

### 6. Proxy Configuration for YouTube Transcript Fetching

**Decision:** `main.py` uses `WebshareProxyConfig` with hardcoded credentials for fetching transcripts, with a 3-retry fallback chain: proxy, then direct English, then any available language.

**What broke:** YouTube aggressively rate-limits transcript API calls from cloud environments (Streamlit Cloud, Heroku, etc.). Direct calls fail with `CouldNotRetrieveTranscript` after a few requests. The proxy routes requests through residential IPs to avoid this.

**Why not use the official YouTube Data API v3:** The Data API provides metadata (titles, descriptions, thumbnails) but **does not expose transcripts**. The `youtube_transcript_api` library scrapes them from the player page, which is inherently fragile and rate-limited. The proxy is the least-bad workaround.

**Known issue:** The proxy credentials are hardcoded in the source. This is a security concern for any public deployment. A production version should use `st.secrets` or environment variables (the commented-out `st.secrets` references show this was intended but not completed).

---

### 7. BLEU Score as a Stability Metric: An Unconventional Choice

**Decision:** Use BLEU score (from `nltk.translate.bleu_score`) to compare original predictions against propagated predictions, with bigram weights `(0.5, 0.5, 0, 0)`.

**What this measures:** How much the propagation *changed* the original labels. A high BLEU means the propagated sequence is very similar to the original, meaning the propagation didn't do much. A low BLEU means significant redistribution happened.

**Why BLEU and not edit distance or accuracy:** BLEU captures *sequential* similarity, not just label-level agreement. Two sequences with the same emotion counts but different orderings will score differently. Since propagation is a sequential operation, a sequential metric makes more sense than a bag-of-labels comparison.

**Why the smoothing function:** Without `SmoothingFunction().method1`, BLEU returns 0.0 whenever there's a zero-count n-gram (common in short transcripts). The smoothing adds a small epsilon to prevent this.

**Caveat:** This is a diagnostic metric, not a ground-truth evaluation. There's no "correct" propagated sequence to compare against. The score tells you how aggressive the propagation was, not whether it was right.

---

### 8. Emotion Drift Score: Measuring Transition Fidelity

**Decision:** `emotion_drift_score()` measures how well the propagated sequence preserves the *transition structure* of the original, covering both stable stretches (same emotion across consecutive lines) and genuine transitions (emotion changes).

**What this captures that BLEU doesn't:** BLEU measures overall sequence similarity. Drift score measures whether the propagation respects the *dynamics*. If the original had a stable "joy" block followed by a transition to "sadness," does the propagated version preserve that structure?

**Known bug / design choice:** The function subtracts `n=3` from the total transitions (`total_transitions = len(true_emotions) - n - 1`) but only checks `i` and `i+1` pairs. The `n` parameter is never used as a window; it just reduces the denominator. This means the score slightly inflates for short transcripts. Whether this is intentional smoothing or a bug depends on interpretation.

---

## Architecture

```
Sequential_Sentiment_Analysis/
├── main.py              # Streamlit app: UI, state management, caching
├── preprocess.py        # Transcript cleaning: minute grouping, lemmatization, normalization
├── propagation.py       # LCA + LBP algorithms, BLEU, drift score
├── visualization.py     # Emotion timeline + distribution charts
├── load_model.py        # Model loading utilities
├── requirements.txt
├── emotion_distribution.png
└── line_chart.png
```

---

## Models & Methods

**Emotion Classification:** `michellejieli/emotion_text_classifier` via HuggingFace `transformers`. Outputs one of 7 labels per text chunk: anger, disgust, fear, joy, neutral, sadness, surprise.

**Leaky Competing Accumulators:** Emotions compete over time with configurable decay (how fast emotions fade), inhibition (how much one emotion suppresses others at the same position), and influence (how much neighbors affect each other). Neutral is penalized and excluded from propagation to prevent label collapse.

**Loopy Belief Propagation:** Smooths emotion distributions over a sliding window using additive neighbor influence. Initialized in log-space to prevent underflow. Iterates in probability space with normalization at each step.

---

## Installation

```bash
git clone https://github.com/patelheer2910/Sequential_Sentiment_Analysis.git
cd Sequential_Sentiment_Analysis
pip install -r requirements.txt
```

Python 3.10+ recommended.

---

## Running the App

```bash
streamlit run main.py
```

Open the local URL shown in your terminal.

---

## How to Use

1. Paste a YouTube URL or video ID
2. Click **Fetch transcript**
3. Choose a propagation algorithm (LCA for short-range dynamics, LBP for long-range consistency)
4. Tune parameters: higher influence = stronger propagation, higher decay = faster fading
5. Run propagation and explore emotion timelines, distribution shifts, and the color-coded transcript

Longer videos take more time. That's the price of context.

---

## Limitations

- **Transcript quality varies wildly.** Auto-generated YouTube captions have no punctuation, frequent errors, and miss tone entirely.
- **Discrete labels, not continuous.** The 7-label scheme can't capture blended emotions or intensity gradients.
- **Propagation models are heuristic.** LCA and LBP are borrowed metaphors, not neuroscientific truths.
- **Minute-level resolution.** Sub-minute emotional shifts are averaged away by the preprocessing grouping.
- **Proxy credentials are hardcoded.** A deployment concern that should be addressed before any public hosting.

---

## Future Directions

- Continuous emotion representations (valence/arousal space instead of discrete labels)
- Multimodal fusion (audio tone + text content)
- Learned propagation via graph neural networks (replace hand-tuned algorithms with data-driven ones)
- Cross-video emotional motif analysis (do TED talks follow similar emotional arcs?)

---

## License

MIT License
