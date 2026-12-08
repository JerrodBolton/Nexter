# Nexter

**A Python learning assistant that predicts user intent.**

Nexter reads a short message and predicts whether the user wants a reminder, learning help, planning, or motivation. It shows the predicted category and a model confidence score, and lets the user save corrections for later retraining.

The project focuses on building, training, explaining, and evaluating a small neural network.

**Status:** In development. The dataset, the baseline model, the neural network, and the desktop app work. The app uses the neural network. The final test-set evaluation is not built yet.

## Project goals

- Build a labeled dataset of everyday requests.
- Train a small neural network to classify previously unseen messages.
- Display predictions through a simple desktop interface.
- Save user corrections for deliberate retraining.
- Measure performance and explain how the network learns.

## Intent categories

| Label | Meaning | Example input |
|---|---|---|
| `reminder` | The user wants to remember a task. | “Remind me to study Java tonight.” |
| `learning_help` | The user wants an explanation or help understanding a topic. | “Explain binary search in simple words.” |
| `planning` | The user wants to organize tasks or time. | “Help me organize my study schedule.” |
| `motivation` | The user wants encouragement. | “I need some encouragement to keep studying.” |

Version one predicts the category. Scheduling actual reminders, generating explanations, and creating plans are possible later features. Rules for ambiguous messages are in [`docs/labeling_rules.md`](docs/labeling_rules.md).

## First-version features

- [x] Accept a typed message.
- [x] Validate empty or whitespace-only input (and messages over 500 characters).
- [x] Predict one of the four intent categories.
- [x] Display the predicted label, model confidence, and the score for every category.
- [x] Let the user choose a corrected label.
- [x] Save corrections separately from the original dataset.
- [x] Load a saved model and its text-processing pipeline.
- [ ] Explain how to train, evaluate, and run the application. *Training and running are documented below; evaluation is not built yet.*

Saving a correction does not change the model. Corrections must be reviewed and included in a later training run.

## Technology

Tested with Python 3.14.10 (64-bit) on Windows 11. Exact package versions are pinned in `requirements.txt`.

| Tool | Version | Use |
|---|---|---|
| Python | 3.14.10 | Application and training code |
| scikit-learn | 1.9.1 | TF-IDF text features, logistic-regression baseline, `MLPClassifier` neural network, evaluation |
| CustomTkinter | 6.0.0 | Desktop message input, prediction display, and correction controls |
| joblib | 1.6.0 | Save and load the fitted preprocessing/model pipeline |
| CSV / JSON | — | Labeled examples, corrections, model metadata, and evaluation results |

A 64-bit Python is required: scikit-learn does not publish ready-made packages for 32-bit Windows Python. No API key or external language model is used.

## Setup

From the project folder, create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS or Linux
```

If `python` opens the Microsoft Store on Windows, use `py` instead, or re-run the Python installer with “Add python.exe to PATH” ticked.

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

| Command | What it does |
|---|---|
| `python -m src.data` | Validates `data/intents.csv` and writes the train/validation/test splits to `data/splits/`. Only needed after editing the dataset. Use `--seed` to change the random seed (default 42). |
| `python train.py` | Trains the baseline and the neural network on the training split, selects each one's settings on the validation split, and saves each model, its metadata, and a validation report. Use `--model baseline` or `--model network` to train only one. |
| `python app.py` | Opens the desktop app. Uses the neural network if it has been trained, otherwise the baseline; the window title shows which. |
| `python -m unittest` | Runs the 37 tests. |

### Using the app

1. Type a message and press **Enter** or click **Predict**.
2. Read the predicted category, the confidence, and the bar for each category. If none of the words were in the training data, the app warns that the prediction is close to a guess.
3. If the prediction is wrong, choose the right category and click **Save correction**. It is appended to `data/feedback/corrections.csv` with the message, original prediction, corrected label, confidence, model name, and timestamp.

If no model has been trained, the app says so and disables prediction.

## How the model works

1. Read the labeled messages from the training split.
2. Convert each message into numerical features with TF-IDF: each word gets a weight that rises the more it appears in the message and falls the more common it is across all messages.
3. Pass the features to a classifier that produces a probability for each of the four categories.
4. During training, compare predictions with the correct labels and adjust the classifier's weights to reduce the error.
5. Save the fitted TF-IDF processor and classifier together as one pipeline, with metadata such as the label order and vocabulary size.
6. In the app, apply the same saved pipeline to each new message.

The **baseline** classifier is logistic regression: each TF-IDF feature has one weight per category.

The **neural network** (`MLPClassifier`) adds one hidden layer between the TF-IDF input and the four outputs:

1. Every TF-IDF feature connects to every hidden unit. A hidden unit adds up its weighted inputs and passes the result through ReLU (negative values become 0), so it can respond to combinations of words, not just single words.
2. The hidden units connect to four outputs, and softmax turns the outputs into probabilities that add up to 1.
3. Training uses the Adam optimizer to reduce cross-entropy loss: how much probability the network gave to the wrong categories. An L2 penalty (`alpha`) keeps weights small so the network does not just memorize the 168 training messages.

Both models are trained on the same splits with the same seed.

A confidence score is the model's estimated probability for a category. It does not guarantee correctness or prove that a message belongs to one of the supported categories.

## Project structure

```text
Nexter/
    README.md
    requirements.txt            pinned, tested dependency versions
    app.py                      desktop app
    train.py                    trains and selects the baseline and the neural network
    src/
        data.py                 dataset loading, validation, and splitting
        inputs.py               message validation
        classifier.py           build, evaluate, predict, save, and load pipelines
        feedback.py             save and load corrections
    data/
        intents.csv             labeled dataset (240 messages)
        splits/                 train.csv, validation.csv, test.csv, split_info.json
        feedback/
            corrections.csv     created when the first correction is saved (not committed)
    models/
        baseline_pipeline.joblib, baseline_metadata.json
        network_pipeline.joblib, network_metadata.json
    reports/
        baseline_validation.json, network_validation.json
    docs/
        labeling_rules.md
    tests/
        test_data.py, test_inputs.py, test_classifier.py, test_feedback.py
```

Planned: `evaluate.py`, test-set reports and a comparison, `docs/architecture.md`, and screenshots.

## Dataset

`data/intents.csv` has `text` and `label` columns and 240 hand-written messages, 60 per category. An optional `group` column can mark paraphrases of the same request.

```csv
text,label
Remind me to review my notes,reminder
Explain how a Python loop works,learning_help
Help me organize tomorrow,planning
I need encouragement to finish this assignment,motivation
```

When the dataset is loaded:

- Text is trimmed; empty text, unknown labels, and missing columns stop loading with the line number.
- Duplicates (ignoring case and punctuation) are removed. The same text with two different labels is an error.
- Messages in the same `group` always go into the same split.

The splits are stratified 70% / 15% / 15% with seed 42:

| Split | reminder | learning_help | planning | motivation | Total |
|---|---|---|---|---|---|
| train | 42 | 42 | 42 | 42 | 168 |
| validation | 9 | 9 | 9 | 9 | 36 |
| test | 9 | 9 | 9 | 9 | 36 |

`data/splits/split_info.json` records the seed, these counts, and a SHA-256 fingerprint of `intents.csv` that identifies the dataset version. TF-IDF is fitted on the training split only.

Validation data is used for choosing settings. The test set is reserved for the final comparison and is never added to training data. Reviewed feedback can extend the training data, but must be checked against the reserved examples first. Private messages are kept out of the dataset and feedback files.

## Evaluation

The baseline and the neural network are trained on the same splits. Settings are chosen on validation data, then the selected models are evaluated once on the same held-out test set.

Saved for each model: accuracy and macro F1; precision, recall, and F1 per category; a confusion matrix; training settings, package versions, random seed, and dataset version; and examples of correct predictions and errors.

To compare a later improvement, keep the original model and evaluate both on the unchanged test set. Repeated tuning against test results weakens its value as an independent check.

### Results so far

Validation split only. The test set has not been used yet.

**Baseline (TF-IDF + logistic regression).**

Six settings were tried (single words or words plus word pairs, each with regularization C = 0.1, 1, 10). Single words with C = 10 scored best, with a vocabulary of 448 words.

| Category | Precision | Recall | F1 |
|---|---|---|---|
| reminder | 0.82 | 1.00 | 0.90 |
| learning_help | 0.73 | 0.89 | 0.80 |
| planning | 0.70 | 0.78 | 0.74 |
| motivation | 0.75 | 0.33 | 0.46 |
| **Overall** | accuracy **0.75** | | macro F1 **0.725** |

Confusion matrix (rows are true labels, columns are predictions):

| | reminder | learning_help | planning | motivation |
|---|---|---|---|---|
| **reminder** | 9 | 0 | 0 | 0 |
| **learning_help** | 0 | 8 | 0 | 1 |
| **planning** | 0 | 2 | 7 | 0 |
| **motivation** | 2 | 1 | 3 | 3 |

Motivation is the weakest category: 6 of 9 were missed, most often predicted as planning. Motivation messages tend to describe a feeling (“I'm exhausted but I still have work to do”) instead of using a keyword the model has learned. With only 9 messages per category, one prediction changes a category's recall by about 0.11, so these figures are rough.

**Neural network (TF-IDF + one hidden layer).**

Twelve settings were tried (single words or words plus word pairs; 16 or 64 hidden units; alpha = 0.0001, 0.01, 1). Words plus word pairs, 16 hidden units, and alpha = 0.01 scored best, with a vocabulary of 1,272 words and pairs.

| Category | Precision | Recall | F1 |
|---|---|---|---|
| reminder | 0.90 | 1.00 | 0.95 |
| learning_help | 0.89 | 0.89 | 0.89 |
| planning | 0.69 | 1.00 | 0.82 |
| motivation | 0.75 | 0.33 | 0.46 |
| **Overall** | accuracy **0.81** | | macro F1 **0.779** |

| | reminder | learning_help | planning | motivation |
|---|---|---|---|---|
| **reminder** | 9 | 0 | 0 | 0 |
| **learning_help** | 0 | 8 | 0 | 1 |
| **planning** | 0 | 0 | 9 | 0 |
| **motivation** | 1 | 1 | 4 | 3 |

The network gets two more validation messages right than the baseline (29 of 36 against 27), both in planning. Motivation is no better: it still misses 6 of 9, and 4 of those are now predicted as planning. Two messages is a small difference on 36 examples, and the network's setting was chosen on these same messages, so the held-out test set is needed before calling it better.

Full details are in `reports/` and `models/` (`*_validation.json`, `*_metadata.json`).

## Development milestones

1. [x] **Prepare the data:** Write labeling rules, collect examples, remove duplicates, and save the splits.
2. [x] **Build the baseline:** Train and validate a simple classifier to establish a comparison.
3. [ ] **Build the neural model:** Train the small network, select settings, and save its pipeline and metadata.
4. [ ] **Evaluate:** Compare selected models on the test set and record results and mistakes.
5. [x] **Build the interface:** Add message input, prediction output, and helpful error messages.
6. [x] **Add corrections:** Save the message, original prediction, corrected label, confidence, and timestamp.
7. [ ] **Improve deliberately:** Review feedback, retrain, and document the comparison.
8. [ ] **Prepare the demonstration:** Capture screenshots and explain the network and its limitations.

**Next task:** Add the `MLPClassifier` neural network to `train.py`, then write `evaluate.py` to compare it with the baseline on the test set.

## Completion checklist

- [x] A clean environment can install the recorded dependencies.
- [ ] Training produces a saved pipeline and metadata. *(Done for the baseline; the neural network is still to come.)*
- [ ] Evaluation produces reproducible metrics on the reserved test set.
- [x] The interface classifies new messages without retraining on every input.
- [x] Empty input and a missing model produce understandable messages.
- [x] A correction is saved and survives an application restart.
- [x] Saving feedback leaves the active model unchanged until deliberate retraining.
- [ ] Baseline and neural-model results are documented, even if the baseline performs better.
- [ ] Architecture, screenshots, limitations, and personal contribution are documented.

## Known limitations

- A small dataset (240 messages) may not represent the variety of real requests.
- The baseline misses most motivation messages that describe feelings rather than asking directly.
- Messages can contain more than one intent, while version one predicts a single label.
- Unsupported requests still receive one of the four labels; the app only warns when none of the words are known.
- High confidence can accompany an incorrect prediction.
- Recognizing a reminder request does not create a scheduled reminder.

## Portfolio evidence

Nexter is intended to support these AI objective areas. Confirm the official wording and suitability during review.

| Objective area | Evidence to prepare |
|---|---|
| AI 3 — Machine-learning systems | Dataset, split method, preprocessing, training code, saved pipeline, and evaluation results |
| AI 5 — Neural networks | Network diagram and explanation of inputs, hidden layers, outputs, weight updates, errors, and limitations |

**Repository:** https://github.com/JerrodBolton/Nexter

Course, professor, screenshots, and demonstration link should be added once confirmed. Objective completion is not claimed by this plan.

## License

No license has been selected yet. Choose a license before distributing the project for reuse.
